// ia-local, prototype benchmark v0.4.
//
// Objectif : mesurer sur le telephone cible (Galaxy SM-A715F/DS,
// Snapdragon 730, Adreno 618, 6 Go RAM) ce qui decidera la repartition
// du futur moteur d'inference :
//   1. bande passante memoire (copie / triad, 1 et 4 threads)
//   2. matvec float 4096x4096 (decode, limite par la memoire),
//      1/2/4/8 threads, NEON quand disponible
//   3. matmul 512^3 (prefill, limite par le calcul), 4 threads
//   4. GPU via OpenCL charge dynamiquement (dlopen "libOpenCL.so") :
//      matvec et matmul, temps kernel seul et transferts separes
// v0.2 (apres mesures v0.1 sur l'appareil : ~10-11 Go/s, matvec float
// meilleur a 1 thread, OpenCL bloque par Android) :
//   5. matvec float 1 thread epingle sur un gros coeur
//   6. matvec Q4 groupes de 32, dequantification NEON (decode reel)
//   7. GPU Vulkan compute (dlopen "libvulkan.so", SPIR-V glslc) :
//      matvec et matmul, OpenCL reduit a un constat rapide
// v0.3 (apres mesures v0.2.2 : Q4 CPU 7,80 ms limite dequantification,
// matvec GPU naif 40,71 ms non coalesce, DEVICE_LOST watchdog sur
// 50 dispatchs en une soumission ~2 s) :
//   8. Q4 CPU optimise : layout nibbles entrelace, correction -8 par
//      sommes de x precalculees, 4 accumulateurs, prefetch, variante
//      SDOT int8 (dotprod) si le CPU le declare, variante groupe 64
//      scales fp16, threads epingles sur les gros coeurs
//   9. Matvec Vulkan coalesce (poids transposes, vec4, Q4 GPU),
//      soumissions separees anti-watchdog (< ~200 ms GPU/soumission)
// v0.4 (apres mesures v0.3 : dotprod oui, Q4 SDOT g32 2,14 ms a
// 2 threads, plancher memoire ~0,95 ms ; GPU decode perdant, Q4 GPU
// 9,14 ms, vec4 float 11,56 ms, seulement 4096 threads) :
//  10. SDOT multi-lignes (2 et 4 lignes/thread, activations int8
//      chargees une fois par groupe et reutilisees, unpack par shifts
//      signes sur nibbles signes, prefetch variante), SDOT g32 scales
//      fp16 ; SDOT v0.3 garde en reference
//  11. Matvec Vulkan split-K (float vec4 et Q4, 8/16 partiels par
//      ligne = 32-64k threads, reduction finale separee)
//
// Code defensif : toute erreur est rapportee dans le texte retourne,
// rien ne doit crasher. OpenCL est declare a la main (pas de header
// Khronos dans le NDK) et resolu par dlsym.

#include <jni.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define IA_HAVE_NEON 1
#else
#define IA_HAVE_NEON 0
#endif

#include <dlfcn.h>
#include <cerrno>
#include <sched.h>
#if defined(__linux__) || defined(__ANDROID__)
#include <sys/auxv.h>
#endif

// SPIR-V : genere au build par le glslc du NDK depuis les .comp
// (voir CMakeLists.txt). Le header embarque corrige n'est qu'un
// fallback explicite (IA_LOCAL_USE_EMBEDDED_SPV=ON / compilation hote).
#ifdef IA_LOCAL_GENERATED_SPV
#include "shaders_spv_generated.h"
#else
#include "shaders_spv.h"
#endif

namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

std::string fmt(const char* pattern, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, pattern);
    std::vsnprintf(buf, sizeof(buf), pattern, ap);
    va_end(ap);
    return std::string(buf);
}

// Journal d'etapes (v0.2.1) : avant chaque etape, le natif appelle
// MainActivity.onBenchStep(String), qui ecrit l'etape courante dans
// SharedPreferences avec commit synchrone. Si le processus meurt
// (crash pilote, LMK...), l'etape reste lisible au prochain lancement.
struct StepReporter {
    JNIEnv* env = nullptr;
    jobject thiz = nullptr;
    jmethodID method = nullptr;
};
StepReporter g_steps;

void step(const char* name) {
    if (g_steps.env == nullptr || g_steps.method == nullptr) return;
    jstring js = g_steps.env->NewStringUTF(name);
    if (js == nullptr) { g_steps.env->ExceptionClear(); return; }
    g_steps.env->CallVoidMethod(g_steps.thiz, g_steps.method, js);
    g_steps.env->DeleteLocalRef(js);
    if (g_steps.env->ExceptionCheck()) g_steps.env->ExceptionClear();
}

// Execute fn(begin, end) sur `threads` fils couvrant [0, n).
template <typename F>
void parallel_for(int64_t n, int threads, F&& fn) {
    if (threads <= 1 || n <= 1) {
        fn(0, n);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(threads - 1));
    int64_t chunk = (n + threads - 1) / threads;
    for (int t = 1; t < threads; ++t) {
        int64_t begin = chunk * t;
        int64_t end = std::min(n, begin + chunk);
        if (begin >= end) break;
        pool.emplace_back([&fn, begin, end]() { fn(begin, end); });
    }
    fn(0, std::min(n, chunk));
    for (auto& th : pool) th.join();
}

// ------------------------------------------------------------------
// 1. Bande passante memoire
// ------------------------------------------------------------------

std::string bench_bandwidth() {
    std::string out = "== Bande passante memoire ==\n";
    // 32 M floats = 128 Mo par tableau, 3 tableaux = 384 Mo.
    const int64_t n = 32LL * 1024 * 1024;
    std::vector<float> a, b, c;
    try {
        a.assign(static_cast<size_t>(n), 0.0f);
        b.assign(static_cast<size_t>(n), 1.0f);
        c.assign(static_cast<size_t>(n), 2.0f);
    } catch (...) {
        return out + "  allocation impossible (384 Mo), test saute\n";
    }
    const int reps = 10;
    const double bytes_copy = 2.0 * n * sizeof(float);   // lu + ecrit
    const double bytes_triad = 3.0 * n * sizeof(float);  // 2 lus + 1 ecrit

    for (int threads : {1, 4}) {
        step(fmt("CPU bande passante copie %d thread(s)", threads).c_str());
        // Copie a = b
        auto t0 = Clock::now();
        for (int r = 0; r < reps; ++r) {
            parallel_for(n, threads, [&](int64_t begin, int64_t end) {
                std::memcpy(a.data() + begin, b.data() + begin,
                            static_cast<size_t>(end - begin) * sizeof(float));
            });
        }
        double dt = seconds_since(t0);
        out += fmt("  copie  %d thread(s) : %6.2f Go/s  (%.1f ms/iter)\n",
                   threads, bytes_copy * reps / dt / 1e9, dt * 1e3 / reps);

        step(fmt("CPU bande passante triad %d thread(s)", threads).c_str());
        // Triad a = b + 1.5 * c
        t0 = Clock::now();
        for (int r = 0; r < reps; ++r) {
            parallel_for(n, threads, [&](int64_t begin, int64_t end) {
                const float* bp = b.data();
                const float* cp = c.data();
                float* ap = a.data();
                for (int64_t i = begin; i < end; ++i) {
                    ap[i] = bp[i] + 1.5f * cp[i];
                }
            });
        }
        dt = seconds_since(t0);
        out += fmt("  triad  %d thread(s) : %6.2f Go/s  (%.1f ms/iter)\n",
                   threads, bytes_triad * reps / dt / 1e9, dt * 1e3 / reps);
    }
    out += fmt("  (controle : a[0]=%.2f, a[n-1]=%.2f)\n",
               static_cast<double>(a.front()), static_cast<double>(a.back()));
    return out;
}

// ------------------------------------------------------------------
// 2. Matvec (decode)
// ------------------------------------------------------------------

inline float dot_row(const float* row, const float* x, int64_t cols) {
#if IA_HAVE_NEON
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int64_t j = 0;
    for (; j + 8 <= cols; j += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(row + j), vld1q_f32(x + j));
        acc1 = vfmaq_f32(acc1, vld1q_f32(row + j + 4), vld1q_f32(x + j + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; j < cols; ++j) sum += row[j] * x[j];
    return sum;
#else
    float sum = 0.0f;
    for (int64_t j = 0; j < cols; ++j) sum += row[j] * x[j];
    return sum;
#endif
}

void matvec_cpu(const float* m, const float* x, float* y, int64_t rows,
                int64_t cols, int threads) {
    parallel_for(rows, threads, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
            y[i] = dot_row(m + i * cols, x, cols);
        }
    });
}

std::string bench_matvec_cpu(const float* m, const float* x, float* y,
                             int64_t dim) {
    std::string out = fmt(
        "== Matvec %lldx%lld float (decode, limite memoire) ==\n"
        "  matrice %.0f Mo, NEON %s\n",
        static_cast<long long>(dim), static_cast<long long>(dim),
        dim * dim * sizeof(float) / 1e6, IA_HAVE_NEON ? "oui" : "non");
    const int reps = 30;
    const double bytes = static_cast<double>(dim) * dim * sizeof(float);
    const double flops = 2.0 * dim * dim;
    for (int threads : {1, 2, 4, 8}) {
        step(fmt("CPU matvec float %d thread(s)", threads).c_str());
        matvec_cpu(m, x, y, dim, dim, threads);  // echauffement
        auto t0 = Clock::now();
        for (int r = 0; r < reps; ++r) matvec_cpu(m, x, y, dim, dim, threads);
        double dt = seconds_since(t0);
        out += fmt("  CPU %d thread(s) : %6.2f ms/token, %6.2f Go/s, %6.2f GFLOPS\n",
                   threads, dt * 1e3 / reps, bytes * reps / dt / 1e9,
                   flops * reps / dt / 1e9);
    }
    double checksum = 0.0;
    for (int64_t i = 0; i < dim; ++i) checksum += y[i];
    out += fmt("  (controle : somme y = %.3f)\n", checksum);
    return out;
}

// ------------------------------------------------------------------
// 3. Matmul (prefill)
// ------------------------------------------------------------------

void matmul_cpu(const float* a, const float* b, float* c, int64_t n,
                int threads) {
    // Ordre ikj : b et c parcourus sequentiellement.
    parallel_for(n, threads, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
            float* crow = c + i * n;
            std::memset(crow, 0, static_cast<size_t>(n) * sizeof(float));
            for (int64_t k = 0; k < n; ++k) {
                float aik = a[i * n + k];
                const float* brow = b + k * n;
                for (int64_t j = 0; j < n; ++j) {
                    crow[j] += aik * brow[j];
                }
            }
        }
    });
}

std::string bench_matmul_cpu() {
    const int64_t n = 512;
    std::string out = fmt("== Matmul %lld^3 float (prefill, limite calcul) ==\n",
                          static_cast<long long>(n));
    std::vector<float> a, b, c;
    try {
        a.assign(static_cast<size_t>(n * n), 0.5f);
        b.assign(static_cast<size_t>(n * n), 0.25f);
        c.assign(static_cast<size_t>(n * n), 0.0f);
    } catch (...) {
        return out + "  allocation impossible, test saute\n";
    }
    const int reps = 8;
    step("CPU matmul 512^3 4 threads");
    matmul_cpu(a.data(), b.data(), c.data(), n, 4);  // echauffement
    auto t0 = Clock::now();
    for (int r = 0; r < reps; ++r) matmul_cpu(a.data(), b.data(), c.data(), n, 4);
    double dt = seconds_since(t0);
    double flops = 2.0 * n * n * n;
    out += fmt("  CPU 4 threads : %6.2f ms/iter, %6.2f GFLOPS\n",
               dt * 1e3 / reps, flops * reps / dt / 1e9);
    out += fmt("  (controle : c[0]=%.2f)\n", static_cast<double>(c[0]));
    return out;
}

// ------------------------------------------------------------------
// 4. GPU OpenCL, charge dynamiquement
// ------------------------------------------------------------------

// Types et constantes OpenCL minimaux (aucun header Khronos).
using cl_int = int32_t;
using cl_uint = uint32_t;
using cl_ulong = uint64_t;
using cl_platform_id = void*;
using cl_device_id = void*;
using cl_context = void*;
using cl_command_queue = void*;
using cl_mem = void*;
using cl_program = void*;
using cl_kernel = void*;
using cl_event = void*;
using cl_bool = cl_uint;
using cl_bitfield = cl_ulong;

constexpr cl_bitfield CL_DEVICE_TYPE_GPU = 1u << 2;
constexpr cl_bitfield CL_MEM_READ_WRITE = 1u << 0;
constexpr cl_bitfield CL_MEM_READ_ONLY = 1u << 2;
constexpr cl_bool CL_TRUE = 1;
constexpr cl_uint CL_DEVICE_NAME = 0x102B;
constexpr cl_uint CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002;
constexpr cl_uint CL_PROGRAM_BUILD_LOG = 0x1183;

struct OpenCl {
    void* lib = nullptr;
    cl_int (*clGetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*) = nullptr;
    cl_int (*clGetDeviceIDs)(cl_platform_id, cl_bitfield, cl_uint,
                             cl_device_id*, cl_uint*) = nullptr;
    cl_int (*clGetDeviceInfo)(cl_device_id, cl_uint, size_t, void*, size_t*) = nullptr;
    cl_context (*clCreateContext)(const void*, cl_uint, const cl_device_id*,
                                  void*, void*, cl_int*) = nullptr;
    cl_command_queue (*clCreateCommandQueue)(cl_context, cl_device_id,
                                             cl_bitfield, cl_int*) = nullptr;
    cl_mem (*clCreateBuffer)(cl_context, cl_bitfield, size_t, void*, cl_int*) = nullptr;
    cl_int (*clEnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_bool, size_t,
                                   size_t, const void*, cl_uint, const cl_event*,
                                   cl_event*) = nullptr;
    cl_int (*clEnqueueReadBuffer)(cl_command_queue, cl_mem, cl_bool, size_t,
                                  size_t, void*, cl_uint, const cl_event*,
                                  cl_event*) = nullptr;
    cl_program (*clCreateProgramWithSource)(cl_context, cl_uint, const char**,
                                            const size_t*, cl_int*) = nullptr;
    cl_int (*clBuildProgram)(cl_program, cl_uint, const cl_device_id*,
                             const char*, void*, void*) = nullptr;
    cl_int (*clGetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t,
                                    void*, size_t*) = nullptr;
    cl_kernel (*clCreateKernel)(cl_program, const char*, cl_int*) = nullptr;
    cl_int (*clSetKernelArg)(cl_kernel, cl_uint, size_t, const void*) = nullptr;
    cl_int (*clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint,
                                     const size_t*, const size_t*, const size_t*,
                                     cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (*clFinish)(cl_command_queue) = nullptr;
    cl_int (*clReleaseKernel)(cl_kernel) = nullptr;
    cl_int (*clReleaseProgram)(cl_program) = nullptr;
    cl_int (*clReleaseMemObject)(cl_mem) = nullptr;
    cl_int (*clReleaseCommandQueue)(cl_command_queue) = nullptr;
    cl_int (*clReleaseContext)(cl_context) = nullptr;

    template <typename T>
    bool sym(T& slot, const char* name) {
        slot = reinterpret_cast<T>(dlsym(lib, name));
        return slot != nullptr;
    }

    bool load(std::string& error) {
        // Sur Android, le pilote vendeur expose libOpenCL.so ; il peut
        // etre absent ou bloque par l'espace de noms du linker.
        const char* candidates[] = {"libOpenCL.so", "libOpenCL.so.1"};
        for (const char* path : candidates) {
            lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
            if (lib != nullptr) break;
        }
        if (lib == nullptr) {
            const char* e = dlerror();
            error = fmt("dlopen libOpenCL.so impossible : %s",
                        e != nullptr ? e : "erreur inconnue");
            return false;
        }
        bool ok = true;
        ok &= sym(clGetPlatformIDs, "clGetPlatformIDs");
        ok &= sym(clGetDeviceIDs, "clGetDeviceIDs");
        ok &= sym(clGetDeviceInfo, "clGetDeviceInfo");
        ok &= sym(clCreateContext, "clCreateContext");
        ok &= sym(clCreateCommandQueue, "clCreateCommandQueue");
        ok &= sym(clCreateBuffer, "clCreateBuffer");
        ok &= sym(clEnqueueWriteBuffer, "clEnqueueWriteBuffer");
        ok &= sym(clEnqueueReadBuffer, "clEnqueueReadBuffer");
        ok &= sym(clCreateProgramWithSource, "clCreateProgramWithSource");
        ok &= sym(clBuildProgram, "clBuildProgram");
        ok &= sym(clGetProgramBuildInfo, "clGetProgramBuildInfo");
        ok &= sym(clCreateKernel, "clCreateKernel");
        ok &= sym(clSetKernelArg, "clSetKernelArg");
        ok &= sym(clEnqueueNDRangeKernel, "clEnqueueNDRangeKernel");
        ok &= sym(clFinish, "clFinish");
        ok &= sym(clReleaseKernel, "clReleaseKernel");
        ok &= sym(clReleaseProgram, "clReleaseProgram");
        ok &= sym(clReleaseMemObject, "clReleaseMemObject");
        ok &= sym(clReleaseCommandQueue, "clReleaseCommandQueue");
        ok &= sym(clReleaseContext, "clReleaseContext");
        if (!ok) error = "symboles OpenCL manquants dans libOpenCL.so";
        return ok;
    }
};

// ------------------------------------------------------------------
// 5. Matvec float 1 thread, affinite gros coeur (v0.2)
// ------------------------------------------------------------------

int read_cpu_max_freq_khz(int cpu) {
    char path[128];
    std::snprintf(path, sizeof(path),
                  "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", cpu);
    FILE* f = std::fopen(path, "r");
    if (f == nullptr) return -1;
    int khz = -1;
    if (std::fscanf(f, "%d", &khz) != 1) khz = -1;
    std::fclose(f);
    return khz;
}

std::string bench_matvec_affinity(const float* m, const float* x, float* y,
                                  int64_t dim) {
    std::string out = "== Matvec float 1 thread, affinite gros coeur ==\n";
    unsigned cores = std::thread::hardware_concurrency();
    int best_cpu = -1;
    int best_khz = -1;
    for (unsigned cpu = 0; cpu < cores; ++cpu) {
        int khz = read_cpu_max_freq_khz(static_cast<int>(cpu));
        if (khz > best_khz) {
            best_khz = khz;
            best_cpu = static_cast<int>(cpu);
        }
    }
    if (best_cpu < 0) {
        return out + "  frequences CPU illisibles, test saute\n";
    }
    out += fmt("  gros coeur vise : cpu%d (max %.2f GHz)\n", best_cpu,
               best_khz / 1e6);

    cpu_set_t original;
    CPU_ZERO(&original);
    bool have_original =
        sched_getaffinity(0, sizeof(original), &original) == 0;
    cpu_set_t pinned;
    CPU_ZERO(&pinned);
    CPU_SET(best_cpu, &pinned);
    step(fmt("CPU matvec affinite cpu%d (sched_setaffinity)", best_cpu).c_str());
    if (sched_setaffinity(0, sizeof(pinned), &pinned) != 0) {
        return out + fmt("  sched_setaffinity refuse (errno %d), test saute\n",
                         errno);
    }

    const int reps = 30;
    const double bytes = static_cast<double>(dim) * dim * sizeof(float);
    matvec_cpu(m, x, y, dim, dim, 1);  // echauffement
    auto t0 = Clock::now();
    for (int r = 0; r < reps; ++r) matvec_cpu(m, x, y, dim, dim, 1);
    double dt = seconds_since(t0);

    if (have_original) {
        sched_setaffinity(0, sizeof(original), &original);
    } else {
        // Sans masque d'origine lisible, restaurer tous les coeurs vus
        // pour ne pas laisser le thread epingle pour la suite.
        cpu_set_t all;
        CPU_ZERO(&all);
        for (unsigned cpu = 0; cpu < cores && cpu < CPU_SETSIZE; ++cpu) {
            CPU_SET(static_cast<int>(cpu), &all);
        }
        sched_setaffinity(0, sizeof(all), &all);
    }
    int ran_on = sched_getcpu();
    out += fmt("  CPU 1 thread epingle cpu%d : %6.2f ms/token, %6.2f Go/s"
               " (thread principal ensuite sur cpu%d)\n",
               best_cpu, dt * 1e3 / reps, bytes * reps / dt / 1e9, ran_on);
    return out;
}

// ------------------------------------------------------------------
// 6. Matvec Q4 CPU (decode reel, v0.2)
// ------------------------------------------------------------------
// Poids 4 bits par groupes de 32 le long des colonnes, une scale float
// par groupe. Valeur = (q - 8) * scale, q dans [0,15] packe en
// nibbles (bas = colonne paire, haut = colonne impaire).

constexpr int64_t kQ4Group = 32;

struct Q4Matrix {
    std::vector<uint8_t> packed;  // dim*dim/2 octets
    std::vector<float> scales;    // dim * (dim/32)
    int64_t dim = 0;
};

bool quantize_q4(const float* m, int64_t dim, Q4Matrix& q) {
    q.dim = dim;
    try {
        q.packed.assign(static_cast<size_t>(dim * dim / 2), 0);
        q.scales.assign(static_cast<size_t>(dim * (dim / kQ4Group)), 0.0f);
    } catch (...) {
        return false;
    }
    for (int64_t i = 0; i < dim; ++i) {
        const float* row = m + i * dim;
        for (int64_t g = 0; g < dim / kQ4Group; ++g) {
            float max_abs = 0.0f;
            for (int64_t j = 0; j < kQ4Group; ++j) {
                max_abs = std::max(max_abs, std::fabs(row[g * kQ4Group + j]));
            }
            float scale = max_abs > 0.0f ? max_abs / 7.0f : 1.0f;
            q.scales[static_cast<size_t>(i * (dim / kQ4Group) + g)] = scale;
            for (int64_t j = 0; j < kQ4Group; j += 2) {
                auto quant = [&](float v) -> uint8_t {
                    int t = static_cast<int>(std::lround(v / scale)) + 8;
                    t = std::max(0, std::min(15, t));
                    return static_cast<uint8_t>(t);
                };
                uint8_t lo = quant(row[g * kQ4Group + j]);
                uint8_t hi = quant(row[g * kQ4Group + j + 1]);
                q.packed[static_cast<size_t>((i * dim + g * kQ4Group + j) / 2)] =
                    static_cast<uint8_t>(lo | (hi << 4));
            }
        }
    }
    return true;
}

inline float dot_row_q4(const uint8_t* packed_row, const float* scales,
                        const float* x, int64_t dim) {
    float sum = 0.0f;
    for (int64_t g = 0; g < dim / kQ4Group; ++g) {
        const uint8_t* p = packed_row + g * (kQ4Group / 2);
        const float* xg = x + g * kQ4Group;
        float scale = scales[g];
#if IA_HAVE_NEON
        // 32 poids = 16 octets packes, deux moities de 16.
        float32x4_t acc = vdupq_n_f32(0.0f);
        uint8x16_t bytes = vld1q_u8(p);
        uint8x16_t lo = vandq_u8(bytes, vdupq_n_u8(0x0F));
        uint8x16_t hi = vshrq_n_u8(bytes, 4);
        // Entrelace lo/hi pour retrouver l'ordre des colonnes :
        // paires (lo0,hi0,lo1,hi1,...) via zip sur les deux moities.
        uint8x16x2_t z0 = vzipq_u8(lo, hi);
        // z0.val[0] = colonnes 0..15, z0.val[1] = colonnes 16..31.
        for (int half = 0; half < 2; ++half) {
            uint8x16_t q = z0.val[half];
            uint16x8_t q16a = vmovl_u8(vget_low_u8(q));
            uint16x8_t q16b = vmovl_u8(vget_high_u8(q));
            float32x4_t w0 = vmulq_n_f32(
                vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(q16a))),
                          vdupq_n_f32(8.0f)), scale);
            float32x4_t w1 = vmulq_n_f32(
                vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(q16a))),
                          vdupq_n_f32(8.0f)), scale);
            float32x4_t w2 = vmulq_n_f32(
                vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(q16b))),
                          vdupq_n_f32(8.0f)), scale);
            float32x4_t w3 = vmulq_n_f32(
                vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(q16b))),
                          vdupq_n_f32(8.0f)), scale);
            const float* xh = xg + half * 16;
            acc = vfmaq_f32(acc, w0, vld1q_f32(xh));
            acc = vfmaq_f32(acc, w1, vld1q_f32(xh + 4));
            acc = vfmaq_f32(acc, w2, vld1q_f32(xh + 8));
            acc = vfmaq_f32(acc, w3, vld1q_f32(xh + 12));
        }
        sum += vaddvq_f32(acc);
#else
        float group_sum = 0.0f;
        for (int64_t j = 0; j < kQ4Group; ++j) {
            uint8_t byte = p[j / 2];
            int t = (j % 2 == 0) ? (byte & 0x0F) : (byte >> 4);
            group_sum += (t - 8) * xg[j];
        }
        sum += group_sum * scale;
#endif
    }
    return sum;
}

void matvec_q4_cpu(const Q4Matrix& q, const float* x, float* y, int threads) {
    int64_t dim = q.dim;
    parallel_for(dim, threads, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
            y[i] = dot_row_q4(q.packed.data() + i * (dim / 2),
                              q.scales.data() + i * (dim / kQ4Group), x, dim);
        }
    });
}


// ------------------------------------------------------------------
// 6b. Matvec Q4 CPU optimise (v0.3)
// ------------------------------------------------------------------
// L'ancien kernel (dot_row_q4) est limite par la dequantification :
// zip pour reordonner les nibbles, scale multipliee par element,
// un seul accumulateur FMA (latence), reduction horizontale par
// groupe. Mesure v0.2.1 : 7,80 ms a 2 threads, 1,34 Go/s de poids,
// alors que le plancher memoire est ~0,95 ms (10,5 Mo a 11 Go/s).
//
// Layout entrelace : dans chaque bloc de 32 colonnes, l'octet b
// (0..15) contient en nibble bas la colonne (b<8 ? b : 16+b-8) et en
// nibble haut la colonne (b<8 ? b+8 : 24+b-8). Le vecteur des nibbles
// bas donne donc les colonnes [0..7, 16..23], celui des hauts
// [8..15, 24..31] : aucun zip, elargissement direct.
// La correction -8 est repliee : somme_g scale_g*(dot(q,x) - 8*sum(x_g))
// avec sum(x_g) precalcule une fois par matvec, pas par ligne.
// 4 accumulateurs vectoriels independants (latence FMA), reduction
// horizontale une seule fois par ligne, prefetch de la ligne suivante.
//
// Variante SDOT : activations quantifiees int8 par groupe de 32
// (scale_x = max|x|/127), poids (q-8) en int8, produit scalaire par
// vdotq_s32 (16 MAC/instruction, FEAT_DotProd). Detection runtime
// via getauxval(AT_HWCAP) ; sans dotprod, repli sur le kernel float.
// C'est la technique des moteurs reels (activations int8).
//
// Variante groupe 64 + scales fp16 : moitie moins de scales, stockees
// en demi-precision (2 octets) : 8,91 Mo au lieu de 10,49 Mo.

struct Q4OptMatrix {
    std::vector<uint8_t> packed;   // layout entrelace, dim*dim/2 octets
    std::vector<float> scales;     // si !fp16_scales
    std::vector<uint16_t> scales16;  // si fp16_scales
    int64_t dim = 0;
    int64_t group = 32;
    bool fp16_scales = false;
    // v0.4 : nibbles signes. Au lieu de q (0..15, valeur q-8), on
    // stocke e = q XOR 8, c'est-a-dire (q-8) en complement a 2 sur
    // 4 bits. L'unpack SDOT devient des shifts arithmetiques :
    // hi = (int8)byte >> 4, lo = (int8)(byte << 4) >> 4, soit
    // 3 instructions au lieu de and/sub + shift/sub (4).
    bool signed_nibbles = false;
    double weight_bytes() const {
        return static_cast<double>(packed.size()) +
               (fp16_scales ? scales16.size() * 2.0
                            : scales.size() * sizeof(float));
    }
};

uint16_t float_to_half(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    uint32_t sign = (bits >> 16) & 0x8000u;
    int exp = static_cast<int>((bits >> 23) & 0xFFu) - 112;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp <= 0) return static_cast<uint16_t>(sign);  // flush denormaux
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) |
                                 (mant >> 13));
}

float half_to_float(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        bits = sign;  // zero / denormal flush (scales >> 0 ici)
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

bool quantize_q4_opt(const float* m, int64_t dim, int64_t group,
                     bool fp16_scales, Q4OptMatrix& q,
                     bool signed_nibbles = false) {
    q.dim = dim;
    q.group = group;
    q.fp16_scales = fp16_scales;
    q.signed_nibbles = signed_nibbles;
    const int64_t groups = dim / group;
    try {
        q.packed.assign(static_cast<size_t>(dim * dim / 2), 0);
        if (fp16_scales) {
            q.scales16.assign(static_cast<size_t>(dim * groups), 0);
        } else {
            q.scales.assign(static_cast<size_t>(dim * groups), 0.0f);
        }
    } catch (...) {
        return false;
    }
    std::vector<uint8_t> qv(static_cast<size_t>(group));
    for (int64_t i = 0; i < dim; ++i) {
        const float* row = m + i * dim;
        for (int64_t g = 0; g < groups; ++g) {
            float max_abs = 0.0f;
            for (int64_t j = 0; j < group; ++j) {
                max_abs = std::max(max_abs, std::fabs(row[g * group + j]));
            }
            float scale = max_abs > 0.0f ? max_abs / 7.0f : 1.0f;
            if (fp16_scales) {
                q.scales16[static_cast<size_t>(i * groups + g)] =
                    float_to_half(scale);
            } else {
                q.scales[static_cast<size_t>(i * groups + g)] = scale;
            }
            for (int64_t j = 0; j < group; ++j) {
                int t = static_cast<int>(std::lround(row[g * group + j] / scale)) + 8;
                t = std::max(0, std::min(15, t));
                if (signed_nibbles) t ^= 8;  // (q-8) en complement a 2 / 4 bits
                qv[static_cast<size_t>(j)] = static_cast<uint8_t>(t);
            }
            // Repack entrelace par sous-blocs de 32.
            uint8_t* dst = q.packed.data() + i * (dim / 2) + g * (group / 2);
            for (int64_t sub = 0; sub < group / 32; ++sub) {
                const uint8_t* src = qv.data() + sub * 32;
                uint8_t* d = dst + sub * 16;
                for (int b = 0; b < 16; ++b) {
                    int lo_col = (b < 8) ? b : 16 + (b - 8);
                    int hi_col = (b < 8) ? b + 8 : 24 + (b - 8);
                    d[b] = static_cast<uint8_t>(src[lo_col] | (src[hi_col] << 4));
                }
            }
        }
    }
    return true;
}

// Valeur q (0..15) d'une colonne, layout entrelace. Controle scalaire.
inline int q4_opt_at(const Q4OptMatrix& q, int64_t row, int64_t col) {
    int64_t group = q.group;
    int64_t g = col / group;
    int64_t in = col % group;
    int64_t sub = in / 32;
    int64_t c = in % 32;
    int b, hi;
    if (c < 8)       { b = static_cast<int>(c);      hi = 0; }
    else if (c < 16) { b = static_cast<int>(c - 8);  hi = 1; }
    else if (c < 24) { b = static_cast<int>(c - 8);  hi = 0; }
    else             { b = static_cast<int>(c - 16); hi = 1; }
    uint8_t byte = q.packed[static_cast<size_t>(
        row * (q.dim / 2) + g * (group / 2) + sub * 16 + b)];
    int nib = hi ? (byte >> 4) : (byte & 0x0F);
    // Retourne toujours q (0..15), quel que soit le stockage.
    return q.signed_nibbles ? (nib ^ 8) : nib;
}

inline float q4_opt_scale(const Q4OptMatrix& q, int64_t idx) {
    return q.fp16_scales ? half_to_float(q.scales16[static_cast<size_t>(idx)])
                         : q.scales[static_cast<size_t>(idx)];
}

// Sommes de x par groupe de 32 (correction -8 repliee).
std::vector<float> group_sums_x(const float* x, int64_t dim, int64_t group) {
    std::vector<float> sums(static_cast<size_t>(dim / group), 0.0f);
    for (int64_t g = 0; g < dim / group; ++g) {
        double s = 0.0;
        for (int64_t j = 0; j < group; ++j) s += x[g * group + j];
        sums[static_cast<size_t>(g)] = static_cast<float>(s);
    }
    return sums;
}

#if IA_HAVE_NEON
inline float32x4_t widen_u8_lo(uint8x8_t v) {
    return vcvtq_f32_u32(vmovl_u16(vget_low_u16(vmovl_u8(v))));
}
inline float32x4_t widen_u8_hi(uint8x8_t v) {
    return vcvtq_f32_u32(vmovl_u16(vget_high_u16(vmovl_u8(v))));
}
#endif

inline float dot_row_q4_opt(const Q4OptMatrix& q, int64_t row,
                            const float* x, const float* x_sums) {
    const int64_t dim = q.dim;
    const int64_t group = q.group;
    const int64_t groups = dim / group;
    float total = 0.0f;
#if IA_HAVE_NEON
    const uint8_t* packed_row = q.packed.data() + row * (dim / 2);
    float32x4_t acc_total = vdupq_n_f32(0.0f);
    for (int64_t g = 0; g < groups; ++g) {
        const uint8_t* p = packed_row + g * (group / 2);
        const float* xg = x + g * group;
        float32x4_t a0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f);
        float32x4_t a3 = vdupq_n_f32(0.0f);
        for (int64_t sub = 0; sub < group / 32; ++sub) {
            uint8x16_t bytes = vld1q_u8(p + sub * 16);
            uint8x16_t lo = vandq_u8(bytes, vdupq_n_u8(0x0F));
            uint8x16_t hi = vshrq_n_u8(bytes, 4);
            const float* xs = xg + sub * 32;
            // lo bas = cols 0..7, hi bas = 8..15, lo haut = 16..23,
            // hi haut = 24..31 (layout entrelace).
            a0 = vfmaq_f32(a0, widen_u8_lo(vget_low_u8(lo)),  vld1q_f32(xs));
            a1 = vfmaq_f32(a1, widen_u8_hi(vget_low_u8(lo)),  vld1q_f32(xs + 4));
            a2 = vfmaq_f32(a2, widen_u8_lo(vget_low_u8(hi)),  vld1q_f32(xs + 8));
            a3 = vfmaq_f32(a3, widen_u8_hi(vget_low_u8(hi)),  vld1q_f32(xs + 12));
            a0 = vfmaq_f32(a0, widen_u8_lo(vget_high_u8(lo)), vld1q_f32(xs + 16));
            a1 = vfmaq_f32(a1, widen_u8_hi(vget_high_u8(lo)), vld1q_f32(xs + 20));
            a2 = vfmaq_f32(a2, widen_u8_lo(vget_high_u8(hi)), vld1q_f32(xs + 24));
            a3 = vfmaq_f32(a3, widen_u8_hi(vget_high_u8(hi)), vld1q_f32(xs + 28));
        }
        float scale = q4_opt_scale(q, row * groups + g);
        float32x4_t gvec = vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3));
        acc_total = vfmaq_n_f32(acc_total, gvec, scale);
        total -= scale * 8.0f * x_sums[g];
    }
    total += vaddvq_f32(acc_total);
#else
    for (int64_t g = 0; g < groups; ++g) {
        double acc = 0.0;
        for (int64_t j = 0; j < group; ++j) {
            acc += q4_opt_at(q, row, g * group + j) * x[g * group + j];
        }
        float scale = q4_opt_scale(q, row * groups + g);
        total += static_cast<float>(scale * (acc - 8.0 * x_sums[g]));
    }
#endif
    return total;
}

// --- Variante SDOT int8 ---
struct XQuant {
    std::vector<int8_t> q;      // layout permute comme les nibbles bas/hauts
    std::vector<float> scales;  // par groupe de 32
    int64_t dim = 0;
};

bool quantize_x_int8(const float* x, int64_t dim, XQuant& xq) {
    xq.dim = dim;
    try {
        xq.q.assign(static_cast<size_t>(dim), 0);
        xq.scales.assign(static_cast<size_t>(dim / 32), 0.0f);
    } catch (...) {
        return false;
    }
    for (int64_t g = 0; g < dim / 32; ++g) {
        float max_abs = 0.0f;
        for (int j = 0; j < 32; ++j) {
            max_abs = std::max(max_abs, std::fabs(x[g * 32 + j]));
        }
        float scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f;
        xq.scales[static_cast<size_t>(g)] = scale;
        int8_t tmp[32];
        for (int j = 0; j < 32; ++j) {
            int t = static_cast<int>(std::lround(x[g * 32 + j] / scale));
            tmp[j] = static_cast<int8_t>(std::max(-127, std::min(127, t)));
        }
        // Permutation : [0..7, 16..23, 8..15, 24..31] pour aligner sur
        // les vecteurs nibbles bas (16) puis hauts (16).
        int8_t* dst = xq.q.data() + g * 32;
        std::memcpy(dst, tmp, 8);
        std::memcpy(dst + 8, tmp + 16, 8);
        std::memcpy(dst + 16, tmp + 8, 8);
        std::memcpy(dst + 24, tmp + 24, 8);
    }
    return true;
}

bool cpu_has_dotprod() {
#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
    // HWCAP_ASIMDDP = 1 << 20 sur aarch64.
    return (getauxval(AT_HWCAP) & (1UL << 20)) != 0;
#else
    return false;
#endif
}

#if IA_HAVE_NEON
__attribute__((target("+dotprod")))
inline float dot_row_q4_sdot(const Q4OptMatrix& q, int64_t row,
                             const XQuant& xq) {
    const int64_t dim = q.dim;
    const int64_t group = q.group;  // 32 ou 64, x quantifie par 32
    const int64_t groups = dim / group;
    const uint8_t* packed_row = q.packed.data() + row * (dim / 2);
    float total = 0.0f;
    for (int64_t g = 0; g < groups; ++g) {
        const uint8_t* p = packed_row + g * (group / 2);
        float scale = q4_opt_scale(q, row * groups + g);
        for (int64_t sub = 0; sub < group / 32; ++sub) {
            uint8x16_t bytes = vld1q_u8(p + sub * 16);
            int8x16_t lo = vreinterpretq_s8_u8(
                vsubq_u8(vandq_u8(bytes, vdupq_n_u8(0x0F)), vdupq_n_u8(8)));
            int8x16_t hi = vreinterpretq_s8_u8(
                vsubq_u8(vshrq_n_u8(bytes, 4), vdupq_n_u8(8)));
            const int8_t* xg = xq.q.data() + (g * (group / 32) + sub) * 32;
            int32x4_t acc = vdupq_n_s32(0);
            acc = vdotq_s32(acc, lo, vld1q_s8(xg));
            acc = vdotq_s32(acc, hi, vld1q_s8(xg + 16));
            float sx = xq.scales[static_cast<size_t>(g * (group / 32) + sub)];
            total += scale * sx * static_cast<float>(vaddvq_s32(acc));
        }
    }
    return total;
}
#else
inline float dot_row_q4_sdot(const Q4OptMatrix& q, int64_t row,
                             const XQuant& xq) {
    // Repli scalaire (hote de validation) : meme arithmetique int8.
    const int64_t dim = q.dim;
    const int64_t group = q.group;
    const int64_t groups = dim / group;
    float total = 0.0f;
    for (int64_t g = 0; g < groups; ++g) {
        double acc = 0.0;
        for (int64_t sub = 0; sub < group / 32; ++sub) {
            int32_t s = 0;
            for (int j = 0; j < 32; ++j) {
                int col = static_cast<int>(g * group + sub * 32 + j);
                int perm = (j < 8) ? j : (j < 16) ? j + 8 : (j < 24) ? j - 8 : j;
                int8_t xv = xq.q[static_cast<size_t>(
                    (g * (group / 32) + sub) * 32 + perm)];
                s += (q4_opt_at(q, row, col) - 8) * xv;
            }
            acc += s * xq.scales[static_cast<size_t>(g * (group / 32) + sub)];
        }
        total += q4_opt_scale(q, row * groups + g) * static_cast<float>(acc);
    }
    return total;
}
#endif

// --- SDOT multi-lignes (v0.4) ---
// Le kernel v0.3 recharge les activations int8 (2 vecteurs) et fait
// une reduction horizontale vaddvq pour chaque ligne et chaque
// groupe de 32. Ici un thread traite R lignes a la fois : les
// activations et leurs scales sont chargees une fois par groupe et
// reutilisees pour les R lignes (registres), l'unpack utilise les
// nibbles signes (shifts arithmetiques, 3 instructions), et
// l'accumulation par groupe reste vectorielle : vcvt int32->float
// puis FMA par (scale_poids * scale_x), reduction horizontale une
// seule fois par ligne en fin de matvec.
// R lignes consecutives : leurs poids sont des flux independants
// (2 Ko/ligne), le prefetch variante vise le bloc suivant.
// Precondition : q.signed_nibbles, groupe 32, row + R <= dim.
#if IA_HAVE_NEON
template <int R, bool PREFETCH>
__attribute__((target("+dotprod"), noinline))
inline void dot_rows_q4_sdot_multi(const Q4OptMatrix& q, int64_t row,
                                   const XQuant& xq, float* y_out,
                                   int64_t row_limit) {
    const int64_t dim = q.dim;
    const int64_t groups = dim / 32;
    const uint8_t* packed = q.packed.data();
    const int64_t row_stride = dim / 2;
    if (PREFETCH && row + R < row_limit) {
        // Bloc suivant : premieres lignes de cache de chaque ligne,
        // puis a 512 o d'intervalle (ligne = 2048 o). 16 prefetch
        // pour 4 lignes, negligeable devant 128 groupes.
        for (int r = 0; r < R; ++r) {
            const uint8_t* next = packed + (row + R + r) * row_stride;
            __builtin_prefetch(next, 0, 1);
            __builtin_prefetch(next + 512, 0, 1);
            __builtin_prefetch(next + 1024, 0, 1);
            __builtin_prefetch(next + 1536, 0, 1);
        }
    }
    float32x4_t facc[R];
    for (int r = 0; r < R; ++r) facc[r] = vdupq_n_f32(0.0f);
    for (int64_t g = 0; g < groups; ++g) {
        const int8_t* xg = xq.q.data() + g * 32;
        int8x16_t xlo = vld1q_s8(xg);
        int8x16_t xhi = vld1q_s8(xg + 16);
        float sx = xq.scales[static_cast<size_t>(g)];
        for (int r = 0; r < R; ++r) {
            uint8x16_t bytes = vld1q_u8(
                packed + (row + r) * row_stride + g * 16);
            int8x16_t b = vreinterpretq_s8_u8(bytes);
            // Nibbles signes : extension de signe par shifts.
            int8x16_t hi = vshrq_n_s8(b, 4);
            int8x16_t lo = vshrq_n_s8(vshlq_n_s8(b, 4), 4);
            int32x4_t acc = vdupq_n_s32(0);
            acc = vdotq_s32(acc, lo, xlo);
            acc = vdotq_s32(acc, hi, xhi);
            float scale = q4_opt_scale(q, (row + r) * groups + g);
            facc[r] = vfmaq_n_f32(facc[r], vcvtq_f32_s32(acc), scale * sx);
        }
    }
    for (int r = 0; r < R; ++r) y_out[r] = vaddvq_f32(facc[r]);
}
#else
template <int R, bool PREFETCH>
inline void dot_rows_q4_sdot_multi(const Q4OptMatrix& q, int64_t row,
                                   const XQuant& xq, float* y_out,
                                   int64_t /*row_limit*/) {
    // Repli scalaire (hote de validation) : meme arithmetique int8,
    // q4_opt_at decode les nibbles signes. PREFETCH ignore.
    const int64_t dim = q.dim;
    for (int r = 0; r < R; ++r) {
        double total = 0.0;
        for (int64_t g = 0; g < dim / 32; ++g) {
            int32_t s = 0;
            for (int j = 0; j < 32; ++j) {
                int perm = (j < 8) ? j : (j < 16) ? j + 8
                           : (j < 24) ? j - 8 : j;
                int8_t xv = xq.q[static_cast<size_t>(g * 32 + perm)];
                s += (q4_opt_at(q, row + r, g * 32 + j) - 8) * xv;
            }
            total += q4_opt_scale(q, (row + r) * (dim / 32) + g) *
                     xq.scales[static_cast<size_t>(g)] * s;
        }
        y_out[r] = static_cast<float>(total);
    }
}
#endif

// Gros coeurs tries par frequence max decroissante.
std::vector<int> big_cores() {
    unsigned cores = std::thread::hardware_concurrency();
    std::vector<std::pair<int, int>> freq;  // (khz, cpu)
    for (unsigned cpu = 0; cpu < cores; ++cpu) {
        int khz = read_cpu_max_freq_khz(static_cast<int>(cpu));
        if (khz > 0) freq.emplace_back(khz, static_cast<int>(cpu));
    }
    std::sort(freq.begin(), freq.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<int> out;
    for (auto& p : freq) out.push_back(p.second);
    return out;
}

// parallel_for avec epinglage : thread t sur cpus[t] si disponible.
template <typename F>
void parallel_for_pinned(int64_t n, int threads,
                         const std::vector<int>& cpus, F&& fn) {
    auto pin = [&](int t) {
        if (t < static_cast<int>(cpus.size())) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(cpus[static_cast<size_t>(t)], &set);
            sched_setaffinity(0, sizeof(set), &set);
        }
    };
    if (threads <= 1 || n <= 1) {
        cpu_set_t original;
        CPU_ZERO(&original);
        bool have = sched_getaffinity(0, sizeof(original), &original) == 0;
        pin(0);
        fn(0, n);
        if (have) sched_setaffinity(0, sizeof(original), &original);
        return;
    }
    std::vector<std::thread> pool;
    int64_t chunk = (n + threads - 1) / threads;
    for (int t = 1; t < threads; ++t) {
        int64_t begin = chunk * t;
        int64_t end = std::min(n, begin + chunk);
        if (begin >= end) break;
        pool.emplace_back([&, t, begin, end]() {
            pin(t);
            fn(begin, end);
        });
    }
    cpu_set_t original;
    CPU_ZERO(&original);
    bool have = sched_getaffinity(0, sizeof(original), &original) == 0;
    pin(0);
    fn(0, std::min(n, chunk));
    if (have) sched_setaffinity(0, sizeof(original), &original);
    for (auto& th : pool) th.join();
}

std::string bench_matvec_q4(const float* m, const float* x, int64_t dim) {
    std::string out = fmt(
        "== Matvec %lldx%lld Q4 (decode reel) ==\n",
        static_cast<long long>(dim), static_cast<long long>(dim));
    Q4Matrix q;
    step("CPU Q4 quantification (ancien layout)");
    if (!quantize_q4(m, dim, q)) {
        return out + "  allocation Q4 impossible, test saute\n";
    }
    const double weight_bytes = static_cast<double>(q.packed.size()) +
                                q.scales.size() * sizeof(float);
    out += fmt("  poids g32 %.2f Mo (float : %.0f Mo), NEON %s, dotprod %s\n",
               weight_bytes / 1e6, dim * dim * sizeof(float) / 1e6,
               IA_HAVE_NEON ? "oui" : "non",
               cpu_has_dotprod() ? "oui" : "non");

    std::vector<float> y(static_cast<size_t>(dim), 0.0f);
    // Reference : dequantification scalaire complete, une fois.
    step("CPU Q4 reference scalaire");
    std::vector<float> y_ref(static_cast<size_t>(dim), 0.0f);
    for (int64_t i = 0; i < dim; ++i) {
        double s = 0.0;
        for (int64_t g = 0; g < dim / kQ4Group; ++g) {
            float scale = q.scales[static_cast<size_t>(i * (dim / kQ4Group) + g)];
            for (int64_t j = 0; j < kQ4Group; ++j) {
                int64_t col = g * kQ4Group + j;
                uint8_t byte = q.packed[static_cast<size_t>((i * dim + col) / 2)];
                int t = (col % 2 == 0) ? (byte & 0x0F) : (byte >> 4);
                s += (t - 8) * scale * x[col];
            }
        }
        y_ref[static_cast<size_t>(i)] = static_cast<float>(s);
    }
    auto max_diff_vs = [&](const std::vector<float>& ref) {
        double d = 0.0;
        for (int64_t i = 0; i < dim; ++i) {
            d = std::max(d, std::fabs(static_cast<double>(y[static_cast<size_t>(i)]) -
                                      ref[static_cast<size_t>(i)]));
        }
        return d;
    };
    const double flops = 2.0 * dim * dim;
    auto report = [&](const char* label, int threads, double dt, int reps,
                      double bytes) {
        out += fmt("  %-34s %d thread(s) : %6.2f ms/token, %6.2f Go/s poids,"
                   " %6.2f GFLOPS\n",
                   label, threads, dt * 1e3 / reps, bytes * reps / dt / 1e9,
                   flops * reps / dt / 1e9);
    };

    // Ancien kernel : reference de controle (v0.2.1 : 7,80 ms a 2 thr).
    {
        const int reps = 30;
        for (int threads : {1, 2}) {
            step(fmt("CPU matvec Q4 ancien %d thread(s)", threads).c_str());
            matvec_q4_cpu(q, x, y.data(), threads);
            auto t0 = Clock::now();
            for (int r = 0; r < reps; ++r) matvec_q4_cpu(q, x, y.data(), threads);
            report("Q4 ancien (reference)", threads, seconds_since(t0), reps,
                   weight_bytes);
        }
        out += fmt("  (controle ancien : ecart max vs reference %.5f)\n",
                   max_diff_vs(y_ref));
    }

    // Kernels optimises, epingles sur les gros coeurs.
    std::vector<int> cpus = big_cores();
    if (cpus.size() >= 2) {
        out += fmt("  gros coeurs : cpu%d, cpu%d\n", cpus[0], cpus[1]);
    } else {
        out += "  frequences illisibles : threads non epingles\n";
    }
    XQuant xq;
    step("CPU Q4 quantification x int8");
    bool have_xq = quantize_x_int8(x, dim, xq);
    const bool use_sdot = have_xq && cpu_has_dotprod();

    // rows > 1 : SDOT multi-lignes v0.4 (nibbles signes, groupe 32).
    struct Variant {
        const char* label; int64_t group; bool fp16; bool sdot;
        int rows; bool prefetch;
    };
    const Variant variants[] = {
        {"Q4 opt float g32 entrelace", 32, false, false, 1, false},
        {"Q4 opt SDOT int8 g32 (ref v0.3)", 32, false, true, 1, false},
        {"Q4 opt SDOT int8 g32 scales fp16", 32, true, true, 1, false},
        {"Q4 opt SDOT x2 lignes g32", 32, false, true, 2, false},
        {"Q4 opt SDOT x4 lignes g32", 32, false, true, 4, false},
        {"Q4 opt SDOT x4 lignes+prefetch", 32, false, true, 4, true},
        {"Q4 opt SDOT x4 lignes g32 fp16", 32, true, true, 4, false},
        {"Q4 opt SDOT int8 g64 scales fp16", 64, true, true, 1, false},
        {"Q4 opt float g64 scales fp16", 64, true, false, 1, false},
    };
    for (const Variant& v : variants) {
        if (v.sdot && !use_sdot) {
            out += fmt("  %-34s saute (dotprod absent)\n", v.label);
            continue;
        }
        Q4OptMatrix qo;
        step(fmt("CPU Q4 quantification %s", v.label).c_str());
        if (!quantize_q4_opt(m, dim, v.group, v.fp16, qo, v.rows > 1)) {
            out += fmt("  %-34s allocation impossible\n", v.label);
            continue;
        }
        std::vector<float> x_sums = group_sums_x(x, dim, v.group);
        auto run = [&](int threads) {
            parallel_for_pinned(dim, threads, cpus,
                                [&](int64_t begin, int64_t end) {
                int64_t i = begin;
                if (v.rows == 2) {
                    for (; i + 2 <= end; i += 2) {
                        dot_rows_q4_sdot_multi<2, false>(
                            qo, i, xq, y.data() + i, end);
                    }
                } else if (v.rows == 4 && v.prefetch) {
                    for (; i + 4 <= end; i += 4) {
                        dot_rows_q4_sdot_multi<4, true>(
                            qo, i, xq, y.data() + i, end);
                    }
                } else if (v.rows == 4) {
                    for (; i + 4 <= end; i += 4) {
                        dot_rows_q4_sdot_multi<4, false>(
                            qo, i, xq, y.data() + i, end);
                    }
                }
                for (; i < end; ++i) {
                    if (v.rows == 1 && i + 4 < end) {
                        __builtin_prefetch(
                            qo.packed.data() + (i + 4) * (dim / 2), 0, 1);
                    }
                    // Reste eventuel d'un bloc multi-lignes : relu en
                    // scalaire via le chemin multi R=1 (nibbles signes).
                    if (v.rows > 1) {
                        dot_rows_q4_sdot_multi<1, false>(
                            qo, i, xq, y.data() + i, end);
                    } else {
                        y[static_cast<size_t>(i)] = v.sdot
                            ? dot_row_q4_sdot(qo, i, xq)
                            : dot_row_q4_opt(qo, i, x, x_sums.data());
                    }
                }
            });
        };
        const int reps = 100;
        for (int threads : {1, 2}) {
            step(fmt("CPU matvec %s %d thread(s) epingle(s)", v.label,
                     threads).c_str());
            run(threads);  // echauffement
            auto t0 = Clock::now();
            for (int r = 0; r < reps; ++r) run(threads);
            report(v.label, threads, seconds_since(t0), reps,
                   qo.weight_bytes());
        }
        // Controle : g32 contre la reference g32 ; g64 contre sa propre
        // dequantification scalaire (quantification differente).
        double diff;
        if (v.group == 32) {
            diff = max_diff_vs(y_ref);
        } else {
            std::vector<float> ref64(static_cast<size_t>(dim), 0.0f);
            for (int64_t i = 0; i < dim; ++i) {
                double s = 0.0;
                for (int64_t col = 0; col < dim; ++col) {
                    float scale = q4_opt_scale(qo, i * (dim / v.group) +
                                                   col / v.group);
                    s += (q4_opt_at(qo, i, col) - 8) * scale * x[col];
                }
                ref64[static_cast<size_t>(i)] = static_cast<float>(s);
            }
            diff = max_diff_vs(ref64);
        }
        out += fmt("  (controle %s : ecart max %.5f, poids %.2f Mo)\n",
                   v.label, diff, qo.weight_bytes() / 1e6);
    }
    return out;
}


// ------------------------------------------------------------------
// 7. GPU Vulkan compute (Adreno), charge dynamiquement (v0.2)
// ------------------------------------------------------------------
// libvulkan.so est la voie officielle d'acces GPU sur Android.
// Chargement par dlopen/dlsym, types declares a la main (pas de
// dependance de link), SPIR-V compile au build par glslc (NDK).

using VkResult = int32_t;
using VkFlags = uint32_t;
using VkDeviceSize = uint64_t;
using VkBool32 = uint32_t;
using VkInstance = void*;
using VkPhysicalDevice = void*;
using VkDevice = void*;
using VkQueue = void*;
using VkBuffer = uint64_t;
using VkDeviceMemory = uint64_t;
using VkShaderModule = uint64_t;
using VkDescriptorSetLayout = uint64_t;
using VkPipelineLayout = uint64_t;
using VkPipeline = uint64_t;
using VkDescriptorPool = uint64_t;
using VkDescriptorSet = uint64_t;
using VkCommandPool = uint64_t;
using VkCommandBuffer = void*;
using VkFence = uint64_t;

constexpr VkResult VK_SUCCESS = 0;
constexpr uint32_t VK_STRUCTURE_TYPE_APPLICATION_INFO = 0;
constexpr uint32_t VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1;
constexpr uint32_t VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO = 2;
constexpr uint32_t VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO = 3;
constexpr uint32_t VK_STRUCTURE_TYPE_SUBMIT_INFO = 4;
constexpr uint32_t VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO = 5;
constexpr uint32_t VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE = 6;
constexpr uint32_t VK_STRUCTURE_TYPE_FENCE_CREATE_INFO = 8;
constexpr uint32_t VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO = 12;
constexpr uint32_t VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18;
constexpr uint32_t VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO = 29;
constexpr uint32_t VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO = 30;
constexpr uint32_t VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32;
constexpr uint32_t VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO = 33;
constexpr uint32_t VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO = 34;
constexpr uint32_t VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET = 35;
constexpr uint32_t VK_STRUCTURE_TYPE_MEMORY_BARRIER = 46;
constexpr uint32_t VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO = 39;
constexpr uint32_t VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT = 0x00000002;
constexpr uint32_t VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO = 40;
constexpr uint32_t VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO = 42;
constexpr uint32_t VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO = 16;

constexpr VkFlags VK_QUEUE_COMPUTE_BIT = 0x2;
constexpr VkFlags VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 0x20;
constexpr VkFlags VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT = 0x1;
constexpr VkFlags VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 0x2;
constexpr VkFlags VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 0x4;
constexpr uint32_t VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7;
constexpr VkFlags VK_SHADER_STAGE_COMPUTE_BIT = 0x20;
constexpr uint32_t VK_SHARING_MODE_EXCLUSIVE = 0;
constexpr uint32_t VK_COMMAND_BUFFER_LEVEL_PRIMARY = 0;
constexpr VkFlags VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT = 0x800;
constexpr VkFlags VK_ACCESS_SHADER_READ_BIT = 0x20;
constexpr VkFlags VK_ACCESS_SHADER_WRITE_BIT = 0x40;
constexpr uint64_t VK_WHOLE_SIZE = ~0ULL;

struct VkApplicationInfo {
    uint32_t sType; const void* pNext;
    const char* pApplicationName; uint32_t applicationVersion;
    const char* pEngineName; uint32_t engineVersion; uint32_t apiVersion;
};
struct VkInstanceCreateInfo {
    uint32_t sType; const void* pNext; VkFlags flags;
    const VkApplicationInfo* pApplicationInfo;
    uint32_t enabledLayerCount; const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount; const char* const* ppEnabledExtensionNames;
};
struct VkDeviceQueueCreateInfo {
    uint32_t sType; const void* pNext; VkFlags flags;
    uint32_t queueFamilyIndex; uint32_t queueCount; const float* pQueuePriorities;
};
struct VkDeviceCreateInfo {
    uint32_t sType; const void* pNext; VkFlags flags;
    uint32_t queueCreateInfoCount; const VkDeviceQueueCreateInfo* pQueueCreateInfos;
    uint32_t enabledLayerCount; const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount; const char* const* ppEnabledExtensionNames;
    const void* pEnabledFeatures;
};
struct VkBufferCreateInfo {
    uint32_t sType; const void* pNext; VkFlags flags;
    VkDeviceSize size; VkFlags usage; uint32_t sharingMode;
    uint32_t queueFamilyIndexCount; const uint32_t* pQueueFamilyIndices;
};
struct VkMemoryRequirements {
    VkDeviceSize size; VkDeviceSize alignment; uint32_t memoryTypeBits;
};
struct VkMemoryAllocateInfo {
    uint32_t sType; const void* pNext; VkDeviceSize allocationSize;
    uint32_t memoryTypeIndex;
};
struct VkMappedMemoryRange {
    uint32_t sType; const void* pNext; VkDeviceMemory memory;
    VkDeviceSize offset; VkDeviceSize size;
};
struct VkDescriptorSetLayoutBinding {
    uint32_t binding; uint32_t descriptorType; uint32_t descriptorCount;
    VkFlags stageFlags; const void* pImmutableSamplers;
};
struct VkDescriptorSetLayoutCreateInfo {
    uint32_t sType; const void* pNext; VkFlags flags;
    uint32_t bindingCount; const VkDescriptorSetLayoutBinding* pBindings;
};
struct VkPipelineLayoutCreateInfo {
    uint32_t sType; const void* pNext; VkFlags flags;
    uint32_t setLayoutCount; const VkDescriptorSetLayout* pSetLayouts;
    uint32_t pushConstantRangeCount; const void* pPushConstantRanges;
};
struct VkShaderModuleCreateInfo {
    uint32_t sType; const void* pNext; VkFlags flags;
    size_t codeSize; const uint32_t* pCode;
};
struct VkPipelineShaderStageCreateInfo {
    uint32_t sType; const void* pNext; VkFlags flags;
    uint32_t stage; VkShaderModule module; const char* pName;
    const void* pSpecializationInfo;
};
struct VkComputePipelineCreateInfo {
    uint32_t sType; const void* pNext; VkFlags flags;
    VkPipelineShaderStageCreateInfo stage;
    VkPipelineLayout layout; VkPipeline basePipelineHandle;
    int32_t basePipelineIndex;
};
struct VkDescriptorPoolSize { uint32_t type; uint32_t descriptorCount; };
struct VkDescriptorPoolCreateInfo {
    uint32_t sType; const void* pNext; VkFlags flags;
    uint32_t maxSets; uint32_t poolSizeCount;
    const VkDescriptorPoolSize* pPoolSizes;
};
struct VkDescriptorSetAllocateInfo {
    uint32_t sType; const void* pNext; VkDescriptorPool descriptorPool;
    uint32_t descriptorSetCount; const VkDescriptorSetLayout* pSetLayouts;
};
struct VkDescriptorBufferInfo {
    VkBuffer buffer; VkDeviceSize offset; VkDeviceSize range;
};
struct VkWriteDescriptorSet {
    uint32_t sType; const void* pNext; VkDescriptorSet dstSet;
    uint32_t dstBinding; uint32_t dstArrayElement; uint32_t descriptorCount;
    uint32_t descriptorType; const void* pImageInfo;
    const VkDescriptorBufferInfo* pBufferInfo; const void* pTexelBufferView;
};
struct VkCommandPoolCreateInfo {
    uint32_t sType; const void* pNext; VkFlags flags; uint32_t queueFamilyIndex;
};
struct VkCommandBufferAllocateInfo {
    uint32_t sType; const void* pNext; VkCommandPool commandPool;
    uint32_t level; uint32_t commandBufferCount;
};
struct VkCommandBufferBeginInfo {
    uint32_t sType; const void* pNext; VkFlags flags; const void* pInheritanceInfo;
};
struct VkMemoryBarrier {
    uint32_t sType; const void* pNext;
    VkFlags srcAccessMask; VkFlags dstAccessMask;
};
struct VkSubmitInfo {
    uint32_t sType; const void* pNext;
    uint32_t waitSemaphoreCount; const void* pWaitSemaphores;
    const VkFlags* pWaitDstStageMask;
    uint32_t commandBufferCount; const VkCommandBuffer* pCommandBuffers;
    uint32_t signalSemaphoreCount; const void* pSignalSemaphores;
};
struct VkFenceCreateInfo {
    uint32_t sType; const void* pNext; VkFlags flags;
};

struct Vulkan {
    void* lib = nullptr;
    void* (*vkGetInstanceProcAddr)(VkInstance, const char*) = nullptr;
    void* (*vkGetDeviceProcAddr)(VkDevice, const char*) = nullptr;
    VkResult (*vkCreateInstance)(const VkInstanceCreateInfo*, const void*, VkInstance*) = nullptr;
    void (*vkDestroyInstance)(VkInstance, const void*) = nullptr;
    VkResult (*vkEnumeratePhysicalDevices)(VkInstance, uint32_t*, VkPhysicalDevice*) = nullptr;
    void (*vkGetPhysicalDeviceProperties)(VkPhysicalDevice, void*) = nullptr;
    void (*vkGetPhysicalDeviceQueueFamilyProperties)(VkPhysicalDevice, uint32_t*, void*) = nullptr;
    void (*vkGetPhysicalDeviceMemoryProperties)(VkPhysicalDevice, void*) = nullptr;
    VkResult (*vkCreateDevice)(VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*) = nullptr;
    void (*vkDestroyDevice)(VkDevice, const void*) = nullptr;
    void (*vkGetDeviceQueue)(VkDevice, uint32_t, uint32_t, VkQueue*) = nullptr;
    VkResult (*vkDeviceWaitIdle)(VkDevice) = nullptr;
    VkResult (*vkCreateBuffer)(VkDevice, const VkBufferCreateInfo*, const void*, VkBuffer*) = nullptr;
    void (*vkDestroyBuffer)(VkDevice, VkBuffer, const void*) = nullptr;
    void (*vkGetBufferMemoryRequirements)(VkDevice, VkBuffer, VkMemoryRequirements*) = nullptr;
    VkResult (*vkAllocateMemory)(VkDevice, const VkMemoryAllocateInfo*, const void*, VkDeviceMemory*) = nullptr;
    void (*vkFreeMemory)(VkDevice, VkDeviceMemory, const void*) = nullptr;
    VkResult (*vkBindBufferMemory)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) = nullptr;
    VkResult (*vkMapMemory)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**) = nullptr;
    void (*vkUnmapMemory)(VkDevice, VkDeviceMemory) = nullptr;
    VkResult (*vkFlushMappedMemoryRanges)(VkDevice, uint32_t, const VkMappedMemoryRange*) = nullptr;
    VkResult (*vkInvalidateMappedMemoryRanges)(VkDevice, uint32_t, const VkMappedMemoryRange*) = nullptr;
    VkResult (*vkCreateDescriptorSetLayout)(VkDevice, const VkDescriptorSetLayoutCreateInfo*, const void*, VkDescriptorSetLayout*) = nullptr;
    void (*vkDestroyDescriptorSetLayout)(VkDevice, VkDescriptorSetLayout, const void*) = nullptr;
    VkResult (*vkCreatePipelineLayout)(VkDevice, const VkPipelineLayoutCreateInfo*, const void*, VkPipelineLayout*) = nullptr;
    void (*vkDestroyPipelineLayout)(VkDevice, VkPipelineLayout, const void*) = nullptr;
    VkResult (*vkCreateShaderModule)(VkDevice, const VkShaderModuleCreateInfo*, const void*, VkShaderModule*) = nullptr;
    void (*vkDestroyShaderModule)(VkDevice, VkShaderModule, const void*) = nullptr;
    VkResult (*vkCreateComputePipelines)(VkDevice, uint64_t, uint32_t, const VkComputePipelineCreateInfo*, const void*, VkPipeline*) = nullptr;
    void (*vkDestroyPipeline)(VkDevice, VkPipeline, const void*) = nullptr;
    VkResult (*vkCreateDescriptorPool)(VkDevice, const VkDescriptorPoolCreateInfo*, const void*, VkDescriptorPool*) = nullptr;
    void (*vkDestroyDescriptorPool)(VkDevice, VkDescriptorPool, const void*) = nullptr;
    VkResult (*vkAllocateDescriptorSets)(VkDevice, const VkDescriptorSetAllocateInfo*, VkDescriptorSet*) = nullptr;
    void (*vkUpdateDescriptorSets)(VkDevice, uint32_t, const VkWriteDescriptorSet*, uint32_t, const void*) = nullptr;
    VkResult (*vkCreateCommandPool)(VkDevice, const VkCommandPoolCreateInfo*, const void*, VkCommandPool*) = nullptr;
    void (*vkDestroyCommandPool)(VkDevice, VkCommandPool, const void*) = nullptr;
    VkResult (*vkAllocateCommandBuffers)(VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*) = nullptr;
    VkResult (*vkBeginCommandBuffer)(VkCommandBuffer, const VkCommandBufferBeginInfo*) = nullptr;
    VkResult (*vkEndCommandBuffer)(VkCommandBuffer) = nullptr;
    VkResult (*vkResetCommandBuffer)(VkCommandBuffer, VkFlags) = nullptr;
    void (*vkCmdBindPipeline)(VkCommandBuffer, uint32_t, VkPipeline) = nullptr;
    void (*vkCmdBindDescriptorSets)(VkCommandBuffer, uint32_t, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet*, uint32_t, const uint32_t*) = nullptr;
    void (*vkCmdDispatch)(VkCommandBuffer, uint32_t, uint32_t, uint32_t) = nullptr;
    void (*vkCmdPipelineBarrier)(VkCommandBuffer, VkFlags, VkFlags, VkFlags, uint32_t, const VkMemoryBarrier*, uint32_t, const void*, uint32_t, const void*) = nullptr;
    VkResult (*vkCreateFence)(VkDevice, const VkFenceCreateInfo*, const void*, VkFence*) = nullptr;
    void (*vkDestroyFence)(VkDevice, VkFence, const void*) = nullptr;
    VkResult (*vkResetFences)(VkDevice, uint32_t, const VkFence*) = nullptr;
    VkResult (*vkWaitForFences)(VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t) = nullptr;
    VkResult (*vkQueueSubmit)(VkQueue, uint32_t, const VkSubmitInfo*, VkFence) = nullptr;

    template <typename T>
    bool sym(T& slot, const char* name) {
        slot = reinterpret_cast<T>(dlsym(lib, name));
        return slot != nullptr;
    }
    template <typename T>
    bool isym(VkInstance inst, T& slot, const char* name) {
        slot = reinterpret_cast<T>(vkGetInstanceProcAddr(inst, name));
        return slot != nullptr;
    }
    template <typename T>
    bool dsym(VkDevice dev, T& slot, const char* name) {
        slot = reinterpret_cast<T>(vkGetDeviceProcAddr(dev, name));
        return slot != nullptr;
    }

    bool load(std::string& error) {
        lib = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
        if (lib == nullptr) {
            const char* e = dlerror();
            error = fmt("dlopen libvulkan.so impossible : %s",
                        e != nullptr ? e : "erreur inconnue");
            return false;
        }
        bool ok = true;
        ok &= sym(vkGetInstanceProcAddr, "vkGetInstanceProcAddr");
        ok &= sym(vkCreateInstance, "vkCreateInstance");
        if (!ok) error = "symboles Vulkan de base manquants";
        return ok;
    }

    bool load_instance(VkInstance inst) {
        bool ok = true;
        ok &= isym(inst, vkDestroyInstance, "vkDestroyInstance");
        ok &= isym(inst, vkEnumeratePhysicalDevices, "vkEnumeratePhysicalDevices");
        ok &= isym(inst, vkGetPhysicalDeviceProperties, "vkGetPhysicalDeviceProperties");
        ok &= isym(inst, vkGetPhysicalDeviceQueueFamilyProperties, "vkGetPhysicalDeviceQueueFamilyProperties");
        ok &= isym(inst, vkGetPhysicalDeviceMemoryProperties, "vkGetPhysicalDeviceMemoryProperties");
        ok &= isym(inst, vkCreateDevice, "vkCreateDevice");
        ok &= isym(inst, vkGetDeviceProcAddr, "vkGetDeviceProcAddr");
        return ok;
    }

    bool load_device(VkDevice dev) {
        bool ok = true;
        ok &= dsym(dev, vkDestroyDevice, "vkDestroyDevice");
        ok &= dsym(dev, vkGetDeviceQueue, "vkGetDeviceQueue");
        ok &= dsym(dev, vkDeviceWaitIdle, "vkDeviceWaitIdle");
        ok &= dsym(dev, vkCreateBuffer, "vkCreateBuffer");
        ok &= dsym(dev, vkDestroyBuffer, "vkDestroyBuffer");
        ok &= dsym(dev, vkGetBufferMemoryRequirements, "vkGetBufferMemoryRequirements");
        ok &= dsym(dev, vkAllocateMemory, "vkAllocateMemory");
        ok &= dsym(dev, vkFreeMemory, "vkFreeMemory");
        ok &= dsym(dev, vkBindBufferMemory, "vkBindBufferMemory");
        ok &= dsym(dev, vkMapMemory, "vkMapMemory");
        ok &= dsym(dev, vkUnmapMemory, "vkUnmapMemory");
        ok &= dsym(dev, vkFlushMappedMemoryRanges, "vkFlushMappedMemoryRanges");
        ok &= dsym(dev, vkInvalidateMappedMemoryRanges, "vkInvalidateMappedMemoryRanges");
        ok &= dsym(dev, vkCreateDescriptorSetLayout, "vkCreateDescriptorSetLayout");
        ok &= dsym(dev, vkDestroyDescriptorSetLayout, "vkDestroyDescriptorSetLayout");
        ok &= dsym(dev, vkCreatePipelineLayout, "vkCreatePipelineLayout");
        ok &= dsym(dev, vkDestroyPipelineLayout, "vkDestroyPipelineLayout");
        ok &= dsym(dev, vkCreateShaderModule, "vkCreateShaderModule");
        ok &= dsym(dev, vkDestroyShaderModule, "vkDestroyShaderModule");
        ok &= dsym(dev, vkCreateComputePipelines, "vkCreateComputePipelines");
        ok &= dsym(dev, vkDestroyPipeline, "vkDestroyPipeline");
        ok &= dsym(dev, vkCreateDescriptorPool, "vkCreateDescriptorPool");
        ok &= dsym(dev, vkDestroyDescriptorPool, "vkDestroyDescriptorPool");
        ok &= dsym(dev, vkAllocateDescriptorSets, "vkAllocateDescriptorSets");
        ok &= dsym(dev, vkUpdateDescriptorSets, "vkUpdateDescriptorSets");
        ok &= dsym(dev, vkCreateCommandPool, "vkCreateCommandPool");
        ok &= dsym(dev, vkDestroyCommandPool, "vkDestroyCommandPool");
        ok &= dsym(dev, vkAllocateCommandBuffers, "vkAllocateCommandBuffers");
        ok &= dsym(dev, vkBeginCommandBuffer, "vkBeginCommandBuffer");
        ok &= dsym(dev, vkEndCommandBuffer, "vkEndCommandBuffer");
        ok &= dsym(dev, vkResetCommandBuffer, "vkResetCommandBuffer");
        ok &= dsym(dev, vkCmdBindPipeline, "vkCmdBindPipeline");
        ok &= dsym(dev, vkCmdBindDescriptorSets, "vkCmdBindDescriptorSets");
        ok &= dsym(dev, vkCmdDispatch, "vkCmdDispatch");
        ok &= dsym(dev, vkCmdPipelineBarrier, "vkCmdPipelineBarrier");
        ok &= dsym(dev, vkCreateFence, "vkCreateFence");
        ok &= dsym(dev, vkDestroyFence, "vkDestroyFence");
        ok &= dsym(dev, vkResetFences, "vkResetFences");
        ok &= dsym(dev, vkWaitForFences, "vkWaitForFences");
        ok &= dsym(dev, vkQueueSubmit, "vkQueueSubmit");
        return ok;
    }
};

struct VkBufferAlloc {
    VkBuffer buffer = 0;
    VkDeviceMemory memory = 0;
    void* mapped = nullptr;
    bool coherent = false;
};


std::string bench_vulkan(const float* m, const float* x, const float* y_cpu,
                         int64_t dim) {
    std::string out = "== GPU Vulkan compute (Adreno) ==\n";
#ifdef IA_LOCAL_GENERATED_SPV
    out += "  SPIR-V : compile au build par glslc (NDK Android)\n";
#else
    out += "  SPIR-V : embarque corrige (fallback, pas glslc)\n";
#endif
    Vulkan vk;
    std::string error;
    step("Vulkan dlopen libvulkan.so");
    if (!vk.load(error)) {
        return out + "  Vulkan indisponible : " + error + "\n";
    }

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "ia-local bench";
    app.apiVersion = (1u << 22);  // Vulkan 1.0
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VkInstance instance = nullptr;
    step("Vulkan vkCreateInstance");
    VkResult err = vk.vkCreateInstance(&ici, nullptr, &instance);
    if (err != VK_SUCCESS || instance == nullptr) {
        return out + fmt("  vkCreateInstance : erreur %d\n", err);
    }
    auto destroy_instance = [&]() {
        if (vk.vkDestroyInstance) vk.vkDestroyInstance(instance, nullptr);
    };
    if (!vk.load_instance(instance)) {
        destroy_instance();
        return out + "  symboles Vulkan instance manquants\n";
    }

    uint32_t phys_count = 0;
    step("Vulkan vkEnumeratePhysicalDevices");
    vk.vkEnumeratePhysicalDevices(instance, &phys_count, nullptr);
    if (phys_count == 0) {
        destroy_instance();
        return out + "  aucun peripherique Vulkan\n";
    }
    std::vector<VkPhysicalDevice> phys(phys_count);
    vk.vkEnumeratePhysicalDevices(instance, &phys_count, phys.data());
    if (phys_count == 0 || phys[0] == nullptr) {
        destroy_instance();
        return out + "  aucun peripherique Vulkan (2e enumeration)\n";
    }
    VkPhysicalDevice gpu = phys[0];

    // VkPhysicalDeviceProperties lu par offsets (struct trop grosse
    // pour etre redeclaree entierement) : apiVersion 0, driverVersion 4,
    // vendorID 8, deviceID 12, deviceType 16, deviceName 20[256],
    // pipelineCacheUUID 276[16], limits 296 (alignement 8)...
    alignas(8) uint8_t props[2048] = {0};
    step("Vulkan vkGetPhysicalDeviceProperties");
    vk.vkGetPhysicalDeviceProperties(gpu, props);
    uint32_t api_version, driver_version, device_type;
    std::memcpy(&api_version, props + 0, 4);
    std::memcpy(&driver_version, props + 4, 4);
    std::memcpy(&device_type, props + 16, 4);
    char device_name[257] = {0};
    std::memcpy(device_name, props + 20, 256);
    // limits commence a 296 (alignement 8 apres l'en-tete de 292) ;
    // dans VkPhysicalDeviceLimits (compte champ par champ, les deux
    // u64 bufferImageGranularity/sparseAddressSpaceSize a +48/+56) :
    // maxComputeSharedMemorySize a +216, maxComputeWorkGroupCount[3]
    // a +220, maxComputeWorkGroupInvocations a +232,
    // maxComputeWorkGroupSize[3] a +236. (v0.2.2 lisait +212/+228/+232,
    // d'ou "shared memory 72 o" = maxFragmentCombinedOutputResources.)
    uint32_t wg_invocations, wg_count[3], wg_size[3], shared_mem;
    std::memcpy(&shared_mem, props + 296 + 216, 4);
    std::memcpy(wg_count, props + 296 + 220, 12);
    std::memcpy(&wg_invocations, props + 296 + 232, 4);
    std::memcpy(wg_size, props + 296 + 236, 12);
    out += fmt("  peripherique : %s (type %u)\n", device_name, device_type);
    out += fmt("  API Vulkan %u.%u.%u, driver 0x%08x\n",
               api_version >> 22, (api_version >> 12) & 0x3FF,
               api_version & 0xFFF, driver_version);
    out += fmt("  workgroup size max %ux%ux%u, count max %ux%ux%u, "
               "invocations max %u, shared memory %u o\n",
               wg_size[0], wg_size[1], wg_size[2],
               wg_count[0], wg_count[1], wg_count[2],
               wg_invocations, shared_mem);

    // Famille de files compute.
    uint32_t family_count = 0;
    step("Vulkan vkGetPhysicalDeviceQueueFamilyProperties");
    vk.vkGetPhysicalDeviceQueueFamilyProperties(gpu, &family_count, nullptr);
    if (family_count > 64) family_count = 64;  // borne defensive
    std::vector<uint8_t> families(static_cast<size_t>(family_count) * 24, 0);
    vk.vkGetPhysicalDeviceQueueFamilyProperties(gpu, &family_count, families.data());
    int compute_family = -1;
    for (uint32_t i = 0; i < family_count; ++i) {
        uint32_t flags, count;
        std::memcpy(&flags, families.data() + i * 24, 4);
        std::memcpy(&count, families.data() + i * 24 + 4, 4);
        if ((flags & VK_QUEUE_COMPUTE_BIT) && count > 0) {
            compute_family = static_cast<int>(i);
            break;
        }
    }
    if (compute_family < 0) {
        destroy_instance();
        return out + "  aucune file compute Vulkan\n";
    }

    float priority = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = static_cast<uint32_t>(compute_family);
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    VkDevice device = nullptr;
    step("Vulkan vkCreateDevice");
    err = vk.vkCreateDevice(gpu, &dci, nullptr, &device);
    if (err != VK_SUCCESS || device == nullptr) {
        destroy_instance();
        return out + fmt("  vkCreateDevice : erreur %d\n", err);
    }
    if (!vk.load_device(device)) {
        vk.vkDestroyDevice(device, nullptr);
        destroy_instance();
        return out + "  symboles Vulkan device manquants\n";
    }
    VkQueue queue = nullptr;
    vk.vkGetDeviceQueue(device, static_cast<uint32_t>(compute_family), 0, &queue);

    // Types de memoire : VkPhysicalDeviceMemoryProperties par offsets.
    alignas(8) uint8_t mem_props[2048] = {0};
    step("Vulkan vkGetPhysicalDeviceMemoryProperties");
    vk.vkGetPhysicalDeviceMemoryProperties(gpu, mem_props);
    uint32_t mem_type_count;
    std::memcpy(&mem_type_count, mem_props, 4);
    if (mem_type_count > 32) mem_type_count = 32;  // VK_MAX_MEMORY_TYPES
    auto mem_type_flags = [&](uint32_t i) -> uint32_t {
        uint32_t flags;
        std::memcpy(&flags, mem_props + 4 + i * 8, 4);
        return flags;
    };

    // Ressources a liberer, dans l'ordre inverse de creation.
    std::vector<VkBufferAlloc> buffers;
    VkDescriptorSetLayout set_layout = 0;
    VkPipelineLayout pipeline_layout = 0;
    VkShaderModule module_trivial = 0, module_matvec = 0, module_matmul = 0;
    VkShaderModule module_coal = 0, module_coal4 = 0, module_q4 = 0;
    VkShaderModule module_coal4_split = 0, module_q4_split = 0;
    VkShaderModule module_reduce = 0;
    VkPipeline pipe_trivial = 0, pipe_matvec = 0, pipe_matmul = 0;
    VkPipeline pipe_coal = 0, pipe_coal4 = 0, pipe_q4 = 0;
    VkPipeline pipe_coal4_split = 0, pipe_q4_split = 0, pipe_reduce = 0;
    VkDescriptorPool desc_pool = 0;
    VkCommandPool cmd_pool = 0;
    VkFence fence = 0;
    auto cleanup = [&]() {
        if (vk.vkDeviceWaitIdle) vk.vkDeviceWaitIdle(device);
        if (fence) vk.vkDestroyFence(device, fence, nullptr);
        if (cmd_pool) vk.vkDestroyCommandPool(device, cmd_pool, nullptr);
        if (desc_pool) vk.vkDestroyDescriptorPool(device, desc_pool, nullptr);
        if (pipe_trivial) vk.vkDestroyPipeline(device, pipe_trivial, nullptr);
        if (pipe_coal) vk.vkDestroyPipeline(device, pipe_coal, nullptr);
        if (pipe_coal4) vk.vkDestroyPipeline(device, pipe_coal4, nullptr);
        if (pipe_q4) vk.vkDestroyPipeline(device, pipe_q4, nullptr);
        if (pipe_coal4_split) vk.vkDestroyPipeline(device, pipe_coal4_split, nullptr);
        if (pipe_q4_split) vk.vkDestroyPipeline(device, pipe_q4_split, nullptr);
        if (pipe_reduce) vk.vkDestroyPipeline(device, pipe_reduce, nullptr);
        if (pipe_matvec) vk.vkDestroyPipeline(device, pipe_matvec, nullptr);
        if (pipe_matmul) vk.vkDestroyPipeline(device, pipe_matmul, nullptr);
        if (module_trivial) vk.vkDestroyShaderModule(device, module_trivial, nullptr);
        if (module_coal) vk.vkDestroyShaderModule(device, module_coal, nullptr);
        if (module_coal4) vk.vkDestroyShaderModule(device, module_coal4, nullptr);
        if (module_q4) vk.vkDestroyShaderModule(device, module_q4, nullptr);
        if (module_coal4_split) vk.vkDestroyShaderModule(device, module_coal4_split, nullptr);
        if (module_q4_split) vk.vkDestroyShaderModule(device, module_q4_split, nullptr);
        if (module_reduce) vk.vkDestroyShaderModule(device, module_reduce, nullptr);
        if (module_matvec) vk.vkDestroyShaderModule(device, module_matvec, nullptr);
        if (module_matmul) vk.vkDestroyShaderModule(device, module_matmul, nullptr);
        if (pipeline_layout) vk.vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
        if (set_layout) vk.vkDestroyDescriptorSetLayout(device, set_layout, nullptr);
        for (auto& b : buffers) {
            if (b.mapped) vk.vkUnmapMemory(device, b.memory);
            if (b.buffer) vk.vkDestroyBuffer(device, b.buffer, nullptr);
            if (b.memory) vk.vkFreeMemory(device, b.memory, nullptr);
        }
        vk.vkDestroyDevice(device, nullptr);
        destroy_instance();
    };
    auto fail = [&](const char* what, VkResult e) {
        cleanup();
        return out + fmt("  %s : erreur %d\n", what, e);
    };

    auto make_buffer = [&](VkDeviceSize size, VkBufferAlloc& alloc) -> VkResult {
        step(fmt("Vulkan buffer %llu o (create/alloc/bind/map)",
                 static_cast<unsigned long long>(size)).c_str());
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = size;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkResult e = vk.vkCreateBuffer(device, &bci, nullptr, &alloc.buffer);
        if (e != VK_SUCCESS) return e;
        buffers.push_back(alloc);
        VkMemoryRequirements req{};
        vk.vkGetBufferMemoryRequirements(device, alloc.buffer, &req);
        // Prefere DEVICE_LOCAL + HOST_VISIBLE (RAM unifiee du telephone),
        // sinon HOST_VISIBLE, coherent si possible.
        int chosen = -1;
        uint32_t best_score = 0;
        for (uint32_t i = 0; i < mem_type_count; ++i) {
            if (!(req.memoryTypeBits & (1u << i))) continue;
            uint32_t flags = mem_type_flags(i);
            if (!(flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) continue;
            uint32_t score = 1;
            if (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) score += 2;
            if (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) score += 1;
            if (score > best_score) {
                best_score = score;
                chosen = static_cast<int>(i);
            }
        }
        if (chosen < 0) return -100;  // aucun type host-visible
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = static_cast<uint32_t>(chosen);
        e = vk.vkAllocateMemory(device, &mai, nullptr, &alloc.memory);
        if (e != VK_SUCCESS) return e;
        buffers.back().memory = alloc.memory;
        e = vk.vkBindBufferMemory(device, alloc.buffer, alloc.memory, 0);
        if (e != VK_SUCCESS) return e;
        alloc.coherent =
            (mem_type_flags(static_cast<uint32_t>(chosen)) &
             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
        e = vk.vkMapMemory(device, alloc.memory, 0, VK_WHOLE_SIZE, 0,
                           &alloc.mapped);
        if (e != VK_SUCCESS) return e;
        buffers.back().mapped = alloc.mapped;
        buffers.back().coherent = alloc.coherent;
        return VK_SUCCESS;
    };

    auto flush = [&](const VkBufferAlloc& alloc) {
        if (alloc.coherent) return;
        VkMappedMemoryRange range{};
        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.memory = alloc.memory;
        range.offset = 0;
        range.size = VK_WHOLE_SIZE;
        vk.vkFlushMappedMemoryRanges(device, 1, &range);
    };
    auto invalidate = [&](const VkBufferAlloc& alloc) {
        if (alloc.coherent) return;
        VkMappedMemoryRange range{};
        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.memory = alloc.memory;
        range.offset = 0;
        range.size = VK_WHOLE_SIZE;
        vk.vkInvalidateMappedMemoryRanges(device, 1, &range);
    };

    // Descriptor set layout : 4 storage buffers, compute (le 4e sert
    // au matvec Q4 GPU ; les autres shaders ne l'utilisent pas).
    VkDescriptorSetLayoutBinding bindings[4]{};
    for (int i = 0; i < 4; ++i) {
        bindings[i].binding = static_cast<uint32_t>(i);
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 4;
    dslci.pBindings = bindings;
    step("Vulkan vkCreateDescriptorSetLayout");
    err = vk.vkCreateDescriptorSetLayout(device, &dslci, nullptr, &set_layout);
    if (err != VK_SUCCESS) return fail("vkCreateDescriptorSetLayout", err);

    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &set_layout;
    step("Vulkan vkCreatePipelineLayout");
    err = vk.vkCreatePipelineLayout(device, &plci, nullptr, &pipeline_layout);
    if (err != VK_SUCCESS) return fail("vkCreatePipelineLayout", err);

    auto make_pipeline = [&](const char* label, const uint32_t* code,
                             size_t code_size, VkShaderModule& module,
                             VkPipeline& pipeline) -> VkResult {
        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = code_size;
        smci.pCode = code;
        step(fmt("Vulkan vkCreateShaderModule %s", label).c_str());
        VkResult e = vk.vkCreateShaderModule(device, &smci, nullptr, &module);
        if (e != VK_SUCCESS) return e;
        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = module;
        cpci.stage.pName = "main";
        cpci.layout = pipeline_layout;
        cpci.basePipelineIndex = -1;
        step(fmt("Vulkan vkCreateComputePipelines %s", label).c_str());
        return vk.vkCreateComputePipelines(device, 0, 1, &cpci, nullptr,
                                           &pipeline);
    };
    // Diagnostic v0.2.2 : pipeline trivial d'abord, etape journalisee
    // separement. S'il passe et pas le matvec, le shader matvec est en
    // cause ; s'il plante aussi, c'est la creation de pipeline.
    err = make_pipeline("trivial", kTrivialSpv, kTrivialSpvSize,
                        module_trivial, pipe_trivial);
    if (err != VK_SUCCESS) return fail("pipeline trivial Vulkan", err);
    out += "  pipeline trivial : OK\n";
    err = make_pipeline("matvec", kMatvecSpv, kMatvecSpvSize,
                        module_matvec, pipe_matvec);
    if (err != VK_SUCCESS) return fail("pipeline matvec Vulkan", err);
    err = make_pipeline("matmul", kMatmulSpv, kMatmulSpvSize,
                        module_matmul, pipe_matmul);
    if (err != VK_SUCCESS) return fail("pipeline matmul Vulkan", err);
#ifdef IA_LOCAL_GENERATED_SPV
    err = make_pipeline("matvec_coal", kMatvecCoalSpv, kMatvecCoalSpvSize,
                        module_coal, pipe_coal);
    if (err != VK_SUCCESS) return fail("pipeline matvec_coal Vulkan", err);
    err = make_pipeline("matvec_coal4", kMatvecCoal4Spv, kMatvecCoal4SpvSize,
                        module_coal4, pipe_coal4);
    if (err != VK_SUCCESS) return fail("pipeline matvec_coal4 Vulkan", err);
    err = make_pipeline("matvec_q4", kMatvecQ4Spv, kMatvecQ4SpvSize,
                        module_q4, pipe_q4);
    if (err != VK_SUCCESS) return fail("pipeline matvec_q4 Vulkan", err);
    err = make_pipeline("matvec_coal4_split", kMatvecCoal4SplitSpv,
                        kMatvecCoal4SplitSpvSize,
                        module_coal4_split, pipe_coal4_split);
    if (err != VK_SUCCESS) return fail("pipeline matvec_coal4_split Vulkan", err);
    err = make_pipeline("matvec_q4_split", kMatvecQ4SplitSpv,
                        kMatvecQ4SplitSpvSize,
                        module_q4_split, pipe_q4_split);
    if (err != VK_SUCCESS) return fail("pipeline matvec_q4_split Vulkan", err);
    err = make_pipeline("matvec_reduce", kMatvecReduceSpv,
                        kMatvecReduceSpvSize, module_reduce, pipe_reduce);
    if (err != VK_SUCCESS) return fail("pipeline matvec_reduce Vulkan", err);
#endif

    VkDescriptorPoolSize pool_size{};
    pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_size.descriptorCount = 64;
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 16;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &pool_size;
    step("Vulkan vkCreateDescriptorPool");
    err = vk.vkCreateDescriptorPool(device, &dpci, nullptr, &desc_pool);
    if (err != VK_SUCCESS) return fail("vkCreateDescriptorPool", err);

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    // Requis pour vkResetCommandBuffer individuel (reutilisation entre mesures).
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = static_cast<uint32_t>(compute_family);
    step("Vulkan vkCreateCommandPool");
    err = vk.vkCreateCommandPool(device, &cpci, nullptr, &cmd_pool);
    if (err != VK_SUCCESS) return fail("vkCreateCommandPool", err);

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    step("Vulkan vkCreateFence");
    err = vk.vkCreateFence(device, &fci, nullptr, &fence);
    if (err != VK_SUCCESS) return fail("vkCreateFence", err);

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = nullptr;
    step("Vulkan vkAllocateCommandBuffers");
    err = vk.vkAllocateCommandBuffers(device, &cbai, &cmd);
    if (err != VK_SUCCESS) return fail("vkAllocateCommandBuffers", err);

    auto make_descriptor_set = [&](const VkBufferAlloc& a,
                                   const VkBufferAlloc& b,
                                   const VkBufferAlloc& c,
                                   const VkBufferAlloc& d,
                                   VkDescriptorSet& set) -> VkResult {
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = desc_pool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &set_layout;
        step("Vulkan vkAllocateDescriptorSets + vkUpdateDescriptorSets");
        VkResult e = vk.vkAllocateDescriptorSets(device, &dsai, &set);
        if (e != VK_SUCCESS) return e;
        VkDescriptorBufferInfo infos[4]{};
        infos[0].buffer = a.buffer; infos[0].range = VK_WHOLE_SIZE;
        infos[1].buffer = b.buffer; infos[1].range = VK_WHOLE_SIZE;
        infos[2].buffer = c.buffer; infos[2].range = VK_WHOLE_SIZE;
        infos[3].buffer = d.buffer; infos[3].range = VK_WHOLE_SIZE;
        VkWriteDescriptorSet writes[4]{};
        for (int i = 0; i < 4; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = set;
            writes[i].dstBinding = static_cast<uint32_t>(i);
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        vk.vkUpdateDescriptorSets(device, 4, writes, 0, nullptr);
        return VK_SUCCESS;
    };

    // Enregistre `reps` dispatchs separes par une barriere memoire,
    // soumet une fois, attend. Retourne le temps total.
    auto run_dispatches = [&](VkPipeline pipeline, VkDescriptorSet set,
                              uint32_t gx, uint32_t gy, int reps,
                              double& seconds) -> VkResult {
        VkResult re = vk.vkResetCommandBuffer(cmd, 0);
        if (re != VK_SUCCESS) return re;
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VkResult e = vk.vkBeginCommandBuffer(cmd, &cbbi);
        if (e != VK_SUCCESS) return e;
        vk.vkCmdBindPipeline(cmd, 1 /*VK_PIPELINE_BIND_POINT_COMPUTE*/, pipeline);
        vk.vkCmdBindDescriptorSets(cmd, 1, pipeline_layout, 0, 1, &set, 0, nullptr);
        VkMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        for (int r = 0; r < reps; ++r) {
            vk.vkCmdDispatch(cmd, gx, gy, 1);
            if (r + 1 < reps) {
                vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                        0, 1, &barrier, 0, nullptr, 0, nullptr);
            }
        }
        e = vk.vkEndCommandBuffer(cmd);
        if (e != VK_SUCCESS) return e;
        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmd;
        e = vk.vkResetFences(device, 1, &fence);
        if (e != VK_SUCCESS) return e;
        auto t0 = Clock::now();
        e = vk.vkQueueSubmit(queue, 1, &submit, fence);
        if (e != VK_SUCCESS) return e;
        e = vk.vkWaitForFences(device, 1, &fence, 1, 2ULL * 1000 * 1000 * 1000);
        seconds = seconds_since(t0);
        return e;
    };

    // --- Mesure anti-watchdog (v0.3) ---
    // v0.2.2 : 50 dispatchs naifs en une soumission (~2 s de GPU) ont
    // declenche VK_ERROR_DEVICE_LOST (-4), watchdog probable. Ici :
    // une soumission par dispatch, fence a chaque fois, nombre de
    // repetitions adapte au premier temps mesure pour viser ~300 ms
    // de mesure totale, jamais plus d'un dispatch (~<200 ms) par
    // soumission. En cas d'erreur, la ligne est rapportee et les
    // mesures deja obtenues sont conservees (fail() garde `out`).
    auto measure = [&](const char* label, VkPipeline pipeline,
                       VkDescriptorSet set, uint32_t gx, uint32_t gy,
                       double bytes, double flops, int max_reps) -> VkResult {
        step(fmt("Vulkan mesure %s", label).c_str());
        double sec = 0.0;
        VkResult e = run_dispatches(pipeline, set, gx, gy, 1, sec);  // warmup
        if (e != VK_SUCCESS) {
            out += fmt("  %-28s erreur %d des l'echauffement\n", label, e);
            return e;
        }
        int reps = max_reps;
        if (sec > 0.0) {
            reps = static_cast<int>(0.30 / sec);
            reps = std::max(3, std::min(max_reps, reps));
        }
        double total = 0.0;
        int done = 0;
        for (int r = 0; r < reps; ++r) {
            e = run_dispatches(pipeline, set, gx, gy, 1, sec);
            if (e != VK_SUCCESS) {
                out += fmt("  %-28s erreur %d apres %d dispatch(s) OK"
                           " (%.2f ms/token avant erreur)\n",
                           label, e, done,
                           done ? total * 1e3 / done : 0.0);
                return e;
            }
            total += sec;
            ++done;
        }
        double ms = total * 1e3 / done;
        out += fmt("  %-28s %6.2f ms/token, %6.2f Go/s, %6.2f GFLOPS"
                   " (%d soumissions separees)\n",
                   label, ms, bytes / (total / done) / 1e9,
                   flops / (total / done) / 1e9, done);
        return VK_SUCCESS;
    };

    // --- Mesure split-K (v0.4) : deux dispatchs dans UNE soumission
    // (partiels puis reduction, barriere memoire entre les deux),
    // toujours une soumission par mesure, anti-watchdog inchange.
    struct Dispatch {
        VkPipeline pipeline; VkDescriptorSet set; uint32_t gx; uint32_t gy;
    };
    auto run_sequence = [&](const Dispatch& d1, const Dispatch& d2,
                            double& seconds) -> VkResult {
        VkResult re = vk.vkResetCommandBuffer(cmd, 0);
        if (re != VK_SUCCESS) return re;
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VkResult e = vk.vkBeginCommandBuffer(cmd, &cbbi);
        if (e != VK_SUCCESS) return e;
        VkMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT |
                                VK_ACCESS_SHADER_WRITE_BIT;
        for (const Dispatch* d : {&d1, &d2}) {
            vk.vkCmdBindPipeline(cmd, 1, d->pipeline);
            vk.vkCmdBindDescriptorSets(cmd, 1, pipeline_layout, 0, 1,
                                       &d->set, 0, nullptr);
            vk.vkCmdDispatch(cmd, d->gx, d->gy, 1);
            if (d == &d1) {
                vk.vkCmdPipelineBarrier(
                    cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier,
                    0, nullptr, 0, nullptr);
            }
        }
        e = vk.vkEndCommandBuffer(cmd);
        if (e != VK_SUCCESS) return e;
        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmd;
        e = vk.vkResetFences(device, 1, &fence);
        if (e != VK_SUCCESS) return e;
        auto t0 = Clock::now();
        e = vk.vkQueueSubmit(queue, 1, &submit, fence);
        if (e != VK_SUCCESS) return e;
        e = vk.vkWaitForFences(device, 1, &fence, 1, 2ULL * 1000 * 1000 * 1000);
        seconds = seconds_since(t0);
        return e;
    };
    auto measure2 = [&](const char* label, const Dispatch& d1,
                        const Dispatch& d2, double bytes, double flops,
                        int max_reps) -> VkResult {
        step(fmt("Vulkan mesure %s", label).c_str());
        double sec = 0.0;
        VkResult e = run_sequence(d1, d2, sec);  // warmup
        if (e != VK_SUCCESS) {
            out += fmt("  %-28s erreur %d des l'echauffement\n", label, e);
            return e;
        }
        int reps = max_reps;
        if (sec > 0.0) {
            reps = static_cast<int>(0.30 / sec);
            reps = std::max(3, std::min(max_reps, reps));
        }
        double total = 0.0;
        int done = 0;
        for (int r = 0; r < reps; ++r) {
            e = run_sequence(d1, d2, sec);
            if (e != VK_SUCCESS) {
                out += fmt("  %-28s erreur %d apres %d dispatch(s) OK"
                           " (%.2f ms/token avant erreur)\n",
                           label, e, done,
                           done ? total * 1e3 / done : 0.0);
                return e;
            }
            total += sec;
            ++done;
        }
        double ms = total * 1e3 / done;
        out += fmt("  %-28s %6.2f ms/token, %6.2f Go/s, %6.2f GFLOPS"
                   " (%d soumissions separees)\n",
                   label, ms, bytes / (total / done) / 1e9,
                   flops / (total / done) / 1e9, done);
        return VK_SUCCESS;
    };
    (void)measure2;  // inutilise en fallback SPIR-V embarque

    // --- Matvec GPU naif (reference v0.2.2 : 40,71 ms) ---
    const VkDeviceSize mat_bytes =
        static_cast<VkDeviceSize>(dim) * dim * sizeof(float);
    const VkDeviceSize vec_bytes = static_cast<VkDeviceSize>(dim) * sizeof(float);
    const double mat_flops = 2.0 * dim * dim;
    VkBufferAlloc buf_m, buf_x, buf_y;
    err = make_buffer(mat_bytes, buf_m);
    if (err == VK_SUCCESS) err = make_buffer(vec_bytes, buf_x);
    if (err == VK_SUCCESS) err = make_buffer(vec_bytes, buf_y);
    if (err != VK_SUCCESS) return fail("buffers matvec Vulkan", err);
    step("Vulkan copie matrice vers buffer mappe");
    auto t0 = Clock::now();
    std::memcpy(buf_m.mapped, m, static_cast<size_t>(mat_bytes));
    std::memcpy(buf_x.mapped, x, static_cast<size_t>(vec_bytes));
    flush(buf_m);
    flush(buf_x);
    double dt_copy = seconds_since(t0);
    out += fmt("  copie matrice (%.0f Mo) vers buffer GPU : %.2f ms, %.2f Go/s"
               " (memoire %s)\n",
               mat_bytes / 1e6, dt_copy * 1e3, mat_bytes / dt_copy / 1e9,
               buf_m.coherent ? "coherente" : "non coherente");

    VkDescriptorSet set_vec = 0;
    err = make_descriptor_set(buf_m, buf_x, buf_y, buf_y, set_vec);
    if (err != VK_SUCCESS) return fail("descriptor set matvec", err);
    uint32_t groups_vec = static_cast<uint32_t>((dim + 63) / 64);
    err = measure("GPU matvec naif", pipe_matvec, set_vec, groups_vec, 1,
                  static_cast<double>(mat_bytes), mat_flops, 10);
    if (err != VK_SUCCESS) return fail("mesure matvec naif Vulkan", err);
    invalidate(buf_y);
    {
        const float* y_gpu = static_cast<const float*>(buf_y.mapped);
        double max_diff = 0.0;
        for (int64_t i = 0; i < dim; ++i) {
            max_diff = std::max(max_diff, std::fabs(
                static_cast<double>(y_gpu[i]) - y_cpu[i]));
        }
        out += fmt("  (controle naif : ecart max vs CPU %.5f)\n", max_diff);
    }

#ifdef IA_LOCAL_GENERATED_SPV
    // --- Matvec GPU coalesce : poids transposes ---
    {
        VkBufferAlloc buf_mt;
        err = make_buffer(mat_bytes, buf_mt);
        if (err != VK_SUCCESS) return fail("buffer transpose Vulkan", err);
        step("Vulkan transposition CPU + copie vers buffer mappe");
        t0 = Clock::now();
        float* mt = static_cast<float*>(buf_mt.mapped);
        for (int64_t i = 0; i < dim; ++i) {
            for (int64_t j = 0; j < dim; ++j) {
                mt[j * dim + i] = m[i * dim + j];
            }
        }
        flush(buf_mt);
        out += fmt("  transposition+copie matrice : %.2f ms\n",
                   seconds_since(t0) * 1e3);
        VkDescriptorSet set_coal = 0;
        err = make_descriptor_set(buf_mt, buf_x, buf_y, buf_y, set_coal);
        if (err != VK_SUCCESS) return fail("descriptor set coal", err);
        err = measure("GPU matvec coalesce", pipe_coal, set_coal,
                      groups_vec, 1, static_cast<double>(mat_bytes),
                      mat_flops, 50);
        if (err != VK_SUCCESS) return fail("mesure matvec coalesce", err);
        err = measure("GPU matvec coalesce vec4", pipe_coal4, set_coal,
                      static_cast<uint32_t>(dim / 4 / 64), 1,
                      static_cast<double>(mat_bytes), mat_flops, 50);
        if (err != VK_SUCCESS) return fail("mesure matvec coalesce vec4", err);
        invalidate(buf_y);
        const float* y_gpu = static_cast<const float*>(buf_y.mapped);
        double max_diff = 0.0;
        for (int64_t i = 0; i < dim; ++i) {
            max_diff = std::max(max_diff, std::fabs(
                static_cast<double>(y_gpu[i]) - y_cpu[i]));
        }
        out += fmt("  (controle coalesce vec4 : ecart max vs CPU %.5f)\n",
                   max_diff);

        // --- Split-K float vec4 (v0.4) : 8/16 partiels par ligne.
        // Partiels max : 16 splits * 1024 vec4 = 256 Ko.
        VkBufferAlloc buf_partials;
        err = make_buffer(16 * 1024 * 16, buf_partials);
        if (err != VK_SUCCESS) return fail("buffer partiels Vulkan", err);
        VkDescriptorSet set_split = 0, set_reduce = 0;
        err = make_descriptor_set(buf_mt, buf_x, buf_partials, buf_partials,
                                  set_split);
        if (err != VK_SUCCESS) return fail("descriptor set split vec4", err);
        err = make_descriptor_set(buf_partials, buf_x, buf_y, buf_y,
                                  set_reduce);
        if (err != VK_SUCCESS) return fail("descriptor set reduce", err);
        for (uint32_t split : {8u, 16u}) {
            // gx = 16 groupes de lignes * split ; reduction 16 x split.
            Dispatch d1{pipe_coal4_split, set_split, 16u * split, 1u};
            Dispatch d2{pipe_reduce, set_reduce, 16u, split};
            err = measure2(fmt("GPU matvec vec4 split-K %u", split).c_str(),
                           d1, d2, static_cast<double>(mat_bytes),
                           mat_flops, 50);
            if (err != VK_SUCCESS) return fail("mesure vec4 split-K", err);
        }
        invalidate(buf_y);
        {
            const float* y_gpu2 = static_cast<const float*>(buf_y.mapped);
            double md = 0.0;
            for (int64_t i = 0; i < dim; ++i) {
                md = std::max(md, std::fabs(
                    static_cast<double>(y_gpu2[i]) - y_cpu[i]));
            }
            out += fmt("  (controle vec4 split-K : ecart max vs CPU %.5f)\n",
                       md);
        }
    }

    // --- Matvec Q4 GPU coalesce ---
    {
        Q4Matrix q;
        step("Vulkan Q4 quantification CPU (layout GPU)");
        if (!quantize_q4(m, dim, q)) {
            out += "  Q4 GPU saute : quantification impossible\n";
        } else {
            const int64_t groups = dim / kQ4Group;  // 128
            const VkDeviceSize q4_bytes =
                static_cast<VkDeviceSize>(dim) * dim / 2;
            const VkDeviceSize scale_bytes =
                static_cast<VkDeviceSize>(groups) * dim * sizeof(float);
            VkBufferAlloc buf_q4, buf_scales;
            err = make_buffer(q4_bytes, buf_q4);
            if (err == VK_SUCCESS) err = make_buffer(scale_bytes, buf_scales);
            if (err != VK_SUCCESS) return fail("buffers Q4 Vulkan", err);
            step("Vulkan copie Q4 entrelace vers buffers mappes");
            uint32_t* q4dst = static_cast<uint32_t*>(buf_q4.mapped);
            float* sdst = static_cast<float*>(buf_scales.mapped);
            for (int64_t g = 0; g < groups; ++g) {
                for (int64_t i = 0; i < dim; ++i) {
                    sdst[g * dim + i] =
                        q.scales[static_cast<size_t>(i * groups + g)];
                    for (int w = 0; w < 4; ++w) {
                        uint32_t packed = 0;
                        for (int k = 0; k < 8; ++k) {
                            int64_t col = g * kQ4Group + w * 8 + k;
                            uint8_t byte = q.packed[static_cast<size_t>(
                                (i * dim + col) / 2)];
                            int t = (col % 2 == 0) ? (byte & 0x0F)
                                                   : (byte >> 4);
                            packed |= static_cast<uint32_t>(t) << (k * 4);
                        }
                        q4dst[(g * 4 + w) * dim + i] = packed;
                    }
                }
            }
            flush(buf_q4);
            flush(buf_scales);
            VkDescriptorSet set_q4 = 0;
            err = make_descriptor_set(buf_q4, buf_scales, buf_x, buf_y, set_q4);
            if (err != VK_SUCCESS) return fail("descriptor set Q4 GPU", err);
            const double q4_weight_bytes =
                static_cast<double>(q4_bytes) + scale_bytes;
            err = measure("GPU matvec Q4 coalesce", pipe_q4, set_q4,
                          groups_vec, 1, q4_weight_bytes, mat_flops, 100);
            if (err != VK_SUCCESS) return fail("mesure matvec Q4 GPU", err);
            // Controle contre le Q4 CPU (meme quantification).
            std::vector<float> y_q4cpu(static_cast<size_t>(dim), 0.0f);
            matvec_q4_cpu(q, x, y_q4cpu.data(), 2);
            invalidate(buf_y);
            const float* y_gpu = static_cast<const float*>(buf_y.mapped);
            double max_diff = 0.0;
            for (int64_t i = 0; i < dim; ++i) {
                max_diff = std::max(max_diff, std::fabs(
                    static_cast<double>(y_gpu[i]) - y_q4cpu[static_cast<size_t>(i)]));
            }
            out += fmt("  (controle Q4 GPU : ecart max vs Q4 CPU %.5f,"
                       " poids %.2f Mo)\n",
                       max_diff, q4_weight_bytes / 1e6);

            // --- Split-K Q4 (v0.4) : 8/16 partiels par ligne,
            // 32-64k invocations. Partiels : 16 * 4096 floats.
            VkBufferAlloc buf_q4_partials;
            err = make_buffer(16 * 4096 * sizeof(float), buf_q4_partials);
            if (err != VK_SUCCESS) return fail("buffer partiels Q4", err);
            VkDescriptorSet set_q4_split = 0, set_q4_reduce = 0;
            err = make_descriptor_set(buf_q4, buf_scales, buf_x,
                                      buf_q4_partials, set_q4_split);
            if (err != VK_SUCCESS) return fail("descriptor set Q4 split", err);
            err = make_descriptor_set(buf_q4_partials, buf_x, buf_y, buf_y,
                                      set_q4_reduce);
            if (err != VK_SUCCESS) return fail("descriptor set Q4 reduce", err);
            for (uint32_t split : {8u, 16u}) {
                // gx = 64 groupes de lignes * split ; reduction 16 x split.
                Dispatch d1{pipe_q4_split, set_q4_split, 64u * split, 1u};
                Dispatch d2{pipe_reduce, set_q4_reduce, 16u, split};
                err = measure2(fmt("GPU matvec Q4 split-K %u", split).c_str(),
                               d1, d2, q4_weight_bytes, mat_flops, 100);
                if (err != VK_SUCCESS) return fail("mesure Q4 split-K", err);
            }
            invalidate(buf_y);
            {
                const float* y_gpu2 =
                    static_cast<const float*>(buf_y.mapped);
                double md = 0.0;
                for (int64_t i = 0; i < dim; ++i) {
                    md = std::max(md, std::fabs(
                        static_cast<double>(y_gpu2[i]) -
                        y_q4cpu[static_cast<size_t>(i)]));
                }
                out += fmt("  (controle Q4 split-K : ecart max vs Q4 CPU"
                           " %.5f)\n", md);
            }
        }
    }
#else
    out += "  matvec coalesce/Q4 GPU/split-K : SPIR-V genere par glslc"
           " requis (fallback embarque limite naif/matmul)\n";
#endif

    // --- Matmul GPU 512^3 (enfin mesure : reps adaptees) ---
    const int64_t n = 512;
    const VkDeviceSize mm_bytes =
        static_cast<VkDeviceSize>(n) * n * sizeof(float);
    VkBufferAlloc buf_a, buf_b, buf_c;
    err = make_buffer(mm_bytes, buf_a);
    if (err == VK_SUCCESS) err = make_buffer(mm_bytes, buf_b);
    if (err == VK_SUCCESS) err = make_buffer(mm_bytes, buf_c);
    if (err != VK_SUCCESS) return fail("buffers matmul Vulkan", err);
    step("Vulkan copie matmul vers buffers mappes");
    {
        std::vector<float> ha(static_cast<size_t>(n * n), 0.5f);
        std::vector<float> hb(static_cast<size_t>(n * n), 0.25f);
        std::memcpy(buf_a.mapped, ha.data(), static_cast<size_t>(mm_bytes));
        std::memcpy(buf_b.mapped, hb.data(), static_cast<size_t>(mm_bytes));
    }
    flush(buf_a);
    flush(buf_b);
    VkDescriptorSet set_mm = 0;
    err = make_descriptor_set(buf_a, buf_b, buf_c, buf_c, set_mm);
    if (err != VK_SUCCESS) return fail("descriptor set matmul", err);
    uint32_t groups_mm = static_cast<uint32_t>(n / 16);
    err = measure("GPU matmul 512^3", pipe_matmul, set_mm, groups_mm,
                  groups_mm, 3.0 * mm_bytes, 2.0 * n * n * n, 20);
    if (err != VK_SUCCESS) return fail("mesure matmul Vulkan", err);
    invalidate(buf_c);
    const float* c_gpu = static_cast<const float*>(buf_c.mapped);
    out += fmt("  (controle matmul : c[0]=%.2f, attendu 64.00)\n",
               static_cast<double>(c_gpu[0]));

    step("Vulkan cleanup (waitIdle/destroy)");
    cleanup();
    return out;
}

// Essai OpenCL rapide : simple constat, le GPU passe par Vulkan.
std::string bench_opencl_quick() {
    step("OpenCL dlopen (constat)");
    OpenCl cl;
    std::string error;
    if (!cl.load(error)) {
        return "== GPU OpenCL (constat) ==\n  indisponible : " + error + "\n";
    }
    return "== GPU OpenCL (constat) ==\n  libOpenCL.so chargeable "
           "(non utilise, Vulkan fait foi)\n";
}


}  // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_re_celimene_ialocal_MainActivity_runBenchmarks(JNIEnv* env, jobject thiz,
                                                    jint mode) {
    // mode : 0 = CPU seul, 1 = Vulkan seul, 2 = tout.
    g_steps.env = env;
    g_steps.thiz = thiz;
    jclass cls = env->GetObjectClass(thiz);
    g_steps.method = (cls != nullptr)
        ? env->GetMethodID(cls, "onBenchStep", "(Ljava/lang/String;)V")
        : nullptr;
    if (env->ExceptionCheck()) env->ExceptionClear();
    if (cls != nullptr) env->DeleteLocalRef(cls);

    std::string report;
    try {
        report += fmt("Coeurs vus par le natif : %u\n\n",
                      std::thread::hardware_concurrency());
        if (mode != 1) {
            step("CPU bande passante (allocation 384 Mo)");
            report += bench_bandwidth();
            report += "\n";
        }

        const int64_t dim = 4096;
        std::vector<float> m, x, y;
        try {
            step("Allocation matrice 4096x4096 (64 Mo)");
            m.assign(static_cast<size_t>(dim * dim), 0.0f);
            x.assign(static_cast<size_t>(dim), 0.0f);
            y.assign(static_cast<size_t>(dim), 0.0f);
        } catch (...) {
            report += "Allocation matvec (64 Mo) impossible, tests matvec/GPU sautes.\n";
            g_steps = StepReporter{};
            return env->NewStringUTF(report.c_str());
        }
        for (int64_t i = 0; i < dim * dim; ++i) {
            m[static_cast<size_t>(i)] =
                static_cast<float>((i * 2654435761u >> 8) & 0xFF) / 255.0f - 0.5f;
        }
        for (int64_t i = 0; i < dim; ++i) {
            x[static_cast<size_t>(i)] = static_cast<float>(i % 17) / 17.0f;
        }

        if (mode != 1) {
            report += bench_matvec_cpu(m.data(), x.data(), y.data(), dim);
            report += "\n";
            report += bench_matvec_affinity(m.data(), x.data(), y.data(), dim);
            report += "\n";
            report += bench_matvec_q4(m.data(), x.data(), dim);
            report += "\n";
            report += bench_matmul_cpu();
            report += "\n";
        } else {
            // Reference CPU pour l'ecart GPU, sans les mesures CPU.
            step("Vulkan seul : reference matvec CPU 1 thread");
            matvec_cpu(m.data(), x.data(), y.data(), dim, dim, 1);
        }
        if (mode != 0) {
            report += bench_vulkan(m.data(), x.data(), y.data(), dim);
            report += "\n";
        }
        if (mode == 2) {
            report += bench_opencl_quick();
        }
        step("Termine");
    } catch (const std::exception& e) {
        report += fmt("\nException : %s\n", e.what());
    } catch (...) {
        report += "\nException inconnue.\n";
    }
    g_steps = StepReporter{};
    return env->NewStringUTF(report.c_str());
}
