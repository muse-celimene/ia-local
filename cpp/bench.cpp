// ia-local, prototype benchmark v0.2.2 (diagnostic).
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
//   7. GPU Vulkan compute (dlopen "libvulkan.so", SPIR-V embarque) :
//      matvec et matmul, kernel seul et soumission par iteration,
//      OpenCL reduit a un constat rapide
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

std::string bench_matvec_q4(const float* m, const float* x, int64_t dim) {
    std::string out = fmt(
        "== Matvec %lldx%lld Q4 groupes de 32 (decode reel) ==\n",
        static_cast<long long>(dim), static_cast<long long>(dim));
    Q4Matrix q;
    step("CPU Q4 quantification");
    if (!quantize_q4(m, dim, q)) {
        return out + "  allocation Q4 impossible, test saute\n";
    }
    const double weight_bytes = static_cast<double>(q.packed.size()) +
                                q.scales.size() * sizeof(float);
    out += fmt("  poids quantifies %.2f Mo (float : %.0f Mo), NEON %s\n",
               weight_bytes / 1e6, dim * dim * sizeof(float) / 1e6,
               IA_HAVE_NEON ? "oui" : "non");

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

    const int reps = 50;
    const double flops = 2.0 * dim * dim;
    for (int threads : {1, 2, 4}) {
        step(fmt("CPU matvec Q4 %d thread(s)", threads).c_str());
        matvec_q4_cpu(q, x, y.data(), threads);  // echauffement
        auto t0 = Clock::now();
        for (int r = 0; r < reps; ++r) matvec_q4_cpu(q, x, y.data(), threads);
        double dt = seconds_since(t0);
        out += fmt("  CPU Q4 %d thread(s) : %6.2f ms/token, %6.2f Go/s poids,"
                   " %6.2f GFLOPS\n",
                   threads, dt * 1e3 / reps, weight_bytes * reps / dt / 1e9,
                   flops * reps / dt / 1e9);
    }
    double checksum = 0.0;
    double max_diff = 0.0;
    for (int64_t i = 0; i < dim; ++i) {
        checksum += y[static_cast<size_t>(i)];
        max_diff = std::max(max_diff, std::fabs(
            static_cast<double>(y[static_cast<size_t>(i)]) - y_ref[static_cast<size_t>(i)]));
    }
    out += fmt("  (controle : somme y = %.3f, ecart max vs reference %.5f)\n",
               checksum, max_diff);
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
    // dans VkPhysicalDeviceLimits : maxComputeSharedMemorySize a +212,
    // maxComputeWorkGroupCount[3] a +216, Invocations a +228,
    // maxComputeWorkGroupSize[3] a +232.
    uint32_t wg_invocations, wg_size[3], shared_mem;
    std::memcpy(&shared_mem, props + 296 + 212, 4);
    std::memcpy(&wg_invocations, props + 296 + 228, 4);
    std::memcpy(wg_size, props + 296 + 232, 12);
    out += fmt("  peripherique : %s (type %u)\n", device_name, device_type);
    out += fmt("  API Vulkan %u.%u.%u, driver 0x%08x\n",
               api_version >> 22, (api_version >> 12) & 0x3FF,
               api_version & 0xFFF, driver_version);
    out += fmt("  workgroup max %ux%ux%u, invocations max %u, "
               "shared memory %u o\n",
               wg_size[0], wg_size[1], wg_size[2], wg_invocations, shared_mem);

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
    VkPipeline pipe_trivial = 0, pipe_matvec = 0, pipe_matmul = 0;
    VkDescriptorPool desc_pool = 0;
    VkCommandPool cmd_pool = 0;
    VkFence fence = 0;
    auto cleanup = [&]() {
        if (vk.vkDeviceWaitIdle) vk.vkDeviceWaitIdle(device);
        if (fence) vk.vkDestroyFence(device, fence, nullptr);
        if (cmd_pool) vk.vkDestroyCommandPool(device, cmd_pool, nullptr);
        if (desc_pool) vk.vkDestroyDescriptorPool(device, desc_pool, nullptr);
        if (pipe_trivial) vk.vkDestroyPipeline(device, pipe_trivial, nullptr);
        if (pipe_matvec) vk.vkDestroyPipeline(device, pipe_matvec, nullptr);
        if (pipe_matmul) vk.vkDestroyPipeline(device, pipe_matmul, nullptr);
        if (module_trivial) vk.vkDestroyShaderModule(device, module_trivial, nullptr);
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

    // Descriptor set layout : 3 storage buffers, compute.
    VkDescriptorSetLayoutBinding bindings[3]{};
    for (int i = 0; i < 3; ++i) {
        bindings[i].binding = static_cast<uint32_t>(i);
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 3;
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

    VkDescriptorPoolSize pool_size{};
    pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_size.descriptorCount = 6;
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 2;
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
                                   VkDescriptorSet& set) -> VkResult {
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = desc_pool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &set_layout;
        step("Vulkan vkAllocateDescriptorSets + vkUpdateDescriptorSets");
        VkResult e = vk.vkAllocateDescriptorSets(device, &dsai, &set);
        if (e != VK_SUCCESS) return e;
        VkDescriptorBufferInfo infos[3]{};
        infos[0].buffer = a.buffer; infos[0].range = VK_WHOLE_SIZE;
        infos[1].buffer = b.buffer; infos[1].range = VK_WHOLE_SIZE;
        infos[2].buffer = c.buffer; infos[2].range = VK_WHOLE_SIZE;
        VkWriteDescriptorSet writes[3]{};
        for (int i = 0; i < 3; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = set;
            writes[i].dstBinding = static_cast<uint32_t>(i);
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        vk.vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);
        return VK_SUCCESS;
    };

    // Enregistre `reps` dispatchs separes par une barriere memoire,
    // soumet une fois, attend. Retourne le temps total.
    auto run_dispatches = [&](VkPipeline pipeline, VkDescriptorSet set,
                              uint32_t gx, uint32_t gy, int reps,
                              double& seconds) -> VkResult {
        step(fmt("Vulkan dispatch %ux%u x%d (record/submit/wait)",
                 gx, gy, reps).c_str());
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
        e = vk.vkWaitForFences(device, 1, &fence, 1, 10ULL * 1000 * 1000 * 1000);
        seconds = seconds_since(t0);
        return e;
    };

    // --- Matvec GPU ---
    const VkDeviceSize mat_bytes =
        static_cast<VkDeviceSize>(dim) * dim * sizeof(float);
    const VkDeviceSize vec_bytes = static_cast<VkDeviceSize>(dim) * sizeof(float);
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
    err = make_descriptor_set(buf_m, buf_x, buf_y, set_vec);
    if (err != VK_SUCCESS) return fail("descriptor set matvec", err);

    double seconds = 0.0;
    uint32_t groups_vec = static_cast<uint32_t>((dim + 63) / 64);
    err = run_dispatches(pipe_matvec, set_vec, groups_vec, 1, 3, seconds);
    if (err != VK_SUCCESS) return fail("dispatch matvec Vulkan", err);
    const int reps_vec = 50;
    err = run_dispatches(pipe_matvec, set_vec, groups_vec, 1, reps_vec, seconds);
    if (err != VK_SUCCESS) return fail("dispatch matvec Vulkan", err);
    out += fmt("  GPU matvec kernel seul (%d dispatchs, 1 soumission) :"
               " %6.2f ms/token, %6.2f Go/s, %6.2f GFLOPS\n",
               reps_vec, seconds * 1e3 / reps_vec,
               mat_bytes * reps_vec / seconds / 1e9,
               2.0 * dim * dim * reps_vec / seconds / 1e9);

    const int reps_submit = 20;
    t0 = Clock::now();
    for (int r = 0; r < reps_submit; ++r) {
        err = run_dispatches(pipe_matvec, set_vec, groups_vec, 1, 1, seconds);
        if (err != VK_SUCCESS) return fail("soumission matvec Vulkan", err);
    }
    double dt_submit = seconds_since(t0);
    out += fmt("  GPU matvec soumission+attente par token : %6.2f ms/token\n",
               dt_submit * 1e3 / reps_submit);

    invalidate(buf_y);
    const float* y_gpu = static_cast<const float*>(buf_y.mapped);
    double max_diff = 0.0;
    for (int64_t i = 0; i < dim; ++i) {
        max_diff = std::max(max_diff,
                            std::fabs(static_cast<double>(y_gpu[i]) - y_cpu[i]));
    }
    out += fmt("  (controle matvec : ecart max vs CPU %.5f)\n", max_diff);

    // --- Matmul GPU 512^3 ---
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
    err = make_descriptor_set(buf_a, buf_b, buf_c, set_mm);
    if (err != VK_SUCCESS) return fail("descriptor set matmul", err);

    uint32_t groups_mm = static_cast<uint32_t>(n / 16);
    err = run_dispatches(pipe_matmul, set_mm, groups_mm, groups_mm, 2, seconds);
    if (err != VK_SUCCESS) return fail("dispatch matmul Vulkan", err);
    const int reps_mm = 20;
    err = run_dispatches(pipe_matmul, set_mm, groups_mm, groups_mm, reps_mm,
                         seconds);
    if (err != VK_SUCCESS) return fail("dispatch matmul Vulkan", err);
    out += fmt("  GPU matmul %lld^3 kernel seul (%d dispatchs) :"
               " %6.2f ms/iter, %6.2f GFLOPS\n",
               static_cast<long long>(n), reps_mm, seconds * 1e3 / reps_mm,
               2.0 * n * n * n * reps_mm / seconds / 1e9);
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
