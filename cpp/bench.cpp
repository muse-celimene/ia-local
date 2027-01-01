// ia-local, prototype benchmark v0.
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

const char* kKernelSource = R"CLC(
__kernel void matvec(__global const float* m, __global const float* x,
                     __global float* y, const int dim) {
    int row = get_global_id(0);
    if (row >= dim) return;
    float sum = 0.0f;
    __global const float* r = m + (size_t)row * dim;
    for (int j = 0; j < dim; ++j) sum += r[j] * x[j];
    y[row] = sum;
}

__kernel void matmul(__global const float* a, __global const float* b,
                     __global float* c, const int n) {
    int i = get_global_id(0);
    int j = get_global_id(1);
    if (i >= n || j >= n) return;
    float sum = 0.0f;
    for (int k = 0; k < n; ++k) sum += a[i * n + k] * b[k * n + j];
    c[i * n + j] = sum;
}
)CLC";

std::string bench_gpu(const float* m, const float* x, const float* y_cpu,
                      int64_t dim) {
    std::string out = "== GPU OpenCL (Adreno) ==\n";
    OpenCl cl;
    std::string error;
    if (!cl.load(error)) {
        return out + "  OpenCL indisponible : " + error + "\n"
               "  (repli envisage : Vulkan compute)\n";
    }

    cl_platform_id platform = nullptr;
    cl_uint num_platforms = 0;
    cl_int err = cl.clGetPlatformIDs(1, &platform, &num_platforms);
    if (err != 0 || platform == nullptr) {
        return out + fmt("  clGetPlatformIDs : erreur %d\n", err);
    }
    cl_device_id device = nullptr;
    cl_uint num_devices = 0;
    err = cl.clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, &num_devices);
    if (err != 0 || device == nullptr) {
        return out + fmt("  aucun peripherique GPU OpenCL (erreur %d)\n", err);
    }
    char name[256] = {0};
    cl.clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(name) - 1, name, nullptr);
    cl_uint compute_units = 0;
    cl.clGetDeviceInfo(device, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(compute_units),
                       &compute_units, nullptr);
    out += fmt("  peripherique : %s (%u unites de calcul)\n", name, compute_units);

    cl_context ctx = cl.clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
    if (ctx == nullptr) return out + fmt("  clCreateContext : erreur %d\n", err);
    cl_command_queue queue = cl.clCreateCommandQueue(ctx, device, 0, &err);
    if (queue == nullptr) {
        cl.clReleaseContext(ctx);
        return out + fmt("  clCreateCommandQueue : erreur %d\n", err);
    }

    auto cleanup = [&](cl_program prog, cl_kernel k1, cl_kernel k2,
                       std::vector<cl_mem> bufs) {
        for (cl_mem buf : bufs) if (buf) cl.clReleaseMemObject(buf);
        if (k1) cl.clReleaseKernel(k1);
        if (k2) cl.clReleaseKernel(k2);
        if (prog) cl.clReleaseProgram(prog);
        cl.clReleaseCommandQueue(queue);
        cl.clReleaseContext(ctx);
    };

    const char* src = kKernelSource;
    cl_program prog = cl.clCreateProgramWithSource(ctx, 1, &src, nullptr, &err);
    if (prog == nullptr) {
        cleanup(nullptr, nullptr, nullptr, {});
        return out + fmt("  clCreateProgramWithSource : erreur %d\n", err);
    }
    err = cl.clBuildProgram(prog, 1, &device, "-cl-fast-relaxed-math", nullptr, nullptr);
    if (err != 0) {
        char log[1024] = {0};
        cl.clGetProgramBuildInfo(prog, device, CL_PROGRAM_BUILD_LOG,
                                 sizeof(log) - 1, log, nullptr);
        cleanup(prog, nullptr, nullptr, {});
        return out + fmt("  clBuildProgram : erreur %d\n  %s\n", err, log);
    }
    cl_kernel k_matvec = cl.clCreateKernel(prog, "matvec", &err);
    cl_kernel k_matmul = cl.clCreateKernel(prog, "matmul", &err);
    if (k_matvec == nullptr || k_matmul == nullptr) {
        cleanup(prog, k_matvec, k_matmul, {});
        return out + fmt("  clCreateKernel : erreur %d\n", err);
    }

    // --- Matvec GPU ---
    const size_t mat_bytes = static_cast<size_t>(dim * dim) * sizeof(float);
    const size_t vec_bytes = static_cast<size_t>(dim) * sizeof(float);
    cl_mem buf_m = cl.clCreateBuffer(ctx, CL_MEM_READ_ONLY, mat_bytes, nullptr, &err);
    cl_mem buf_x = cl.clCreateBuffer(ctx, CL_MEM_READ_ONLY, vec_bytes, nullptr, &err);
    cl_mem buf_y = cl.clCreateBuffer(ctx, CL_MEM_READ_WRITE, vec_bytes, nullptr, &err);
    if (buf_m == nullptr || buf_x == nullptr || buf_y == nullptr) {
        cleanup(prog, k_matvec, k_matmul, {buf_m, buf_x, buf_y});
        return out + fmt("  clCreateBuffer matvec : erreur %d\n", err);
    }

    auto t0 = Clock::now();
    err = cl.clEnqueueWriteBuffer(queue, buf_m, CL_TRUE, 0, mat_bytes, m, 0,
                                  nullptr, nullptr);
    double dt_write = seconds_since(t0);
    if (err != 0) {
        cleanup(prog, k_matvec, k_matmul, {buf_m, buf_x, buf_y});
        return out + fmt("  transfert matrice vers GPU : erreur %d\n", err);
    }
    cl.clEnqueueWriteBuffer(queue, buf_x, CL_TRUE, 0, vec_bytes, x, 0, nullptr, nullptr);
    out += fmt("  transfert matrice (%.0f Mo) vers GPU : %.2f ms, %.2f Go/s\n",
               mat_bytes / 1e6, dt_write * 1e3, mat_bytes / dt_write / 1e9);

    int dim_i = static_cast<int>(dim);
    cl.clSetKernelArg(k_matvec, 0, sizeof(buf_m), &buf_m);
    cl.clSetKernelArg(k_matvec, 1, sizeof(buf_x), &buf_x);
    cl.clSetKernelArg(k_matvec, 2, sizeof(buf_y), &buf_y);
    cl.clSetKernelArg(k_matvec, 3, sizeof(dim_i), &dim_i);
    size_t global_vec = static_cast<size_t>(dim);

    // Echauffement (compilation JIT eventuelle, caches).
    cl.clEnqueueNDRangeKernel(queue, k_matvec, 1, nullptr, &global_vec, nullptr,
                              0, nullptr, nullptr);
    cl.clFinish(queue);

    const int reps_vec = 50;
    t0 = Clock::now();
    for (int r = 0; r < reps_vec; ++r) {
        cl.clEnqueueNDRangeKernel(queue, k_matvec, 1, nullptr, &global_vec,
                                  nullptr, 0, nullptr, nullptr);
    }
    cl.clFinish(queue);
    double dt = seconds_since(t0);
    out += fmt("  GPU matvec kernel seul : %6.2f ms/token, %6.2f Go/s, %6.2f GFLOPS\n",
               dt * 1e3 / reps_vec, mat_bytes * reps_vec / dt / 1e9,
               2.0 * dim * dim * reps_vec / dt / 1e9);

    std::vector<float> y_gpu(static_cast<size_t>(dim), 0.0f);
    t0 = Clock::now();
    err = cl.clEnqueueReadBuffer(queue, buf_y, CL_TRUE, 0, vec_bytes,
                                 y_gpu.data(), 0, nullptr, nullptr);
    double dt_read = seconds_since(t0);
    if (err == 0) {
        double max_diff = 0.0;
        for (int64_t i = 0; i < dim; ++i) {
            max_diff = std::max(max_diff,
                                std::fabs(static_cast<double>(y_gpu[static_cast<size_t>(i)]) -
                                          y_cpu[i]));
        }
        out += fmt("  lecture resultat : %.3f ms, ecart max vs CPU %.5f\n",
                   dt_read * 1e3, max_diff);
    } else {
        out += fmt("  lecture resultat : erreur %d\n", err);
    }
    cl.clReleaseMemObject(buf_m);
    cl.clReleaseMemObject(buf_x);
    cl.clReleaseMemObject(buf_y);

    // --- Matmul GPU 512^3 ---
    const int64_t n = 512;
    const size_t mm_bytes = static_cast<size_t>(n * n) * sizeof(float);
    std::vector<float> ha(static_cast<size_t>(n * n), 0.5f);
    std::vector<float> hb(static_cast<size_t>(n * n), 0.25f);
    cl_mem buf_a = cl.clCreateBuffer(ctx, CL_MEM_READ_ONLY, mm_bytes, nullptr, &err);
    cl_mem buf_b = cl.clCreateBuffer(ctx, CL_MEM_READ_ONLY, mm_bytes, nullptr, &err);
    cl_mem buf_c = cl.clCreateBuffer(ctx, CL_MEM_READ_WRITE, mm_bytes, nullptr, &err);
    if (buf_a == nullptr || buf_b == nullptr || buf_c == nullptr) {
        cleanup(prog, k_matvec, k_matmul, {buf_a, buf_b, buf_c});
        return out + fmt("  clCreateBuffer matmul : erreur %d\n", err);
    }
    cl.clEnqueueWriteBuffer(queue, buf_a, CL_TRUE, 0, mm_bytes, ha.data(), 0,
                            nullptr, nullptr);
    cl.clEnqueueWriteBuffer(queue, buf_b, CL_TRUE, 0, mm_bytes, hb.data(), 0,
                            nullptr, nullptr);
    int n_i = static_cast<int>(n);
    cl.clSetKernelArg(k_matmul, 0, sizeof(buf_a), &buf_a);
    cl.clSetKernelArg(k_matmul, 1, sizeof(buf_b), &buf_b);
    cl.clSetKernelArg(k_matmul, 2, sizeof(buf_c), &buf_c);
    cl.clSetKernelArg(k_matmul, 3, sizeof(n_i), &n_i);
    size_t global_mm[2] = {static_cast<size_t>(n), static_cast<size_t>(n)};

    cl.clEnqueueNDRangeKernel(queue, k_matmul, 2, nullptr, global_mm, nullptr,
                              0, nullptr, nullptr);
    cl.clFinish(queue);
    const int reps_mm = 20;
    t0 = Clock::now();
    for (int r = 0; r < reps_mm; ++r) {
        cl.clEnqueueNDRangeKernel(queue, k_matmul, 2, nullptr, global_mm, nullptr,
                                  0, nullptr, nullptr);
    }
    cl.clFinish(queue);
    dt = seconds_since(t0);
    out += fmt("  GPU matmul %lld^3 kernel seul : %6.2f ms/iter, %6.2f GFLOPS\n",
               static_cast<long long>(n), dt * 1e3 / reps_mm,
               2.0 * n * n * n * reps_mm / dt / 1e9);

    cleanup(prog, k_matvec, k_matmul, {buf_a, buf_b, buf_c});
    return out;
}

}  // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_re_celimene_ialocal_MainActivity_runBenchmarks(JNIEnv* env, jobject /*thiz*/) {
    std::string report;
    try {
        report += fmt("Coeurs vus par le natif : %u\n\n",
                      std::thread::hardware_concurrency());
        report += bench_bandwidth();
        report += "\n";

        const int64_t dim = 4096;
        std::vector<float> m, x, y;
        try {
            m.assign(static_cast<size_t>(dim * dim), 0.0f);
            x.assign(static_cast<size_t>(dim), 0.0f);
            y.assign(static_cast<size_t>(dim), 0.0f);
        } catch (...) {
            report += "Allocation matvec (64 Mo) impossible, tests matvec/GPU sautes.\n";
            return env->NewStringUTF(report.c_str());
        }
        // Valeurs deterministes, petites, sans NaN.
        for (int64_t i = 0; i < dim * dim; ++i) {
            m[static_cast<size_t>(i)] =
                static_cast<float>((i * 2654435761u >> 8) & 0xFF) / 255.0f - 0.5f;
        }
        for (int64_t i = 0; i < dim; ++i) {
            x[static_cast<size_t>(i)] = static_cast<float>(i % 17) / 17.0f;
        }

        report += bench_matvec_cpu(m.data(), x.data(), y.data(), dim);
        report += "\n";
        report += bench_matmul_cpu();
        report += "\n";
        report += bench_gpu(m.data(), x.data(), y.data(), dim);
    } catch (const std::exception& e) {
        report += fmt("\nException : %s\n", e.what());
    } catch (...) {
        report += "\nException inconnue.\n";
    }
    return env->NewStringUTF(report.c_str());
}
