// Kernel matvec Q4 g32 rectangulaire, activations int8 (SDOT).
// Layout pack : nibbles signes entrelaces (voir FORMAT.md), scales f32
// [row][groupe]. Deux chemins, meme arithmetique int8 :
//  - NEON dotprod x4 lignes (repris du benchmark v0.4, garde HWCAP,
//    execute uniquement si FEAT_DotProd present) ;
//  - scalaire portable (hote x86, validation) : memes quantifications,
//    memes produits int32 par groupe, accumulation float par groupe.
// Pool de threads persistant maison (pas d'OpenMP : portable Android).
#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#include <sys/auxv.h>
#define IALOCAL_NEON 1
#else
#define IALOCAL_NEON 0
#endif
#if defined(__AVX2__)
#include <immintrin.h>  // en tete : jamais au milieu du namespace
#endif
#if defined(__linux__) || defined(__ANDROID__)
#include <sched.h>
#include <cstdio>
#endif

namespace ialocal {

// --- Pool persistant : parallel_for sur [0,n) en chunks contigus. ---
struct Pool {
    int nthreads = 1;
    std::vector<std::thread> workers;
    std::mutex m;
    std::condition_variable cv_work, cv_done;
    std::function<void(int, int)> job;  // (begin, end)
    int job_n = 0;
    uint64_t generation = 0;
    int remaining = 0;
    bool stop = false;
    bool initialized = false;
    uint64_t init_epoch = 0;  // incremente a chaque init()
    std::vector<int> cores;  // gros coeurs, frequence decroissante

    // Gros coeurs tries par cpuinfo_max_freq decroissante (mesure
    // v0.3/v0.4 : cpu6/cpu7 sur le Snapdragon 730, sweet spot
    // 2 threads). Vide si illisible : aucune affinite imposee.
    static std::vector<int> big_cores() {
        std::vector<int> out;
#if defined(__linux__) || defined(__ANDROID__)
        std::vector<std::pair<long, int>> freq;
        for (int c = 0; c < 64; ++c) {
            char path[96];
            std::snprintf(path, sizeof(path),
                "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c);
            FILE* f = std::fopen(path, "r");
            if (!f) continue;
            long v = 0;
            if (std::fscanf(f, "%ld", &v) == 1 && v > 0)
                freq.emplace_back(v, c);
            std::fclose(f);
        }
        std::sort(freq.begin(), freq.end(),
                  [](const auto& a, const auto& b) { return a > b; });
        for (auto& e : freq) out.push_back(e.second);
#endif
        return out;
    }
    static void pin_to(int cpu) {
#if defined(__linux__) || defined(__ANDROID__)
        if (cpu < 0) return;
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu, &set);
        sched_setaffinity(0, sizeof(set), &set);  // echec ignore
#else
        (void)cpu;
#endif
    }

    explicit Pool(int threads) { init(threads); }
    Pool() = default;
    ~Pool() { shutdown(); }
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;

    // Epingle le thread appelant sur le plus gros coeur. A appeler
    // depuis le thread qui execute reellement le travail (le thread
    // d'arriere-plan JNI n'est pas celui de nativeLoad) : memoise
    // par thread et par init() pour ne pas repeter le syscall a
    // chaque matvec.
    void pin_caller() {
        if (cores.empty()) return;
        thread_local const Pool* pinned_pool = nullptr;
        thread_local uint64_t pinned_epoch = 0;
        if (pinned_pool == this && pinned_epoch == init_epoch) return;
        pin_to(cores[0]);
        pinned_pool = this;
        pinned_epoch = init_epoch;
    }

    // Idempotent : un second init() (rechargement de session) arrete
    // proprement les workers existants avant d'en recreer. L'ancien
    // job est efface et les nouveaux workers partent avec
    // seen == generation courante : sans cela ils reexecuteraient
    // le dernier job (qui capture des references mortes).
    void init(int threads) {
        if (initialized) shutdown();
        nthreads = std::max(1, threads);
        cores = big_cores();
        uint64_t seen0;
        {
            std::lock_guard<std::mutex> lk(m);
            stop = false;
            job = nullptr;
            job_n = 0;
            remaining = 0;
            ++init_epoch;
            // Generation de depart des workers, capturee ici sous
            // mutex avant spawn : un worker qui demarre tard (apres
            // le premier parallel_for) ne doit ni rejouer l'ancien
            // job ni manquer le nouveau.
            seen0 = generation;
        }
        pin_caller();  // thread appelant
        for (int t = 1; t < nthreads; ++t)
            workers.emplace_back([this, t, seen0] { worker(t, seen0); });
        initialized = true;
    }
    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(m);
            stop = true;
            ++generation;
            job = nullptr;
            job_n = 0;
            remaining = 0;
        }
        cv_work.notify_all();
        for (auto& w : workers) if (w.joinable()) w.join();
        workers.clear();
        initialized = false;
    }
    void worker(int t, uint64_t seen) {
        if (t < static_cast<int>(cores.size())) pin_to(cores[t]);
        for (;;) {
            std::function<void(int, int)> fn;
            int n;
            {
                std::unique_lock<std::mutex> lk(m);
                cv_work.wait(lk, [&] { return stop || generation != seen; });
                if (stop) return;
                seen = generation;
                fn = job;
                n = job_n;
            }
            int chunk = (n + nthreads - 1) / nthreads;
            int begin = chunk * t, end = std::min(n, begin + chunk);
            if (fn && begin < end) fn(begin, end);
            {
                std::lock_guard<std::mutex> lk(m);
                if (--remaining == 0) cv_done.notify_one();
            }
        }
    }
    // fn(begin, end) sur des chunks disjoints couvrant [0, n).
    void parallel_for(int n, const std::function<void(int, int)>& fn) {
        pin_caller();  // l'appelant calcule le chunk 0, sur gros coeur
        if (nthreads <= 1 || n < 64) { fn(0, n); return; }
        {
            std::lock_guard<std::mutex> lk(m);
            job = fn;
            job_n = n;
            remaining = nthreads - 1;
            ++generation;
        }
        cv_work.notify_all();
        int chunk = (n + nthreads - 1) / nthreads;
        fn(0, std::min(n, chunk));
        std::unique_lock<std::mutex> lk(m);
        cv_done.wait(lk, [&] { return remaining == 0; });
        // Liberer les captures des que le job est termine : aucune
        // reference pendante ne survit a l'appel.
        job = nullptr;
        job_n = 0;
    }
};

// --- Quantification des activations int8 par groupe de 32. ---
struct XQuant {
    std::vector<int8_t> q;      // permute [0..7,16..23, 8..15,24..31]/groupe
    std::vector<float> scales;  // par groupe
    int dim = 0;
    void resize(int d) {
        dim = d;
        q.assign(static_cast<size_t>(d), 0);
        scales.assign(static_cast<size_t>(d / 32), 0.0f);
    }
};

inline void quantize_x(const float* x, int dim, XQuant& xq) {
    if (xq.dim != dim) xq.resize(dim);
    for (int g = 0; g < dim / 32; ++g) {
        float max_abs = 0.0f;
        for (int j = 0; j < 32; ++j)
            max_abs = std::max(max_abs, std::fabs(x[g * 32 + j]));
        float scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f;
        xq.scales[static_cast<size_t>(g)] = scale;
        int8_t tmp[32];
        float inv = 1.0f / scale;
        for (int j = 0; j < 32; ++j) {
            int t = static_cast<int>(std::lround(x[g * 32 + j] * inv));
            tmp[j] = static_cast<int8_t>(std::max(-127, std::min(127, t)));
        }
        int8_t* dst = xq.q.data() + g * 32;
        std::memcpy(dst, tmp, 8);
        std::memcpy(dst + 8, tmp + 16, 8);
        std::memcpy(dst + 16, tmp + 8, 8);
        std::memcpy(dst + 24, tmp + 24, 8);
    }
}

inline bool cpu_has_dotprod() {
#if IALOCAL_NEON && (defined(__linux__) || defined(__ANDROID__))
    return (getauxval(AT_HWCAP) & (1UL << 20)) != 0;  // HWCAP_ASIMDDP
#else
    return false;
#endif
}

// Dequantifie une ligne Q4 (embedding d'entree).
inline void dequant_row(const uint8_t* packed, const float* scales,
                        int cols, float* out) {
    static constexpr int lo_col[16] = {0,1,2,3,4,5,6,7,16,17,18,19,20,21,22,23};
    static constexpr int hi_col[16] = {8,9,10,11,12,13,14,15,24,25,26,27,28,29,30,31};
    for (int g = 0; g < cols / 32; ++g) {
        float s = scales[g];
        const uint8_t* p = packed + g * 16;
        float* o = out + g * 32;
        for (int b = 0; b < 16; ++b) {
            int8_t byte = static_cast<int8_t>(p[b]);
            o[lo_col[b]] = static_cast<float>(static_cast<int8_t>(byte << 4) >> 4) * s;
            o[hi_col[b]] = static_cast<float>(byte >> 4) * s;
        }
    }
}

namespace detail {

// Chemin scalaire : R lignes, activations reutilisees, produits int32
// par groupe exactement comme le SDOT (lo puis hi, 16+16 MAC).
template <int R>
inline void rows_scalar(const uint8_t* packed, const float* scales,
                        int row, int cols, const XQuant& xq, float* y) {
    const int groups = cols / 32;
    const int stride = cols / 2;
    float total[R] = {};
    for (int g = 0; g < groups; ++g) {
        const int8_t* xlo = xq.q.data() + g * 32;
        const int8_t* xhi = xlo + 16;
        float sx = xq.scales[static_cast<size_t>(g)];
        for (int r = 0; r < R; ++r) {
            const uint8_t* p = packed + (row + r) * stride + g * 16;
            int32_t acc = 0;
            for (int b = 0; b < 16; ++b) {
                int8_t byte = static_cast<int8_t>(p[b]);
                acc += static_cast<int32_t>(static_cast<int8_t>(byte << 4) >> 4) * xlo[b];
                acc += static_cast<int32_t>(byte >> 4) * xhi[b];
            }
            total[r] += scales[(row + r) * groups + g] * sx *
                        static_cast<float>(acc);
        }
    }
    for (int r = 0; r < R; ++r) y[r] = total[r];
}

#if defined(__AVX2__)
// Chemin AVX2 (hote x86 uniquement, validation rapide) : meme
// arithmetique int8 exacte. Nibbles non signes u = e XOR 8 (0..15),
// valeur = u - 8 ; maddubs calcule les paires u*x, correction
// -8 * paires de x, aucun debordement int16 (max 15*127*2 = 3810).
inline void rows4_avx2(const uint8_t* packed, const float* scales,
                       int row, int cols, const XQuant& xq, float* y) {
    const int groups = cols / 32;
    const int stride = cols / 2;
    float total[4] = {};
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i xor8 = _mm256_set1_epi8(0x08);
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i eight16 = _mm256_set1_epi16(8);
    for (int g = 0; g < groups; ++g) {
        __m256i xv = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(xq.q.data() + g * 32));
        __m256i pair_x = _mm256_maddubs_epi16(ones8, xv);
        __m256i corr = _mm256_mullo_epi16(pair_x, eight16);
        float sx = xq.scales[static_cast<size_t>(g)];
        for (int r = 0; r < 4; ++r) {
            __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                packed + (row + r) * stride + g * 16));
            __m128i lo = _mm_and_si128(bytes, _mm_set1_epi8(0x0F));
            __m128i hi = _mm_and_si128(_mm_srli_epi16(bytes, 4),
                                       _mm_set1_epi8(0x0F));
            __m256i u = _mm256_xor_si256(
                _mm256_set_m128i(hi, lo), xor8);
            (void)mask0f;
            __m256i prod16 = _mm256_sub_epi16(
                _mm256_maddubs_epi16(u, xv), corr);
            __m256i prod32 = _mm256_madd_epi16(prod16, ones16);
            alignas(32) int32_t lanes[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), prod32);
            int32_t acc = 0;
            for (int i = 0; i < 8; ++i) acc += lanes[i];
            total[r] += scales[(row + r) * groups + g] * sx *
                        static_cast<float>(acc);
        }
    }
    for (int r = 0; r < 4; ++r) y[r] = total[r];
}
#endif

#if IALOCAL_NEON
// Chemin NEON dotprod x4 (benchmark v0.4 generalise rectangulaire).
// Nibbles signes : unpack par shifts arithmetiques, accumulation
// vectorielle par groupe, reduction horizontale unique par ligne.
__attribute__((target("+dotprod"), noinline))
inline void rows4_neon(const uint8_t* packed, const float* scales,
                       int row, int cols, const XQuant& xq, float* y) {
    const int groups = cols / 32;
    const int stride = cols / 2;
    float32x4_t facc[4] = {vdupq_n_f32(0), vdupq_n_f32(0),
                           vdupq_n_f32(0), vdupq_n_f32(0)};
    for (int g = 0; g < groups; ++g) {
        const int8_t* xg = xq.q.data() + g * 32;
        int8x16_t xlo = vld1q_s8(xg);
        int8x16_t xhi = vld1q_s8(xg + 16);
        float sx = xq.scales[static_cast<size_t>(g)];
        for (int r = 0; r < 4; ++r) {
            uint8x16_t bytes = vld1q_u8(packed + (row + r) * stride + g * 16);
            int8x16_t b = vreinterpretq_s8_u8(bytes);
            int8x16_t hi = vshrq_n_s8(b, 4);
            int8x16_t lo = vshrq_n_s8(vshlq_n_s8(b, 4), 4);
            int32x4_t acc = vdupq_n_s32(0);
            acc = vdotq_s32(acc, lo, xlo);
            acc = vdotq_s32(acc, hi, xhi);
            float scale = scales[(row + r) * groups + g];
            facc[r] = vfmaq_n_f32(facc[r], vcvtq_f32_s32(acc), scale * sx);
        }
    }
    for (int r = 0; r < 4; ++r) y[r] = vaddvq_f32(facc[r]);
}
#endif

}  // namespace detail

// y[rows] = W[rows x cols] * x, W Q4 g32, x deja quantifie (xq).
// rows % 4 == 0 attendu (toutes les matrices Qwen3) ; reste scalaire sinon.
inline void matvec_q4(const uint8_t* packed, const float* scales,
                      int rows, int cols, const XQuant& xq, float* y,
                      Pool& pool, bool use_neon) {
    auto range = [&](int begin, int end) {
        int r = begin;
#if IALOCAL_NEON
        if (use_neon) {
            for (; r + 4 <= end; r += 4)
                detail::rows4_neon(packed, scales, r, cols, xq, y + r);
        } else
#endif
        {
            (void)use_neon;
            for (; r + 4 <= end; r += 4) {
#if defined(__AVX2__)
                detail::rows4_avx2(packed, scales, r, cols, xq, y + r);
#else
                detail::rows_scalar<4>(packed, scales, r, cols, xq, y + r);
#endif
            }
        }
        for (; r < end; ++r)
            detail::rows_scalar<1>(packed, scales, r, cols, xq, y + r);
    };
    // Chunks multiples de 4 pour garder le x4 aligne par thread.
    int units = rows / 4;
    pool.parallel_for(units, [&](int b, int e) { range(b * 4, e * 4); });
    if (rows % 4) range(units * 4, rows);
}

}  // namespace ialocal
