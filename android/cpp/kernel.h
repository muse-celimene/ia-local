// Kernel matvec Q4 g32 rectangulaire, activations int8 (SDOT).
// Layout pack : nibbles signes entrelaces (voir FORMAT.md), scales f32
// [row][groupe]. Deux chemins, meme arithmetique int8 :
//  - NEON dotprod x4 lignes (repris du benchmark v0.4, garde HWCAP,
//    execute uniquement si FEAT_DotProd present) ;
//  - scalaire portable (hote x86, validation) : memes quantifications,
//    memes produits int32 par groupe, accumulation float par groupe.
// Pool de threads persistant maison (pas d'OpenMP : portable Android).
// v2.0 (profiling/RAPPORT.md) : pool a spin borne avant condition
// variable, quantize_x NEON/AVX2 sans lround (arrondi au plus proche,
// ties-to-even comme vcvtn), silu vectorisee (exp polynomiale bornee),
// matvec fusionne multi-tenseurs a quantize partage (q+k+v, gate+up).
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
    // Miroirs atomiques pour le spin borne (v2.0) : les workers et
    // l'appelant tournent d'abord en attente active courte (les
    // parallel_for se succedent a quelques us d'intervalle pendant un
    // forward, le reveil condition_variable coutait plus que le job
    // pour les petites barrieres), puis retombent sur les CV. Les
    // champs sous mutex restent la source de verite pour le job.
    std::atomic<uint64_t> gen_atomic{0};
    std::atomic<int> remaining_atomic{0};
    std::atomic<bool> stop_atomic{false};
    static constexpr int kSpinIters = 6000;
    static void cpu_relax() {
#if defined(__aarch64__)
        __asm__ volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
        __asm__ volatile("pause" ::: "memory");
#else
        std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
    }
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
            stop_atomic.store(false, std::memory_order_release);
            gen_atomic.store(generation, std::memory_order_release);
            remaining_atomic.store(0, std::memory_order_release);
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
            stop_atomic.store(true, std::memory_order_release);
            gen_atomic.store(generation, std::memory_order_release);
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
            // Spin borne avant de dormir sur la CV : pendant un
            // forward le prochain job arrive en general avant la fin
            // du spin, on evite le reveil noyau. Borne stricte :
            // entre deux generations le worker finit par dormir.
            for (int i = 0; i < kSpinIters; ++i) {
                if (stop_atomic.load(std::memory_order_acquire) ||
                    gen_atomic.load(std::memory_order_acquire) != seen)
                    break;
                cpu_relax();
            }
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
                int r = --remaining;
                remaining_atomic.store(r, std::memory_order_release);
                if (r == 0) cv_done.notify_one();
            }
        }
    }
    // fn(begin, end) sur des chunks disjoints couvrant [0, n).
    // min_n : en dessous, execution inline (barriere non rentable) ;
    // l'attention passe min_n=1 (16 tetes, gros travail par element).
    void parallel_for(int n, const std::function<void(int, int)>& fn,
                      int min_n = 64) {
        pin_caller();  // l'appelant calcule le chunk 0, sur gros coeur
        if (nthreads <= 1 || n < min_n) { fn(0, n); return; }
        {
            std::lock_guard<std::mutex> lk(m);
            job = fn;
            job_n = n;
            remaining = nthreads - 1;
            remaining_atomic.store(remaining, std::memory_order_release);
            ++generation;
            gen_atomic.store(generation, std::memory_order_release);
        }
        cv_work.notify_all();
        int chunk = (n + nthreads - 1) / nthreads;
        fn(0, std::min(n, chunk));
        // Spin borne sur la fin des workers (chunks equilibres : ils
        // terminent en general juste apres l'appelant), puis CV.
        for (int i = 0; i < kSpinIters; ++i) {
            if (remaining_atomic.load(std::memory_order_acquire) == 0)
                break;
            cpu_relax();
        }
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

// Arrondi au plus proche, egalites a .5 loin de zero, comme le
// lround scalaire de la v1.2 mais sans l'appel libm : vcvtn NEON /
// cvtps AVX2 (ties-to-even) plus correction des egalites exactes
// (detectees par y - round(y) == copysign(0.5, y) : ties-to-even a
// arrondi vers zero, seul cas ou il differe de half-away-from-zero). Mesure sur
// activations reelles : 34 egalites divergentes sur 20 forwards,
// assez pour faire diverger le greedy au token ~29 ; avec correction
// la quantification est bit-identique a la v1.2 sur les trois chemins.
inline void quantize_x(const float* x, int dim, XQuant& xq) {
    if (xq.dim != dim) xq.resize(dim);
    for (int g = 0; g < dim / 32; ++g) {
        const float* src = x + g * 32;
        int8_t* dst = xq.q.data() + g * 32;
#if IALOCAL_NEON
        float32x4_t v[8];
        float32x4_t mx = vdupq_n_f32(0.0f);
        for (int j = 0; j < 8; ++j) {
            v[j] = vld1q_f32(src + j * 4);
            mx = vmaxq_f32(mx, vabsq_f32(v[j]));
        }
        float max_abs = vmaxvq_f32(mx);
        float scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f;
        xq.scales[static_cast<size_t>(g)] = scale;
        float32x4_t invv = vdupq_n_f32(1.0f / scale);
        const int32x4_t lo127 = vdupq_n_s32(-127);
        const int32x4_t hi127 = vdupq_n_s32(127);
        int8x8_t c[4];  // c[j] = elements 8j..8j+7 quantifies
        auto round_half_away = [](float32x4_t y) {
            int32x4_t r = vcvtnq_s32_f32(y);
            float32x4_t diff = vsubq_f32(y, vcvtq_f32_s32(r));
            uint32x4_t tie = vceqq_f32(
                diff, vbslq_f32(vcgeq_f32(y, vdupq_n_f32(0.0f)),
                                vdupq_n_f32(0.5f), vdupq_n_f32(-0.5f)));
            int32x4_t adj = vbslq_s32(
                tie,
                vbslq_s32(vcgeq_f32(y, vdupq_n_f32(0.0f)),
                          vdupq_n_s32(1), vdupq_n_s32(-1)),
                vdupq_n_s32(0));
            return vaddq_s32(r, adj);
        };
        for (int j = 0; j < 4; ++j) {
            int32x4_t a = vminq_s32(
                vmaxq_s32(round_half_away(vmulq_f32(v[2 * j], invv)),
                          lo127),
                hi127);
            int32x4_t b = vminq_s32(
                vmaxq_s32(round_half_away(vmulq_f32(v[2 * j + 1], invv)),
                          lo127),
                hi127);
            c[j] = vmovn_s16(vcombine_s16(vmovn_s32(a), vmovn_s32(b)));
        }
        // Permutation du layout pack : [0..7, 16..23, 8..15, 24..31].
        vst1_s8(dst, c[0]);
        vst1_s8(dst + 8, c[2]);
        vst1_s8(dst + 16, c[1]);
        vst1_s8(dst + 24, c[3]);
#elif defined(__AVX2__)
        const __m256 absmask =
            _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        __m256 v[4];
        __m256 mx = _mm256_setzero_ps();
        for (int j = 0; j < 4; ++j) {
            v[j] = _mm256_loadu_ps(src + j * 8);
            mx = _mm256_max_ps(mx, _mm256_and_ps(v[j], absmask));
        }
        __m128 m = _mm_max_ps(_mm256_castps256_ps128(mx),
                              _mm256_extractf128_ps(mx, 1));
        m = _mm_max_ps(m, _mm_shuffle_ps(m, m, _MM_SHUFFLE(1, 0, 3, 2)));
        m = _mm_max_ps(m, _mm_shuffle_ps(m, m, _MM_SHUFFLE(2, 3, 0, 1)));
        float max_abs = _mm_cvtss_f32(m);
        float scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f;
        xq.scales[static_cast<size_t>(g)] = scale;
        __m256 invv = _mm256_set1_ps(1.0f / scale);
        __m256i a[4];
        for (int j = 0; j < 4; ++j) {
            __m256 y = _mm256_mul_ps(v[j], invv);
            __m256i r = _mm256_cvtps_epi32(y);
            // Correction des egalites exactes (voir commentaire NEON).
            __m256 diff = _mm256_sub_ps(y, _mm256_cvtepi32_ps(r));
            __m256 half = _mm256_blendv_ps(_mm256_set1_ps(0.5f),
                                           _mm256_set1_ps(-0.5f), y);
            __m256i tie = _mm256_castps_si256(
                _mm256_cmp_ps(diff, half, _CMP_EQ_OQ));
            __m256i sign = _mm256_srai_epi32(
                _mm256_castps_si256(y), 31);  // 0 si y >= 0, -1 sinon
            __m256i adj = _mm256_and_si256(
                tie,
                _mm256_sub_epi32(
                    _mm256_set1_epi32(1),
                    _mm256_and_si256(sign, _mm256_set1_epi32(2))));
            __m256i t = _mm256_add_epi32(r, adj);
            a[j] = _mm256_min_epi32(
                _mm256_max_epi32(t, _mm256_set1_epi32(-127)),
                _mm256_set1_epi32(127));
        }
        // Pack epi32 -> epi8 puis permutation [0..7,16..23,8..15,24..31]
        // (voir test micro quantize : compare au scalaire element par
        // element).
        __m256i b0 = _mm256_packs_epi32(a[0], a[1]);
        __m256i b1 = _mm256_packs_epi32(a[2], a[3]);
        __m256i pk = _mm256_packs_epi16(b0, b1);
        const __m128i shuf = _mm_setr_epi8(
            0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15);
        __m128i l0 = _mm_shuffle_epi8(_mm256_castsi256_si128(pk), shuf);
        __m128i l1 = _mm_shuffle_epi8(_mm256_extracti128_si256(pk, 1),
                                      shuf);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst),
                         _mm_unpacklo_epi32(l0, l1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 16),
                         _mm_unpackhi_epi32(l0, l1));
#else
        float max_abs = 0.0f;
        for (int j = 0; j < 32; ++j)
            max_abs = std::max(max_abs, std::fabs(src[j]));
        float scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f;
        xq.scales[static_cast<size_t>(g)] = scale;
        int8_t tmp[32];
        float inv = 1.0f / scale;
        for (int j = 0; j < 32; ++j) {
            int t = static_cast<int>(std::lround(src[j] * inv));
            tmp[j] = static_cast<int8_t>(std::max(-127, std::min(127, t)));
        }
        std::memcpy(dst, tmp, 8);
        std::memcpy(dst + 8, tmp + 16, 8);
        std::memcpy(dst + 16, tmp + 8, 8);
        std::memcpy(dst + 24, tmp + 24, 8);
#endif
    }
}

// --- SiLU vectorisee : gate[i] = silu(gate[i]) * up[i]. ---
// exp(-t), t = |x| borne a 30 (au-dela exp(-30) ~ 1e-13, silu est
// indiscernable de max(x,0) en float), par reduction d'argument
// k = round(-t*log2(e)), r = -t - k*ln2 (|r| <= 0.347), polynome de
// Taylor degre 7 (erreur de troncature ~5e-9 relatif), remise a
// l'echelle 2^k par construction des bits float. Meme polynome sur
// les trois chemins ; erreur mesuree vs expf dans le test micro.
namespace detail {
inline float exp_neg_poly(float t) {  // t dans [0, 30]
    float kf = std::nearbyint(-t * 1.4426950408889634f);
    float r = std::fma(-kf, 0.6931471805599453f, -t);
    float p = 1.0f / 5040.0f;
    p = std::fma(p, r, 1.0f / 720.0f);
    p = std::fma(p, r, 1.0f / 120.0f);
    p = std::fma(p, r, 1.0f / 24.0f);
    p = std::fma(p, r, 1.0f / 6.0f);
    p = std::fma(p, r, 0.5f);
    p = std::fma(p, r, 1.0f);
    p = std::fma(p, r, 1.0f);
    uint32_t bits = static_cast<uint32_t>(
        (static_cast<int>(kf) + 127) << 23);
    float scale;
    std::memcpy(&scale, &bits, 4);
    return p * scale;
}
inline float silu_poly(float x) {
    float e = exp_neg_poly(std::min(std::fabs(x), 30.0f));
    float inv = 1.0f / (1.0f + e);
    float sig = x >= 0.0f ? inv : e * inv;
    return x * sig;
}
#if IALOCAL_NEON
inline float32x4_t exp_neg_poly_neon(float32x4_t t) {  // t dans [0,30]
    int32x4_t ki = vcvtnq_s32_f32(vmulq_n_f32(t, -1.4426950408889634f));
    float32x4_t kf = vcvtq_f32_s32(ki);
    float32x4_t r = vfmaq_f32(vnegq_f32(t), kf,
                              vdupq_n_f32(-0.6931471805599453f));
    float32x4_t p = vdupq_n_f32(1.0f / 5040.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 720.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 120.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    int32x4_t bits =
        vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(bits));
}
#endif
#if defined(__AVX2__) && defined(__FMA__)
inline __m256 exp_neg_poly_avx2(__m256 t) {  // t dans [0,30]
    __m256i ki = _mm256_cvtps_epi32(
        _mm256_mul_ps(t, _mm256_set1_ps(-1.4426950408889634f)));
    __m256 kf = _mm256_cvtepi32_ps(ki);
    __m256 r = _mm256_fmadd_ps(kf, _mm256_set1_ps(-0.6931471805599453f),
                               _mm256_sub_ps(_mm256_setzero_ps(), t));
    __m256 p = _mm256_set1_ps(1.0f / 5040.0f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 720.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    __m256i bits = _mm256_slli_epi32(
        _mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(bits));
}
#endif
}  // namespace detail

inline void silu_mul(float* gate, const float* up, int n) {
    int i = 0;
#if IALOCAL_NEON
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t tmax = vdupq_n_f32(30.0f);
    const float32x4_t zero = vdupq_n_f32(0.0f);
    for (; i + 4 <= n; i += 4) {
        float32x4_t x = vld1q_f32(gate + i);
        float32x4_t e = detail::exp_neg_poly_neon(
            vminq_f32(vabsq_f32(x), tmax));
        float32x4_t inv = vdivq_f32(one, vaddq_f32(one, e));
        float32x4_t sig = vmulq_f32(
            vbslq_f32(vcgeq_f32(x, zero), one, e), inv);
        vst1q_f32(gate + i,
                  vmulq_f32(vmulq_f32(x, sig), vld1q_f32(up + i)));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 tmax = _mm256_set1_ps(30.0f);
    const __m256 absmask =
        _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    for (; i + 8 <= n; i += 8) {
        __m256 x = _mm256_loadu_ps(gate + i);
        __m256 e = detail::exp_neg_poly_avx2(
            _mm256_min_ps(_mm256_and_ps(x, absmask), tmax));
        __m256 inv = _mm256_div_ps(one, _mm256_add_ps(one, e));
        __m256 sig = _mm256_mul_ps(
            _mm256_blendv_ps(e, one,
                             _mm256_cmp_ps(x, _mm256_setzero_ps(),
                                           _CMP_GE_OQ)),
            inv);
        _mm256_storeu_ps(gate + i,
                         _mm256_mul_ps(_mm256_mul_ps(x, sig),
                                       _mm256_loadu_ps(up + i)));
    }
#endif
    for (; i < n; ++i) gate[i] = detail::silu_poly(gate[i]) * up[i];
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

namespace detail {
// Lignes [begin, end) d'un matvec, sans barriere (le parallel_for est
// chez l'appelant, ce qui permet la fusion multi-tenseurs).
// noinline : un seul exemplaire du kernel lignes (appele une fois par
// chunk, cout d'appel negligeable) ; sans cela le compilateur
// duplique la boucle chaude dans chaque lambda appelante et le
// forward hote perd ~15 % (mesure v2.0, alignement/icache).
__attribute__((noinline)) inline void matvec_rows(
    const uint8_t* packed, const float* scales, int cols,
    const XQuant& xq, float* y, int begin, int end, bool use_neon) {
    int r = begin;
#if IALOCAL_NEON
    if (use_neon) {
        for (; r + 4 <= end; r += 4)
            rows4_neon(packed, scales, r, cols, xq, y + r);
    } else
#endif
    {
        (void)use_neon;
        for (; r + 4 <= end; r += 4) {
#if defined(__AVX2__)
            rows4_avx2(packed, scales, r, cols, xq, y + r);
#else
            rows_scalar<4>(packed, scales, r, cols, xq, y + r);
#endif
        }
    }
    for (; r < end; ++r)
        rows_scalar<1>(packed, scales, r, cols, xq, y + r);
}
}  // namespace detail

// y[rows] = W[rows x cols] * x, W Q4 g32, x deja quantifie (xq).
// rows % 4 == 0 attendu (toutes les matrices Qwen3) ; reste scalaire sinon.
inline void matvec_q4(const uint8_t* packed, const float* scales,
                      int rows, int cols, const XQuant& xq, float* y,
                      Pool& pool, bool use_neon) {
    // Chunks multiples de 4 pour garder le x4 aligne par thread.
    int units = rows / 4;
    pool.parallel_for(units, [&](int b, int e) {
        detail::matvec_rows(packed, scales, cols, xq, y, b * 4, e * 4,
                            use_neon);
    });
    if (rows % 4)
        detail::matvec_rows(packed, scales, cols, xq, y, units * 4, rows,
                            use_neon);
}

// Matvec fusionne (v2.0) : plusieurs tenseurs de meme cols partageant
// la meme activation quantifiee (q+k+v sur xn, gate+up sur xn) en un
// seul parallel_for sur l'ensemble des lignes. Memes tenseurs, meme
// xq, meme arithmetique par ligne que les matvec separes : resultats
// bit-identiques, seules la quantize (x1 au lieu de xN) et les
// barrieres (1 au lieu de N) sont economisees. Le decoupage en chunks
// contigus equilibre par nombre de lignes (cout par ligne egal a cols
// egal). Repli : si un rows % 4 != 0 (jamais sur Qwen3, formes
// validees au load), matvec separes.
struct MatvecJob {
    const uint8_t* packed;
    const float* scales;
    int rows;
    float* y;
};
inline void matvec_q4_fused(const MatvecJob* jobs, int njobs, int cols,
                            const XQuant& xq, Pool& pool, bool use_neon) {
    int total_units = 0;
    for (int j = 0; j < njobs; ++j) {
        if (jobs[j].rows % 4 != 0) {
            for (int k = 0; k < njobs; ++k)
                matvec_q4(jobs[k].packed, jobs[k].scales, jobs[k].rows,
                          cols, xq, jobs[k].y, pool, use_neon);
            return;
        }
        total_units += jobs[j].rows / 4;
    }
    pool.parallel_for(total_units, [&](int begin, int end) {
        int unit = begin;
        int job_start = 0;  // premiere unite du job courant
        for (int j = 0; j < njobs && unit < end; ++j) {
            int job_units = jobs[j].rows / 4;
            if (unit < job_start + job_units) {
                int local = unit - job_start;
                int take = std::min(end - unit, job_units - local);
                detail::matvec_rows(jobs[j].packed, jobs[j].scales, cols,
                                    xq, jobs[j].y, local * 4,
                                    (local + take) * 4, use_neon);
                unit += take;
            }
            job_start += job_units;
        }
    });
}

}  // namespace ialocal
