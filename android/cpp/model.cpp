#include "model.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace ialocal {
namespace {

uint16_t float_to_half(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    uint32_t sign = (bits >> 16) & 0x8000u;
    int exp = static_cast<int>((bits >> 23) & 0xFFu) - 112;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t half_mant = mant >> shift;
        if ((mant >> (shift - 1)) & 1u) ++half_mant;  // arrondi au plus proche
        return static_cast<uint16_t>(sign | half_mant);
    }
    uint32_t half = sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    if (mant & 0x1000u) ++half;
    return static_cast<uint16_t>(half);
}

float half_to_float(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {  // denormal -> normaliser
            int e = -14;
            while ((mant & 0x400u) == 0) { mant <<= 1; --e; }
            mant &= 0x3FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// Attention d'une tete (v2.0) : scores float (avant : dot double,
// exp double, conversions fp16 brancheuses, mono-thread), softmax
// expf, somme float, poids normalises dans scores[0..pos], sortie
// ecrite en entier dans out[0..hd). kbase/vbase pointent la tete KV
// concernee a la position 0 ; pas entre positions = kv_dim.
// Ecarts vs v1.2 : ordre d'accumulation float (accumulateurs
// vectoriels) et somme softmax float au lieu de double ; ecart
// relatif attendu ~1e-6 sur la sortie, greedy vise inchange (verifie
// sur hote, voir rapport v2.0).
// Chemins : NEON (vcvt_f32_f16 + FMA, armv8-a de base, pas de
// dotprod requis), AVX2+F16C+FMA sur hote x86, scalaire float sinon.
// Les chemins vectoriels exigent hd % 8 == 0 (128 sur Qwen3, valide
// au load pour hd <= 128 ; repli scalaire sinon).
void attention_head(const float* qh, const uint16_t* kbase,
                    const uint16_t* vbase, int pos, int hd, int kv_dim,
                    float attn_scale, float* out, float* scores) {
    float max_s = -1e30f;
#if IALOCAL_NEON
    if (hd % 8 == 0) {
        for (int t = 0; t <= pos; ++t) {
            const __fp16* kt =
                reinterpret_cast<const __fp16*>(kbase +
                                                static_cast<size_t>(t) *
                                                    kv_dim);
            float32x4_t acc0 = vdupq_n_f32(0.0f);
            float32x4_t acc1 = vdupq_n_f32(0.0f);
            for (int i = 0; i < hd; i += 8) {
                float16x8_t h8 = vld1q_f16(kt + i);
                acc0 = vfmaq_f32(acc0, vld1q_f32(qh + i),
                                 vcvt_f32_f16(vget_low_f16(h8)));
                acc1 = vfmaq_f32(acc1, vld1q_f32(qh + i + 4),
                                 vcvt_f32_f16(vget_high_f16(h8)));
            }
            float dot = vaddvq_f32(vaddq_f32(acc0, acc1));
            scores[t] = dot * attn_scale;
            max_s = std::max(max_s, scores[t]);
        }
    } else
#elif defined(__AVX2__) && defined(__F16C__) && defined(__FMA__)
    if (hd % 8 == 0) {
        for (int t = 0; t <= pos; ++t) {
            const uint16_t* kt = kbase + static_cast<size_t>(t) * kv_dim;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            int i = 0;
            for (; i + 16 <= hd; i += 16) {
                acc0 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(qh + i),
                    _mm256_cvtph_ps(_mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(kt + i))),
                    acc0);
                acc1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(qh + i + 8),
                    _mm256_cvtph_ps(_mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(kt + i + 8))),
                    acc1);
            }
            for (; i < hd; i += 8)
                acc0 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(qh + i),
                    _mm256_cvtph_ps(_mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(kt + i))),
                    acc0);
            __m256 acc = _mm256_add_ps(acc0, acc1);
            __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc),
                                  _mm256_extractf128_ps(acc, 1));
            s = _mm_add_ps(s, _mm_shuffle_ps(s, s, _MM_SHUFFLE(1, 0, 3, 2)));
            s = _mm_add_ps(s, _mm_shuffle_ps(s, s, _MM_SHUFFLE(2, 3, 0, 1)));
            scores[t] = _mm_cvtss_f32(s) * attn_scale;
            max_s = std::max(max_s, scores[t]);
        }
    } else
#endif
    {
        for (int t = 0; t <= pos; ++t) {
            const uint16_t* kt = kbase + static_cast<size_t>(t) * kv_dim;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            int i = 0;
            for (; i + 4 <= hd; i += 4) {
                acc0 += qh[i] * half_to_float(kt[i]);
                acc1 += qh[i + 1] * half_to_float(kt[i + 1]);
                acc2 += qh[i + 2] * half_to_float(kt[i + 2]);
                acc3 += qh[i + 3] * half_to_float(kt[i + 3]);
            }
            float dot = (acc0 + acc1) + (acc2 + acc3);
            for (; i < hd; ++i) dot += qh[i] * half_to_float(kt[i]);
            scores[t] = dot * attn_scale;
            max_s = std::max(max_s, scores[t]);
        }
    }
    float sum = 0.0f;
    for (int t = 0; t <= pos; ++t) {
        scores[t] = std::exp(scores[t] - max_s);  // expf, pas double
        sum += scores[t];
    }
    float inv_sum = 1.0f / sum;
    for (int t = 0; t <= pos; ++t) scores[t] *= inv_sum;

    // Somme ponderee des V, par blocs de 32 dims pour garder les
    // accumulateurs en registres (scores contient deja les poids).
#if IALOCAL_NEON
    if (hd % 32 == 0) {
        for (int base = 0; base < hd; base += 32) {
            float32x4_t acc[8];
            for (int j = 0; j < 8; ++j) acc[j] = vdupq_n_f32(0.0f);
            for (int t = 0; t <= pos; ++t) {
                float w = scores[t];
                const __fp16* vt = reinterpret_cast<const __fp16*>(
                    vbase + static_cast<size_t>(t) * kv_dim + base);
                for (int j = 0; j < 4; ++j) {
                    float16x8_t h8 = vld1q_f16(vt + j * 8);
                    acc[2 * j] = vfmaq_n_f32(
                        acc[2 * j], vcvt_f32_f16(vget_low_f16(h8)), w);
                    acc[2 * j + 1] = vfmaq_n_f32(
                        acc[2 * j + 1], vcvt_f32_f16(vget_high_f16(h8)),
                        w);
                }
            }
            for (int j = 0; j < 8; ++j) vst1q_f32(out + base + j * 4, acc[j]);
        }
        return;
    }
#elif defined(__AVX2__) && defined(__F16C__) && defined(__FMA__)
    if (hd % 32 == 0) {
        for (int base = 0; base < hd; base += 32) {
            __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(),
                             _mm256_setzero_ps(), _mm256_setzero_ps()};
            for (int t = 0; t <= pos; ++t) {
                __m256 w = _mm256_set1_ps(scores[t]);
                const uint16_t* vt =
                    vbase + static_cast<size_t>(t) * kv_dim + base;
                for (int j = 0; j < 4; ++j)
                    acc[j] = _mm256_fmadd_ps(
                        w,
                        _mm256_cvtph_ps(_mm_loadu_si128(
                            reinterpret_cast<const __m128i*>(vt + j * 8))),
                        acc[j]);
            }
            for (int j = 0; j < 4; ++j)
                _mm256_storeu_ps(out + base + j * 8, acc[j]);
        }
        return;
    }
#endif
    for (int i = 0; i < hd; ++i) out[i] = 0.0f;
    for (int t = 0; t <= pos; ++t) {
        float w = scores[t];
        const uint16_t* vt = vbase + static_cast<size_t>(t) * kv_dim;
        for (int i = 0; i < hd; ++i) out[i] += w * half_to_float(vt[i]);
    }
}

}  // namespace

void Model::load(const std::string& pack_path, int threads, int max_context) {
    // Invalider les pointeurs caches avant de fermer l'ancien pack.
    layers.clear();
    emb_t = nullptr;
    final_norm_t = nullptr;
    pack.open(pack_path);
    pool.init(threads);
    use_neon = cpu_has_dotprod();
    max_ctx = std::min(max_context, pack.max_pos);
    const int d = pack.d_model, kv_dim = pack.n_kv_heads * pack.head_dim;
    // Cache des pointeurs par couche : snprintf + hash une seule fois
    // ici, plus aucun lookup dans forward().
    emb_t = &pack.get("embed_tokens");
    final_norm_t = &pack.get("final_norm");
    layers.resize(static_cast<size_t>(pack.n_layers));
    char name[64];
    for (int layer = 0; layer < pack.n_layers; ++layer) {
        auto L = [&](const char* suffix) -> const Tensor* {
            std::snprintf(name, sizeof(name), "layers.%d.%s", layer, suffix);
            return &pack.get(name);
        };
        LayerTensors& lt = layers[static_cast<size_t>(layer)];
        lt.attn_norm = L("attn_norm");
        lt.q_proj = L("q_proj");
        lt.k_proj = L("k_proj");
        lt.v_proj = L("v_proj");
        lt.q_norm = L("q_norm");
        lt.k_norm = L("k_norm");
        lt.o_proj = L("o_proj");
        lt.ffn_norm = L("ffn_norm");
        lt.gate_proj = L("gate_proj");
        lt.up_proj = L("up_proj");
        lt.down_proj = L("down_proj");
    }
    kv.assign(static_cast<size_t>(pack.n_layers) * 2 * max_ctx * kv_dim, 0);
    x.assign(d, 0); xn.assign(d, 0);
    q.assign(pack.n_heads * pack.head_dim, 0);
    k.assign(kv_dim, 0); v.assign(kv_dim, 0);
    attn.assign(pack.n_heads * pack.head_dim, 0);
    o.assign(d, 0);
    gate.assign(pack.d_ff, 0); up.assign(pack.d_ff, 0);
    logits.assign(pack.vocab, 0);
    attn_scores.assign(static_cast<size_t>(pack.n_heads) * max_ctx, 0);
    qk_tmp.assign(pack.head_dim, 0);
    debug_hidden_layer0.assign(d, 0);
    kv_pos = 0;
}

void Model::matvec(const Tensor& t, const float* in, float* out) {
    quantize_x(in, t.cols, xq);
    matvec_q4(t.packed, t.scales, t.rows, t.cols, xq, out, pool, use_neon);
}

void Model::matvec_multi(const Tensor* const* ts, float* const* outs, int n,
                         const float* in) {
    // Tous les tenseurs partagent cols (q/k/v et gate/up : d_model,
    // formes validees au load) donc une seule quantize.
    quantize_x(in, ts[0]->cols, xq);
    if (n > 8) {  // jamais en pratique (q+k+v, gate+up)
        for (int i = 0; i < n; ++i)
            matvec_q4(ts[i]->packed, ts[i]->scales, ts[i]->rows,
                      ts[i]->cols, xq, outs[i], pool, use_neon);
        return;
    }
    MatvecJob jobs[8];
    for (int i = 0; i < n; ++i)
        jobs[i] = {ts[i]->packed, ts[i]->scales, ts[i]->rows, outs[i]};
    matvec_q4_fused(jobs, n, ts[0]->cols, xq, pool, use_neon);
}

void Model::rmsnorm(const float* in, const float* w, float* out, int n) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += static_cast<double>(in[i]) * in[i];
    float scale = static_cast<float>(1.0 / std::sqrt(ss / n + pack.rms_eps));
    for (int i = 0; i < n; ++i) out[i] = in[i] * scale * w[i];
}

const std::vector<float>& Model::forward(int token) {
    const int d = pack.d_model, hd = pack.head_dim;
    const int nq = pack.n_heads, nkv = pack.n_kv_heads;
    const int kv_dim = nkv * hd, group = nq / nkv;
    if (kv_pos >= max_ctx) throw std::runtime_error("contexte plein");
    if (token < 0 || token >= pack.vocab)
        throw std::runtime_error("token hors vocabulaire");
    const int pos = kv_pos;

    // Embedding tied Q4 : dequantifier la ligne du token.
    dequant_row(emb_t->packed + static_cast<size_t>(token) * (d / 2),
                emb_t->scales + static_cast<size_t>(token) * (d / 32), d,
                x.data());

    // RoPE : cos/sin par paire (i, i+hd/2), theta 1e6.
    float rope_cos[64], rope_sin[64];
    for (int i = 0; i < hd / 2; ++i) {
        double freq = std::pow(static_cast<double>(pack.rope_theta),
                               -2.0 * i / hd);
        double ang = pos * freq;
        rope_cos[i] = static_cast<float>(std::cos(ang));
        rope_sin[i] = static_cast<float>(std::sin(ang));
    }
    auto apply_rope = [&](float* vec, int heads) {
        for (int h = 0; h < heads; ++h) {
            float* p = vec + h * hd;
            for (int i = 0; i < hd / 2; ++i) {
                float a = p[i], b = p[i + hd / 2];
                p[i] = a * rope_cos[i] - b * rope_sin[i];
                p[i + hd / 2] = b * rope_cos[i] + a * rope_sin[i];
            }
        }
    };

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
    for (int layer = 0; layer < pack.n_layers; ++layer) {
        const LayerTensors& lt = layers[static_cast<size_t>(layer)];
        // Attention : q+k+v fusionnes, quantize partagee.
        rmsnorm(x.data(), lt.attn_norm->f32, xn.data(), d);
        {
            const Tensor* ts[3] = {lt.q_proj, lt.k_proj, lt.v_proj};
            float* outs[3] = {q.data(), k.data(), v.data()};
            matvec_multi(ts, outs, 3, xn.data());
        }
        // QK-norm : RMSNorm par tete sur head_dim, avant RoPE.
        for (int h = 0; h < nq; ++h) {
            rmsnorm(q.data() + h * hd, lt.q_norm->f32, qk_tmp.data(), hd);
            std::memcpy(q.data() + h * hd, qk_tmp.data(),
                        hd * sizeof(float));
        }
        for (int h = 0; h < nkv; ++h) {
            rmsnorm(k.data() + h * hd, lt.k_norm->f32, qk_tmp.data(), hd);
            std::memcpy(k.data() + h * hd, qk_tmp.data(),
                        hd * sizeof(float));
        }
        apply_rope(q.data(), nq);
        apply_rope(k.data(), nkv);
        // KV cache fp16.
        uint16_t* kcache = kv.data() +
            (static_cast<size_t>(layer) * 2 * max_ctx + pos) * kv_dim;
        uint16_t* vcache = kcache + static_cast<size_t>(max_ctx) * kv_dim;
        for (int i = 0; i < kv_dim; ++i) {
            kcache[i] = float_to_half(k[i]);
            vcache[i] = float_to_half(v[i]);
        }
        // Attention causale GQA : 16 tetes reparties sur le pool
        // (8 par thread a 2 threads), scores prives par tete. En
        // dessous de 16 positions le travail par tete est trop
        // faible pour une barriere : execution inline.
        auto heads = [&](int begin, int end) {
            for (int h = begin; h < end; ++h) {
                int kvh = h / group;
                const uint16_t* kbase =
                    kv.data() +
                    static_cast<size_t>(layer) * 2 * max_ctx * kv_dim +
                    kvh * hd;
                attention_head(q.data() + h * hd, kbase,
                               kbase + static_cast<size_t>(max_ctx) * kv_dim,
                               pos, hd, kv_dim, attn_scale,
                               attn.data() + h * hd,
                               attn_scores.data() +
                                   static_cast<size_t>(h) * max_ctx);
            }
        };
        if (pos + 1 >= 16)
            pool.parallel_for(nq, heads, 1);
        else
            heads(0, nq);
        matvec(*lt.o_proj, attn.data(), o.data());
        for (int i = 0; i < d; ++i) x[i] += o[i];

        // FFN SwiGLU : gate+up fusionnes, quantize partagee.
        rmsnorm(x.data(), lt.ffn_norm->f32, xn.data(), d);
        {
            const Tensor* ts[2] = {lt.gate_proj, lt.up_proj};
            float* outs[2] = {gate.data(), up.data()};
            matvec_multi(ts, outs, 2, xn.data());
        }
        silu_mul(gate.data(), up.data(), pack.d_ff);
        matvec(*lt.down_proj, gate.data(), o.data());
        for (int i = 0; i < d; ++i) x[i] += o[i];

        if (layer == 0) debug_hidden_layer0 = x;
    }

    rmsnorm(x.data(), final_norm_t->f32, xn.data(), d);
    matvec(*emb_t, xn.data(), logits.data());  // lm_head tied
    ++kv_pos;
    return logits;
}

bool Sampler::loop_detected() const {
    const int h = static_cast<int>(history.size());
    // Periode p : les 3 (ou 4) derniers blocs de p tokens sont-ils
    // identiques ? Span minimal pour ne pas punir une liste
    // legitime a structure repetee mais contenu different.
    for (int period = 1; period <= 24; ++period) {
        for (int reps = 4; reps >= 3; --reps) {
            int span = period * reps;
            if (span < (reps == 4 ? 16 : 24) || h < span) continue;
            bool same = true;
            for (int i = 0; i < span - period && same; ++i)
                same = history[h - span + i] ==
                       history[h - span + i + period];
            if (same) return true;
        }
    }
    return false;
}

int Sampler::sample(const std::vector<float>& logits, int limit) {
    int n = static_cast<int>(logits.size());
    if (limit > 0) n = std::min(n, limit);
    if (n <= 0) throw std::runtime_error("sampling sans logit");

    // --- Anti-repetition v2.1 : preparation ---
    // Comptages d'occurrences sur la fenetre recente, dans un
    // tableau par id remis a zero via la liste des ids touches
    // (aucune allocation, aucun hash sur 151669 logits).
    const bool penalize = !history.empty() &&
        (repetition_penalty != 1.0f || presence_penalty != 0.0f ||
         frequency_penalty != 0.0f);
    buf_touched.clear();
    if (penalize) {
        if (static_cast<int>(buf_counts.size()) < n)
            buf_counts.resize(static_cast<size_t>(n), 0);
        int from = penalty_window > 0
            ? std::max(0, static_cast<int>(history.size()) -
                              penalty_window)
            : 0;
        for (size_t i = static_cast<size_t>(from);
             i < history.size(); ++i) {
            int id = history[i];
            if (id < 0 || id >= n) continue;
            if (buf_counts[static_cast<size_t>(id)] == 0)
                buf_touched.push_back(id);
            ++buf_counts[static_cast<size_t>(id)];
        }
    }
    // Completions interdites par le no-repeat-ngram : tout token
    // qui, ajoute au suffixe courant, recreerait un n-gramme deja
    // produit dans le tour. Recherche lineaire sur l'historique
    // (<= quelques centaines de tokens), liste en general vide
    // ou tres courte.
    buf_banned.clear();
    if (no_repeat_ngram >= 2 &&
        static_cast<int>(history.size()) >= no_repeat_ngram) {
        const int pre = no_repeat_ngram - 1;
        const int h = static_cast<int>(history.size());
        for (int i = 0; i + pre < h; ++i) {
            bool match = true;
            for (int j = 0; j < pre; ++j)
                if (history[i + j] != history[h - pre + j]) {
                    match = false;
                    break;
                }
            if (!match) continue;
            int cand = history[i + pre];
            if (cand == eos_token || cand == bos_token ||
                cand >= special_start)
                continue;  // jamais bloquer la fin de tour
            if (std::find(buf_banned.begin(), buf_banned.end(),
                          cand) == buf_banned.end())
                buf_banned.push_back(cand);
        }
    }
    auto exempt = [&](int id) {
        return id == eos_token || id == bos_token ||
               id >= special_start;
    };
    auto banned = [&](int id) {
        return !buf_banned.empty() && !exempt(id) &&
               std::find(buf_banned.begin(), buf_banned.end(), id) !=
                   buf_banned.end();
    };
    // Logit ajuste : -inf si bloque, penalites sinon. Sans
    // historique ni penalite, identique au logit brut (greedy et
    // sampling v2.0 inchanges dans ce cas).
    auto adjusted = [&](int id) -> float {
        float li = logits[static_cast<size_t>(id)];
        if (banned(id)) return -1e30f;
        if (!penalize || exempt(id)) return li;
        int c = buf_counts[static_cast<size_t>(id)];
        if (c == 0) return li;
        if (repetition_penalty != 1.0f)
            li = li > 0.0f ? li / repetition_penalty
                           : li * repetition_penalty;
        float sub = presence_penalty +
                    frequency_penalty * static_cast<float>(c - 1);
        if (sub > penalty_cap) sub = penalty_cap;
        return li - sub;
    };
    auto clear_counts = [&]() {
        for (int id : buf_touched)
            buf_counts[static_cast<size_t>(id)] = 0;
        buf_touched.clear();
    };

    if (temperature <= 0.0f) {
        // Greedy sur logits ajustes (penalites/blocages compris :
        // c'est aussi lui qui boucle le plus volontiers).
        int best = 0;
        float best_v = adjusted(0);
        for (int i = 1; i < n; ++i) {
            float v = adjusted(i);
            if (v > best_v) { best_v = v; best = i; }
        }
        clear_counts();
        return best;
    }
    // Top-k en un passage (v2.0) sur logits ajustes (v2.1) :
    // insertion dans un petit tableau trie decroissant, buffers
    // membres prealloues, aucune allocation par token. Egalites :
    // l'indice le plus petit est conserve.
    // Repli partial_sort prealloue si top_k desactive ou tres grand.
    int keep = 0;
    if (top_k > 0 && top_k <= 256) {
        int target = std::min(top_k, n);
        if (static_cast<int>(buf_idx.size()) < target) {
            buf_idx.resize(static_cast<size_t>(target));
            buf_adj.resize(static_cast<size_t>(target));
        }
        for (int i = 0; i < n; ++i) {
            float li = adjusted(i);
            if (keep < target) {
                int p = keep++;
                while (p > 0 && buf_adj[p - 1] < li) {
                    buf_idx[p] = buf_idx[p - 1];
                    buf_adj[p] = buf_adj[p - 1];
                    --p;
                }
                buf_idx[p] = i;
                buf_adj[p] = li;
            } else if (li > buf_adj[keep - 1]) {
                int p = keep - 1;
                while (p > 0 && buf_adj[p - 1] < li) {
                    buf_idx[p] = buf_idx[p - 1];
                    buf_adj[p] = buf_adj[p - 1];
                    --p;
                }
                buf_idx[p] = i;
                buf_adj[p] = li;
            }
        }
    } else {
        if (static_cast<int>(buf_idx.size()) < n) {
            buf_idx.resize(static_cast<size_t>(n));
            buf_adj.resize(static_cast<size_t>(n));
        }
        for (int i = 0; i < n; ++i) {
            buf_idx[static_cast<size_t>(i)] = i;
            buf_adj[static_cast<size_t>(i)] = adjusted(i);
        }
        keep = top_k > 0 ? std::min(top_k, n) : n;
        std::partial_sort(buf_idx.begin(), buf_idx.begin() + keep,
                          buf_idx.begin() + n, [&](int a, int b) {
                              return buf_adj[static_cast<size_t>(a)] >
                                     buf_adj[static_cast<size_t>(b)];
                          });
        // Remettre les logits ajustes dans l'ordre des candidats.
        // (buf_adj etait indexe par id ; on le recompacte via un
        // second passage sur les keep premiers, en place depuis la
        // fin pour ne pas ecraser une valeur encore utile : les
        // ids retenus sont < n et les positions < keep, un id
        // retenu peut etre < keep, d'ou le tampon probs reutilise
        // comme zone temporaire float.)
        if (static_cast<int>(buf_probs.size()) < keep)
            buf_probs.resize(static_cast<size_t>(keep));
        for (int i = 0; i < keep; ++i)
            buf_probs[static_cast<size_t>(i)] =
                buf_adj[static_cast<size_t>(buf_idx[i])];
        for (int i = 0; i < keep; ++i)
            buf_adj[static_cast<size_t>(i)] =
                static_cast<float>(buf_probs[static_cast<size_t>(i)]);
    }
    clear_counts();
    float max_l = buf_adj[0];
    if (static_cast<int>(buf_probs.size()) < keep)
        buf_probs.resize(static_cast<size_t>(keep));
    double sum = 0.0;
    for (int i = 0; i < keep; ++i) {
        buf_probs[static_cast<size_t>(i)] =
            std::exp((buf_adj[static_cast<size_t>(i)] - max_l) /
                     temperature);
        sum += buf_probs[static_cast<size_t>(i)];
    }
    // top_p : couper la queue au-dela de la masse cumulee.
    double cum = 0.0;
    int cutoff = keep;
    for (int i = 0; i < keep; ++i) {
        cum += buf_probs[static_cast<size_t>(i)] / sum;
        if (cum >= top_p) { cutoff = i + 1; break; }
    }
    double mass = 0.0;
    for (int i = 0; i < cutoff; ++i) mass += buf_probs[static_cast<size_t>(i)];
    std::uniform_real_distribution<double> uni(0.0, mass);
    double r = uni(rng);
    for (int i = 0; i < cutoff; ++i) {
        r -= buf_probs[static_cast<size_t>(i)];
        if (r <= 0.0) return buf_idx[static_cast<size_t>(i)];
    }
    return buf_idx[static_cast<size_t>(cutoff - 1)];
}

}  // namespace ialocal
