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

float silu(float x) { return x / (1.0f + std::exp(-x)); }

}  // namespace

void Model::load(const std::string& pack_path, int threads, int max_context) {
    pack.open(pack_path);
    pool.init(threads);
    use_neon = cpu_has_dotprod();
    max_ctx = std::min(max_context, pack.max_pos);
    const int d = pack.d_model, kv_dim = pack.n_kv_heads * pack.head_dim;
    kv.assign(static_cast<size_t>(pack.n_layers) * 2 * max_ctx * kv_dim, 0);
    x.assign(d, 0); xn.assign(d, 0);
    q.assign(pack.n_heads * pack.head_dim, 0);
    k.assign(kv_dim, 0); v.assign(kv_dim, 0);
    attn.assign(pack.n_heads * pack.head_dim, 0);
    o.assign(d, 0);
    gate.assign(pack.d_ff, 0); up.assign(pack.d_ff, 0);
    logits.assign(pack.vocab, 0);
    scores.assign(max_ctx, 0);
    debug_hidden_layer0.assign(d, 0);
}

void Model::matvec(const Tensor& t, const float* in, float* out) {
    quantize_x(in, t.cols, xq);
    matvec_q4(t.packed, t.scales, t.rows, t.cols, xq, out, pool, use_neon);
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
    const Tensor& emb = pack.get("embed_tokens");
    dequant_row(emb.packed + static_cast<size_t>(token) * (d / 2),
                emb.scales + static_cast<size_t>(token) * (d / 32), d,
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

    char name[64];
    for (int layer = 0; layer < pack.n_layers; ++layer) {
        auto L = [&](const char* suffix) -> const Tensor& {
            std::snprintf(name, sizeof(name), "layers.%d.%s", layer, suffix);
            return pack.get(name);
        };
        // Attention.
        rmsnorm(x.data(), L("attn_norm").f32, xn.data(), d);
        matvec(L("q_proj"), xn.data(), q.data());
        matvec(L("k_proj"), xn.data(), k.data());
        matvec(L("v_proj"), xn.data(), v.data());
        // QK-norm : RMSNorm par tete sur head_dim, avant RoPE.
        {
            std::vector<float> tmp(hd);
            for (int h = 0; h < nq; ++h) {
                rmsnorm(q.data() + h * hd, L("q_norm").f32, tmp.data(), hd);
                std::memcpy(q.data() + h * hd, tmp.data(), hd * sizeof(float));
            }
            for (int h = 0; h < nkv; ++h) {
                rmsnorm(k.data() + h * hd, L("k_norm").f32, tmp.data(), hd);
                std::memcpy(k.data() + h * hd, tmp.data(), hd * sizeof(float));
            }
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
        // Attention causale GQA, tete par tete.
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
        std::fill(attn.begin(), attn.end(), 0.0f);
        for (int h = 0; h < nq; ++h) {
            int kvh = h / group;
            const float* qh = q.data() + h * hd;
            float max_s = -1e30f;
            for (int t = 0; t <= pos; ++t) {
                const uint16_t* kt = kv.data() +
                    (static_cast<size_t>(layer) * 2 * max_ctx + t) * kv_dim +
                    kvh * hd;
                double dot = 0.0;
                for (int i = 0; i < hd; ++i)
                    dot += static_cast<double>(qh[i]) * half_to_float(kt[i]);
                scores[t] = static_cast<float>(dot) * attn_scale;
                max_s = std::max(max_s, scores[t]);
            }
            double sum = 0.0;
            for (int t = 0; t <= pos; ++t) {
                scores[t] = std::exp(scores[t] - max_s);
                sum += scores[t];
            }
            float* out_h = attn.data() + h * hd;
            for (int t = 0; t <= pos; ++t) {
                float w = static_cast<float>(scores[t] / sum);
                const uint16_t* vt = kv.data() +
                    (static_cast<size_t>(layer) * 2 * max_ctx + t) * kv_dim +
                    static_cast<size_t>(max_ctx) * kv_dim + kvh * hd;
                for (int i = 0; i < hd; ++i)
                    out_h[i] += w * half_to_float(vt[i]);
            }
        }
        matvec(L("o_proj"), attn.data(), o.data());
        for (int i = 0; i < d; ++i) x[i] += o[i];

        // FFN SwiGLU.
        rmsnorm(x.data(), L("ffn_norm").f32, xn.data(), d);
        matvec(L("gate_proj"), xn.data(), gate.data());
        matvec(L("up_proj"), xn.data(), up.data());
        for (int i = 0; i < pack.d_ff; ++i)
            gate[i] = silu(gate[i]) * up[i];
        matvec(L("down_proj"), gate.data(), o.data());
        for (int i = 0; i < d; ++i) x[i] += o[i];

        if (layer == 0) debug_hidden_layer0 = x;
    }

    rmsnorm(x.data(), pack.get("final_norm").f32, xn.data(), d);
    matvec(emb, xn.data(), logits.data());  // lm_head tied
    ++kv_pos;
    return logits;
}

int Sampler::sample(const std::vector<float>& logits, int limit) {
    int n = static_cast<int>(logits.size());
    if (limit > 0) n = std::min(n, limit);
    if (n <= 0) throw std::runtime_error("sampling sans logit");
    if (temperature <= 0.0f) {
        return static_cast<int>(
            std::max_element(logits.begin(), logits.begin() + n) -
            logits.begin());
    }
    std::vector<int> idx(static_cast<size_t>(n));
    std::iota(idx.begin(), idx.end(), 0);
    int keep = top_k > 0 ? std::min<int>(top_k, static_cast<int>(idx.size()))
                         : static_cast<int>(idx.size());
    std::partial_sort(idx.begin(), idx.begin() + keep, idx.end(),
                      [&](int a, int b) { return logits[a] > logits[b]; });
    idx.resize(keep);
    float max_l = logits[idx[0]];
    std::vector<double> probs(keep);
    double sum = 0.0;
    for (int i = 0; i < keep; ++i) {
        probs[i] = std::exp((logits[idx[i]] - max_l) / temperature);
        sum += probs[i];
    }
    // top_p : couper la queue au-dela de la masse cumulee.
    double cum = 0.0;
    int cutoff = keep;
    for (int i = 0; i < keep; ++i) {
        cum += probs[i] / sum;
        if (cum >= top_p) { cutoff = i + 1; break; }
    }
    double mass = 0.0;
    for (int i = 0; i < cutoff; ++i) mass += probs[i];
    std::uniform_real_distribution<double> uni(0.0, mass);
    double r = uni(rng);
    for (int i = 0; i < cutoff; ++i) {
        r -= probs[i];
        if (r <= 0.0) return idx[i];
    }
    return idx[cutoff - 1];
}

}  // namespace ialocal
