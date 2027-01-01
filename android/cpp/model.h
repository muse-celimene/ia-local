// Forward Qwen3 (Luth-1.7B) : embedding tied Q4, RMSNorm, QK-norm,
// RoPE theta 1e6 (rotate_half), GQA 16Q/8KV head_dim 128, attention
// causale, KV cache fp16 (112 Kio/token : 28 couches x 2 x 8 x 128 x 2 o),
// SwiGLU, lm_head tied sur l'embedding Q4, sampling greedy/temp/top_p/top_k.
// Prefill token par token (pas de batch : decode et prefill partagent le
// meme chemin matvec, coherent avec la cible telephone).
#pragma once
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "kernel.h"
#include "pack.h"

namespace ialocal {

struct Model {
    Pack pack;
    Pool pool;
    bool use_neon = false;
    int max_ctx = 2048;

    // KV cache fp16 : [couche][2][pos][n_kv_heads*head_dim]
    std::vector<uint16_t> kv;
    int kv_pos = 0;  // positions deja remplies

    // Buffers de travail prealloues.
    std::vector<float> x, xn, q, k, v, attn, o, gate, up, logits, scores;
    XQuant xq;

    void load(const std::string& pack_path, int threads, int max_context);
    void reset() { kv_pos = 0; }
    // Avance d'un token, retourne les logits (vocab). pos = kv_pos.
    const std::vector<float>& forward(int token);
    // Dump de controle : hidden apres la couche 0 du dernier forward.
    std::vector<float> debug_hidden_layer0;

   private:
    void matvec(const Tensor& t, const float* in, float* out);
    void rmsnorm(const float* in, const float* w, float* out, int n);
};

struct Sampler {
    float temperature = 0.0f;  // 0 = greedy
    float top_p = 1.0f;
    int top_k = 0;             // 0 = desactive
    std::mt19937 rng{12345};
    // limit : ne jamais echantillonner au-dela (vocabulaire du
    // tokenizer, 151669 ; le pack a 151936 lignes dont 267 de
    // padding sans token defini). 0 = tout le vecteur.
    int sample(const std::vector<float>& logits, int limit = 0);
};

}  // namespace ialocal
