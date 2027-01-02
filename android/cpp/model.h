// Forward Qwen3 (Luth-1.7B) : embedding tied Q4, RMSNorm, QK-norm,
// RoPE theta 1e6 (rotate_half), GQA 16Q/8KV head_dim 128, attention
// causale, KV cache fp16 (112 Kio/token : 28 couches x 2 x 8 x 128 x 2 o),
// SwiGLU, lm_head tied sur l'embedding Q4, sampling greedy/temp/top_p/top_k.
// Prefill token par token (pas de batch : decode et prefill partagent le
// meme chemin matvec, coherent avec la cible telephone).
// v2.0 : attention float NEON fp16 (vcvt_f32_f16 + FMA, expf) / AVX2
// F16C sur hote / scalaire float, tetes parallelisees sur le pool,
// matvec q+k+v et gate+up fusionnes (quantize partage), pointeurs de
// tenseurs par couche caches au load (plus de hash/snprintf par token),
// sampler top-k en un passage sur buffers prealloues.
// v2.1 anti-repetition (boucle observee sur Galaxy le 2027-01-02,
// 239 tokens a 5,56 tok/s puis motif repete jusqu'a arret manuel) :
// penalite CTRL/presence-frequence sur fenetre recente, blocage
// no-repeat-ngram, detection de boucle en secours. Voir Sampler.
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

    // Pointeurs de tenseurs caches au load (v2.0) : pointent dans
    // pack.tensors (noeuds unordered_map, adresses stables tant que le
    // pack reste ouvert) ; remplis apres chaque pack.open(), invalides
    // des le debut d'un rechargement.
    struct LayerTensors {
        const Tensor *attn_norm, *q_proj, *k_proj, *v_proj, *q_norm,
            *k_norm, *o_proj, *ffn_norm, *gate_proj, *up_proj, *down_proj;
    };
    std::vector<LayerTensors> layers;
    const Tensor* emb_t = nullptr;
    const Tensor* final_norm_t = nullptr;

    // Buffers de travail prealloues.
    std::vector<float> x, xn, q, k, v, attn, o, gate, up, logits;
    // Scores/ poids d'attention par tete : [n_heads][max_ctx], pour
    // paralleliser les tetes sans buffer partage.
    std::vector<float> attn_scores;
    std::vector<float> qk_tmp;  // QK-norm, head_dim
    XQuant xq;

    void load(const std::string& pack_path, int threads, int max_context);
    void reset() { kv_pos = 0; }
    // Avance d'un token, retourne les logits (vocab). pos = kv_pos.
    const std::vector<float>& forward(int token);
    // Dump de controle : hidden apres la couche 0 du dernier forward.
    std::vector<float> debug_hidden_layer0;

   private:
    void matvec(const Tensor& t, const float* in, float* out);
    // Plusieurs tenseurs de meme cols sur la meme entree : quantize
    // unique, un seul parallel_for (voir matvec_q4_fused).
    void matvec_multi(const Tensor* const* ts, float* const* outs, int n,
                      const float* in);
    void rmsnorm(const float* in, const float* w, float* out, int n);
};

struct Sampler {
    float temperature = 0.0f;  // 0 = greedy
    float top_p = 1.0f;
    int top_k = 0;             // 0 = desactive
    std::mt19937 rng{12345};

    // --- Anti-repetition v2.1 ---
    // Reglages prudents, valides sur hote (pack reel, prompt du
    // plantage Galaxy) : assez forts pour casser une boucle de
    // liste, assez doux pour ne pas punir le francais normal
    // (articles, prepositions, ponctuation reviennent sans cesse).
    // 1) Penalite type CTRL : tout token deja produit dans la
    //    fenetre recente voit son logit divise par
    //    repetition_penalty s'il est positif, multiplie sinon
    //    (convention CTRL/HF). 1.0 = desactive.
    float repetition_penalty = 1.08f;
    // 2) Presence/frequence (convention OpenAI) : soustraction
    //    presence_penalty si le token est dans la fenetre, plus
    //    frequency_penalty par occurrence supplementaire, le total
    //    presence+frequence plafonne a penalty_cap pour ne jamais
    //    interdire de fait un mot-outil indispensable.
    float presence_penalty = 0.10f;
    float frequency_penalty = 0.05f;
    float penalty_cap = 0.60f;
    // Fenetre recente (tokens generes du tour courant) pour 1+2.
    int penalty_window = 128;
    // 3) No-repeat-ngram : interdire de completer un n-gramme
    //    deja produit dans le tour. n=4 casse les motifs de liste
    //    (« a la redaction de textes, ») sans interdire les
    //    tournures courtes legitimes. 0 = desactive.
    int no_repeat_ngram = 4;
    // Tokens jamais penalises ni bloques : EOS/BOS et tokens
    // speciaux (>= special_start, 151643 pour Qwen/Luth). Le tour
    // doit toujours pouvoir se terminer proprement.
    int eos_token = -1;
    int bos_token = -1;
    int special_start = 0x7fffffff;

    // Historique du tour courant (tokens generes, hors prompt).
    std::vector<int> history;
    // Buffers prealloues (v2.0/v2.1) : aucune allocation par token
    // une fois dimensionnes.
    std::vector<int> buf_idx;
    std::vector<float> buf_adj;   // logits ajustes des candidats
    std::vector<double> buf_probs;
    std::vector<int> buf_counts;  // occurrences fenetre, par id
    std::vector<int> buf_touched; // ids a remettre a zero
    std::vector<int> buf_banned;  // completions n-gramme interdites

    // Debut de tour : vide l'historique, memorise les exemptions.
    void begin_turn(int eos, int bos, int specials_from = 0x7fffffff) {
        eos_token = eos;
        bos_token = bos;
        special_start = specials_from;
        history.clear();
    }
    // Enregistre un token genere (apres sampling, avant forward).
    void observe(int token) { history.push_back(token); }
    // Detection de boucle en secours : vrai si la fin de
    // l'historique est un motif exact repete au moins 3 fois sur
    // >= 24 tokens, ou 4 fois sur >= 16 tokens (periode 1..24).
    // Le no-repeat-ngram rend ce cas rare ; c'est le filet si un
    // motif varie juste assez pour passer entre les mailles.
    bool loop_detected() const;
    // limit : ne jamais echantillonner au-dela (vocabulaire du
    // tokenizer, 151669 ; le pack a 151936 lignes dont 267 de
    // padding sans token defini). 0 = tout le vecteur.
    int sample(const std::vector<float>& logits, int limit = 0);
};

}  // namespace ialocal
