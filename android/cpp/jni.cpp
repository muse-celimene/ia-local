// Pont JNI ia-local v1 : session unique protegee par mutex,
// generation annulable (atomic), streaming token par token vers
// MainActivity.onToken(String). Toute exception C++ est rattrapee
// a la frontiere et rendue en chaine d'erreur, jamais propagee
// a travers JNI. Toute exception Java pendante est verifiee et
// effacee avant l'appel JNI suivant (seuls ExceptionCheck/Clear
// et DeleteLocalRef sont licites avec une exception pendante).
#include <jni.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <string>
#include <vector>

#include "model.h"
#include "tokenizer.h"

using namespace ialocal;

namespace {

struct Session {
    std::mutex m;                 // charge / generation / reset
    std::atomic<bool> cancel{false};
    Model model;
    Tokenizer tok;
    Sampler sampler;
    // Reglages labo v2.3 : prompt systeme editable. Valeur par
    // defaut = celle des versions precedentes.
    std::string system_prompt =
        "Tu es un assistant utile, concis et en français.";
    bool loaded = false;
    bool started = false;         // un tour deja dans le KV cache
};

Session g;

// Efface une eventuelle exception Java pendante. Retourne true
// s'il y en avait une.
bool clear_pending(JNIEnv* env) {
    if (!env->ExceptionCheck()) return false;
    env->ExceptionClear();
    return true;
}

// jstring (UTF-16) -> UTF-8 standard, paires de substitution
// comprises (GetStringUTFChars rendrait du modified UTF-8).
// False si l'entree est nulle ou si un appel JNI a echoue
// (exception effacee, aucun appel ulterieur avec pendante).
bool jstr(JNIEnv* env, jstring s, std::string& out) {
    out.clear();
    if (!s) return false;
    clear_pending(env);
    jsize n = env->GetStringLength(s);
    if (clear_pending(env) || n < 0) return false;
    const jchar* u = env->GetStringChars(s, nullptr);
    if (!u) { clear_pending(env); return false; }
    out.reserve(static_cast<size_t>(n));
    for (jsize i = 0; i < n; ++i) {
        uint32_t cp = u[i];
        if (cp >= 0xD800 && cp <= 0xDBFF && i + 1 < n &&
            u[i + 1] >= 0xDC00 && u[i + 1] <= 0xDFFF) {
            cp = 0x10000 + ((cp - 0xD800) << 10) + (u[i + 1] - 0xDC00);
            ++i;
        }
        if (cp < 0x80) out += static_cast<char>(cp);
        else if (cp < 0x800) {
            out += static_cast<char>(0xC0 | (cp >> 6));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            out += static_cast<char>(0xE0 | (cp >> 12));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else {
            out += static_cast<char>(0xF0 | (cp >> 18));
            out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        }
    }
    env->ReleaseStringChars(s, u);
    return !clear_pending(env);
}

// UTF-8 standard -> jstring via UTF-16 (NewStringUTF attend du
// modified UTF-8 et garblerait les caracteres hors BMP, emoji).
// Null si la creation echoue (exception effacee).
jstring make_jstr(JNIEnv* env, const std::string& s) {
    clear_pending(env);
    std::vector<jchar> u16;
    u16.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        uint8_t c = static_cast<uint8_t>(s[i]);
        uint32_t cp;
        int len;
        if (c < 0x80) { cp = c; len = 1; }
        else if ((c >> 5) == 0x6) { cp = c & 0x1F; len = 2; }
        else if ((c >> 4) == 0xE) { cp = c & 0x0F; len = 3; }
        else if ((c >> 3) == 0x1E) { cp = c & 0x07; len = 4; }
        else { cp = 0xFFFD; len = 1; }
        if (i + len > s.size()) { cp = 0xFFFD; len = 1; }
        for (int k = 1; k < len; ++k) {
            uint8_t cc = static_cast<uint8_t>(s[i + k]);
            if ((cc >> 6) != 0x2) { cp = 0xFFFD; len = k; break; }
            cp = (cp << 6) | (cc & 0x3F);
        }
        i += static_cast<size_t>(len);
        if (cp > 0xFFFF) {
            cp -= 0x10000;
            u16.push_back(static_cast<jchar>(0xD800 + (cp >> 10)));
            u16.push_back(static_cast<jchar>(0xDC00 + (cp & 0x3FF)));
        } else {
            u16.push_back(static_cast<jchar>(cp));
        }
    }
    jstring js = env->NewString(u16.data(), static_cast<jsize>(u16.size()));
    if (!js) { clear_pending(env); return nullptr; }
    return js;
}

// Session incoherente (annulation ou erreur en plein tour) :
// repartir d'un KV vide plutot que d'enchainer un tour user
// apres un tour assistant incomplet.
void reset_session() {
    g.model.reset();
    g.started = false;
    // Historique anti-repetition vide aussi (v2.3 : le bouton
    // nouvelle conversation doit tout remettre a zero).
    g.sampler.history.clear();
}

// Applique les reglages labo au sampler. Intensite anti-
// repetition : 0 = penalites et no-repeat-ngram off (filet
// anti-boucle toujours actif), 1 = reglages v2.1 valides,
// 2 = double. Bornes re-verifiees cote natif.
void apply_params(float temperature, float top_p, int top_k,
                  float rep) {
    auto clampf = [](float v, float lo, float hi, float def) {
        if (!(v == v) || v < lo) return v == v ? lo : def;
        return v > hi ? hi : v;
    };
    g.sampler.temperature = clampf(temperature, 0.0f, 1.5f, 0.7f);
    g.sampler.top_p = clampf(top_p, 0.0f, 1.0f, 0.8f);
    g.sampler.top_k = top_k < 0 ? 0 : (top_k > 100 ? 100 : top_k);
    float i = clampf(rep, 0.0f, 2.0f, 1.0f);
    g.sampler.repetition_penalty = 1.0f + 0.08f * i;
    g.sampler.presence_penalty = 0.10f * i;
    g.sampler.frequency_penalty = 0.05f * i;
    g.sampler.penalty_cap = 0.60f * i;
    g.sampler.penalty_window = 128;
    g.sampler.no_repeat_ngram = i > 0.0f ? 4 : 0;
}

}  // namespace

extern "C" {

// Retourne null si OK, sinon le message d'erreur.
JNIEXPORT jstring JNICALL
Java_re_celimene_ialocal_app_MainActivity_nativeLoad(
        JNIEnv* env, jobject, jstring pack_path, jstring tok_path) {
    clear_pending(env);
    std::unique_lock<std::mutex> lk(g.m, std::try_to_lock);
    if (!lk.owns_lock()) return make_jstr(env, "session occupee");
    try {
        std::string pack, tok;
        if (!jstr(env, pack_path, pack) || !jstr(env, tok_path, tok))
            return make_jstr(env, "chemins invalides");
        g.loaded = false;
        g.started = false;
        g.tok.load(tok);
        // 2 threads : sweet spot mesure v0.3/v0.4 (gros coeurs).
        // Contexte 2048 : KV fp16 = 2048 x 112 Kio = 224 Mio.
        g.model.load(pack, 2, 2048);
        g.model.reset();
        g.sampler.history.clear();
        // Defauts labo (= v2.1/v2.2) ; MainActivity reapplique
        // ensuite les reglages persistants via nativeSetParams.
        apply_params(0.7f, 0.8f, 20, 1.0f);
        g.loaded = true;
        return nullptr;
    } catch (const std::exception& e) {
        g.loaded = false;
        return make_jstr(env, e.what());
    } catch (...) {
        g.loaded = false;
        return make_jstr(env, "erreur native inconnue au chargement");
    }
}

JNIEXPORT void JNICALL
Java_re_celimene_ialocal_app_MainActivity_nativeStop(JNIEnv* env, jobject) {
    clear_pending(env);
    g.cancel.store(true);
}

JNIEXPORT jstring JNICALL
Java_re_celimene_ialocal_app_MainActivity_nativeReset(
        JNIEnv* env, jobject) {
    clear_pending(env);
    std::unique_lock<std::mutex> lk(g.m, std::try_to_lock);
    if (!lk.owns_lock()) return make_jstr(env, "session occupee");
    reset_session();
    return nullptr;
}

// Reglages labo v2.3. Retourne null si OK. Un changement de
// prompt systeme apres le premier tour reinitialise la session
// (l'ancien systeme est deja dans le KV) ; les parametres de
// sampling s'appliquent au tour suivant sans reset.
JNIEXPORT jstring JNICALL
Java_re_celimene_ialocal_app_MainActivity_nativeSetParams(
        JNIEnv* env, jobject, jstring system_prompt,
        jfloat temperature, jfloat top_p, jint top_k,
        jfloat repetition_intensity) {
    clear_pending(env);
    std::unique_lock<std::mutex> lk(g.m, std::try_to_lock);
    if (!lk.owns_lock()) return make_jstr(env, "session occupee");
    std::string sys;
    if (!jstr(env, system_prompt, sys) || sys.empty())
        return make_jstr(env, "prompt systeme invalide");
    if (sys.size() > 8000)
        return make_jstr(env, "prompt systeme trop long");
    if (sys != g.system_prompt) {
        g.system_prompt = sys;
        if (g.started) reset_session();
    }
    apply_params(temperature, top_p, top_k, repetition_intensity);
    return nullptr;
}

// Bloquant : appele depuis un thread d'arriere-plan Java.
// Retourne un bilan "tokens|secondes|tok_s" ou
// "tokens|secondes|tok_s|boucle" si l'arret anti-boucle v2.1 a
// coupe le tour, ou "ERREUR: ...".
JNIEXPORT jstring JNICALL
Java_re_celimene_ialocal_app_MainActivity_nativeGenerate(
        JNIEnv* env, jobject thiz, jstring prompt, jint max_tokens) {
    clear_pending(env);
    std::unique_lock<std::mutex> lk(g.m, std::try_to_lock);
    if (!lk.owns_lock()) return make_jstr(env, "ERREUR: session occupee");
    if (!g.loaded) return make_jstr(env, "ERREUR: modele non charge");
    if (max_tokens <= 0)
        return make_jstr(env, "ERREUR: max_tokens invalide");
    g.cancel.store(false);
    // Ce thread d'arriere-plan calcule le chunk 0 de chaque matvec :
    // l'epingler sur le plus gros coeur (nativeLoad tournait sur un
    // autre thread, son affinite ne vaut pas ici).
    g.model.pool.pin_caller();
    try {
        jclass cls = env->GetObjectClass(thiz);
        if (!cls) {
            clear_pending(env);
            return make_jstr(env, "ERREUR: callback absent");
        }
        jmethodID on_token = env->GetMethodID(
            cls, "onToken", "(Ljava/lang/String;)V");
        bool method_failed = clear_pending(env);
        env->DeleteLocalRef(cls);
        if (!on_token || method_failed)
            return make_jstr(env, "ERREUR: callback absent");

        std::string user_prompt;
        if (!jstr(env, prompt, user_prompt))
            return make_jstr(env, "ERREUR: prompt invalide");
        std::string text;
        if (!g.started)
            text += "<|im_start|>system\n" + g.system_prompt
                    + "<|im_end|>\n";
        text += "<|im_start|>user\n" + user_prompt + "<|im_end|>\n";
        text += "<|im_start|>assistant\n<think>\n\n</think>\n\n";

        std::vector<int> ids = g.tok.encode(text);
        // +1 : la fermeture du tour par im_end apres EOS.
        if (g.model.kv_pos + static_cast<int>(ids.size()) + max_tokens + 1 >
            g.model.max_ctx)
            return make_jstr(env,
                "ERREUR: contexte plein, nouvelle conversation requise");

        const std::vector<float>* logits = nullptr;
        for (int id : ids) {
            if (g.cancel.load()) {
                reset_session();  // prefill incomplet : KV incoherent
                return make_jstr(env, "0|0|0");
            }
            logits = &g.model.forward(id);
        }
        g.started = true;

        StreamDecoder decoder(g.tok);
        int generated = 0;
        int pending = -1;      // token genere pas encore dans le KV
        bool completed = false;  // tour ferme par im_end
        bool loop_stop = false;  // arret anti-boucle v2.1
        // Historique anti-repetition du tour : EOS/BOS et tokens
        // speciaux exemptes (le tour doit toujours pouvoir finir).
        int specials_from = 0x7fffffff;
        for (const auto& s : g.tok.specials)
            specials_from = std::min(specials_from, s.second);
        g.sampler.begin_turn(g.model.pack.eos, g.model.pack.bos,
                             specials_from);
        auto t0 = std::chrono::steady_clock::now();
        for (int step = 0; step < max_tokens; ++step) {
            if (g.cancel.load()) break;
            // Masque au vocabulaire du tokenizer (151669) : les 267
            // lignes de padding du pack ne sont jamais echantillonnees.
            int next = g.sampler.sample(*logits, g.tok.vocab_size);
            if (next == g.model.pack.eos || next == g.model.pack.bos) {
                // Fermer le tour dans le KV : im_end (pack.eos)
                // avance d'une position, le tour suivant s'enchaine
                // sur un historique ChatML complet.
                g.model.forward(g.model.pack.eos);
                completed = true;
                break;
            }
            std::string piece = decoder.push(next);
            ++generated;
            pending = next;
            g.sampler.observe(next);
            if (!piece.empty()) {
                jstring js = make_jstr(env, piece);
                if (!js) {
                    reset_session();
                    return make_jstr(env, "ERREUR: callback Java");
                }
                env->CallVoidMethod(thiz, on_token, js);
                bool callback_failed = clear_pending(env);
                env->DeleteLocalRef(js);
                if (callback_failed) {
                    reset_session();
                    return make_jstr(env, "ERREUR: callback Java");
                }
            }
            // Filet anti-boucle v2.1 : motif exact repete malgre
            // penalites et no-repeat-ngram. Arret propre : le
            // token courant est deja affiche, le tour est ferme
            // ci-dessous comme un plafond atteint, et le bilan
            // porte le marqueur "boucle" pour le statut Java.
            if (g.sampler.loop_detected()) {
                loop_stop = true;
                break;
            }
            if (step + 1 < max_tokens) {
                logits = &g.model.forward(next);
                pending = -1;
            }
        }
        if (!completed) {
            if (g.cancel.load()) {
                // Generation incomplete annulee : ne pas laisser un
                // tour assistant tronque dans le KV.
                reset_session();
            } else {
                // Plafond max_tokens ou arret anti-boucle :
                // enregistrer le dernier token puis fermer le tour
                // par im_end, l'historique ChatML reste coherent.
                if (pending >= 0) g.model.forward(pending);
                g.model.forward(g.model.pack.eos);
            }
        }
        std::string tail = decoder.flush();
        if (!tail.empty()) {
            jstring js = make_jstr(env, tail);
            if (js) {
                env->CallVoidMethod(thiz, on_token, js);
                clear_pending(env);
                env->DeleteLocalRef(js);
            }
        }
        double secs = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();
        char buf[128];
        std::snprintf(buf, sizeof(buf), "%d|%.2f|%.2f%s", generated,
                      secs, secs > 0 ? generated / secs : 0.0,
                      loop_stop ? "|boucle" : "");
        return make_jstr(env, buf);
    } catch (const std::exception& e) {
        reset_session();
        return make_jstr(env, std::string("ERREUR: ") + e.what());
    } catch (...) {
        reset_session();
        return make_jstr(env, "ERREUR: erreur native inconnue");
    }
}

}  // extern "C"
