// Lecteur du pack IALOCAL1 (voir ../FORMAT.md) : mmap lecture seule,
// aucun parsing JSON, pointeurs directs sur packed/scales pour le kernel.
#pragma once
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace ialocal {

struct Tensor {
    int kind = 0;  // 0 = Q4 g32, 1 = fp32 brut
    int rows = 0, cols = 0;
    const uint8_t* packed = nullptr;  // kind 0 : rows*cols/2 octets
    const float* scales = nullptr;    // kind 0 : rows*(cols/32) floats
    const float* f32 = nullptr;       // kind 1 : cols floats
};

struct Pack {
    int fd = -1;
    const uint8_t* base = nullptr;
    size_t size = 0;
    int n_layers = 0, d_model = 0, n_heads = 0, n_kv_heads = 0;
    int head_dim = 0, d_ff = 0, vocab = 0, max_pos = 0;
    float rope_theta = 1e6f, rms_eps = 1e-6f;
    int bos = 0, eos = 0, group = 32;
    std::string model_id;
    std::unordered_map<std::string, Tensor> tensors;

    ~Pack() { close(); }
    // Idempotent : recharger un pack (remplacement via l'app)
    // libere l'ancien mmap/fd au lieu de les fuiter.
    void close() {
        if (base) munmap(const_cast<uint8_t*>(base), size);
        if (fd >= 0) ::close(fd);
        base = nullptr;
        fd = -1;
        size = 0;
        tensors.clear();
    }
    Pack() = default;
    Pack(const Pack&) = delete;
    Pack& operator=(const Pack&) = delete;

    const Tensor& get(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end())
            throw std::runtime_error("tenseur absent du pack : " + name);
        return it->second;
    }

    void open(const std::string& path) {
        close();
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("ouverture pack impossible : " + path);
        struct stat st {};
        if (fstat(fd, &st) != 0) throw std::runtime_error("fstat pack");
        size = static_cast<size_t>(st.st_size);
        void* p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) throw std::runtime_error("mmap pack");
        base = static_cast<const uint8_t*>(p);
        // Aucun madvise : MADV_SEQUENTIAL ferait evincer les pages
        // derriere la lecture, or le decode relit tout le pack a
        // chaque token ; WILLNEED declencherait un readahead de
        // 1 Go. Le noyau garde sa politique par defaut.

        auto need = [&](size_t off, size_t n) {
            if (off > size || n > size - off)
                throw std::runtime_error("pack tronque");
        };
        need(0, 256);
        if (std::memcmp(base, "IALOCAL1", 8) != 0)
            throw std::runtime_error("magic pack invalide");
        auto u32 = [&](size_t o) { uint32_t v; std::memcpy(&v, base + o, 4); return v; };
        auto u64 = [&](size_t o) { uint64_t v; std::memcpy(&v, base + o, 8); return v; };
        auto f32 = [&](size_t o) { float v; std::memcpy(&v, base + o, 4); return v; };
        if (u32(8) != 1) throw std::runtime_error("version pack != 1");
        uint32_t header_size = u32(12);
        uint64_t data_start = u64(16);
        if (u64(24) != size) throw std::runtime_error("taille pack incoherente");
        uint32_t n_tensors = u32(32);
        n_layers = u32(36); d_model = u32(40); n_heads = u32(44);
        n_kv_heads = u32(48); head_dim = u32(52); d_ff = u32(56);
        vocab = u32(60); max_pos = u32(64);
        rope_theta = f32(68); rms_eps = f32(72);
        bos = u32(80); eos = u32(84); group = u32(88);
        if (group != 32 || u32(92) != 1)
            throw std::runtime_error("schema Q4 non supporte");
        // Validation de l'en-tete : dimensions plausibles et
        // coherentes avec les buffers du forward (rope[64] impose
        // head_dim <= 128, GQA impose n_heads % n_kv_heads == 0).
        if (header_size < 256 || data_start < header_size ||
            data_start > size || n_tensors == 0 || n_tensors > 100000 ||
            n_layers <= 0 || n_layers > 512 || d_model <= 0 ||
            d_model % 32 != 0 || n_heads <= 0 || n_kv_heads <= 0 ||
            n_heads % n_kv_heads != 0 || head_dim <= 0 ||
            head_dim % 2 != 0 || head_dim > 128 || d_ff <= 0 ||
            d_ff % 32 != 0 || vocab <= 0 || max_pos <= 0 ||
            bos < 0 || bos >= vocab || eos < 0 || eos >= vocab ||
            !(rope_theta > 0.0f) || !(rms_eps > 0.0f))
            throw std::runtime_error("en-tete pack incoherent");
        model_id.assign(reinterpret_cast<const char*>(base + 104),
                        strnlen(reinterpret_cast<const char*>(base + 104), 64));

        size_t pos = header_size;
        need(pos, 4);
        if (u32(pos) != n_tensors) throw std::runtime_error("repertoire incoherent");
        pos += 4;
        for (uint32_t i = 0; i < n_tensors; ++i) {
            need(pos, 2);
            uint16_t nl; std::memcpy(&nl, base + pos, 2); pos += 2;
            need(pos, nl + 1 + 8 + 32);
            std::string name(reinterpret_cast<const char*>(base + pos), nl);
            pos += nl;
            Tensor t;
            t.kind = base[pos]; pos += 1;
            t.rows = static_cast<int>(u32(pos)); pos += 4;
            t.cols = static_cast<int>(u32(pos)); pos += 4;
            uint64_t off = u64(pos); pos += 8;
            uint64_t pb = u64(pos); pos += 8;
            uint64_t soff = u64(pos); pos += 8;
            uint64_t sb = u64(pos); pos += 8;
            need(static_cast<size_t>(off), static_cast<size_t>(pb));
            if (t.rows <= 0 || t.cols <= 0)
                throw std::runtime_error("forme tenseur invalide : " + name);
            if (tensors.count(name))
                throw std::runtime_error("tenseur en double : " + name);
            if (t.kind == 0) {
                if (t.cols % 32 != 0 ||
                    pb != static_cast<uint64_t>(t.rows) * t.cols / 2 ||
                    sb != static_cast<uint64_t>(t.rows) * (t.cols / 32) * 4)
                    throw std::runtime_error("tenseur Q4 incoherent : " + name);
                if (soff % alignof(float) != 0)
                    throw std::runtime_error("scales non alignees : " + name);
                need(static_cast<size_t>(soff), static_cast<size_t>(sb));
                t.packed = base + off;
                t.scales = reinterpret_cast<const float*>(base + soff);
            } else if (t.kind == 1) {
                if (off % alignof(float) != 0 ||
                    pb != static_cast<uint64_t>(t.cols) * 4)
                    throw std::runtime_error("tenseur fp32 incoherent : " + name);
                t.f32 = reinterpret_cast<const float*>(base + off);
            } else {
                throw std::runtime_error("kind inconnu : " + name);
            }
            tensors.emplace(std::move(name), t);
        }
        if (pos > data_start) throw std::runtime_error("repertoire deborde");
        validate_shapes();
    }

    // Formes exactes attendues par le forward Qwen3, verifiees
    // contre l'en-tete : un pack corrompu ou d'une autre
    // architecture est rejete ici, pas en pleine generation.
    void validate_shapes() const {
        auto expect = [&](const std::string& name, int kind,
                          int rows, int cols) {
            const Tensor& t = get(name);
            if (t.kind != kind || t.rows != rows || t.cols != cols)
                throw std::runtime_error("forme inattendue : " + name);
        };
        const int q_dim = n_heads * head_dim;
        const int kv_dim = n_kv_heads * head_dim;
        expect("embed_tokens", 0, vocab, d_model);
        expect("final_norm", 1, 1, d_model);
        char name[64];
        for (int l = 0; l < n_layers; ++l) {
            auto L = [&](const char* suffix, int kind, int rows, int cols) {
                std::snprintf(name, sizeof(name), "layers.%d.%s", l, suffix);
                expect(name, kind, rows, cols);
            };
            L("attn_norm", 1, 1, d_model);
            L("q_proj", 0, q_dim, d_model);
            L("k_proj", 0, kv_dim, d_model);
            L("v_proj", 0, kv_dim, d_model);
            L("q_norm", 1, 1, head_dim);
            L("k_norm", 1, 1, head_dim);
            L("o_proj", 0, d_model, q_dim);
            L("ffn_norm", 1, 1, d_model);
            L("gate_proj", 0, d_ff, d_model);
            L("up_proj", 0, d_ff, d_model);
            L("down_proj", 0, d_model, d_ff);
        }
    }
};

}  // namespace ialocal
