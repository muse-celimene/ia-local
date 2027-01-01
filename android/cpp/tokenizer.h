// Tokenizer BPE byte-level Qwen (voir ../TOKENIZER.md), sans dependance.
// Tables chargees depuis tokenizer.bin (genere par tools/gen_tokenizer.py).
// Encodage : tokens speciaux litteraux en amont, scanner UTF-8 manuel
// reproduisant la regex de pre-decoupage Qwen/GPT-4 sans moteur regex,
// puis BPE par merges prioritaires. Hypothese : entree deja NFC
// (clavier Android / fichiers UTF-8 usuels ; risque faible en francais,
// documente). Decodage : octets par id, flux UTF-8 avec bufferisation
// des sequences multi-octets coupees entre tokens.
#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ialocal {

struct Tokenizer {
    std::vector<char> data;             // contenu tokenizer.bin
    int vocab_size = 0;
    // Tables u32 copiees par memcpy : dans le fichier, byte_to_id
    // suit le blob de taille arbitraire et n'est pas aligne sur 4 ;
    // aucun acces uint32 non aligne ne subsiste.
    std::vector<uint32_t> offsets;      // vocab_size+1
    const uint8_t* blob = nullptr;      // octets decodes par id (dans data)
    std::vector<uint32_t> byte_to_id;   // 256 entrees
    std::unordered_map<uint64_t, uint32_t> merge_rank;  // (a,b)->rang
    std::vector<uint32_t> merge_result;                 // rang -> id fusionne
    std::vector<std::pair<std::string, int>> specials;  // texte -> id
    std::vector<std::pair<uint32_t, uint32_t>> letter_ranges, number_ranges;

    void load(const std::string& path);
    std::vector<int> encode(const std::string& text) const;
    // Octets bruts d'un id (vide si id de padding/inconnu).
    std::string decode_id(int id) const;
    bool is_special(int id) const;

   private:
    void encode_segment(const std::string& text, std::vector<int>& out) const;
    bool in_ranges(const std::vector<std::pair<uint32_t, uint32_t>>& r,
                   uint32_t cp) const;
};

// Decodage en flux : accumule les octets, n'emet que l'UTF-8 complet.
struct StreamDecoder {
    const Tokenizer& tok;
    std::string pending;
    explicit StreamDecoder(const Tokenizer& t) : tok(t) {}
    // Retourne le texte emettable apres ce token (peut etre vide).
    std::string push(int id);
    std::string flush();
};

}  // namespace ialocal
