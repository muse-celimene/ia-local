#include "tokenizer.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace ialocal {

void Tokenizer::load(const std::string& path) {
    // Tout est parse dans des temporaires puis commite d'un bloc :
    // un rechargement (meme en echec) ne laisse ni specials/merges
    // de l'ancien fichier, ni pointeur pendant dans l'ancien data.
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("tokenizer.bin introuvable : " + path);
    std::streamoff file_size = in.tellg();
    if (file_size <= 0) throw std::runtime_error("tokenizer.bin vide");
    std::vector<char> new_data(static_cast<size_t>(file_size));
    in.seekg(0);
    in.read(new_data.data(), static_cast<std::streamsize>(new_data.size()));
    if (!in) throw std::runtime_error("lecture tokenizer.bin incomplete");
    const uint8_t* p = reinterpret_cast<const uint8_t*>(new_data.data());
    size_t size = new_data.size();
    auto need = [&](size_t off, size_t n) {
        if (off > size || n > size - off)
            throw std::runtime_error("tokenizer.bin tronque");
    };
    need(0, 8 + 24);
    if (std::memcmp(p, "IATOK1\0\0", 8) != 0)
        throw std::runtime_error("magic tokenizer invalide");
    // Toute lecture u32 du fichier passe par memcpy (alignement
    // non garanti : le blob precede byte_to_id).
    auto u32 = [&](size_t o) { uint32_t v; std::memcpy(&v, p + o, 4); return v; };
    if (u32(8) != 1) throw std::runtime_error("version tokenizer != 1");
    int new_vocab = static_cast<int>(u32(12));
    if (new_vocab <= 0 || new_vocab > 1000000)
        throw std::runtime_error("vocabulaire tokenizer invalide");
    uint32_t n_merges = u32(16), n_special = u32(20);
    uint32_t n_letters = u32(24), n_numbers = u32(28);
    if (n_merges > 1000000 || n_special > 10000 ||
        n_letters > 100000 || n_numbers > 100000)
        throw std::runtime_error("comptes tokenizer invalides");
    size_t pos = 32;
    need(pos, static_cast<size_t>(new_vocab + 1) * 4);
    std::vector<uint32_t> new_offsets(static_cast<size_t>(new_vocab) + 1);
    std::memcpy(new_offsets.data(), p + pos, new_offsets.size() * 4);
    pos += new_offsets.size() * 4;
    // Offsets monotones croissants depuis 0 : decode_id ne doit
    // jamais lire hors du blob.
    if (new_offsets[0] != 0)
        throw std::runtime_error("offsets tokenizer invalides");
    for (int i = 0; i < new_vocab; ++i)
        if (new_offsets[i + 1] < new_offsets[i])
            throw std::runtime_error("offsets tokenizer non monotones");
    uint32_t blob_size = new_offsets[new_vocab];
    need(pos, blob_size);
    size_t blob_offset = pos;
    pos += blob_size;
    need(pos, 256 * 4);
    std::vector<uint32_t> new_byte_to_id(256);
    std::memcpy(new_byte_to_id.data(), p + pos, 256 * 4);
    pos += 256 * 4;
    for (int i = 0; i < 256; ++i)
        if (new_byte_to_id[i] >= static_cast<uint32_t>(new_vocab))
            throw std::runtime_error("byte_to_id hors vocabulaire");
    need(pos, static_cast<size_t>(n_merges) * 12);
    std::unordered_map<uint64_t, uint32_t> new_merge_rank;
    new_merge_rank.reserve(static_cast<size_t>(n_merges) * 2);
    std::vector<uint32_t> new_merge_result(n_merges);
    for (uint32_t i = 0; i < n_merges; ++i) {
        uint32_t a = u32(pos), b = u32(pos + 4), c = u32(pos + 8);
        pos += 12;
        if (a >= static_cast<uint32_t>(new_vocab) ||
            b >= static_cast<uint32_t>(new_vocab) ||
            c >= static_cast<uint32_t>(new_vocab))
            throw std::runtime_error("merge hors vocabulaire");
        new_merge_rank[(static_cast<uint64_t>(a) << 32) | b] = i;
        new_merge_result[i] = c;
    }
    std::vector<std::pair<std::string, int>> new_specials;
    for (uint32_t i = 0; i < n_special; ++i) {
        need(pos, 8);
        uint32_t id = u32(pos), len = u32(pos + 4);
        pos += 8;
        if (id >= static_cast<uint32_t>(new_vocab) || len == 0)
            throw std::runtime_error("token special invalide");
        need(pos, len);
        new_specials.emplace_back(
            std::string(reinterpret_cast<const char*>(p + pos), len),
            static_cast<int>(id));
        pos += len;
    }
    std::sort(new_specials.begin(), new_specials.end(),
              [](const auto& a, const auto& b) {
                  return a.first.size() > b.first.size();
              });
    auto read_ranges = [&](uint32_t n) {
        need(pos, static_cast<size_t>(n) * 8);
        std::vector<std::pair<uint32_t, uint32_t>> r;
        r.reserve(n);
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t lo = u32(pos), hi = u32(pos + 4);
            pos += 8;
            if (lo > hi || (!r.empty() && lo <= r.back().second))
                throw std::runtime_error("plages Unicode invalides");
            r.emplace_back(lo, hi);
        }
        return r;
    };
    auto new_letter_ranges = read_ranges(n_letters);
    auto new_number_ranges = read_ranges(n_numbers);
    if (pos != size)
        throw std::runtime_error("tokenizer.bin : octets surnumeraires");

    // Commit : anciens specials/merges/plages integralement remplaces.
    data = std::move(new_data);
    vocab_size = new_vocab;
    offsets = std::move(new_offsets);
    blob = reinterpret_cast<const uint8_t*>(data.data()) + blob_offset;
    byte_to_id = std::move(new_byte_to_id);
    merge_rank = std::move(new_merge_rank);
    merge_result = std::move(new_merge_result);
    specials = std::move(new_specials);
    letter_ranges = std::move(new_letter_ranges);
    number_ranges = std::move(new_number_ranges);
}

bool Tokenizer::in_ranges(
    const std::vector<std::pair<uint32_t, uint32_t>>& r, uint32_t cp) const {
    size_t lo = 0, hi = r.size();
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (cp < r[mid].first) hi = mid;
        else if (cp > r[mid].second) lo = mid + 1;
        else return true;
    }
    return false;
}

bool Tokenizer::is_special(int id) const {
    for (auto& s : specials) if (s.second == id) return true;
    return false;
}

std::string Tokenizer::decode_id(int id) const {
    if (id < 0 || id >= vocab_size) return {};
    uint32_t a = offsets[id], b = offsets[id + 1];
    return std::string(reinterpret_cast<const char*>(blob + a), b - a);
}

namespace {

struct Cp {
    uint32_t cp;
    size_t byte_pos, byte_len;
};

std::vector<Cp> decode_utf8(const std::string& s) {
    std::vector<Cp> out;
    size_t i = 0;
    while (i < s.size()) {
        uint8_t c = static_cast<uint8_t>(s[i]);
        int len = (c < 0x80) ? 1 : (c >> 5) == 0x6 ? 2
                  : (c >> 4) == 0xE ? 3 : (c >> 3) == 0x1E ? 4 : 1;
        if (i + len > s.size()) len = 1;
        uint32_t cp = (len == 1) ? c : (c & (0x7F >> len));
        bool ok = len > 1;
        for (int k = 1; k < len; ++k) {
            uint8_t cc = static_cast<uint8_t>(s[i + k]);
            if ((cc >> 6) != 0x2) { ok = false; break; }
            cp = (cp << 6) | (cc & 0x3F);
        }
        if (!ok) { cp = c; len = 1; }  // octet brut : classe "autre"
        out.push_back({cp, i, static_cast<size_t>(len)});
        i += static_cast<size_t>(len);
    }
    return out;
}

bool is_space(uint32_t cp) {  // \p{White_Space}
    return (cp >= 0x09 && cp <= 0x0D) || cp == 0x20 || cp == 0x85 ||
           cp == 0xA0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) ||
           cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F ||
           cp == 0x3000;
}

}  // namespace

void Tokenizer::encode_segment(const std::string& text,
                               std::vector<int>& out) const {
    std::vector<Cp> cps = decode_utf8(text);
    const int n = static_cast<int>(cps.size());
    auto is_L = [&](int i) { return in_ranges(letter_ranges, cps[i].cp); };
    auto is_N = [&](int i) { return in_ranges(number_ranges, cps[i].cp); };
    auto is_S = [&](int i) { return is_space(cps[i].cp); };

    // Pre-decoupage : alternatives de la regex Qwen, dans l'ordre.
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|
    //  ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    std::vector<std::pair<int, int>> chunks;  // [debut, fin) en codepoints
    static const char* contractions[] = {"'re", "'ve", "'ll",
                                         "'s",  "'t",  "'m",  "'d"};
    int i = 0;
    while (i < n) {
        int end = -1;
        // 1. Contractions anglaises (insensible a la casse).
        if (cps[i].cp == '\'') {
            for (const char* c : contractions) {
                int len = static_cast<int>(std::strlen(c));
                if (i + len > n) continue;
                bool match = true;
                for (int k = 1; k < len; ++k) {
                    uint32_t cp = cps[i + k].cp;
                    if (cp >= 'A' && cp <= 'Z') cp += 32;
                    if (cp != static_cast<uint32_t>(c[k])) { match = false; break; }
                }
                if (match) { end = i + len; break; }
            }
        }
        // 2. [^\r\n\p{L}\p{N}]? \p{L}+
        if (end < 0) {
            int j = i;
            if (cps[j].cp != '\r' && cps[j].cp != '\n' && !is_L(j) && !is_N(j))
                ++j;
            int k = j;
            while (k < n && is_L(k)) ++k;
            if (k > j) end = k;
        }
        // 3. \p{N} (un chiffre a la fois)
        if (end < 0 && is_N(i)) end = i + 1;
        // 4. ?[^\s\p{L}\p{N}]+[\r\n]*
        if (end < 0) {
            int j = i;
            if (cps[j].cp == ' ') ++j;
            int k = j;
            while (k < n && !is_S(k) && !is_L(k) && !is_N(k)) ++k;
            if (k > j) {
                while (k < n && (cps[k].cp == '\r' || cps[k].cp == '\n')) ++k;
                end = k;
            }
        }
        // 5. \s*[\r\n]+
        if (end < 0) {
            int k = i;
            while (k < n && is_S(k)) ++k;
            int j = k;
            while (j > i && cps[j - 1].cp != '\r' && cps[j - 1].cp != '\n') --j;
            // Le match doit se terminer par un \r/\n et etre maximal :
            // \s* gourmand puis [\r\n]+ ; on prend le plus long prefixe
            // d'espaces se terminant par \r ou \n.
            if (j > i) end = k;  // tous les espaces si le dernier bloc finit par \n
            // Correction : si des espaces suivent le dernier \n, ils ne
            // font pas partie de ce match (regex backtracke \s*).
            if (end > 0) {
                int e = end;
                while (e > i && cps[e - 1].cp != '\r' && cps[e - 1].cp != '\n')
                    --e;
                if (e > i) end = e;
                else end = -1;
            }
        }
        // 6. \s+(?!\S) : espaces non suivis d'un non-espace
        // 7. \s+
        if (end < 0) {
            int k = i;
            while (k < n && is_S(k)) ++k;
            if (k > i) {
                if (k == n) end = k;                 // fin de texte
                else if (k - i >= 2) end = k - 1;    // laisse le dernier
                else end = k;                        // alternative 7
            }
        }
        if (end <= i) end = i + 1;  // securite, ne devrait pas arriver
        chunks.emplace_back(i, end);
        i = end;
    }

    // BPE par chunk : symboles initiaux = octets (byte-level).
    std::vector<int> ids;
    for (auto [a, b] : chunks) {
        size_t byte_a = cps[a].byte_pos;
        size_t byte_b = cps[b - 1].byte_pos + cps[b - 1].byte_len;
        ids.clear();
        for (size_t k = byte_a; k < byte_b; ++k)
            ids.push_back(static_cast<int>(
                byte_to_id[static_cast<uint8_t>(text[k])]));
        while (ids.size() > 1) {
            uint32_t best_rank = UINT32_MAX;
            for (size_t k = 0; k + 1 < ids.size(); ++k) {
                auto it = merge_rank.find(
                    (static_cast<uint64_t>(static_cast<uint32_t>(ids[k])) << 32) |
                    static_cast<uint32_t>(ids[k + 1]));
                if (it != merge_rank.end() && it->second < best_rank)
                    best_rank = it->second;
            }
            if (best_rank == UINT32_MAX) break;
            std::vector<int> next;
            next.reserve(ids.size());
            for (size_t k = 0; k < ids.size();) {
                if (k + 1 < ids.size()) {
                    auto it = merge_rank.find(
                        (static_cast<uint64_t>(static_cast<uint32_t>(ids[k])) << 32) |
                        static_cast<uint32_t>(ids[k + 1]));
                    if (it != merge_rank.end() && it->second == best_rank) {
                        next.push_back(static_cast<int>(merge_result[best_rank]));
                        k += 2;
                        continue;
                    }
                }
                next.push_back(ids[k]);
                ++k;
            }
            ids.swap(next);
        }
        out.insert(out.end(), ids.begin(), ids.end());
    }
}

std::vector<int> Tokenizer::encode(const std::string& text) const {
    std::vector<int> out;
    size_t pos = 0, seg_start = 0;
    while (pos < text.size()) {
        bool matched = false;
        for (auto& [literal, id] : specials) {
            if (text.compare(pos, literal.size(), literal) == 0) {
                if (pos > seg_start)
                    encode_segment(text.substr(seg_start, pos - seg_start), out);
                out.push_back(id);
                pos += literal.size();
                seg_start = pos;
                matched = true;
                break;
            }
        }
        if (!matched) ++pos;
    }
    if (seg_start < text.size())
        encode_segment(text.substr(seg_start), out);
    return out;
}

std::string StreamDecoder::push(int id) {
    pending += tok.decode_id(id);
    // N'emettre que jusqu'a la derniere sequence UTF-8 complete.
    size_t i = 0, last_complete = 0;
    while (i < pending.size()) {
        uint8_t c = static_cast<uint8_t>(pending[i]);
        int len = (c < 0x80) ? 1 : (c >> 5) == 0x6 ? 2
                  : (c >> 4) == 0xE ? 3 : (c >> 3) == 0x1E ? 4 : 1;
        if (i + len > pending.size()) break;
        bool ok = true;
        for (int k = 1; k < len; ++k)
            if ((static_cast<uint8_t>(pending[i + k]) >> 6) != 0x2) ok = false;
        i += ok ? len : 1;
        last_complete = i;
    }
    std::string emit = pending.substr(0, last_complete);
    pending.erase(0, last_complete);
    return emit;
}

std::string StreamDecoder::flush() {
    std::string s = pending;
    pending.clear();
    return s;
}

}  // namespace ialocal
