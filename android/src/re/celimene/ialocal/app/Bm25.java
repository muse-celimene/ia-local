package re.celimene.ialocal.app;

import java.text.Normalizer;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * RAG lexical BM25 maison, aucune dependance.
 * Documents decoupes en extraits ~600 caracteres avec
 * recouvrement, index inverse en memoire, recherche top-N.
 * Logique pure (aucun Android) : testable hors appareil.
 */
public final class Bm25 {

    public static final int CHUNK_CHARS = 600;
    public static final int CHUNK_OVERLAP = 100;
    public static final int MAX_CHUNKS = 20000;

    public static final class Chunk {
        public final String source;
        public final String text;
        final Map<String, Integer> tf = new HashMap<String, Integer>();
        int length;
        Chunk(String source, String text) {
            this.source = source;
            this.text = text;
        }
    }

    public static final class Hit {
        public final Chunk chunk;
        public final double score;
        Hit(Chunk chunk, double score) {
            this.chunk = chunk;
            this.score = score;
        }
    }

    private final List<Chunk> chunks = new ArrayList<Chunk>();
    private final Map<String, Integer> docFreq =
            new HashMap<String, Integer>();
    private double avgLength = 0;

    private static final Set<String> STOP = new HashSet<String>();
    static {
        String[] words = {
            "le", "la", "les", "de", "des", "du", "un", "une", "et",
            "est", "en", "a", "au", "aux", "que", "qui", "dans",
            "pour", "pas", "sur", "par", "avec", "ce", "cette",
            "il", "elle", "on", "se", "ne", "je", "tu", "nous",
            "vous", "ils", "elles", "son", "sa", "ses", "leur",
            "mais", "ou", "donc", "car", "si", "comme", "plus",
            "the", "of", "and", "to", "in", "is", "for"
        };
        for (String w : words) STOP.add(w);
    }

    /** Minuscules, accents retires, tokens alphanumeriques >= 2. */
    public static List<String> tokenize(String text) {
        List<String> out = new ArrayList<String>();
        for (String tok : tokenizeRaw(text))
            if (!STOP.contains(tok)) out.add(tok);
        return out;
    }

    /** Tokens normalises sans retrait des mots-outils (v2.2 :
     * detection des questions de capacite « sais tu »...). */
    public static List<String> tokenizeRaw(String text) {
        List<String> out = new ArrayList<String>();
        if (text == null) return out;
        String norm = Normalizer.normalize(text.toLowerCase(Locale.FRANCE),
                Normalizer.Form.NFD).replaceAll("\\p{M}+", "");
        for (String tok : norm.split("[^a-z0-9]+")) {
            if (tok.length() >= 2) out.add(tok);
        }
        return out;
    }

    /** Decoupage ~600 caracteres, recouvrement 100, coupe aux espaces. */
    public static List<String> chunkText(String text) {
        List<String> out = new ArrayList<String>();
        if (text == null) return out;
        String t = text.trim();
        int n = t.length();
        int start = 0;
        while (start < n && out.size() < MAX_CHUNKS) {
            int end = Math.min(n, start + CHUNK_CHARS);
            if (end < n) {
                int cut = t.lastIndexOf(' ', end);
                if (cut > start + CHUNK_CHARS / 2) end = cut;
            }
            String piece = t.substring(start, end).trim();
            if (!piece.isEmpty()) out.add(piece);
            if (end >= n) break;
            start = Math.max(start + 1, end - CHUNK_OVERLAP);
        }
        return out;
    }

    public void clear() {
        chunks.clear();
        docFreq.clear();
        avgLength = 0;
    }

    public void addDocument(String source, String text) {
        for (String piece : chunkText(text)) {
            if (chunks.size() >= MAX_CHUNKS) return;
            Chunk c = new Chunk(source, piece);
            for (String tok : tokenize(piece)) {
                Integer v = c.tf.get(tok);
                c.tf.put(tok, v == null ? 1 : v + 1);
                c.length++;
            }
            if (c.length == 0) continue;
            for (String tok : c.tf.keySet()) {
                Integer v = docFreq.get(tok);
                docFreq.put(tok, v == null ? 1 : v + 1);
            }
            chunks.add(c);
        }
        long total = 0;
        for (Chunk c : chunks) total += c.length;
        avgLength = chunks.isEmpty() ? 0 : (double) total / chunks.size();
    }

    public int chunkCount() { return chunks.size(); }

    /** BM25 classique k1=1.2, b=0.75. Top-N, score > 0. */
    public List<Hit> search(String query, int topN) {
        List<Hit> hits = new ArrayList<Hit>();
        if (chunks.isEmpty() || topN <= 0) return hits;
        Set<String> terms = new HashSet<String>(tokenize(query));
        if (terms.isEmpty()) return hits;
        double k1 = 1.2, b = 0.75;
        int n = chunks.size();
        for (Chunk c : chunks) {
            double score = 0;
            for (String term : terms) {
                Integer tfBox = c.tf.get(term);
                if (tfBox == null) continue;
                int tf = tfBox;
                int df = docFreq.containsKey(term) ? docFreq.get(term) : 0;
                double idf = Math.log(1.0 + (n - df + 0.5) / (df + 0.5));
                double denom = tf + k1 * (1 - b + b * c.length
                        / Math.max(1.0, avgLength));
                score += idf * tf * (k1 + 1) / denom;
            }
            if (score > 0) hits.add(new Hit(c, score));
        }
        Collections.sort(hits, new Comparator<Hit>() {
            @Override public int compare(Hit x, Hit y) {
                return Double.compare(y.score, x.score);
            }
        });
        if (hits.size() > topN) return new ArrayList<Hit>(hits.subList(0, topN));
        return hits;
    }

    /** Recouvrement lexical demande/skill, pour selection auto. */
    public static double overlapScore(String query, String document) {
        Set<String> q = new HashSet<String>(tokenize(query));
        if (q.isEmpty()) return 0;
        Set<String> d = new HashSet<String>(tokenize(document));
        int common = 0;
        for (String t : q) if (d.contains(t)) common++;
        return (double) common / q.size();
    }
}
