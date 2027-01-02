package re.celimene.ialocal.app;

import java.text.Normalizer;
import java.util.List;
import java.util.Locale;

/**
 * Reglages labo v2.3 et commandes explicites, logique pure
 * testable hors appareil. Demande utilisateur 2027-01-02 :
 * savoir si Luth utilise skills/documents quand on le lui dit,
 * et pouvoir modifier prompt systeme, temperature et autres
 * parametres dans une version de test.
 */
public final class Lab {

    public static final String DEFAULT_SYSTEM =
            "Tu es un assistant utile, concis et en français.";
    public static final int SYSTEM_MAX_CHARS = 2000;

    public static final float TEMP_DEFAULT = 0.7f;
    public static final float TEMP_MIN = 0f, TEMP_MAX = 1.5f;
    public static final float TOP_P_DEFAULT = 0.8f;
    public static final float TOP_P_MIN = 0f, TOP_P_MAX = 1f;
    public static final int TOP_K_DEFAULT = 20;
    public static final int TOP_K_MIN = 0, TOP_K_MAX = 100;
    // Intensite anti-repetition : 0 = penalites off (le filet
    // anti-boucle natif reste actif), 1 = reglages v2.1 valides,
    // 2 = double. Bornee pour ne pas detruire le francais.
    public static final float REP_DEFAULT = 1f;
    public static final float REP_MIN = 0f, REP_MAX = 2f;
    public static final int MAX_TOKENS_DEFAULT = 384;
    public static final int MAX_TOKENS_MIN = 64;
    public static final int MAX_TOKENS_MAX = 1024;

    private Lab() { }

    public static float clamp(float v, float lo, float hi, float def) {
        if (Float.isNaN(v) || Float.isInfinite(v)) return def;
        return Math.max(lo, Math.min(hi, v));
    }

    public static int clamp(int v, int lo, int hi) {
        return Math.max(lo, Math.min(hi, v));
    }

    /** Parse decimal francais ou anglais, repli sur defaut. */
    public static float parseFloat(String s, float def) {
        if (s == null) return def;
        try {
            return Float.parseFloat(s.trim().replace(',', '.'));
        } catch (Exception e) {
            return def;
        }
    }

    public static int parseInt(String s, int def) {
        if (s == null) return def;
        try {
            return Integer.parseInt(s.trim());
        } catch (Exception e) {
            return def;
        }
    }

    /** Prompt systeme borne, jamais vide (defaut si vide). */
    public static String cleanSystem(String s) {
        if (s == null) return DEFAULT_SYSTEM;
        String t = s.trim();
        if (t.isEmpty()) return DEFAULT_SYSTEM;
        return t.length() <= SYSTEM_MAX_CHARS
                ? t : t.substring(0, SYSTEM_MAX_CHARS);
    }

    /** Minuscules sans accents, ponctuation -> espaces. */
    public static String fold(String s) {
        if (s == null) return "";
        String n = Normalizer.normalize(s, Normalizer.Form.NFD)
                .replaceAll("\\p{M}", "")
                .toLowerCase(Locale.FRANCE);
        return n.replaceAll("[^a-z0-9]+", " ").trim()
                .replaceAll(" +", " ");
    }

    /** Commande explicite detectee dans le message. */
    public static final class Command {
        public boolean forceSkillAuto;
        public String forcedSkillName;  // nom demande, ou null
        public boolean forceRag;
        public boolean any() {
            return forceSkillAuto || forcedSkillName != null
                    || forceRag;
        }
    }

    /**
     * « utilise tes skills », « utilise le skill X »,
     * « utilise tes documents », « cherche dans tes documents ».
     * Insensible aux accents/casse. Sans commande, tout est
     * faux : comportement v2.2 inchange.
     */
    public static Command parseCommand(String query) {
        Command c = new Command();
        String q = " " + fold(query) + " ";
        if (q.contains(" utilise tes skills ")
                || q.contains(" utilise tes skill ")
                || q.contains(" utilise un skill ")
                || q.contains(" utilise le skill ")
                || q.contains(" applique tes skills ")
                || q.contains(" applique le skill ")) {
            // Nom eventuel apres « skill » : mots suivants,
            // jusqu'a un mot de liaison courant.
            String[] toks = q.trim().split(" ");
            for (int i = 0; i + 1 < toks.length; i++) {
                if (toks[i].equals("skill")
                        || toks[i].equals("skills")) {
                    StringBuilder name = new StringBuilder();
                    for (int j = i + 1; j < toks.length
                            && name.length() < 60; j++) {
                        String w = toks[j];
                        if (w.equals("pour") || w.equals("et")
                                || w.equals("puis")
                                || w.equals("ensuite")
                                || w.equals("stp")
                                || w.equals("merci")) break;
                        if (name.length() > 0) name.append(' ');
                        name.append(w);
                    }
                    String n = name.toString().trim();
                    // « utilise tes skills » sans nom propre :
                    // les mots restants sont la demande, pas un
                    // nom. On ne retient un nom que s'il suit
                    // « le skill » / « applique le skill ».
                    boolean named = i > 0
                            && (toks[i - 1].equals("le")
                                || toks[i - 1].equals("du"));
                    if (named && !n.isEmpty())
                        c.forcedSkillName = n;
                    break;
                }
            }
            if (c.forcedSkillName == null) c.forceSkillAuto = true;
        }
        if (q.contains(" utilise tes documents ")
                || q.contains(" utilise tes document ")
                || q.contains(" cherche dans tes documents ")
                || q.contains(" cherche dans tes document ")
                || q.contains(" utilise ta bibliotheque ")
                || q.contains(" cherche dans ta bibliotheque "))
            c.forceRag = true;
        return c;
    }

    /**
     * Skill nomme -> index dans la bibliotheque : correspondance
     * sur le nom replie (sans accents, separateurs espaces),
     * egalite ou inclusion. -1 si introuvable ou ambigu.
     */
    public static int findSkill(String wanted, List<String> names) {
        if (wanted == null || names == null) return -1;
        String w = fold(wanted);
        if (w.isEmpty()) return -1;
        int found = -1;
        for (int i = 0; i < names.size(); i++) {
            String n = fold(names.get(i)
                    .replaceAll("\\.(md|txt|markdown)$", ""));
            if (n.equals(w) || n.contains(w) || w.contains(n)) {
                if (found >= 0) return -1;  // ambigu
                found = i;
            }
        }
        return found;
    }

    /** Resume diagnostic d'un tour, affiche dans le chat. */
    public static String diagnostic(String skillName, int ragHits,
                                    int promptChars, float temp,
                                    float topP, int topK, float rep,
                                    int maxTokens) {
        return String.format(Locale.FRANCE,
                "[Diagnostic : skill=%s, extraits RAG=%d, "
                + "prompt injecte=%d car., temp=%.2f, top_p=%.2f, "
                + "top_k=%d, anti-rep=%.2f, max_tokens=%d]",
                skillName == null || skillName.isEmpty()
                        ? "aucun" : skillName,
                ragHits, promptChars, temp, topP, topK, rep,
                maxTokens);
    }
}
