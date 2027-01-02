package re.celimene.ialocal.app;

import java.util.HashSet;
import java.util.List;
import java.util.Set;

/**
 * Selection automatique de skill, logique pure testable hors
 * appareil. v2.2 : beaucoup plus stricte qu'en v2.0/v2.1.
 *
 * Fait appareil 2027-01-02 : « sais tu calculer » avait
 * selectionne webapp-monopage.md (recouvrement 0,5 sur le seul
 * mot « calculer » present dans le corps du skill) et le modele
 * avait repondu par une page HTML au lieu de repondre.
 *
 * Regles :
 * - score sur le nom + l'en-tete du skill (400 premiers
 *   caracteres : titre/description), pas tout le corps, pour
 *   eviter les faux positifs des exemples et garde-fous ;
 * - seuil 0,5 et au moins 2 mots communs ;
 * - le meilleur doit depasser le deuxieme (pas d'egalite) ;
 * - un skill « action » (webapp, HTML, application, outil...)
 *   exige un mot declencheur fort dans la demande ;
 * - une question de capacite (« sais tu », « peux tu »,
 *   « quelles sont »...) ne declenche jamais un skill action :
 *   on repond a la question, on ne produit pas son format ;
 * - correction verificateur 2027-01-02 : la formulation longue
 *   reelle « realisons une petite webapp monopage realisant une
 *   calculatrice scientifique, tu es libre d'utiliser les
 *   langages de script que tu veux » scorait 0,235 (denominateur
 *   dilue par les mots sans rapport, calculatrice != calculateur
 *   de l'en-tete). Deux correctifs, sans rouvrir les faux
 *   positifs : normalisation morphologique simple (famille
 *   calcul*, pluriels) et critere declencheur fort distinct du
 *   score dilue : un skill action non-capacite avec declencheur
 *   et au moins 2 correspondances fortes (mot du nom ou
 *   declencheur present dans nom/en-tete) est selectionne meme
 *   si la demande longue dilue le score. « sais tu calculer »,
 *   « calcule log(2) » et « peux tu faire une webapp » restent
 *   exclus (capacite, ou une seule correspondance forte).
 * La selection manuelle et le mode « aucun » restent prioritaires
 * et sont geres par l'appelant.
 */
public final class SkillSelect {

    public static final double THRESHOLD = 0.5;
    public static final int MIN_COMMON = 2;
    public static final int HEAD_CHARS = 400;

    private static final Set<String> ACTION_TRIGGERS =
            new HashSet<String>();
    private static final Set<String> ACTION_MARKERS =
            new HashSet<String>();
    static {
        String[] triggers = {
            "webapp", "html", "page", "application", "app",
            "outil", "calculatrice", "calculateur", "interface",
            "site", "formulaire", "script", "code"
        };
        for (String w : triggers) ACTION_TRIGGERS.add(w);
        String[] markers = {
            "webapp", "html", "application", "outil", "page",
            "calculatrice", "interface", "monopage"
        };
        for (String w : markers) ACTION_MARKERS.add(w);
    }

    private SkillSelect() { }

    /** Question de capacite : on demande si le modele sait faire. */
    public static boolean isCapabilityQuestion(String query) {
        List<String> raw = Bm25.tokenizeRaw(query);
        for (int i = 0; i + 1 < raw.size(); i++) {
            String a = raw.get(i), b = raw.get(i + 1);
            if ((a.equals("sais") || a.equals("peux")
                    || a.equals("peut") || a.equals("pouvez")
                    || a.equals("savez")) && b.equals("tu"))
                return true;
            if ((a.equals("quelles") || a.equals("quels")
                    || a.equals("quelle") || a.equals("quel"))
                    && (b.equals("sont") || b.equals("est")))
                return true;
            if (a.equals("que") && (b.equals("sais")
                    || b.equals("peux")))
                return true;
        }
        return raw.contains("capable") || raw.contains("competences")
                || raw.contains("competence");
    }

    /** Skill d'action : produit un artefact (page, outil, code). */
    public static boolean isActionSkill(String name, String text) {
        Set<String> toks = new HashSet<String>(
                Bm25.tokenize(name + " " + head(text)));
        for (String m : ACTION_MARKERS)
            if (toks.contains(m)) return true;
        return false;
    }

    public static boolean hasActionTrigger(String query) {
        for (String t : Bm25.tokenize(query))
            if (ACTION_TRIGGERS.contains(t)) return true;
        return false;
    }

    /**
     * Normalisation morphologique simple, selection uniquement
     * (le RAG BM25 garde ses tokens exacts) : famille calcul*
     * (calculatrice/calculateur/calculer/calcul -> calcul) et
     * pluriel final -s/-x retire si le mot fait plus de
     * 3 caracteres (applications -> application, reponses ->
     * reponse, competences -> competence).
     */
    static String stem(String t) {
        if (t.startsWith("calcul")) return "calcul";
        if (t.length() > 3 && (t.endsWith("s") || t.endsWith("x")))
            return t.substring(0, t.length() - 1);
        return t;
    }

    private static Set<String> stemSet(List<String> toks) {
        Set<String> out = new HashSet<String>();
        for (String t : toks) out.add(stem(t));
        return out;
    }

    private static String head(String text) {
        if (text == null) return "";
        return text.length() <= HEAD_CHARS
                ? text : text.substring(0, HEAD_CHARS);
    }

    /**
     * Index du skill auto-selectionne, ou -1. names/texts
     * paralleles, dans l'ordre de la bibliotheque.
     */
    public static int pickAuto(String query, List<String> names,
                               List<String> texts) {
        Set<String> qRaw = new HashSet<String>(Bm25.tokenize(query));
        Set<String> q = stemSet(Bm25.tokenize(query));
        if (q.size() < MIN_COMMON) return -1;
        boolean capability = isCapabilityQuestion(query);
        boolean trigger = hasActionTrigger(query);
        int bestIdx = -1;
        double best = 0, second = 0;
        boolean bestStrong = false;
        for (int i = 0; i < names.size(); i++) {
            String name = names.get(i);
            String text = i < texts.size() ? texts.get(i) : "";
            boolean action = isActionSkill(name, text);
            if (action && (capability || !trigger))
                continue;
            Set<String> d = stemSet(
                    Bm25.tokenize(name + " " + head(text)));
            Set<String> nameToks = stemSet(Bm25.tokenize(name));
            int common = 0;
            int strong = 0;
            double num = 0, den = 0;
            for (String t : q) {
                boolean isTrigger = false;
                for (String r : qRaw)
                    if (stem(r).equals(t)
                            && ACTION_TRIGGERS.contains(r))
                        isTrigger = true;
                boolean strongTok = nameToks.contains(t) || isTrigger;
                double w = strongTok ? 2.0 : 1.0;
                den += w;
                if (d.contains(t)) {
                    common++; num += w;
                    if (strongTok) strong++;
                }
            }
            if (common < MIN_COMMON) continue;
            double score = den > 0 ? num / den : 0;
            // Critere declencheur fort, distinct du score dilue :
            // demande longue explicite d'artefact (declencheur +
            // >= 2 correspondances fortes, hors capacite) passe
            // meme si les mots sans rapport diluent le score
            // sous le seuil (cas reel 0,235). Une seule
            // correspondance forte ne suffit jamais : « calcule
            // log(2) » (calcul seul) reste hors webapp.
            boolean strongCriterion = action && trigger
                    && !capability && strong >= 2;
            if (!strongCriterion && score < THRESHOLD) {
                if (score > second) second = score;
                continue;
            }
            // Candidat retenu : le critere fort prime sur le
            // score, puis le meilleur score, egalite = aucun.
            if (bestIdx < 0
                    || (strongCriterion && !bestStrong)
                    || (strongCriterion == bestStrong
                            && score > best)) {
                if (bestIdx >= 0 && !bestStrong)
                    second = Math.max(second, best);
                best = score; bestIdx = i;
                bestStrong = strongCriterion;
            } else if (!bestStrong && score > second) {
                second = score;
            } else if (bestStrong && strongCriterion
                    && score == best) {
                second = score;  // egalite forte : aucun
            }
        }
        if (bestIdx >= 0 && (bestStrong || best > second))
            return bestIdx;
        return -1;
    }
}
