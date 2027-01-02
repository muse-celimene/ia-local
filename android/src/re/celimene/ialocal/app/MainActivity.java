package re.celimene.ialocal.app;

import android.app.Activity;
import android.content.ClipData;
import android.content.Intent;
import android.content.IntentFilter;
import android.content.SharedPreferences;
import android.database.Cursor;
import android.net.Uri;
import android.os.BatteryManager;
import android.os.Bundle;
import android.provider.OpenableColumns;
import android.view.View;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;

/**
 * ia-local v2.5 persistance, skills guides, synthese de contexte : chat 100 % local avec Luth-1.7B Q4,
 * memoire locale (bibliotheque SAF, RAG BM25, skills Markdown,
 * creation de skill validee par l'utilisateur), anti-repetition
 * natif, selection auto de skill stricte (SkillSelect),
 * reglages labo persistants (prompt systeme, temperature,
 * top_p/top_k, intensite anti-repetition, max tokens),
 * commandes explicites « utilise tes skills/documents » et
 * diagnostic par tour (Lab). v2.4 : navigation par onglets
 * Chat | Bibliotheque | Reglages, chat prioritaire plein ecran,
 * reponse en streaming visible, diagnostic replie sous la
 * reponse, compteur « reponse : N tokens » (prompt non compte).
 *
 * Aucune permission : le pack modele (1,08 Go) est choisi par
 * l'utilisateur via le Storage Access Framework
 * (ACTION_OPEN_DOCUMENT, selection multiple), soit en un seul
 * fichier, soit en 5 parties de 256 Mio max
 * (luth-1.7b-q4.ialocal.part00 a part04) reassemblees en flux.
 * Dans les deux cas : copie en stockage interne, verification
 * des tailles exactes puis du SHA-256 final avant tout
 * chargement. Le tokenizer est un
 * asset extrait au premier lancement. Generation native sur thread
 * d'arriere-plan, streaming token par token, annulable.
 */
public class MainActivity extends Activity {

    static {
        System.loadLibrary("ialocal");
    }

    private static final int REQ_PACK = 1;
    private static final int REQ_DOCS = 2;
    private static final int REQ_SKILLS = 3;
    // Budgets prompt : contexte 2048 tokens, prefill cher a
    // ~2,8 tok/s. Extraits et skill bornes en caracteres.
    private static final int RAG_TOP = 3;
    private static final int RAG_BUDGET_CHARS = 2400;
    private static final int SKILL_BUDGET_CHARS = 3000;
    // Selection auto de skill : SkillSelect (seuil 0,5, >= 2 mots
    // communs, declencheur fort pour les skills action, jamais
    // sur une question de capacite). v2.2 apres le faux positif
    // « sais tu calculer » -> webapp sur le Galaxy.
    private static final long PACK_SIZE = 1075796352L;
    private static final String PACK_SHA256 =
            "6e11065e0ab07bf595d65decf996fd47dcd810967769b392da405f61fa328f40";
    private static final String PACK_NAME = "luth-1.7b-q4.ialocal";
    // Decoupage livraison : 4 parties de 256 Mio + une derniere.
    // 4 * 268435456 + 2054528 = 1075796352 = PACK_SIZE.
    private static final int PART_COUNT = 5;
    private static final long PART_SIZE = 268435456L;
    private static final long LAST_PART_SIZE = 2054528L;
    // v2.1 : plafond reduit 512 -> 384 (boucle Galaxy du
    // 2027-01-02 : 239 tokens de motif repete). La creation de
    // skill garde 512 pour ne pas tronquer un brouillon
    // Markdown structure.
    private static final int MAX_TOKENS = Lab.MAX_TOKENS_DEFAULT;
    private static final int SKILL_MAX_TOKENS = 512;
    // Synthese en session neuve : contexte 2048 tokens. Extrait
    // borne a 3600 caracteres + instruction (~350) + sortie 384
    // tokens : marge meme a ~2,5 caracteres/token. L'ancien
    // extrait de 6000 caracteres dans une session deja pleine
    // garantissait « contexte plein » sur les longues
    // conversations.
    private static final int SYNTH_TAIL_CHARS = 3600;
    private static final int SYNTH_MAX_TOKENS = 384;
    // Tokenizer versionne par empreinte : un asset mis a jour dans
    // un nouvel APK ne reutilise jamais l'ancien fichier extrait,
    // et tout fichier extrait est verifie taille + SHA-256.
    private static final long TOKENIZER_SIZE = 3407605L;
    private static final String TOKENIZER_SHA256 =
            "a81bd33f4c91f5c9bce847135a459a574a92168e356abd067fa9c2907069a3ce";
    private static final String TOKENIZER_NAME =
            "tokenizer-a81bd33f.bin";

    private native String nativeLoad(String packPath, String tokPath);
    private native String nativeGenerate(String prompt, int maxTokens);
    // Reglages labo v2.3 : null si OK. Un changement de prompt
    // systeme reinitialise le KV natif (l'ancien systeme y est
    // deja prefill).
    private native String nativeSetParams(String systemPrompt,
            float temperature, float topP, int topK,
            float repetitionIntensity);
    private native void nativeStop();
    private native String nativeReset();

    private TextView statusView;
    private TextView libraryStatusView;
    private TextView settingsStatusView;
    private LinearLayout chatPage;
    private LinearLayout libraryPage;
    private LinearLayout settingsPage;
    private Button chatTabButton;
    private Button libraryTabButton;
    private Button settingsTabButton;
    private EditText skillSubjectView;
    private TextView chatView;
    private ScrollView chatScroll;
    private EditText promptView;
    private Button chooseButton;
    private Button sendButton;
    private Button stopButton;
    private Button resetButton;
    private Button docsButton;
    private Button skillsButton;
    private Button skillModeButton;
    private Button deleteButton;
    private Button createSkillButton;
    private Button saveSkillButton;
    private Button testSkillButton;
    private Button synthesizeButton;
    private Button saveContextButton;
    private CheckBox contextCheck;
    private EditText contextView;
    private volatile boolean pendingContext = false;
    // Memoire modele (KV) vide : vrai au demarrage/restauration,
    // apres reset et apres synthese (session neuve), faux des
    // qu'une generation normale a rempli le KV.
    private volatile boolean modelMemoryEmpty = true;
    private boolean restoredConversation = false;
    private int currentTab = 0;
    private CheckBox ragCheck;
    private TextView libraryView;
    private EditText draftView;
    // Reglages labo v2.3, persistés SharedPreferences.
    private EditText systemView;
    private EditText tempView;
    private EditText topPView;
    private EditText topKView;
    private EditText repView;
    private EditText maxTokensView;
    private Button applyLabButton;
    private Button resetLabButton;
    private volatile String labSystem = Lab.DEFAULT_SYSTEM;
    private volatile float labTemp = Lab.TEMP_DEFAULT;
    private volatile float labTopP = Lab.TOP_P_DEFAULT;
    private volatile int labTopK = Lab.TOP_K_DEFAULT;
    private volatile float labRep = Lab.REP_DEFAULT;
    private volatile int labMaxTokens = Lab.MAX_TOKENS_DEFAULT;
    private Library library;
    private final Bm25 bm25 = new Bm25();
    // -2 = auto, -1 = aucun, >=0 = index skill manuel.
    private volatile int skillMode = -2;
    private volatile String activeSkillName = "";
    private final StringBuilder capture = new StringBuilder();
    private volatile boolean capturing = false;

    // Etat partage UI / threads d'arriere-plan : volatile pour la
    // visibilite, stateLock pour les transitions check-then-set
    // (envoi, choix du pack, chargement) sans course.
    private final Object stateLock = new Object();
    private volatile boolean busy = false;     // copie ou generation
    private volatile boolean loading = false;  // verification/chargement
    private volatile boolean modelReady = false;
    private volatile boolean generating = false;  // Stop actif seulement la

    /** Appele par le natif (thread d'arriere-plan) a chaque morceau. */
    public void onToken(final String piece) {
        if (capturing) {
            synchronized (capture) { capture.append(piece); }
        }
        runOnUiThread(new Runnable() {
            @Override public void run() {
                chatView.append(piece);
                scrollToBottom();
            }
        });
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        library = new Library(getFilesDir());
        loadLabPrefs();
        loadStatePrefs();

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        int pad = (int) (12 * getResources().getDisplayMetrics().density);
        root.setPadding(pad, pad, pad, pad);

        // Onglets en haut : Chat prioritaire et par defaut.
        LinearLayout tabs = new LinearLayout(this);
        tabs.setOrientation(LinearLayout.HORIZONTAL);
        chatTabButton = tabButton(tabs, "Chat", 0);
        libraryTabButton = tabButton(tabs, "Bibliotheque", 1);
        settingsTabButton = tabButton(tabs, "Reglages", 2);
        root.addView(tabs);

        LinearLayout pages = new LinearLayout(this);
        pages.setOrientation(LinearLayout.VERTICAL);
        root.addView(pages, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));

        // ---- Onglet Chat : conversation presque plein ecran,
        // message + Envoyer/Stop toujours visibles en bas.
        chatPage = new LinearLayout(this);
        chatPage.setOrientation(LinearLayout.VERTICAL);
        statusView = new TextView(this);
        statusView.setText("ia-local v2.5 — verification du pack...");
        statusView.setTextSize(13);
        statusView.setSingleLine(true);
        statusView.setEllipsize(
                android.text.TextUtils.TruncateAt.END);
        chatPage.addView(statusView);
        chatView = new TextView(this);
        chatView.setTextSize(16);
        chatView.setTextIsSelectable(true);
        chatScroll = new ScrollView(this);
        chatScroll.setFillViewport(true);
        chatScroll.addView(chatView);
        chatPage.addView(chatScroll, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));
        promptView = new EditText(this);
        promptView.setHint("Votre message...");
        promptView.setMinLines(1);
        promptView.setMaxLines(4);
        chatPage.addView(promptView);
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        sendButton = new Button(this);
        sendButton.setText("Envoyer");
        sendButton.setEnabled(false);
        sendButton.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) { send(); }
        });
        row.addView(sendButton, new LinearLayout.LayoutParams(
                0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        stopButton = new Button(this);
        stopButton.setText("Stop");
        stopButton.setEnabled(false);
        stopButton.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) { nativeStop(); }
        });
        row.addView(stopButton);
        resetButton = new Button(this);
        resetButton.setText("Nouvelle conversation");
        resetButton.setEnabled(false);
        resetButton.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) {
                synchronized (stateLock) {
                    if (busy || loading || !modelReady) return;
                }
                String err = nativeReset();
                if (err == null) {
                    modelMemoryEmpty = true;
                    restoredConversation = false;
                    chatView.setText("");
                    pendingContext = contextCheck.isChecked()
                            && hasContext();
                    saveState();
                    setStatus("Nouvelle conversation : KV vide."
                            + (pendingContext
                                ? " contexte.md sera injecte au"
                                  + " premier message." : "")
                            + " " + battery());
                } else {
                    setStatus("Reset refuse : " + err);
                }
            }
        });
        row.addView(resetButton);
        chatPage.addView(row);
        pages.addView(chatPage, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.MATCH_PARENT));

        // ---- Onglet Bibliotheque : docs/skills, RAG, creation.
        libraryPage = new LinearLayout(this);
        libraryPage.setOrientation(LinearLayout.VERTICAL);
        libraryStatusView = new TextView(this);
        libraryStatusView.setTextSize(13);
        libraryPage.addView(libraryStatusView);
        LinearLayout libRow = new LinearLayout(this);
        libRow.setOrientation(LinearLayout.HORIZONTAL);
        docsButton = new Button(this);
        docsButton.setText("Importer docs");
        docsButton.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) { chooseTexts(REQ_DOCS); }
        });
        libRow.addView(docsButton);
        skillsButton = new Button(this);
        skillsButton.setText("Importer skills");
        skillsButton.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) { chooseTexts(REQ_SKILLS); }
        });
        libRow.addView(skillsButton);
        deleteButton = new Button(this);
        deleteButton.setText("Supprimer dernier");
        deleteButton.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) { deleteLast(); }
        });
        libRow.addView(deleteButton);
        libraryPage.addView(libRow);
        LinearLayout ragRow = new LinearLayout(this);
        ragRow.setOrientation(LinearLayout.HORIZONTAL);
        ragCheck = new CheckBox(this);
        ragCheck.setText("RAG bibliotheque");
        ragCheck.setChecked(savedRag);
        ragCheck.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) { saveState(); }
        });
        ragRow.addView(ragCheck);
        skillModeButton = new Button(this);
        skillModeButton.setText(skillModeLabel());
        skillModeButton.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) { cycleSkillMode(); }
        });
        ragRow.addView(skillModeButton);
        libraryPage.addView(ragRow);
        libraryView = new TextView(this);
        libraryView.setTextSize(13);
        libraryPage.addView(libraryView);
        skillSubjectView = new EditText(this);
        skillSubjectView.setHint("Sujet du skill a creer...");
        libraryPage.addView(skillSubjectView);
        LinearLayout skillRow = new LinearLayout(this);
        skillRow.setOrientation(LinearLayout.HORIZONTAL);
        createSkillButton = new Button(this);
        createSkillButton.setText("Creer un skill");
        createSkillButton.setEnabled(false);
        createSkillButton.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) { createSkill(); }
        });
        skillRow.addView(createSkillButton);
        saveSkillButton = new Button(this);
        saveSkillButton.setText("Enregistrer le skill");
        saveSkillButton.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) { saveSkillDraft(); }
        });
        skillRow.addView(saveSkillButton);
        libraryPage.addView(skillRow);
        draftView = new EditText(this);
        draftView.setHint("Brouillon de skill editable, enregistre "
                + "seulement apres votre validation...");
        draftView.setMinLines(3);
        draftView.setMaxLines(8);
        libraryPage.addView(draftView);
        testSkillButton = new Button(this);
        testSkillButton.setText("Tester le skill cree");
        testSkillButton.setEnabled(false);
        testSkillButton.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) { testSkillDraft(); }
        });
        libraryPage.addView(testSkillButton);
        TextView ctxTitle = new TextView(this);
        ctxTitle.setText("Synthese de contexte (contexte.md)");
        ctxTitle.setTextSize(15);
        libraryPage.addView(ctxTitle);
        contextCheck = new CheckBox(this);
        contextCheck.setText("Injecter contexte.md en nouvelle"
                + " conversation");
        contextCheck.setChecked(savedContextInject);
        contextCheck.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) {
                // Cocher avec un KV vide arme l'injection au
                // prochain message ; decocher la desarme.
                pendingContext = contextCheck.isChecked()
                        && modelMemoryEmpty && hasContext();
                saveState();
            }
        });
        libraryPage.addView(contextCheck);
        LinearLayout ctxRow = new LinearLayout(this);
        ctxRow.setOrientation(LinearLayout.HORIZONTAL);
        synthesizeButton = new Button(this);
        synthesizeButton.setText("Synthetiser le contexte");
        synthesizeButton.setEnabled(false);
        synthesizeButton.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) { synthesizeContext(); }
        });
        ctxRow.addView(synthesizeButton);
        saveContextButton = new Button(this);
        saveContextButton.setText("Enregistrer contexte.md");
        saveContextButton.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) { saveContext(); }
        });
        ctxRow.addView(saveContextButton);
        libraryPage.addView(ctxRow);
        contextView = new EditText(this);
        contextView.setHint("Synthese editable avant enregistrement"
                + " comme contexte.md...");
        contextView.setMinLines(3);
        contextView.setMaxLines(8);
        libraryPage.addView(contextView);
        ScrollView libraryScroll = new ScrollView(this);
        libraryScroll.addView(libraryPage);
        pages.addView(libraryScroll, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.MATCH_PARENT));

        // ---- Onglet Reglages : pack/modele + labo.
        settingsPage = new LinearLayout(this);
        settingsPage.setOrientation(LinearLayout.VERTICAL);
        TextView title = new TextView(this);
        title.setText("ia-local v2.5 — Luth-1.7B, memoire locale");
        title.setTextSize(18);
        settingsPage.addView(title);
        settingsStatusView = new TextView(this);
        settingsStatusView.setTextSize(13);
        settingsPage.addView(settingsStatusView);
        chooseButton = new Button(this);
        chooseButton.setText("Choisir le pack ou ses 5 parties");
        chooseButton.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) { choosePack(); }
        });
        settingsPage.addView(chooseButton);
        TextView help = new TextView(this);
        help.setText("Pack livre en 5 parties "
                + "luth-1.7b-q4.ialocal.part00 a part04 : "
                + "telechargez les 5, puis ici appui long sur la "
                + "premiere et selectionnez les 5 fichiers. "
                + "L'app les trie, verifie chaque taille, les "
                + "reassemble et controle le SHA-256 final. "
                + "Le pack entier en un seul fichier est aussi "
                + "accepte.");
        settingsPage.addView(help);
        TextView labTitle = new TextView(this);
        labTitle.setText("Reglages labo (prompt systeme, "
                + "temperature 0-1,5, top_p 0-1, top_k 0-100, "
                + "anti-repetition 0-2, max tokens 64-1024)");
        labTitle.setTextSize(13);
        settingsPage.addView(labTitle);
        systemView = new EditText(this);
        systemView.setHint("Prompt systeme");
        systemView.setMinLines(1);
        systemView.setMaxLines(3);
        systemView.setText(labSystem);
        settingsPage.addView(systemView);
        LinearLayout labRow1 = new LinearLayout(this);
        labRow1.setOrientation(LinearLayout.HORIZONTAL);
        tempView = labField(labRow1, "temp", labTemp);
        topPView = labField(labRow1, "top_p", labTopP);
        topKView = labField(labRow1, "top_k", labTopK);
        settingsPage.addView(labRow1);
        LinearLayout labRow2 = new LinearLayout(this);
        labRow2.setOrientation(LinearLayout.HORIZONTAL);
        repView = labField(labRow2, "anti-rep", labRep);
        maxTokensView = labField(labRow2, "max tokens",
                labMaxTokens);
        applyLabButton = new Button(this);
        applyLabButton.setText("Appliquer");
        applyLabButton.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) { applyLab(); }
        });
        labRow2.addView(applyLabButton);
        resetLabButton = new Button(this);
        resetLabButton.setText("Defauts");
        resetLabButton.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) { resetLab(); }
        });
        labRow2.addView(resetLabButton);
        settingsPage.addView(labRow2);
        ScrollView settingsScroll = new ScrollView(this);
        settingsScroll.addView(settingsPage);
        pages.addView(settingsScroll, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.MATCH_PARENT));

        setContentView(root);
        restoreState();
        showTab(currentTab);
        refreshLibrary();
        prepareModel();
    }

    private Button tabButton(LinearLayout tabs, String label,
                             final int index) {
        Button b = new Button(this);
        b.setText(label);
        b.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) { showTab(index); }
        });
        tabs.addView(b, new LinearLayout.LayoutParams(
                0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        return b;
    }

    /** Un seul onglet visible ; Chat (0) par defaut. */
    private void showTab(final int index) {
        currentTab = index;
        runOnUiThread(new Runnable() {
            @Override public void run() {
                chatPage.setVisibility(index == 0
                        ? View.VISIBLE : View.GONE);
                // Les pages Bibliotheque/Reglages sont dans un
                // ScrollView : on bascule le parent.
                ((View) libraryPage.getParent()).setVisibility(
                        index == 1 ? View.VISIBLE : View.GONE);
                ((View) settingsPage.getParent()).setVisibility(
                        index == 2 ? View.VISIBLE : View.GONE);
                chatTabButton.setEnabled(index != 0);
                libraryTabButton.setEnabled(index != 1);
                settingsTabButton.setEnabled(index != 2);
                if (index == 0) scrollToBottom();
            }
        });
    }

    private File packFile() {
        return new File(getFilesDir(), PACK_NAME);
    }

    private String battery() {
        Intent i = registerReceiver(null,
                new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
        if (i == null) return "";
        float temp = i.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0)
                / 10.0f;
        int level = i.getIntExtra(BatteryManager.EXTRA_LEVEL, -1);
        int scale = i.getIntExtra(BatteryManager.EXTRA_SCALE, 100);
        int pct = scale > 0 ? level * 100 / scale : -1;
        return String.format(Locale.FRANCE,
                "Batterie %.1f C, %d %%.", temp, pct);
    }

    private void setStatus(final String s) {
        runOnUiThread(new Runnable() {
            @Override public void run() {
                statusView.setText(s);
                if (libraryStatusView != null)
                    libraryStatusView.setText(s);
                if (settingsStatusView != null)
                    settingsStatusView.setText(s);
            }
        });
    }

    private void scrollToBottom() {
        chatScroll.post(new Runnable() {
            @Override public void run() {
                chatScroll.fullScroll(View.FOCUS_DOWN);
            }
        });
    }

    // Boutons derives de l'etat courant : pendant une copie, un
    // chargement ou un remplacement du pack, ni envoi, ni reset,
    // ni nouveau choix de fichier.
    private void setBusyUi(final boolean ignored) {
        runOnUiThread(new Runnable() {
            @Override public void run() {
                boolean idle = !busy && !loading;
                sendButton.setEnabled(idle && modelReady);
                stopButton.setEnabled(generating);
                resetButton.setEnabled(idle && modelReady);
                chooseButton.setEnabled(idle);
                docsButton.setEnabled(idle);
                skillsButton.setEnabled(idle);
                deleteButton.setEnabled(idle);
                skillModeButton.setEnabled(idle);
                createSkillButton.setEnabled(idle && modelReady);
                saveSkillButton.setEnabled(idle);
                if (testSkillButton != null)
                    testSkillButton.setEnabled(idle && modelReady);
                if (synthesizeButton != null)
                    synthesizeButton.setEnabled(idle && modelReady);
                if (saveContextButton != null)
                    saveContextButton.setEnabled(idle);
                if (applyLabButton != null)
                    applyLabButton.setEnabled(idle);
                if (resetLabButton != null)
                    resetLabButton.setEnabled(idle);
            }
        });
    }

    /**
     * Asset tokenizer -> stockage interne, fichier versionne par
     * empreinte. Un fichier deja extrait n'est reutilise qu'apres
     * verification taille + SHA-256 ; l'extraction est plafonnee
     * a la taille attendue et verifiee avant renommage.
     */
    private File extractTokenizer() throws Exception {
        File out = new File(getFilesDir(), TOKENIZER_NAME);
        if (out.exists() && out.length() == TOKENIZER_SIZE
                && TOKENIZER_SHA256.equals(sha256(out))) return out;
        File tmp = new File(getFilesDir(), TOKENIZER_NAME + ".tmp");
        InputStream in = getAssets().open("tokenizer.bin");
        try {
            FileOutputStream fos = new FileOutputStream(tmp);
            try {
                MessageDigest md = MessageDigest.getInstance("SHA-256");
                byte[] buf = new byte[65536];
                long done = 0;
                int n;
                while (done <= TOKENIZER_SIZE
                        && (n = in.read(buf, 0, (int) Math.min(buf.length,
                                TOKENIZER_SIZE + 1 - done))) > 0) {
                    fos.write(buf, 0, n);
                    md.update(buf, 0, n);
                    done += n;
                }
                if (done != TOKENIZER_SIZE) {
                    tmp.delete();
                    throw new Exception("taille tokenizer incorrecte : "
                            + done);
                }
                StringBuilder sb = new StringBuilder();
                for (byte b : md.digest())
                    sb.append(String.format("%02x", b));
                if (!TOKENIZER_SHA256.equals(sb.toString())) {
                    tmp.delete();
                    throw new Exception("SHA-256 tokenizer incorrect");
                }
            } finally {
                fos.close();
            }
        } finally {
            in.close();
        }
        if (out.exists()) out.delete();
        if (!tmp.renameTo(out)) throw new Exception("extraction tokenizer");
        return out;
    }

    private void prepareModel() {
        synchronized (stateLock) {
            if (loading || busy) return;  // un seul chargement a la fois
            loading = true;
            modelReady = false;
        }
        setBusyUi(true);
        new Thread(new Runnable() {
            @Override public void run() {
                try {
                    File tok = extractTokenizer();
                    File pack = packFile();
                    if (!pack.exists() || pack.length() != PACK_SIZE) {
                        setStatus("Pack absent ou incomplet. "
                                + "Choisissez les 5 parties "
                                + PACK_NAME + ".part00 a part04 "
                                + "(ou le pack entier, "
                                + "1 075 796 352 octets). " + battery());
                        return;
                    }
                    setStatus("Verification SHA-256 du pack...");
                    String sha = sha256(pack);
                    if (!PACK_SHA256.equals(sha)) {
                        setStatus("SHA-256 du pack incorrect : " + sha
                                + " — rechoisissez le bon fichier.");
                        return;
                    }
                    setStatus("Chargement du modele...");
                    String err = nativeLoad(pack.getAbsolutePath(),
                            tok.getAbsolutePath());
                    if (err != null) {
                        setStatus("Chargement refuse : " + err);
                        return;
                    }
                    String perr = nativeSetParams(labSystem,
                            labTemp, labTopP, labTopK, labRep);
                    if (perr != null) {
                        setStatus("Reglages labo refuses : " + perr);
                        return;
                    }
                    modelReady = true;
                    setStatus("Modele pret (Luth-1.7B Q4, 2 threads). "
                            + restoredNote() + battery());
                } catch (final Exception e) {
                    modelReady = false;
                    setStatus("Erreur preparation : " + e.getMessage());
                } finally {
                    synchronized (stateLock) { loading = false; }
                    setBusyUi(false);
                }
            }
        }).start();
    }

    private String sha256(File f) throws Exception {
        MessageDigest md = MessageDigest.getInstance("SHA-256");
        InputStream in = new java.io.FileInputStream(f);
        byte[] buf = new byte[1 << 20];
        int n;
        while ((n = in.read(buf)) > 0) md.update(buf, 0, n);
        in.close();
        StringBuilder sb = new StringBuilder();
        for (byte b : md.digest())
            sb.append(String.format("%02x", b));
        return sb.toString();
    }

    private void choosePack() {
        synchronized (stateLock) {
            if (busy || loading) return;  // pas pendant copie/chargement
        }
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType("*/*");
        // Pack entier (1 fichier) ou 5 parties selectionnees ensemble.
        intent.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
        startActivityForResult(intent, REQ_PACK);
    }

    /** Nom affiche SAF (DISPLAY_NAME), repli sur le dernier segment. */
    private String displayName(Uri uri) {
        Cursor c = null;
        try {
            c = getContentResolver().query(uri,
                    new String[] { OpenableColumns.DISPLAY_NAME },
                    null, null, null);
            if (c != null && c.moveToFirst()) {
                int i = c.getColumnIndex(OpenableColumns.DISPLAY_NAME);
                if (i >= 0 && !c.isNull(i)) return c.getString(i);
            }
        } catch (Exception ignored) {
            // repli ci-dessous
        } finally {
            if (c != null) c.close();
        }
        String seg = uri.getLastPathSegment();
        return seg == null ? "" : seg;
    }

    private static long expectedPartSize(int i) {
        return i < PART_COUNT - 1 ? PART_SIZE : LAST_PART_SIZE;
    }

    /**
     * Trie les parties par nom affiche et valide : exactement
     * part00..part04 dans l'ordre (suffixe .part0i, suffixe de
     * doublon " (n)" tolere). Pas de rejet sur la taille declaree
     * SAF : certains fournisseurs declarent 0 pour des fichiers
     * locaux reels (constate sur Galaxy, v1.1). La copie
     * plafonnee par partie, la taille exacte reelle lue et le
     * SHA-256 final suffisent. Retourne null + statut si rejet.
     */
    private List<Uri> sortAndValidateParts(List<Uri> uris) {
        final List<String> names = new ArrayList<String>();
        for (Uri u : uris) names.add(displayName(u));
        List<Integer> order = new ArrayList<Integer>();
        for (int i = 0; i < uris.size(); i++) order.add(i);
        Collections.sort(order, new Comparator<Integer>() {
            @Override public int compare(Integer a, Integer b) {
                return names.get(a).compareTo(names.get(b));
            }
        });
        List<Uri> sorted = new ArrayList<Uri>();
        for (int i = 0; i < PART_COUNT; i++) {
            int idx = order.get(i);
            String name = names.get(idx);
            String suffix = ".part0" + i;
            boolean okName = name.endsWith(suffix)
                    || name.matches(".*" + "\\.part0" + i
                            + " \\([0-9]+\\)");
            if (!okName) {
                setStatus("Partie " + i + " attendue (" + suffix
                        + "), recu : " + name
                        + ". Selectionnez les 5 parties "
                        + "part00 a part04. Fichier rejete.");
                return null;
            }
            sorted.add(uris.get(idx));
        }
        return sorted;
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode,
                                    Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (resultCode != RESULT_OK || data == null) return;
        if (requestCode == REQ_DOCS || requestCode == REQ_SKILLS) {
            importTexts(requestCode == REQ_SKILLS, data);
            return;
        }
        if (requestCode != REQ_PACK) return;
        final List<Uri> uris = new ArrayList<Uri>();
        ClipData clip = data.getClipData();
        if (clip != null) {
            for (int i = 0; i < clip.getItemCount(); i++) {
                Uri u = clip.getItemAt(i).getUri();
                if (u != null) uris.add(u);
            }
        }
        if (uris.isEmpty() && data.getData() != null)
            uris.add(data.getData());
        if (uris.isEmpty()) return;
        synchronized (stateLock) {
            if (busy || loading) return;
            busy = true;  // envoi/reset/choix bloques pendant la copie
        }
        setBusyUi(true);
        // Statut immediat : l'utilisateur voit que la selection
        // est prise en compte avant validation et copie.
        setStatus(uris.size() == PART_COUNT
                ? "Assemblage des 5 parties..."
                : uris.size() == 1 ? "Copie du pack..."
                : "Verification de la selection...");
        new Thread(new Runnable() {
            @Override public void run() {
                File tmp = new File(getFilesDir(), PACK_NAME + ".tmp");
                boolean copied = false;
                try {
                    final List<Uri> ordered;
                    final long[] expected;
                    if (uris.size() == 1) {
                        ordered = uris;
                        expected = new long[] { PACK_SIZE };
                    } else if (uris.size() == PART_COUNT) {
                        ordered = sortAndValidateParts(uris);
                        if (ordered == null) return;
                        expected = new long[PART_COUNT];
                        for (int i = 0; i < PART_COUNT; i++)
                            expected[i] = expectedPartSize(i);
                    } else {
                        setStatus(uris.size() + " fichiers choisis : "
                                + "il faut soit le pack entier "
                                + "(1 fichier), soit les 5 parties "
                                + "part00 a part04. Fichier rejete.");
                        return;
                    }
                    FileOutputStream out = new FileOutputStream(tmp);
                    try {
                        MessageDigest md =
                                MessageDigest.getInstance("SHA-256");
                        byte[] buf = new byte[1 << 20];
                        long doneTotal = 0;
                        long lastReport = 0;
                        for (int p = 0; p < ordered.size(); p++) {
                            InputStream in = getContentResolver()
                                    .openInputStream(ordered.get(p));
                            if (in == null)
                                throw new Exception("lecture refusee"
                                        + (ordered.size() > 1
                                                ? " partie " + p : ""));
                            try {
                                long donePart = 0;
                                int n;
                                // Plafond par partie (attendue + 1)
                                // et plafond total PACK_SIZE + 1 :
                                // un mauvais fichier est rejete sans
                                // remplir le stockage.
                                while (donePart <= expected[p]
                                        && doneTotal <= PACK_SIZE
                                        && (n = in.read(buf, 0,
                                                (int) Math.min(buf.length,
                                                        Math.min(
                                                            expected[p] + 1
                                                                - donePart,
                                                            PACK_SIZE + 1
                                                                - doneTotal))))
                                                > 0) {
                                    out.write(buf, 0, n);
                                    md.update(buf, 0, n);
                                    donePart += n;
                                    doneTotal += n;
                                    if (doneTotal - lastReport
                                            > 8L << 20) {
                                        lastReport = doneTotal;
                                        setStatus(String.format(
                                                Locale.FRANCE,
                                                ordered.size() > 1
                                                    ? "Assemblage partie "
                                                      + (p + 1) + "/5 : "
                                                      + "%.0f / 1 076 Mo..."
                                                    : "Copie du pack : "
                                                      + "%.0f / 1 076 Mo...",
                                                doneTotal / 1e6));
                                    }
                                }
                                if (donePart != expected[p]) {
                                    tmp.delete();
                                    setStatus("Taille incorrecte"
                                            + (ordered.size() > 1
                                                    ? " partie " + p
                                                            + " (part0" + p
                                                            + ")"
                                                    : "")
                                            + " : "
                                            + (donePart > expected[p]
                                                    ? "plus de "
                                                            + expected[p]
                                                    : String.valueOf(
                                                            donePart))
                                            + " octets, attendu "
                                            + expected[p]
                                            + ". Fichier rejete.");
                                    return;
                                }
                            } finally {
                                in.close();
                            }
                        }
                        if (doneTotal != PACK_SIZE) {
                            tmp.delete();
                            setStatus("Taille totale incorrecte : "
                                    + doneTotal + " octets, attendu "
                                    + PACK_SIZE + ". Fichier rejete.");
                            return;
                        }
                        StringBuilder sb = new StringBuilder();
                        for (byte b : md.digest())
                            sb.append(String.format("%02x", b));
                        if (!PACK_SHA256.equals(sb.toString())) {
                            tmp.delete();
                            setStatus("SHA-256 incorrect : " + sb
                                    + ". Fichier rejete.");
                            return;
                        }
                    } finally {
                        out.close();
                    }
                    File dest = packFile();
                    if (dest.exists()) dest.delete();
                    if (!tmp.renameTo(dest))
                        throw new Exception("renommage du pack impossible");
                    copied = true;
                    setStatus("Pack verifie. Chargement...");
                } catch (final Exception e) {
                    tmp.delete();
                    setStatus("Erreur copie pack : " + e.getMessage());
                } finally {
                    synchronized (stateLock) { busy = false; }
                    setBusyUi(false);
                }
                // Hors du finally : prepareModel reprend la main sous
                // son propre garde loading, boutons desactives.
                if (copied) prepareModel();
            }
        }).start();
    }


    // ---- Bibliotheque locale / RAG / skills (v2.0) ----

    private void chooseTexts(int request) {
        synchronized (stateLock) {
            if (busy || loading) return;
        }
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType("text/*");
        intent.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
        startActivityForResult(intent, request);
    }

    private List<Uri> urisFrom(Intent data) {
        List<Uri> uris = new ArrayList<Uri>();
        ClipData clip = data.getClipData();
        if (clip != null) {
            for (int i = 0; i < clip.getItemCount(); i++) {
                Uri u = clip.getItemAt(i).getUri();
                if (u != null) uris.add(u);
            }
        }
        if (uris.isEmpty() && data.getData() != null)
            uris.add(data.getData());
        return uris;
    }

    private void importTexts(final boolean skill, Intent data) {
        final List<Uri> uris = urisFrom(data);
        if (uris.isEmpty()) return;
        if (uris.size() > 50) {
            setStatus("Trop de fichiers d'un coup (50 max).");
            return;
        }
        synchronized (stateLock) {
            if (busy || loading) return;
            busy = true;
        }
        setBusyUi(true);
        setStatus("Import " + (skill ? "skills" : "documents") + "...");
        new Thread(new Runnable() {
            @Override public void run() {
                int ok = 0;
                StringBuilder errors = new StringBuilder();
                for (Uri u : uris) {
                    String name = displayName(u);
                    InputStream in = null;
                    try {
                        in = getContentResolver().openInputStream(u);
                        if (in == null) throw new Exception(name
                                + " : lecture refusee");
                        library.importStream(skill, name, in);
                        ok++;
                    } catch (Exception e) {
                        if (errors.length() < 300)
                            errors.append(e.getMessage()).append(" ");
                    } finally {
                        if (in != null) try { in.close(); }
                            catch (Exception ignored) { }
                    }
                }
                rebuildIndex();
                synchronized (stateLock) { busy = false; }
                setBusyUi(false);
                refreshLibrary();
                setStatus("Import termine : " + ok + "/" + uris.size()
                        + (skill ? " skills. " : " documents. ")
                        + errors + battery());
            }
        }).start();
    }

    /** Index BM25 reconstruit depuis le stockage interne. */
    private void rebuildIndex() {
        synchronized (bm25) {
            bm25.clear();
            for (String name : library.list(false)) {
                try {
                    bm25.addDocument(name, library.read(false, name));
                } catch (Exception ignored) { }
            }
        }
    }

    private void refreshLibrary() {
        new Thread(new Runnable() {
            @Override public void run() {
                rebuildIndex();
                final List<String> docs = library.list(false);
                final List<String> skills = library.list(true);
                final int chunks;
                synchronized (bm25) { chunks = bm25.chunkCount(); }
                runOnUiThread(new Runnable() {
                    @Override public void run() {
                        libraryView.setText("Bibliotheque : "
                                + docs.size() + " docs (" + chunks
                                + " extraits), " + skills.size()
                                + " skills"
                                + (docs.isEmpty() ? "" : " | docs: "
                                    + joinNames(docs))
                                + (skills.isEmpty() ? "" : " | skills: "
                                    + joinNames(skills)));
                    }
                });
            }
        }).start();
    }

    private static String joinNames(List<String> names) {
        StringBuilder sb = new StringBuilder();
        int shown = Math.min(names.size(), 8);
        for (int i = 0; i < shown; i++) {
            if (i > 0) sb.append(", ");
            sb.append(names.get(i));
        }
        if (names.size() > shown)
            sb.append(", +").append(names.size() - shown);
        return sb.toString();
    }

    private void deleteLast() {
        synchronized (stateLock) {
            if (busy || loading) return;
            busy = true;
        }
        setBusyUi(true);
        new Thread(new Runnable() {
            @Override public void run() {
                List<String> docs = library.list(false);
                List<String> skills = library.list(true);
                String msg;
                // Dernier skill d'abord, sinon dernier document.
                if (!skills.isEmpty()) {
                    String name = skills.get(skills.size() - 1);
                    msg = library.delete(true, name)
                            ? "Skill supprime : " + name
                            : "Suppression impossible : " + name;
                    if (skillMode >= library.list(true).size())
                        skillMode = -2;
                } else if (!docs.isEmpty()) {
                    String name = docs.get(docs.size() - 1);
                    msg = library.delete(false, name)
                            ? "Document supprime : " + name
                            : "Suppression impossible : " + name;
                } else {
                    msg = "Bibliotheque vide, rien a supprimer.";
                }
                rebuildIndex();
                synchronized (stateLock) { busy = false; }
                setBusyUi(false);
                refreshLibrary();
                setStatus(msg);
            }
        }).start();
    }

    private void cycleSkillMode() {
        List<String> skills = library.list(true);
        // auto (-2) -> aucun (-1) -> chaque skill -> auto
        if (skillMode == -2) skillMode = -1;
        else if (skillMode == -1 && !skills.isEmpty()) skillMode = 0;
        else if (skillMode >= 0 && skillMode + 1 < skills.size())
            skillMode++;
        else skillMode = -2;
        String label = skillModeLabel();
        skillModeButton.setText(label);
        saveState();
        setStatus(label);
    }

    /**
     * Skill applicable : manuel si choisi (prioritaire), aucun
     * si mode aucun, sinon auto stricte (SkillSelect : seuil
     * 0,5, >= 2 mots communs sur nom+en-tete, declencheur fort
     * pour les skills action, jamais sur une question de
     * capacite). Retourne {nom, contenu} ou null. Contenu
     * borne au budget.
     */
    private String[] pickSkill(String query) {
        return pickSkill(query, null);
    }

    /**
     * cmd non null : commande explicite du message. Elle prime
     * sur le mode courant pour ce tour : skill nomme force,
     * sinon auto forcee meme en mode aucun/manuel.
     */
    private String[] pickSkill(String query, Lab.Command cmd) {
        List<String> skills = library.list(true);
        if (skills.isEmpty()) return null;
        if (cmd == null && skillMode == -1) return null;
        try {
            if (cmd != null && cmd.forcedSkillName != null) {
                int idx = Lab.findSkill(cmd.forcedSkillName, skills);
                if (idx >= 0) {
                    String name = skills.get(idx);
                    return new String[] { name,
                            truncate(library.read(true, name),
                                    SKILL_BUDGET_CHARS) };
                }
                return null;  // nomme mais introuvable : diagnostic
            }
            if (cmd == null && skillMode >= 0
                    && skillMode < skills.size()) {
                String name = skills.get(skillMode);
                return new String[] { name,
                        truncate(library.read(true, name),
                                SKILL_BUDGET_CHARS) };
            }
            List<String> texts = new ArrayList<String>();
            for (String name : skills)
                texts.add(library.read(true, name));
            int idx = SkillSelect.pickAuto(query, skills, texts);
            if (idx >= 0)
                return new String[] { skills.get(idx),
                        truncate(texts.get(idx),
                                SKILL_BUDGET_CHARS) };
        } catch (Exception ignored) { }
        return null;
    }

    private static String truncate(String text, int max) {
        if (text == null) return "";
        return text.length() <= max ? text : text.substring(0, max);
    }

    /**
     * Prompt augmente : skill actif + extraits RAG sources +
     * question. Retourne {promptNatif, resumeSources}.
     */
    private String[] buildPrompt(String query, boolean useRag) {
        return buildPrompt(query, useRag, null);
    }

    /**
     * Retourne {promptNatif, resumeSources, diagnostic}.
     * Commande explicite : force RAG et/ou skill pour ce tour,
     * et le resume dit ce qui a ete force.
     */
    private String[] buildPrompt(String query, boolean useRag,
                                 Lab.Command cmd) {
        boolean rag = useRag || (cmd != null && cmd.forceRag);
        StringBuilder sb = new StringBuilder();
        StringBuilder sources = new StringBuilder();
        if (cmd != null && cmd.any()) {
            sources.append("commande forcee :");
            if (cmd.forcedSkillName != null)
                sources.append(" skill ").append(cmd.forcedSkillName);
            else if (cmd.forceSkillAuto)
                sources.append(" skills auto");
            if (cmd.forceRag) sources.append(" documents");
            sources.append(" | ");
        }
        String[] skill = pickSkill(query, cmd);
        if (cmd != null && cmd.forcedSkillName != null
                && skill == null)
            sources.append("skill demande introuvable | ");
        activeSkillName = skill == null ? "" : skill[0];
        if (skill != null) {
            // En-tete conditionnel (v2.2) : le skill est une
            // methode a appliquer seulement si la demande
            // correspond ; sinon reponse normale, sans produire
            // son format de sortie (faux positif Galaxy :
            // « sais tu calculer » -> page HTML).
            sb.append("[Skill actif : ").append(skill[0])
              .append("]\nCe skill est une methode a appliquer "
                      + "UNIQUEMENT si la demande ci-dessous "
                      + "correspond a son objet. Si elle n'y "
                      + "correspond pas, ou si c'est une simple "
                      + "question (capacite, calcul, information), "
                      + "reponds normalement en texte, sans "
                      + "produire le format de sortie du skill.\n")
              .append(skill[1]).append("\n\n");
            sources.append("skill ").append(skill[0]);
        }
        int ragHits = 0;
        if (rag) {
            List<Bm25.Hit> hits;
            synchronized (bm25) { hits = bm25.search(query, RAG_TOP); }
            int budget = RAG_BUDGET_CHARS;
            StringBuilder ragText = new StringBuilder();
            for (Bm25.Hit h : hits) {
                if (budget <= 0) break;
                ragHits++;
                String piece = truncate(h.chunk.text, budget);
                ragText.append("[Source : ").append(h.chunk.source)
                   .append("]\n").append(piece).append("\n\n");
                budget -= piece.length();
                if (sources.length() > 0) sources.append(", ");
                sources.append(h.chunk.source);
            }
            if (ragText.length() > 0) {
                sb.append("Extraits de la bibliotheque locale, "
                        + "utilise-les si pertinents et cite la "
                        + "source :\n").append(ragText);
            }
        }
        if (pendingContext) {
            pendingContext = false;
            persistPendingContext();
            try {
                String ctx = truncate(library.read(false,
                        "contexte.md"), 3000);
                if (!ctx.trim().isEmpty()) {
                    sb.insert(0, "[Contexte synthetise des"
                            + " conversations precedentes]\n"
                            + ctx + "\n\n");
                    sources.append(sources.length() > 0
                            ? ", contexte.md" : "contexte.md");
                } else {
                    sources.append(sources.length() > 0
                            ? ", contexte.md vide (rien injecte)"
                            : "contexte.md vide (rien injecte)");
                }
            } catch (Exception e) {
                sources.append(sources.length() > 0
                        ? ", contexte.md introuvable"
                          + " (rien injecte)"
                        : "contexte.md introuvable"
                          + " (rien injecte)");
            }
        }
        sb.append("Question : ").append(query);
        String prompt = sb.toString();
        String diag = Lab.diagnostic(
                skill == null ? "" : skill[0], ragHits,
                prompt.length(), labTemp, labTopP, labTopK, labRep,
                labMaxTokens);
        return new String[] { prompt, sources.toString(), diag };
    }

    private void createSkill() {
        String subj = skillSubjectView.getText().toString().trim();
        if (subj.isEmpty())
            subj = promptView.getText().toString().trim();
        final String subject = subj;
        if (subject.isEmpty()) {
            setStatus("Ecrivez d'abord le sujet du skill.");
            return;
        }
        // Gabarit impose v2.5 : titre, declencheur, methode,
        // exemple, garde-fous. La validation avant sauvegarde
        // exige ces sections (validateSkillDraft).
        String instruction = "Redige un skill Markdown pour : "
                + subject + "\nFormat exact, sections dans cet"
                + " ordre, aucune autre section :\n"
                + "# Nom court du skill\n"
                + "## Declencheur\nQuand appliquer ce skill,"
                + " en une phrase, et quand ne pas l'appliquer.\n"
                + "## Methode\nEtapes numerotees, concretes,"
                + " courtes.\n"
                + "## Exemple\nUn exemple complet et correct"
                + " d'application.\n"
                + "## Garde-fous\nLimites et erreurs a eviter.\n"
                + "Reponds uniquement avec le Markdown du skill,"
                + " en francais, sans preambule ni conclusion.";
        generate("Creer un skill : " + subject, instruction, 1);
    }

    /** Validation gabarit : sections requises + longueur. */
    static String validateSkillDraft(String draft) {
        if (draft == null || draft.trim().length() < 200)
            return "brouillon trop court (200 caracteres min)";
        if (draft.length() > 6000)
            return "brouillon trop long (6000 caracteres max)";
        String low = java.text.Normalizer.normalize(
                draft.toLowerCase(Locale.FRANCE),
                java.text.Normalizer.Form.NFD)
                .replaceAll("\\p{M}+", "");
        // Titre strict : premiere ligne non vide « # Nom »,
        // jamais « ## Section » (l'ancien contains("# ")
        // acceptait les sections comme titre).
        String first = "";
        for (String line : draft.split("\n")) {
            if (!line.trim().isEmpty()) {
                first = line.trim();
                break;
            }
        }
        if (!first.matches("#\\s+\\S.*")
                || first.startsWith("##"))
            return "titre manquant (# Nom du skill en premiere"
                    + " ligne)";
        String[] sections = { "## declencheur", "## methode",
                "## exemple", "## garde-fous" };
        int pos = -1;
        for (String sec : sections) {
            int i = low.indexOf(sec);
            if (i < 0) return "section manquante : " + sec;
            if (i < pos) return "sections dans le desordre : "
                    + sec;
            pos = i;
        }
        return null;
    }

    private void testSkillDraft() {
        final String draft = draftView.getText().toString().trim();
        String err = validateSkillDraft(draft);
        if (err != null) {
            setStatus("Skill non testable : " + err + ".");
            return;
        }
        String subj = skillSubjectView.getText().toString().trim();
        String demande = subj.isEmpty()
                ? "Applique ce skill a un cas typique de son"
                  + " declencheur et montre le resultat."
                : "Applique ce skill : " + subj;
        String prompt = "[Skill a tester]\n" + draft
                + "\n\nDemande : " + demande;
        generate("Tester le skill cree", prompt, 0);
    }

    private boolean hasContext() {
        return library.list(false).contains("contexte.md");
    }

    /**
     * Extrait a synthetiser : lignes de diagnostic et notes de
     * restauration retirees, queue bornee a SYNTH_TAIL_CHARS
     * caracteres (budget contexte 2048 avec instruction et
     * sortie 384 tokens), debut tronque signale.
     */
    static String synthesisExcerpt(String chat) {
        StringBuilder clean = new StringBuilder();
        for (String line : chat.split("\n")) {
            String t = line.trim();
            if (t.startsWith("[diag :")
                    || t.startsWith("[Conversation restauree")
                    || t.startsWith("[Generation interrompue"))
                continue;
            clean.append(line).append("\n");
        }
        String text = clean.toString().trim();
        if (text.length() <= SYNTH_TAIL_CHARS) return text;
        String tail = text.substring(
                text.length() - SYNTH_TAIL_CHARS);
        int nl = tail.indexOf('\n');
        if (nl >= 0 && nl < 300) tail = tail.substring(nl + 1);
        return "[... debut de conversation tronque ...]\n" + tail;
    }

    private void synthesizeContext() {
        // Capture du texte AVANT tout reset : la conversation
        // affichee est conservee, seul le KV modele repart a
        // zero. Synthetiser dans la session pleine garantissait
        // « contexte plein » sur les longues conversations.
        final String chat = chatView.getText().toString().trim();
        if (chat.length() < 80) {
            setStatus("Conversation trop courte a synthetiser.");
            return;
        }
        synchronized (stateLock) {
            if (busy || loading || !modelReady) return;
        }
        String excerpt = synthesisExcerpt(chat);
        String err = nativeReset();
        if (err != null) {
            setStatus("Synthese refusee, reset KV impossible : "
                    + err);
            return;
        }
        modelMemoryEmpty = true;
        pendingContext = false;
        persistPendingContext();
        String instruction = "Synthetise le contexte utile de"
                + " cette conversation pour le reutiliser plus"
                + " tard. Format exact :\n# Contexte\n"
                + "## Faits\n- ...\n## Decisions\n- ...\n"
                + "## Preferences\n- ...\n## En cours\n- ...\n"
                + "Uniquement ce qui est dit dans la conversation,"
                + " rien d'invente, puces courtes, en francais."
                + "\n\nConversation :\n" + excerpt;
        generate("Synthetiser le contexte (session neuve : KV"
                + " reinitialise, conversation affichee"
                + " conservee)", instruction, 2,
                "synthese session neuve, extrait "
                        + excerpt.length() + " caracteres",
                SYNTH_MAX_TOKENS);
    }

    private void saveContext() {
        final String text = contextView.getText().toString().trim();
        if (text.isEmpty()) {
            setStatus("Aucune synthese a enregistrer.");
            return;
        }
        synchronized (stateLock) {
            if (busy || loading) return;
            busy = true;
        }
        setBusyUi(true);
        new Thread(new Runnable() {
            @Override public void run() {
                String msg;
                try {
                    library.saveOverwrite(false, "contexte.md",
                            text);
                    if (modelMemoryEmpty
                            && contextCheck.isChecked()) {
                        // KV vide (apres synthese/reset) : le
                        // nouveau contexte part au prochain
                        // message, sans nouvelle conversation.
                        pendingContext = true;
                        persistPendingContext();
                        msg = "contexte.md enregistre : il sera"
                                + " injecte au prochain message"
                                + " (memoire modele vide).";
                    } else {
                        msg = "contexte.md enregistre"
                                + " (reutilisable, injection en"
                                + " nouvelle conversation si"
                                + " l'interrupteur est actif).";
                    }
                } catch (Exception e) {
                    msg = "Enregistrement refuse : "
                            + e.getMessage();
                }
                synchronized (stateLock) { busy = false; }
                setBusyUi(false);
                refreshLibrary();
                setStatus(msg);
            }
        }).start();
    }

    private void saveSkillDraft() {
        final String draft = draftView.getText().toString().trim();
        String verr = validateSkillDraft(draft);
        if (verr != null) {
            setStatus("Skill refuse : " + verr
                    + ". Corrigez le brouillon puis reessayez.");
            return;
        }
        synchronized (stateLock) {
            if (busy || loading) return;
            busy = true;
        }
        setBusyUi(true);
        new Thread(new Runnable() {
            @Override public void run() {
                String msg;
                try {
                    String title = "skill";
                    for (String line : draft.split("\n")) {
                        String t = line.trim();
                        if (t.startsWith("#")) {
                            title = t.replaceAll("^#+\\s*", "");
                            break;
                        }
                        if (!t.isEmpty()) { title = t; break; }
                    }
                    String saved = library.save(true,
                            Library.slug(title), draft);
                    msg = "Skill enregistre : " + saved
                            + " (reutilisable immediatement)";
                } catch (Exception e) {
                    msg = "Enregistrement refuse : " + e.getMessage();
                }
                synchronized (stateLock) { busy = false; }
                setBusyUi(false);
                refreshLibrary();
                setStatus(msg);
            }
        }).start();
    }

    private void send() {
        final String prompt = promptView.getText().toString().trim();
        if (prompt.isEmpty()) return;
        final boolean useRag = ragCheck.isChecked();
        // Construction du prompt augmente hors UI (lecture skills,
        // recherche BM25) puis generation.
        synchronized (stateLock) {
            if (busy || loading || !modelReady) return;
            busy = true;
        }
        setBusyUi(true);
        new Thread(new Runnable() {
            @Override public void run() {
                Lab.Command cmd = Lab.parseCommand(prompt);
                String[] built = buildPrompt(prompt, useRag,
                        cmd.any() ? cmd : null);
                synchronized (stateLock) { busy = false; }
                String src = built[1];
                generate(prompt, built[0], 0,
                        (src.isEmpty() ? "" : src + "\n")
                                + built[2]);
            }
        }).start();
    }

    private void generate(String display, String nativePrompt,
                          int captureKind) {
        generate(display, nativePrompt, captureKind, "", 0);
    }

    private void generate(String display, String nativePrompt,
                          int captureKind, String sources) {
        generate(display, nativePrompt, captureKind, sources, 0);
    }

    // captureKind : 0 = chat, 1 = brouillon skill,
    // 2 = synthese de contexte.
    private void generate(final String display,
                          final String nativePrompt,
                          final int captureKind,
                          final String sources,
                          final int maxTokensOverride) {
        final boolean captureDraft = captureKind != 0;
        synchronized (stateLock) {
            if (busy || loading || !modelReady) return;
            busy = true;
            generating = true;
        }
        showTab(0);
        runOnUiThread(new Runnable() {
            @Override public void run() {
                promptView.setText("");
                // v2.4 : rien entre la question et la reponse.
                // Sources/diagnostic replie sous la reponse, a la
                // fin du tour (ils repoussaient la reponse hors
                // ecran en v2.3).
                chatView.append("\nVous : " + display
                        + "\n\nAssistant : ");
                scrollToBottom();
            }
        });
        setBusyUi(true);
        final String before = battery();
        setStatus("Generation... " + before);
        synchronized (capture) { capture.setLength(0); }
        capturing = captureDraft;
        getSharedPreferences("etat", MODE_PRIVATE).edit()
                .putBoolean("generation_en_cours", true).apply();
        runOnUiThread(new Runnable() {
            @Override public void run() { saveState(); }
        });
        new Thread(new Runnable() {
            @Override public void run() {
                if (captureKind != 2) modelMemoryEmpty = false;
                String result = nativeGenerate(nativePrompt,
                        maxTokensOverride > 0
                                ? maxTokensOverride
                                : captureDraft
                                        ? Math.max(
                                                SKILL_MAX_TOKENS,
                                                labMaxTokens)
                                        : labMaxTokens);
                capturing = false;
                // Synthese : session neuve aussi a la sortie, le
                // KV ne garde ni l'instruction ni l'extrait.
                String synthResetErr = null;
                if (captureKind == 2) {
                    synthResetErr = nativeReset();
                    modelMemoryEmpty = true;
                    pendingContext = false;
                    persistPendingContext();
                }
                getSharedPreferences("etat", MODE_PRIVATE).edit()
                        .putBoolean("generation_en_cours", false)
                        .apply();
                synchronized (stateLock) { busy = false; generating = false; }
                setBusyUi(false);
                final String draft;
                synchronized (capture) { draft = capture.toString(); }
                runOnUiThread(new Runnable() {
                    @Override public void run() {
                        chatView.append("\n");
                        if (!sources.isEmpty())
                            chatView.append("[diag : "
                                    + sources.replace("\n", " | ")
                                    + "]\n");
                        scrollToBottom();
                        if (captureKind == 1
                                && !draft.trim().isEmpty()) {
                            draftView.setText(draft.trim());
                            String verr = validateSkillDraft(
                                    draft.trim());
                            setStatus(verr == null
                                    ? "Brouillon valide : testez-le"
                                      + " ou enregistrez-le."
                                    : "Brouillon a corriger : "
                                      + verr + ".");
                        }
                        if (captureKind == 2
                                && !draft.trim().isEmpty()) {
                            contextView.setText(draft.trim());
                        }
                        saveState();
                    }
                });
                // Bilan natif : tokens|secondes|tok_s, plus
                // "|boucle" si l'arret anti-boucle v2.1 a coupe.
                boolean loopStop = result != null
                        && result.endsWith("|boucle");
                if (captureKind == 2) {
                    if (result != null
                            && result.startsWith("ERREUR")) {
                        setStatus("Synthese echouee : " + result
                                + " KV reinitialise, conversation"
                                + " affichee conservee. "
                                + battery());
                    } else {
                        setStatus("Synthese prete : relisez dans"
                                + " Bibliotheque, corrigez, puis"
                                + " Enregistrer contexte.md (injecte"
                                + " au prochain message, memoire"
                                + " modele vide)."
                                + (synthResetErr != null
                                        ? " Reset KV refuse : "
                                          + synthResetErr + "."
                                        : "")
                                + " " + battery());
                    }
                    return;
                }
                if (captureDraft) {
                    String verr = validateSkillDraft(draft.trim());
                    setStatus((verr == null
                            ? "Brouillon de skill valide : testez-le"
                              + " ou enregistrez-le. "
                            : "Brouillon a corriger : " + verr
                              + ". ") + "Relisez, corrigez, puis"
                            + " Enregistrer le skill."
                            + (loopStop
                                ? " (Arret anti-boucle : brouillon"
                                  + " peut-etre tronque.)" : "")
                            + " " + battery());
                    return;
                }
                if (result != null && result.startsWith("ERREUR")) {
                    setStatus(result + " " + battery());
                } else if (result != null) {
                    String[] parts = result.split("\\|");
                    if (parts.length >= 3) {
                        // Compteur natif : tokens generes de ce
                        // tour uniquement (generated++ par token
                        // echantillonne), prompt et historique
                        // non comptes.
                        setStatus(String.format(Locale.FRANCE,
                                "reponse : %s tokens en %s s = %s"
                                + " tok/s (prompt non compte).%s"
                                + " Avant : %s Apres : %s",
                                parts[0], parts[1], parts[2],
                                loopStop ? " Arret anti-boucle"
                                        + " (repetition detectee)."
                                        : "",
                                before, battery()));
                    } else {
                        setStatus("Termine. " + battery());
                    }
                }
            }
        }).start();
    }

    // ---- Persistance v2.5 ----
    // Conversation affichee, brouillons, onglet, RAG, mode
    // skill, injection contexte : SharedPreferences, sauvegarde
    // onPause et a chaque fin de tour, restauration onCreate.
    // Le pack interne est recharge automatiquement
    // (prepareModel). Generation : le thread natif continue
    // quand l'app est reduite tant qu'Android ne tue pas le
    // processus (aucun service, aucune permission) ; si le
    // processus est tue, l'etat restaure le signale.
    private boolean savedRag = true;
    private boolean savedContextInject = true;
    private String savedChat = "";
    private String savedPrompt = "";
    private String savedSkillSubject = "";
    private String savedDraft = "";
    private String savedContextDraft = "";
    private boolean savedInterrupted = false;

    private void loadStatePrefs() {
        SharedPreferences p = getSharedPreferences("etat",
                MODE_PRIVATE);
        savedChat = p.getString("chat", "");
        savedPrompt = p.getString("prompt", "");
        savedSkillSubject = p.getString("skill_subject", "");
        savedDraft = p.getString("draft", "");
        savedContextDraft = p.getString("context_draft", "");
        savedRag = p.getBoolean("rag", true);
        savedContextInject = p.getBoolean("context_inject", true);
        currentTab = Math.max(0, Math.min(2,
                p.getInt("tab", 0)));
        skillMode = p.getInt("skill_mode", -2);
        pendingContext = p.getBoolean("pending_context", false);
        savedInterrupted = p.getBoolean(
                "generation_en_cours", false);
        if (savedInterrupted)
            p.edit().putBoolean("generation_en_cours", false)
                    .apply();
    }

    /** Note affichee quand une conversation est restauree
     *  sans KV modele : reinjection contexte.md ou avertissement
     *  explicite. Evite les doublons si l'app est tuee puis
     *  relancee sans nouveau tour. */
    static boolean needsRestoreNote(String chat) {
        int i = chat.lastIndexOf("[Conversation restauree");
        if (i < 0) return true;
        return chat.indexOf("\nVous :", i) >= 0;
    }

    private String restoredNote() {
        if (!restoredConversation) return "";
        if (pendingContext)
            return "Conversation restauree, memoire modele"
                    + " vide : contexte.md sera reinjecte au"
                    + " premier message. ";
        return "Conversation restauree, memoire modele vide :"
                + " le modele ne se souvient pas des echanges"
                + " affiches (aucun contexte.md injecte). ";
    }

    private void restoreState() {
        restoredConversation = !savedChat.trim().isEmpty();
        modelMemoryEmpty = true;
        if (restoredConversation) {
            // Le KV n'est jamais restaure : soit contexte.md
            // repart au premier message, soit l'utilisateur est
            // averti explicitement dans la conversation.
            boolean ctx = hasContext();
            if (ctx && contextCheck.isChecked()) {
                pendingContext = true;
            } else if (pendingContext && !ctx) {
                pendingContext = false;
            }
            StringBuilder sb = new StringBuilder(savedChat);
            if (savedInterrupted)
                sb.append("\n[Generation interrompue : Android"
                        + " a tue le processus pendant"
                        + " l'arriere-plan. Relancez la demande.]\n");
            if (needsRestoreNote(sb.toString())) {
                if (pendingContext) {
                    sb.append("\n[Conversation restauree :"
                            + " memoire modele vide (KV non"
                            + " restaure), contexte.md sera"
                            + " reinjecte au premier message.]\n");
                } else if (ctx) {
                    sb.append("\n[Conversation restauree :"
                            + " memoire modele vide (KV non"
                            + " restaure), contexte.md existe mais"
                            + " son injection est desactivee : le"
                            + " modele ne se souvient pas des"
                            + " echanges ci-dessus.]\n");
                } else {
                    sb.append("\n[Conversation restauree :"
                            + " memoire modele vide (KV non"
                            + " restaure), aucun contexte.md a"
                            + " reinjecter : le modele ne se"
                            + " souvient pas des echanges"
                            + " ci-dessus. Synthetisez le contexte"
                            + " ou recommencez une conversation.]\n");
                }
            }
            chatView.setText(sb.toString());
        } else if (pendingContext && !hasContext()) {
            pendingContext = false;
        }
        promptView.setText(savedPrompt);
        skillSubjectView.setText(savedSkillSubject);
        draftView.setText(savedDraft);
        contextView.setText(savedContextDraft);
        if (contextView.getText().toString().trim().isEmpty()
                && hasContext()) {
            try {
                contextView.setText(library.read(false,
                        "contexte.md"));
            } catch (Exception ignored) { }
        }
        // Mode skill manuel restaure seulement s'il existe
        // encore, sinon retour auto.
        if (skillMode >= library.list(true).size())
            skillMode = -2;
        skillModeButton.setText(skillModeLabel());
        saveState();
        scrollToBottom();
    }

    private void persistPendingContext() {
        getSharedPreferences("etat", MODE_PRIVATE).edit()
                .putBoolean("pending_context", pendingContext)
                .apply();
    }

    private String skillModeLabel() {
        if (skillMode == -2) return "Skill : auto";
        if (skillMode == -1) return "Skill : aucun";
        java.util.List<String> skills = library.list(true);
        return skillMode >= 0 && skillMode < skills.size()
                ? "Skill : " + skills.get(skillMode)
                : "Skill : auto";
    }

    private void saveState() {
        if (chatView == null) return;
        String chat = chatView.getText().toString();
        if (chat.length() > 200000)
            chat = chat.substring(chat.length() - 200000);
        getSharedPreferences("etat", MODE_PRIVATE).edit()
                .putString("chat", chat)
                .putString("prompt",
                        promptView.getText().toString())
                .putString("skill_subject",
                        skillSubjectView.getText().toString())
                .putString("draft",
                        draftView.getText().toString())
                .putString("context_draft",
                        contextView.getText().toString())
                .putBoolean("rag", ragCheck.isChecked())
                .putBoolean("context_inject",
                        contextCheck.isChecked())
                .putBoolean("pending_context", pendingContext)
                .putInt("tab", currentTab)
                .putInt("skill_mode", skillMode)
                .apply();
    }

    @Override
    protected void onPause() {
        super.onPause();
        // Reduire l'app ne perd rien : etat sauvegarde ici, et
        // la generation en cours continue sur son thread.
        saveState();
        saveLabPrefs();
    }

    // ---- Reglages labo v2.3 ----

    private EditText labField(LinearLayout row, String label,
                              float value) {
        EditText e = new EditText(this);
        e.setHint(label);
        e.setText(String.format(Locale.FRANCE, "%.2f", value)
                .replace(',', '.'));
        e.setSingleLine(true);
        row.addView(e, new LinearLayout.LayoutParams(
                0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        return e;
    }

    private EditText labField(LinearLayout row, String label,
                              int value) {
        EditText e = new EditText(this);
        e.setHint(label);
        e.setText(String.valueOf(value));
        e.setSingleLine(true);
        row.addView(e, new LinearLayout.LayoutParams(
                0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        return e;
    }

    private void loadLabPrefs() {
        SharedPreferences p = getSharedPreferences("labo",
                MODE_PRIVATE);
        labSystem = Lab.cleanSystem(p.getString("system",
                Lab.DEFAULT_SYSTEM));
        labTemp = Lab.clamp(p.getFloat("temp", Lab.TEMP_DEFAULT),
                Lab.TEMP_MIN, Lab.TEMP_MAX, Lab.TEMP_DEFAULT);
        labTopP = Lab.clamp(p.getFloat("top_p", Lab.TOP_P_DEFAULT),
                Lab.TOP_P_MIN, Lab.TOP_P_MAX, Lab.TOP_P_DEFAULT);
        labTopK = Lab.clamp(p.getInt("top_k", Lab.TOP_K_DEFAULT),
                Lab.TOP_K_MIN, Lab.TOP_K_MAX);
        labRep = Lab.clamp(p.getFloat("rep", Lab.REP_DEFAULT),
                Lab.REP_MIN, Lab.REP_MAX, Lab.REP_DEFAULT);
        labMaxTokens = Lab.clamp(
                p.getInt("max_tokens", Lab.MAX_TOKENS_DEFAULT),
                Lab.MAX_TOKENS_MIN, Lab.MAX_TOKENS_MAX);
    }

    private void saveLabPrefs() {
        getSharedPreferences("labo", MODE_PRIVATE).edit()
                .putString("system", labSystem)
                .putFloat("temp", labTemp)
                .putFloat("top_p", labTopP)
                .putInt("top_k", labTopK)
                .putFloat("rep", labRep)
                .putInt("max_tokens", labMaxTokens)
                .apply();
    }

    private void showLab() {
        systemView.setText(labSystem);
        tempView.setText(String.valueOf(labTemp));
        topPView.setText(String.valueOf(labTopP));
        topKView.setText(String.valueOf(labTopK));
        repView.setText(String.valueOf(labRep));
        maxTokensView.setText(String.valueOf(labMaxTokens));
    }

    private void applyLab() {
        synchronized (stateLock) {
            if (busy || loading) return;
        }
        String prevSystem = labSystem;
        labSystem = Lab.cleanSystem(
                systemView.getText().toString());
        labTemp = Lab.clamp(Lab.parseFloat(
                tempView.getText().toString(), Lab.TEMP_DEFAULT),
                Lab.TEMP_MIN, Lab.TEMP_MAX, Lab.TEMP_DEFAULT);
        labTopP = Lab.clamp(Lab.parseFloat(
                topPView.getText().toString(), Lab.TOP_P_DEFAULT),
                Lab.TOP_P_MIN, Lab.TOP_P_MAX, Lab.TOP_P_DEFAULT);
        labTopK = Lab.clamp(Lab.parseInt(
                topKView.getText().toString(), Lab.TOP_K_DEFAULT),
                Lab.TOP_K_MIN, Lab.TOP_K_MAX);
        labRep = Lab.clamp(Lab.parseFloat(
                repView.getText().toString(), Lab.REP_DEFAULT),
                Lab.REP_MIN, Lab.REP_MAX, Lab.REP_DEFAULT);
        labMaxTokens = Lab.clamp(Lab.parseInt(
                maxTokensView.getText().toString(),
                Lab.MAX_TOKENS_DEFAULT),
                Lab.MAX_TOKENS_MIN, Lab.MAX_TOKENS_MAX);
        saveLabPrefs();
        showLab();
        if (modelReady) {
            String err = nativeSetParams(labSystem, labTemp,
                    labTopP, labTopK, labRep);
            if (err != null) {
                setStatus("Reglages refuses : " + err);
                return;
            }
            if (!prevSystem.equals(labSystem)) {
                // Le natif a vide le KV : contexte.md peut
                // repartir au prochain message.
                modelMemoryEmpty = true;
                pendingContext = contextCheck.isChecked()
                        && hasContext();
                persistPendingContext();
            }
        }
        setStatus(String.format(Locale.FRANCE,
                "Reglages labo appliques : temp=%.2f top_p=%.2f "
                + "top_k=%d anti-rep=%.2f max_tokens=%d. "
                + "Si le prompt systeme a change, conversation "
                + "reinitialisee. %s",
                labTemp, labTopP, labTopK, labRep, labMaxTokens,
                battery()));
    }

    private void resetLab() {
        labSystem = Lab.DEFAULT_SYSTEM;
        labTemp = Lab.TEMP_DEFAULT;
        labTopP = Lab.TOP_P_DEFAULT;
        labTopK = Lab.TOP_K_DEFAULT;
        labRep = Lab.REP_DEFAULT;
        labMaxTokens = Lab.MAX_TOKENS_DEFAULT;
        saveLabPrefs();
        showLab();
        applyLab();
    }
}
