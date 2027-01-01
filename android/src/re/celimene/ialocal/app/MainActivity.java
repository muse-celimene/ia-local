package re.celimene.ialocal.app;

import android.app.Activity;
import android.content.Intent;
import android.content.IntentFilter;
import android.net.Uri;
import android.os.BatteryManager;
import android.os.Bundle;
import android.view.View;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.security.MessageDigest;
import java.util.Locale;

/**
 * ia-local v1 : chat 100 % local avec Luth-1.7B Q4.
 *
 * Aucune permission : le pack modele (1,08 Go) est choisi par
 * l'utilisateur via le Storage Access Framework
 * (ACTION_OPEN_DOCUMENT), copie en stockage interne, puis verifie
 * par taille et SHA-256 avant tout chargement. Le tokenizer est un
 * asset extrait au premier lancement. Generation native sur thread
 * d'arriere-plan, streaming token par token, annulable.
 */
public class MainActivity extends Activity {

    static {
        System.loadLibrary("ialocal");
    }

    private static final int REQ_PACK = 1;
    private static final long PACK_SIZE = 1075796352L;
    private static final String PACK_SHA256 =
            "6e11065e0ab07bf595d65decf996fd47dcd810967769b392da405f61fa328f40";
    private static final String PACK_NAME = "luth-1.7b-q4.ialocal";
    private static final int MAX_TOKENS = 512;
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
    private native void nativeStop();
    private native String nativeReset();

    private TextView statusView;
    private TextView chatView;
    private ScrollView chatScroll;
    private EditText promptView;
    private Button chooseButton;
    private Button sendButton;
    private Button stopButton;
    private Button resetButton;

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

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        int pad = (int) (16 * getResources().getDisplayMetrics().density);
        root.setPadding(pad, pad, pad, pad);

        TextView title = new TextView(this);
        title.setText("ia-local v1 — Luth-1.7B local");
        title.setTextSize(20);
        root.addView(title);

        statusView = new TextView(this);
        statusView.setText("Verification du pack...");
        root.addView(statusView);

        chooseButton = new Button(this);
        chooseButton.setText("Choisir le pack modele (1,08 Go)");
        chooseButton.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) { choosePack(); }
        });
        root.addView(chooseButton);

        chatView = new TextView(this);
        chatView.setTextSize(16);
        chatView.setTextIsSelectable(true);
        chatScroll = new ScrollView(this);
        chatScroll.addView(chatView);
        root.addView(chatScroll, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));

        promptView = new EditText(this);
        promptView.setHint("Votre message...");
        root.addView(promptView);

        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        sendButton = new Button(this);
        sendButton.setText("Envoyer");
        sendButton.setEnabled(false);
        sendButton.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) { send(); }
        });
        row.addView(sendButton);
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
                    chatView.setText("");
                    setStatus("Nouvelle conversation. " + battery());
                } else {
                    setStatus("Reset refuse : " + err);
                }
            }
        });
        row.addView(resetButton);
        root.addView(row);

        setContentView(root);
        prepareModel();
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
            @Override public void run() { statusView.setText(s); }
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
                                + "Choisissez le fichier " + PACK_NAME
                                + " (1 075 796 352 octets). " + battery());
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
                    modelReady = true;
                    setStatus("Modele pret (Luth-1.7B Q4, 2 threads). "
                            + battery());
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
        startActivityForResult(intent, REQ_PACK);
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode,
                                    Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode != REQ_PACK || resultCode != RESULT_OK
                || data == null || data.getData() == null) return;
        final Uri uri = data.getData();
        synchronized (stateLock) {
            if (busy || loading) return;
            busy = true;  // envoi/reset/choix bloques pendant la copie
        }
        setBusyUi(true);
        new Thread(new Runnable() {
            @Override public void run() {
                File tmp = new File(getFilesDir(), PACK_NAME + ".tmp");
                boolean copied = false;
                try {
                    InputStream in = getContentResolver()
                            .openInputStream(uri);
                    if (in == null) throw new Exception("lecture refusee");
                    try {
                        FileOutputStream out = new FileOutputStream(tmp);
                        try {
                            MessageDigest md =
                                    MessageDigest.getInstance("SHA-256");
                            byte[] buf = new byte[1 << 20];
                            long done = 0;
                            int n;
                            long lastReport = 0;
                            // Plafond PACK_SIZE+1 : un fichier trop
                            // gros est rejete sans remplir le stockage.
                            while (done <= PACK_SIZE
                                    && (n = in.read(buf, 0,
                                            (int) Math.min(buf.length,
                                                    PACK_SIZE + 1 - done))) > 0) {
                                out.write(buf, 0, n);
                                md.update(buf, 0, n);
                                done += n;
                                if (done - lastReport > 32L << 20) {
                                    lastReport = done;
                                    setStatus(String.format(Locale.FRANCE,
                                            "Copie du pack : %.0f / 1 076 Mo...",
                                            done / 1e6));
                                }
                            }
                            if (done != PACK_SIZE) {
                                tmp.delete();
                                setStatus("Taille incorrecte : "
                                        + (done > PACK_SIZE
                                                ? "plus de " + PACK_SIZE
                                                : String.valueOf(done))
                                        + " octets, attendu " + PACK_SIZE
                                        + ". Fichier rejete.");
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
                    } finally {
                        in.close();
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

    private void send() {
        final String prompt = promptView.getText().toString().trim();
        if (prompt.isEmpty()) return;
        synchronized (stateLock) {
            if (busy || loading || !modelReady) return;
            busy = true;
            generating = true;
        }
        promptView.setText("");
        chatView.append("\nVous : " + prompt + "\n\nAssistant : ");
        scrollToBottom();
        setBusyUi(true);
        final String before = battery();
        setStatus("Generation... " + before);
        new Thread(new Runnable() {
            @Override public void run() {
                String result = nativeGenerate(prompt, MAX_TOKENS);
                synchronized (stateLock) { busy = false; generating = false; }
                setBusyUi(false);
                runOnUiThread(new Runnable() {
                    @Override public void run() {
                        chatView.append("\n");
                        scrollToBottom();
                    }
                });
                if (result != null && result.startsWith("ERREUR")) {
                    setStatus(result + " " + battery());
                } else if (result != null) {
                    String[] parts = result.split("\\|");
                    if (parts.length == 3) {
                        setStatus(String.format(Locale.FRANCE,
                                "%s tokens en %s s = %s tok/s. Avant : %s"
                                + " Apres : %s",
                                parts[0], parts[1], parts[2],
                                before, battery()));
                    } else {
                        setStatus("Termine. " + battery());
                    }
                }
            }
        }).start();
    }
}
