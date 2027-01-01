package re.celimene.ialocal;

import android.app.Activity;
import android.content.Intent;
import android.content.IntentFilter;
import android.content.SharedPreferences;
import android.os.BatteryManager;
import android.os.Build;
import android.os.Bundle;
import android.view.View;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import java.util.Locale;

/**
 * ia-local, prototype benchmark v0.2.1 (diagnostic).
 *
 * Java pur, aucune dependance : UI programmatique, mesures en natif
 * (voir cpp/bench.cpp). Aucune permission reseau.
 *
 * Diagnostic plantage : avant chaque etape, le natif appelle
 * onBenchStep(), qui ecrit l'etape courante dans SharedPreferences
 * avec commit() synchrone. Si le processus meurt pendant une etape,
 * le marqueur reste et s'affiche au prochain lancement. Il n'est
 * efface qu'en fin normale d'un run.
 */
public class MainActivity extends Activity {

    static {
        System.loadLibrary("bench");
    }

    private static final int MODE_CPU = 0;
    private static final int MODE_VULKAN = 1;
    private static final int MODE_ALL = 2;

    private static final String PREFS = "bench_diag";
    private static final String KEY_STEP = "step";

    /** mode : 0 CPU seul, 1 Vulkan seul, 2 tout. */
    private native String runBenchmarks(int mode);

    private Button cpuButton;
    private Button vulkanButton;
    private Button allButton;
    private TextView resultsView;

    /** Appele par le natif avant chaque etape. Commit synchrone. */
    public void onBenchStep(String step) {
        getSharedPreferences(PREFS, MODE_PRIVATE)
                .edit().putString(KEY_STEP, step).commit();
    }

    private void clearStepMarker() {
        getSharedPreferences(PREFS, MODE_PRIVATE)
                .edit().remove(KEY_STEP).commit();
    }

    private String previousCrashStep() {
        SharedPreferences prefs = getSharedPreferences(PREFS, MODE_PRIVATE);
        return prefs.getString(KEY_STEP, null);
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        int pad = (int) (16 * getResources().getDisplayMetrics().density);
        root.setPadding(pad, pad, pad, pad);

        TextView title = new TextView(this);
        title.setText("ia-local — benchmark v0.2.1");
        title.setTextSize(20);
        root.addView(title);

        TextView info = new TextView(this);
        info.setText(deviceInfo());
        root.addView(info);

        cpuButton = makeButton(root, "CPU seul (bande passante, matvec, Q4, matmul)",
                MODE_CPU);
        vulkanButton = makeButton(root, "Vulkan seul (Adreno)", MODE_VULKAN);
        allButton = makeButton(root, "Tout", MODE_ALL);

        resultsView = new TextView(this);
        resultsView.setTypeface(android.graphics.Typeface.MONOSPACE);
        resultsView.setTextSize(13);
        resultsView.setTextIsSelectable(true);

        String crash = previousCrashStep();
        String head = "";
        if (crash != null) {
            head = "Plantage precedent apres l'etape : " + crash + "\n\n";
        }
        resultsView.setText(head
                + "Pret. Commencer par CPU seul, puis Vulkan seul :\n"
                + "si ca plante, rouvrir l'app, l'etape fautive s'affichera ici.\n");

        ScrollView scroll = new ScrollView(this);
        scroll.addView(resultsView);
        root.addView(scroll, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));

        setContentView(root);
    }

    private Button makeButton(LinearLayout root, String label, final int mode) {
        Button b = new Button(this);
        b.setText(label);
        b.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                runAll(mode);
            }
        });
        root.addView(b);
        return b;
    }

    private void setButtonsEnabled(boolean enabled) {
        cpuButton.setEnabled(enabled);
        vulkanButton.setEnabled(enabled);
        allButton.setEnabled(enabled);
    }

    private void runAll(final int mode) {
        setButtonsEnabled(false);
        final String tempBefore = batteryTemperature();
        resultsView.setText("Mesures en cours (mode " + mode + ")...\n"
                + "Temperature batterie avant : " + tempBefore + "\n");

        new Thread(new Runnable() {
            @Override
            public void run() {
                String report;
                onBenchStep("Demarrage mode " + mode);
                try {
                    report = runBenchmarks(mode);
                } catch (Throwable t) {
                    report = "Erreur native : " + t + "\n";
                }
                // Fin normale (meme avec erreur rapportee) : effacer.
                clearStepMarker();
                final String text = "Temperature batterie avant : " + tempBefore + "\n"
                        + "Temperature batterie apres : " + batteryTemperature() + "\n\n"
                        + report;
                runOnUiThread(new Runnable() {
                    @Override
                    public void run() {
                        resultsView.setText(text);
                        setButtonsEnabled(true);
                    }
                });
            }
        }, "bench").start();
    }

    private String deviceInfo() {
        Runtime rt = Runtime.getRuntime();
        return String.format(Locale.FRANCE,
                "%s %s (%s)\nAndroid %s (API %d), ABI %s\nCoeurs : %d, tas Java max : %d Mo\n"
                        + "Temperature batterie : %s\n",
                Build.MANUFACTURER, Build.MODEL, Build.DEVICE,
                Build.VERSION.RELEASE, Build.VERSION.SDK_INT,
                Build.SUPPORTED_ABIS.length > 0 ? Build.SUPPORTED_ABIS[0] : "?",
                rt.availableProcessors(), rt.maxMemory() / (1024 * 1024),
                batteryTemperature());
    }

    /** Temperature batterie via l'intent sticky, sans permission. */
    private String batteryTemperature() {
        try {
            Intent intent = registerReceiver(null,
                    new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
            if (intent == null) {
                return "inconnue";
            }
            int tenths = intent.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Integer.MIN_VALUE);
            if (tenths == Integer.MIN_VALUE) {
                return "inconnue";
            }
            int level = intent.getIntExtra(BatteryManager.EXTRA_LEVEL, -1);
            int scale = intent.getIntExtra(BatteryManager.EXTRA_SCALE, -1);
            String charge = (level >= 0 && scale > 0)
                    ? String.format(Locale.FRANCE, ", charge %d %%", level * 100 / scale)
                    : "";
            return String.format(Locale.FRANCE, "%.1f C%s", tenths / 10.0, charge);
        } catch (Exception e) {
            return "inconnue (" + e.getMessage() + ")";
        }
    }
}
