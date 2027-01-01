package re.celimene.ialocal;

import android.app.Activity;
import android.content.Intent;
import android.content.IntentFilter;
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
 * ia-local, prototype benchmark v0.
 *
 * Java pur, aucune dependance : UI programmatique, mesures en natif
 * (voir cpp/bench.cpp). Aucune permission reseau.
 */
public class MainActivity extends Activity {

    static {
        System.loadLibrary("bench");
    }

    /** Lance tous les benchmarks natifs, retourne le rapport formate. */
    private native String runBenchmarks();

    private Button runButton;
    private TextView resultsView;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        int pad = (int) (16 * getResources().getDisplayMetrics().density);
        root.setPadding(pad, pad, pad, pad);

        TextView title = new TextView(this);
        title.setText("ia-local — benchmark v0");
        title.setTextSize(20);
        root.addView(title);

        TextView info = new TextView(this);
        info.setText(deviceInfo());
        root.addView(info);

        runButton = new Button(this);
        runButton.setText("Lancer les benchmarks");
        runButton.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                runAll();
            }
        });
        root.addView(runButton);

        resultsView = new TextView(this);
        resultsView.setTypeface(android.graphics.Typeface.MONOSPACE);
        resultsView.setTextSize(13);
        resultsView.setTextIsSelectable(true);
        resultsView.setText("Pret. Le lancement prend quelques secondes;\n"
                + "le telephone peut chauffer, c'est une des mesures.\n");

        ScrollView scroll = new ScrollView(this);
        scroll.addView(resultsView);
        root.addView(scroll, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));

        setContentView(root);
    }

    private void runAll() {
        runButton.setEnabled(false);
        final String tempBefore = batteryTemperature();
        resultsView.setText("Mesures en cours...\nTemperature batterie avant : "
                + tempBefore + "\n");

        new Thread(new Runnable() {
            @Override
            public void run() {
                String report;
                try {
                    report = runBenchmarks();
                } catch (Throwable t) {
                    report = "Erreur native : " + t + "\n";
                }
                final String text = "Temperature batterie avant : " + tempBefore + "\n"
                        + "Temperature batterie apres : " + batteryTemperature() + "\n\n"
                        + report;
                runOnUiThread(new Runnable() {
                    @Override
                    public void run() {
                        resultsView.setText(text);
                        runButton.setEnabled(true);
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
