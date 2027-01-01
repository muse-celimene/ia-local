# ia-local — prototype benchmark v0

Mesurer sur le Galaxy SM-A715F/DS (Snapdragon 730, Adreno 618, 6 Go RAM)
ce qui décidera la répartition CPU/GPU du moteur d'inférence :
bande passante mémoire, matvec (decode), matmul (prefill), GPU OpenCL.
Aucune permission réseau, aucune dépendance, Java pur + C++17/NEON.

## Builder

Le build se fait sur GitHub Actions (pas de wrapper Gradle dans le dépôt) :

1. Pousser ce dossier à la racine du dépôt `ia-local`.
2. Onglet **Actions** → workflow **Build APK** (se lance à chaque push,
   ou manuellement via *Run workflow*).
3. À la fin du run, télécharger l'artifact **ia-local-bench-apk** :
   il contient `app-debug.apk` (nom exact selon Gradle).

Versions fixées : AGP 8.5.2, JDK 17, compileSdk/targetSdk 34, minSdk 26,
NDK 26.1.10909125, CMake 3.22.1, ABI `arm64-v8a` uniquement.

## Installer sur le Galaxy

1. Transférer l'APK sur le téléphone (câble, ou téléchargement direct).
2. L'ouvrir et autoriser l'installation depuis cette source si Android
   le demande. APK debug non signé pour le Play Store : normal.
3. Lancer **ia-local bench**. Idéalement : mode avion, batterie > 50 %,
   téléphone froid, luminosité basse — pour des chiffres comparables.

## Lancer

Bouton **Lancer les benchmarks** : quelques secondes de mesures, puis le
rapport complet s'affiche (texte sélectionnable, copiable). La température
batterie est relevée avant et après. Refaire 2–3 fois de suite montre
l'effet de la chauffe (throttling).

## Mesures attendues et lecture

- **Bande passante copie/triad** (1 et 4 threads) : le plafond mémoire
  réel du téléphone. C'est lui qui borne le decode.
- **Matvec 4096×4096 float** (64 Mo relus par token) en 1/2/4/8 threads :
  ms/token et Go/s. Le meilleur nombre de threads et l'écart au plafond
  mémoire disent si le CPU suffit au decode, et avec quelle marge.
  Rappel : en 4 bits, la même matrice pèse ~8 Mo, soit ~8× moins de
  trafic — extrapoler en conséquence.
- **Matmul 512³** 4 threads : GFLOPS CPU pour le prefill.
- **GPU OpenCL** (chargé dynamiquement via `libOpenCL.so`) : nom du
  périphérique, transfert de la matrice, matvec et matmul kernel seul,
  écart de résultat vs CPU. Si OpenCL est absent ou bloqué sur l'appareil,
  le rapport l'indique proprement et le repli envisagé est Vulkan compute.

Ces quatre chiffres tranchent : part du decode sur Adreno vs NEON,
intérêt du prefill GPU, taille de pack modèle tenable en 6 Go.
