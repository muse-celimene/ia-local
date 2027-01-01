# ia-local — prototype benchmark v0.2

Mesurer sur le Galaxy SM-A715F/DS (Snapdragon 730, Adreno 618, 6 Go RAM)
ce qui décidera la répartition CPU/GPU du moteur d'inférence :
bande passante mémoire, matvec float et Q4 (decode), matmul (prefill),
GPU Adreno via Vulkan compute.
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

1. Télécharger l'APK depuis la release GitHub du dépôt
   `muse-celimene/ia-local` uniquement, et vérifier son empreinte
   SHA-256 contre celle annoncée avant installation.
2. Autoriser temporairement l'installation depuis la source utilisée,
   installer, puis révoquer aussitôt cette autorisation
   (Paramètres → Applications → Accès spécial → Installer des applis
   inconnues). APK debug non signé pour le Play Store : normal.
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
- **Matvec float 1 thread épinglé** sur le plus gros cœur (affinité) :
  la v0.1 a montré 1 thread meilleur que 2/4/8 ; le placement change-t-il
  encore le résultat ?
- **Matvec Q4** (groupes de 32, déquantification NEON à la volée) en
  1/2/4 threads : ms/token et Go/s sur les poids quantifiés (~10,5 Mo, scales float incluses).
  C'est la mesure clé du decode réel : extrapolée à un modèle, elle donne
  les tokens/s selon les paramètres actifs par token.
- **GPU Vulkan compute** (chargé dynamiquement via `libvulkan.so`,
  SPIR-V précompilé embarqué dans `cpp/shaders_spv.h`, sources GLSL
  équivalentes `cpp/*.comp` non utilisées au build) : nom du GPU,
  version API, limites workgroup, copie de la matrice, matvec et matmul
  kernel seul (dispatchs répétés, une soumission) et avec
  soumission+attente par itération, écart de résultat vs CPU.
  OpenCL, bloqué sur l'appareil en v0.1, n'est plus qu'un constat rapide.

Résultats v0.1 sur l'appareil : bande passante ~10-11 Go/s, matvec float
meilleur à 1 thread (6,99 ms, 9,61 Go/s), OpenCL indisponible.
La v0.2 tranche : decode Q4 CPU vs Adreno Vulkan, coût de soumission GPU
par token, intérêt du prefill GPU.
