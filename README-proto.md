# ia-local — prototype benchmark v0.4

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
Les shaders `cpp/*.comp` sont compilés au build par le `glslc` du NDK
(`<NDK>/shader-tools/<host-tag>/glslc`, SPIR-V Vulkan 1.0) ; si `glslc`
est introuvable, le build échoue proprement. Fallback explicite
uniquement : `-DIA_LOCAL_USE_EMBEDDED_SPV=ON` (SPIR-V embarqué corrigé
de `cpp/shaders_spv.h`).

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

La v0.4 pousse les deux pistes ouvertes par la v0.3. CPU : SDOT
multi-lignes (2 et 4 lignes par thread, activations int8 chargées une
fois par groupe et réutilisées en registres, unpack par shifts signés
sur nibbles signés, variante prefetch du bloc suivant), SDOT groupe 32
scales fp16 (~9,44 Mo), SDOT v0.3 gardé en référence. GPU : matvec
split-K float vec4 et Q4 (chaque ligne découpée en 8/16 partiels,
32-64k threads au lieu de 4096, réduction finale séparée
déterministe, sans atomiques). Soumissions séparées anti-watchdog
inchangées (une mesure par soumission, répétitions adaptées).
Boutons :
**CPU seul**, **Vulkan seul**, **Tout**. Avant chaque étape, l'app écrit
l'étape courante dans ses préférences (commit synchrone) ; si elle plante,
rouvrir l'app affiche « Plantage précédent après l'étape : X ». Le
marqueur n'est effacé qu'en fin normale d'un run. Procédure : lancer
**CPU seul** (récupère les mesures CPU/Q4), copier le rapport, puis
**Vulkan seul** ; en cas de plantage, rouvrir et noter l'étape affichée.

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
- **Matvec Q4** : ancien kernel en référence (1/2 threads), puis
  kernels optimisés épinglés gros cœurs en 1/2 threads — float g32
  entrelacé, SDOT int8 g32 (référence v0.3), SDOT g32 scales fp16,
  SDOT multi-lignes x2/x4 (+prefetch, x4 fp16), SDOT/float g64 scales
  fp16 (~8,91 Mo). Écart vs référence scalaire affiché pour chaque
  variante. Objectif : approcher le plancher mémoire (~0,95 ms pour
  10,5 Mo à 11 Go/s).
- **GPU Vulkan compute** (chargé dynamiquement via `libvulkan.so`,
  shaders `cpp/*.comp` compilés au build par le `glslc` du NDK) :
  matvec naïf (référence), coalescé transposé, coalescé vec4, vec4
  split-K 8/16, Q4 GPU coalescé, Q4 split-K 8/16, matmul 512³. Chaque mesure = soumissions séparées avec
  fence (anti-watchdog), répétitions adaptées au premier temps mesuré,
  écart vs CPU affiché. OpenCL n'est plus qu'un constat rapide.

Résultats v0.1 sur l'appareil : bande passante ~10-11 Go/s, matvec float
meilleur à 1 thread (6,99 ms, 9,61 Go/s), OpenCL indisponible.
Résultats CPU v0.2.1 : bande passante copie 11,52 Go/s (1 thread),
matvec float 6,01 ms épinglé cpu6, matvec Q4 meilleur à 2 threads
(7,80 ms, 1,34 Go/s de poids : limité par la déquantification, ~8× de
marge avant le plafond mémoire), matmul CPU 6,24 GFLOPS.
La v0.2.1 plantait dans `vkCreateComputePipelines` (OpPhi SPIR-V mal
encodés) ; la v0.2.2 (SPIR-V via `glslc`) a mesuré l'Adreno 618
(Vulkan 1.1.128) : pipeline trivial OK, copie matrice vers buffer GPU
2,64 Go/s, matvec GPU naïf 40,71 ms/token (1,65 Go/s, lectures non
coalescées), puis `VK_ERROR_DEVICE_LOST` (-4) sur la boucle de
soumission (50 dispatchs en une soumission ≈ 2 s, watchdog probable) ;
le matmul GPU n'a pas été atteint.
Résultats v0.3 sur l'appareil (37,4-37,6 °C, stable) : dotprod oui.
CPU : bande passante copie 10,93 Go/s (1 thread), matvec float
5,81 ms (1 thread, 11,55 Go/s), Q4 ancien 7,22 ms (2 threads), Q4
float entrelacé 4,85 ms, **Q4 SDOT g32 2,14 ms à 2 threads épinglés
cpu6/cpu7 (4,90 Go/s de poids, 15,68 GFLOPS, écart max 0,024 lié à la
quantification int8 des activations)**, SDOT g64 scales fp16 2,25 ms,
matmul CPU 6,85 GFLOPS. Le decode CPU SDOT est donc ~3,4x plus rapide
que l'ancien Q4, plancher mémoire ~0,95 ms encore ~2,3x plus bas.
GPU Vulkan : shared memory 32 768 o (offset corrigé), aucun device
lost, contrôles exacts ; matvec naïf 156,62 ms en soumissions
séparées, coalescé 27,91 ms, coalescé vec4 11,56 ms (5,80 Go/s),
Q4 GPU coalescé 9,14 ms (plus lent que l'ancien Q4 CPU), matmul GPU
5,05 GFLOPS (CPU 6,85). GPU decode perdant à 4096 threads : d'où le
split-K v0.4. Le build v0.3 a pris 27 min, bloqué sur l'installation
du NDK par sdkmanager : la v0.4 ajoute un cache NDK/Gradle
(actions/cache) et l'annulation des runs intermédiaires
(concurrency cancel-in-progress).
