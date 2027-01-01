# ia-local v1 — app Android

Chat 100 % local avec Luth-1.7B-Instruct quantifié Q4 g32, moteur
maison C++ (kernel SDOT NEON x4 lignes, 2 threads gros cœurs,
KV cache fp16, contexte 2048). Aucune permission Android, en
particulier aucun réseau : le mode avion est l'état normal.

## Pack modèle

L'APK ne contient pas le modèle. Le pack `luth-1.7b-q4.ialocal`
(1 075 796 352 octets, SHA-256
`6e11065e0ab07bf595d65decf996fd47dcd810967769b392da405f61fa328f40`)
est livré séparément : dans l'app, « Choisir le pack modèle » ouvre
le sélecteur de fichiers Android (Storage Access Framework, aucune
permission stockage), copie en stockage interne avec progression,
puis vérifie taille et SHA-256 avant chargement. Tout fichier non
conforme est rejeté et supprimé. Le tokenizer (3,4 Mo) est un asset
de l'APK, extrait au premier lancement.

Choix de livraison du pack à trancher avant publication (décision
ultérieure) : asset de release GitHub séparé (limite 2 Go par
fichier, compatible), ou transfert direct sur le téléphone. Dans
les deux cas, l'app ne télécharge rien elle-même.

## Structure

- `src/re/celimene/ialocal/app/MainActivity.java` : UI Java pure,
  aucun AndroidX. État du pack, chat en streaming, envoyer/stop,
  nouvelle conversation, tok/s et température batterie avant/après.
- `cpp/` : moteur durci (copie de `../engine/`) + `jni.cpp`.
  Session unique sous mutex, génération annulable, exceptions
  rattrapées à la frontière JNI, conversions UTF-8/UTF-16 propres.
- `assets/tokenizer.bin` : tables BPE Qwen.
- `.github/workflows/build-v1.yml` : à placer à la racine du dépôt
  (`.github/workflows/`), le projet vivant dans `android/`.
  Concurrency cancel-in-progress, caches NDK/Gradle, release `v1.0`
  avec l'APK uniquement.

`applicationId` : `re.celimene.ialocal.app`, distinct du benchmark
(`re.celimene.ialocal`) pour éviter tout conflit de signature.
versionCode 1, versionName 1.0, compile/target 34, min 26,
arm64-v8a uniquement, AGP 8.5.2, NDK 26.1.10909125, CMake 3.22.1.

## Durcissement moteur (remarques vérificateur)

- Formes de tous les tenseurs validées contre l'en-tête du pack
  (embed, normes, projections par couche, head_dim ≤ 128,
  n_heads % n_kv_heads == 0, doublons rejetés, alignements).
- Tokenizer : offsets monotones depuis 0, byte_to_id/merges/
  spéciaux dans le vocabulaire, plages Unicode triées, taille exacte.
- `#include <immintrin.h>` en tête de `kernel.h`.
- `Pool::init` idempotent (rechargement de session propre) :
  ancien job effacé, workers démarrant à la génération courante
  capturée sous mutex avant spawn (jamais de rejeu, test
  `tests/test_pool.cpp`), affinité sur les gros cœurs triés par
  `cpuinfo_max_freq` (thread appelant épinglé dans
  `parallel_for`/`nativeGenerate`, worker sur le suivant).
- Sampling masqué au vocabulaire du tokenizer (151669, les 267
  lignes de padding du pack ne sont jamais échantillonnées).
- JNI : exceptions Java pendantes vérifiées/effacées avant tout
  appel suivant ; tour fermé par `im_end` dans le KV après EOS
  (et au plafond de tokens), session réinitialisée si annulation
  en plein prefill/génération ou erreur de callback.
- Copie SAF plafonnée à `PACK_SIZE + 1` octets lus ; état Java
  `busy`/`loading`/`modelReady` volatiles sous verrou, boutons
  désactivés pendant copie/chargement/remplacement.
- Tokenizer extrait sous nom versionné par empreinte, vérifié
  taille + SHA-256 avant réutilisation comme après extraction ;
  tables u32 copiées par `memcpy` (aucun accès non aligné),
  rechargement atomique (anciens spéciaux/merges remplacés).
- Plus de `MADV_SEQUENTIAL` : aucun avis mémoire, le decode relit
  tout le pack à chaque token.
- `Pack::open` idempotent (ancien mmap/fd libérés au rechargement).

## Validations locales

- Moteur hôte recompilé sans warning, génération réelle sur le pack
  Luth (prompt français, réponse cohérente).
- Tests tokenizer rejoués : 23/23 vecteurs conformes.
- `jni.cpp` + moteur : syntaxe vérifiée avec stub JNI.
- Workflow YAML parsé.
- Non testé localement (pas de SDK/NDK/javac ici, aucun
  téléchargement) : compilation Android réelle, validée par le
  build GitHub Actions ; comportement SAF sur l'appareil.
