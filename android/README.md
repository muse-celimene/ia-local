# ia-local v2.0 — app Android, mémoire locale

Chat 100 % local avec Luth-1.7B-Instruct quantifié Q4 g32, moteur
maison C++ (kernel SDOT NEON x4 lignes, 2 threads gros cœurs,
KV cache fp16, contexte 2048). Aucune permission Android, en
particulier aucun réseau : le mode avion est l'état normal.

## Pack modèle

L'APK ne contient pas le modèle. Le pack `luth-1.7b-q4.ialocal`
(1 075 796 352 octets, SHA-256
`6e11065e0ab07bf595d65decf996fd47dcd810967769b392da405f61fa328f40`)
est livré en 5 parties de 256 Mio max :
`luth-1.7b-q4.ialocal.part00` à `part03` (268 435 456 octets
chacune) et `part04` (2 054 528 octets). Dans l'app,
« Choisir le pack ou ses 5 parties » ouvre le sélecteur de
fichiers Android (Storage Access Framework, sélection multiple,
aucune permission stockage) : sélectionnez les 5 parties
ensemble (appui long puis cocher les 5). L'app les trie par nom
affiché, exige exactement part00..part04, puis les concatène
en flux vers un temporaire : statut immédiat dès la sélection,
progression tous les 8 Mo, copie plafonnée par partie et au
total, taille exacte réelle de chaque partie vérifiée pendant
la copie, puis SHA-256 final
avant renommage et chargement. Aucun rejet sur la taille
déclarée par le fournisseur SAF : sur le Galaxy, il déclarait
0 octet pour des parties locales réelles (rejet v1.1) ; seule
la taille réellement lue compte. Partie manquante, en trop,
mauvais nom ou mauvaise taille : rejet propre, temporaire
supprimé. Le pack entier en un seul fichier reste accepté
(même vérification). Le tokenizer (3,4 Mo) est un asset de
l'APK, extrait au premier lancement. L'app ne télécharge rien
elle-même.

## Structure

- `src/re/celimene/ialocal/app/MainActivity.java` : UI Java pure,
  aucun AndroidX. État du pack, chat en streaming, envoyer/stop,
  nouvelle conversation, tok/s et température batterie avant/après,
  bibliothèque locale, RAG, skills, création de skill.
- `src/re/celimene/ialocal/app/Library.java` : documents et skills
  Markdown en stockage interne (import SAF text/* multi-sélection,
  512 Ko/fichier, 20 Mo total, 200 fichiers/dossier, noms assainis,
  binaire rejeté, suppression, persistance entre lancements).
- `src/re/celimene/ialocal/app/Bm25.java` : RAG lexical BM25 maison
  (extraits ~600 caractères, recouvrement 100, index inversé en
  mémoire reconstruit au lancement, top 3, budget 2 400 caractères,
  sources affichées, interrupteur RAG). Skills : sélection auto par
  recouvrement lexical (seuil 0,25) ou manuelle (bouton cyclique
  auto/aucun/chaque skill), instructions injectées en préfixe
  (budget 3 000 caractères), skill actif affiché dans les sources.
  Création de skill : sujet saisi, brouillon Markdown structuré
  généré par le modèle, éditable, enregistré seulement après
  validation utilisateur, réutilisable immédiatement.
- `cpp/` : moteur durci (copie de `../engine/`) + `jni.cpp`.
  Session unique sous mutex, génération annulable, exceptions
  rattrapées à la frontière JNI, conversions UTF-8/UTF-16 propres.
- `assets/tokenizer.bin` : tables BPE Qwen.
- `.github/workflows/build-v1.yml` : à placer à la racine du dépôt
  (`.github/workflows/`), le projet vivant dans `android/`.
  Concurrency cancel-in-progress, caches NDK/Gradle, release `v2.0`
  avec l'APK uniquement.

`applicationId` : `re.celimene.ialocal.app`, distinct du benchmark
(`re.celimene.ialocal`) pour éviter tout conflit de signature.
versionCode 4, versionName 2.0, compile/target 34, min 26,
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
