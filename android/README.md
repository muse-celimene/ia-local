# ia-local v2.5 persistance, skills guides, synthese de contexte — app Android, mémoire locale, réglages de test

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
- `src/re/celimene/ialocal/app/SkillSelect.java` : sélection auto
  de skill stricte, logique pure testable hors appareil.
- `src/re/celimene/ialocal/app/Lab.java` : réglages labo v2.3 et
  commandes explicites, logique pure testable hors appareil.
- `src/re/celimene/ialocal/app/Bm25.java` : RAG lexical BM25 maison
  (extraits ~600 caractères, recouvrement 100, index inversé en
  mémoire reconstruit au lancement, top 3, budget 2 400 caractères,
  sources affichées, interrupteur RAG). Skills : sélection auto
  stricte v2.2 (`SkillSelect.java` : score pondéré nom/déclencheurs
  sur nom + en-tête 400 caractères, seuil 0,5, ≥ 2 mots communs,
  pas d'égalité ; un skill « action » exige un déclencheur fort
  — webapp/html/page/application/outil/calculatrice — et une
  question de capacité « sais tu / peux tu / quelles sont » ne
  le déclenche jamais) ou manuelle (bouton cyclique
  auto/aucun/chaque skill, prioritaire ; mode aucun respecté),
  instructions injectées en préfixe avec en-tête conditionnel
  (appliquer seulement si la demande correspond, sinon répondre
  normalement ; budget 3 000 caractères), skill actif affiché
  dans les sources. Fait appareil 2027-01-02 : « sais tu
  calculer » avait sélectionné webapp-monopage à tort (réponse
  HTML) ; cas de test hôte : cette question → aucun skill,
  « réalisons une webapp calculatrice scientifique monopage »
  → webapp, « calcule log(2) » → pas webapp. Correction
  vérificateur : la formulation longue réelle « réalisons une
  petite webapp monopage réalisant une calculatrice
  scientifique, tu es libre d'utiliser les langages de script
  que tu veux » scorait 0,235 (dénominateur dilué,
  calculatrice ≠ calculateur) ; normalisation morphologique
  simple (famille calcul*, pluriels) + critère déclencheur
  fort distinct du score (déclencheur + ≥ 2 correspondances
  fortes nom/en-tête, hors capacité) → webapp, sans rouvrir
  « sais tu calculer » / « calcule log(2) » / « peux tu faire
  une webapp ».
  Création de skill : sujet saisi, brouillon Markdown structuré
  généré par le modèle, éditable, enregistré seulement après
  validation utilisateur, réutilisable immédiatement.
- `cpp/` : moteur durci (copie de `../engine/`) + `jni.cpp`.
  Session unique sous mutex, génération annulable, exceptions
  rattrapées à la frontière JNI, conversions UTF-8/UTF-16 propres.
- `assets/tokenizer.bin` : tables BPE Qwen.
- `.github/workflows/build-v1.yml` : à placer à la racine du dépôt
  (`.github/workflows/`), le projet vivant dans `android/`.
  Concurrency cancel-in-progress, caches NDK/Gradle, release `v2.4`
  avec l'APK uniquement.

`applicationId` : `re.celimene.ialocal.app`, distinct du benchmark
(`re.celimene.ialocal`) pour éviter tout conflit de signature.
versionCode 8, versionName 2.4, compile/target 34, min 26,
arm64-v8a uniquement, AGP 8.5.2, NDK 26.1.10909125, CMake 3.22.1.

## Réglages labo et commandes explicites (v2.3)

Demande utilisateur 2027-01-02 : savoir si Luth utilise
skills/documents quand on le lui dit, sinon version de test
paramétrable. Section « Réglages labo » dans l'app : prompt
système éditable (défaut « Tu es un assistant utile, concis et
en français. », borné 2 000 caractères, bouton Défauts),
température 0–1,5, top_p 0–1, top_k 0–100, intensité
anti-répétition 0–2 (0 = pénalités et no-repeat-4gram off, le
filet anti-boucle reste actif ; 1 = réglages v2.1 validés ;
2 = double), max tokens 64–1024 (création de skill : au moins
512). Valeurs bornées des deux côtés Java et natif, persistées
en SharedPreferences, appliquées via `nativeSetParams` au
chargement et au bouton Appliquer. Changer le prompt système
après le premier tour réinitialise le KV (l'ancien système y
est déjà prefill) ; les paramètres de sampling s'appliquent au
tour suivant sans reset.

Commandes explicites dans le message, pour ce tour seulement :
« utilise tes skills » force la sélection auto même en mode
aucun/manuel, « utilise le skill X » force le skill nommé
(correspondance sur le nom, insensible aux accents ; introuvable
ou ambigu = signalé, aucun skill injecté), « utilise tes
documents » / « cherche dans tes documents » force le RAG même
si l'interrupteur est éteint. Sans commande, comportement v2.2
inchangé. Le résumé des sources dit ce qui a été forcé, et
chaque tour affiche un diagnostic : skill injecté ou aucun,
nombre d'extraits RAG, taille du prompt injecté en caractères,
paramètres de sampling utilisés.

## UX onglets (v2.4)

Retour Galaxy sur v2.3 : réponse invisible, compteur de tokens
jugé élevé. Cause : tous les contrôles (pack, bibliothèque,
labo) empilés au-dessus du chat écrasaient la zone conversation,
et sources + diagnostic précédaient la réponse. v2.4 : onglets
Chat | Bibliothèque | Réglages en haut, Chat par défaut et
prioritaire (conversation presque plein écran, message +
Envoyer/Stop toujours visibles, statut compact une ligne,
seule action hors envoi : nouvelle conversation). Bibliothèque :
import docs/skills, RAG, mode skill, création/enregistrement de
skill. Réglages : pack/modèle et labo. Streaming token par token
sur le fil UI avec défilement automatique ; rien entre la
question et la réponse, diagnostic replié en une ligne `[diag]`
sous la réponse. Compteur explicite « réponse : N tokens en X s
= Y tok/s (prompt non compté) » : le natif ne compte que les
tokens générés du tour, ni prompt ni historique. Bouton « Nouvelle
conversation (reset KV) » : KV et historique anti-répétition
vidés (vérifié côté natif, `reset_session`).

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
- Anti-répétition v2.1 (boucle observée sur Galaxy le 2027-01-02 :
  239 tokens à 5,56 tok/s puis motif « à la rédaction de
  textes, » répété jusqu'à arrêt manuel) : pénalité type CTRL
  1,08 + présence 0,10 + fréquence 0,05/occurrence (plafond 0,60)
  sur les 128 derniers tokens générés du tour, blocage
  no-repeat-4gram sur tout le tour, EOS/BOS/tokens spéciaux
  exemptés, détection de boucle en secours (motif exact répété
  3× sur ≥ 24 tokens ou 4× sur ≥ 16) avec arrêt propre du tour
  et statut explicite « Arret anti-boucle ». Plafond de
  génération 512 → 384 tokens (création de skill : 512 conservé).
  Sampling inchangé : température 0,7, top_p 0,8, top_k 20.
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
- Anti-répétition v2.1 validé sur hôte (pack réel) : le prompt du
  plantage bouclait avant (seed 1, 300 tokens, 153/297 4-grammes
  répétés), il se termine proprement après (81 tokens, 0 répété) ;
  deux générations longues de 384 tokens (Réunion, conseils
  batterie) sans aucun 4-gramme répété, français préservé ;
  greedy anti-répétition désactivé bit-identique à la v2.0 ;
  tests unitaires sampler (blocage 4-gramme, exemption EOS,
  pénalité, détection de boucle, non-boucle de liste) OK.
- Tests tokenizer rejoués : 23/23 vecteurs conformes.
- `jni.cpp` + moteur : syntaxe vérifiée avec stub JNI.
- Workflow YAML parsé.
- Non testé localement (pas de SDK/NDK/javac ici, aucun
  téléchargement) : compilation Android réelle, validée par le
  build GitHub Actions ; comportement SAF sur l'appareil.


## Persistance, skills guidés, synthèse (v2.5)

- Réduire puis rappeler l'app ne réinitialise plus rien :
  conversation affichée, brouillons (message, sujet, skill,
  synthèse), onglet courant, interrupteur RAG, mode skill et
  réglages labo sont sauvegardés (`onPause`, fin de tour) et
  restaurés au retour/relance ; le pack interne est rechargé
  automatiquement. `configChanges` couvre orientation/clavier.
- Arrière-plan honnête : la génération continue sur son thread
  quand l'app est réduite et le résultat s'affiche au retour,
  tant qu'Android ne tue pas le processus. Aucun service, aucune
  permission : si le processus est tué (mémoire, batterie),
  l'état est restauré avec un message « génération
  interrompue », la demande est à relancer.
- Création de skill guidée : gabarit imposé (titre,
  ## Déclencheur, ## Méthode, ## Exemple, ## Garde-fous),
  validation avant sauvegarde (sections présentes et dans
  l'ordre, 200-6 000 caractères), bouton « Tester le skill
  créé » avant enregistrement, sauvegarde toujours après
  validation utilisateur.
- Synthèse de contexte : bouton dans Bibliothèque, Luth produit
  un résumé structuré (Faits, Décisions, Préférences, En cours)
  éditable, enregistré comme document `contexte.md`
  (écrasement), injectable automatiquement au premier message
  d'une nouvelle conversation (interrupteur). La synthèse se
  fait en session neuve : texte capturé, KV réinitialisé avant
  et après (conversation affichée conservée), extrait borné à
  3 600 caractères et sortie à 384 tokens pour tenir dans le
  contexte de 2 048 tokens même sur une longue conversation.
- Restauration honnête : le KV modèle n'est jamais restauré.
  Conversation restaurée non vide = `contexte.md` réinjecté au
  premier message s'il existe et si l'interrupteur est actif,
  sinon avertissement explicite « mémoire modèle vide » dans la
  conversation et le statut. L'armement d'injection
  (`pending_context`) est persisté.
