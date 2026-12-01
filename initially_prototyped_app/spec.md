# ZebraTelescope — Spec app Android (DWARF + MegaDetector + ByteTrack)

Oct 13, 2026 · @Antoine

## Objectif

Une app Android (Google Pixel 6, Android 17) qui pilote un télescope DWARF en Wi-Fi et exécute le protocole ZebraTelescope en 5 phases : scan 360°, choix d'une working area, détection + tracking des zèbres (MegaDetector + ByteTrack sur le téléphone), puis tracking séquentiel de chaque individu avec le tracker intégré du DWARF, le tout enregistré avec métadonnées.

C'est une expérience préliminaire pour The Wilds (Ohio), 5 zèbres, une après-midi. Priorité absolue : ça marche sur le terrain demain. Pas d'architecture, pas de tests, pas de features hors de ces 5 phases.

Le but scientifique derrière : collecter des données vidéo exploitables pour la ré-identification par rayures (capture-recapture avec re-ID comme marque virtuelle). La re-ID elle-même reste hors app, en post-traitement.

## Matériel, API DWARF et dépôts à utiliser

Le téléphone se connecte au hotspot Wi-Fi du DWARF et lui parle en WebSocket/protobuf ; le flux vidéo arrive en HTTP. Toute la logique (détection, tracking, machine à états, enregistrement) tourne sur le Pixel ; le DWARF n'est qu'une caméra PTZ avec un tracker intégré.

| Élément | Valeur | Source |
| --- | --- | --- |
| Téléphone | Google Pixel 6, Android 17, Kotlin + Jetpack Compose | — |
| Télescope | DWARF 3 : tele + wide 24 mm (40,8° FOV horizontal), moteurs pan/tilt, tracker SiamRPN sur NPU | [dwarf-ii-research](https://github.com/TherealJoeyw/dwarf-ii-research) |
| API de contrôle | `ws://<ip>:9900`, protobuf `WsPacket{cmd, data}`, keep-alive ping texte + ping frame | [dwarf-ii-research](https://github.com/TherealJoeyw/dwarf-ii-research) |
| Flux vidéo | HTTP port 8092 : `/mainstream` (tele), `/thirdstream` (wide) ; RTSP non confirmé | [PR #3 dwarf-ii-research](https://github.com/TherealJoeyw/dwarf-ii-research/pull/3) |
| Référence API la plus à jour | `stevejcl/dwarf_python_api`, branche V3 (protocole protobuf/WebSocket actuel, Dwarf II/3/Mini) : motor, camera, tracking, ping | [dwarf\_python\_api](https://github.com/stevejcl/dwarf_python_api) |
| Fichiers .proto | Dans `dwarf_python_api/proto/` du dépôt ci-dessus ; les compiler pour Kotlin avec protobuf-lite | [dwarf\_python\_api](https://github.com/stevejcl/dwarf_python_api) |
| Doc officielle API v2 | Feishu, lien dans le README de dwarf-ii-research | [API V2](https://tinyphoton.feishu.cn/docx/GBkcdldTIo3SrdxFJDscYVYDnvf) |
| Autres exemples | `stevejcl/dwarfium` (JS), `stevejcl/astro_dwarf_session` (Python, flux caméra live), org `DwarfTelescopeUsers` | [DwarfTelescopeUsers](https://github.com/DwarfTelescopeUsers) |
| Détecteur | MegaDetector v5a (YOLOv5) ou v6 compact, exporté en TFLite INT8, exécuté via TensorFlow Lite + délégué GPU/NNAPI | [MegaDetector](https://github.com/agentmorris/MegaDetector) |
| Tracker téléphone | ByteTrack réimplémenté en Kotlin (≈150 lignes : Kalman + IoU Hungarian, deux seuils) | — |

Points à vérifier en premier par Claude Code, avant d'écrire l'UI : (1) le nom exact de la commande moteur « slew à vitesse constante » et de la commande « start tracking sur une bbox » dans les .proto V3 ; (2) le format réel du flux `/mainstream` (MJPEG probable) ; (3) la position pan/tilt est-elle lisible en retour, sinon l'app l'estime par vitesse × temps.

MegaDetector sort 3 classes (animal, personne, véhicule), pas « zèbre ». À The Wilds avec 5 zèbres, la classe `animal` suffit ; la classe `zebra` d'un modèle COCO est l'alternative si MegaDetector ne tient pas sur le téléphone.

## Machine à états : les 5 phases

Une seule boucle, un seul état courant, affiché en bas à gauche de l'écran. L'enregistrement vidéo tourne du premier au dernier état sans interruption.

1. **IDLE** — connecté au DWARF, flux wide affiché, bouton « Démarrer ». Transition : appui sur Démarrer → début de l'enregistrement + SCAN.
2. **SCAN\_360** — le DWARF tourne en pan à `scanSpeed` °/s sur 360°, lentille wide. À chaque frame, MegaDetector compte les animaux ; l'app accumule une carte de densité angulaire (histogramme par bins de 5°, pondéré par la confiance). Transition : 360° atteints → SELECT\_AREA.
3. **SELECT\_AREA** — l'app choisit la fenêtre de `workingAreaDeg` (défaut 19°) qui maximise la densité, pointe le DWARF à son centre et attend l'arrêt du moteur (1 s). Transition automatique → DETECT\_GROUP. Si aucun animal détecté : retour SCAN\_360 après `rescanDelaySec`.
4. **DETECT\_GROUP** — lentille wide fixe pendant `groupWindowSec` (défaut 10 s). MegaDetector + ByteTrack attribuent un ID temporaire à chaque zèbre ; les tracks vivants à la fin de la fenêtre forment le « group sighting » (liste d'IDs + dernière bbox). Transition : fenêtre écoulée et ≥ 1 track → TRACK\_INDIVIDUAL ; 0 track → SCAN\_360.
5. **TRACK\_INDIVIDUAL** — pour chaque ID du group sighting, dans l'ordre : convertir sa bbox wide en commande « start tracking » du DWARF (tracker SiamRPN intégré, lentille tele), tenir `trackDurationSec` (défaut 60 s) puis « stop tracking ». Pendant ce temps l'app continue à faire tourner MegaDetector + ByteTrack sur le flux affiché, pour l'overlay et les métadonnées. Transition : dernier individu terminé → DONE ; perte de tracking détectée (le DWARF renvoie un échec, ou plus aucune détection pendant `lostTimeoutSec`) → individu suivant.
6. **DONE** — enregistrement fermé, métadonnées flushées, résumé à l'écran (durée, nb d'individus, taille des fichiers). Bouton « Recommencer » → IDLE.

Depuis n'importe quel état, le bouton « Reset » arrête les moteurs, ferme proprement les fichiers et revient à IDLE. Un bouton « Passer » force la transition suivante (utile si un état bloque sur le terrain).

## Pipeline ML sur le téléphone

Un seul thread d'inférence, cadence cible 5 à 10 images/s sur le flux affiché ; l'UI ne doit jamais attendre l'inférence.

1. Décodage du flux HTTP du DWARF en `Bitmap` (une coroutine dédiée, on garde seulement la dernière frame).
2. MegaDetector TFLite (entrée 640×640 letterbox, délégué GPU, fallback CPU 4 threads). Sortie : bboxes + confiance ; on ne garde que la classe `animal` au-dessus de `detectionThreshold`.
3. ByteTrack : association haute confiance puis basse confiance, Kalman à vitesse constante, IoU Hungarian. Paramètres : `trackThresh`, `matchThresh`, `trackBuffer` (frames avant suppression d'un track perdu).
4. Résultat par frame : liste `{trackId, bbox, conf, frameIdx, timestampMs}` publiée vers l'overlay, la machine à états et le journal de métadonnées.

Le tracker du DWARF (SiamRPN sur son NPU) ne sert qu'en phase TRACK\_INDIVIDUAL pour le mouvement physique du télescope ; ByteTrack sur le téléphone continue de tourner en parallèle pour l'overlay et le log. Les deux ne sont pas fusionnés : on enregistre juste l'ID ByteTrack visé au moment de l'ordre « start tracking ».

Modèle : exporter MegaDetector v5a en TFLite INT8 via `ultralytics export` (ou prendre un export communautaire existant), le placer dans `app/src/main/assets/megadetector.tflite`. Si l'inférence dépasse 200 ms/frame sur le Pixel, descendre l'entrée à 416×416 avant de chercher un autre modèle.

## Interface : un seul écran

L'écran principal est le flux vidéo plein écran en paysage, avec l'overlay dessiné par-dessus ; tout le reste est une feuille de réglages qui glisse depuis la droite.

- **Vidéo** : flux DWARF plein écran (wide pendant SCAN/SELECT/DETECT, tele pendant TRACK\_INDIVIDUAL), fond noir.
- **Overlay** : une bbox fine par détection, couleur stable par trackId (palette de 8 teintes), étiquette `#id · 0.87` au-dessus. Pendant SCAN\_360, une jauge d'angle circulaire discrète en haut à droite qui se remplit, avec le pan courant en degrés. Pendant SELECT\_AREA, la fenêtre choisie surlignée sur la jauge.
- **Bas gauche** : une phrase d'état en petites capitales monospace, ex. `SCAN 360° · 214° · 3 animaux`, `TRACKING #2 · 41 s restantes · 2/4`. C'est le seul texte permanent.
- **Bas droite** : trois boutons ronds translucides : Démarrer/Reset, Passer, Réglages. Un point rouge pulsé « REC » quand l'enregistrement tourne.
- **Haut gauche** : état de connexion DWARF (pastille verte/rouge + IP), batterie du DWARF si l'API la renvoie, fps d'inférence.
- **Feuille de réglages** : sliders avec valeur affichée, regroupés en Scan / Détection / Tracking / Enregistrement ; bouton « Valeurs par défaut » ; les réglages sont sauvés en DataStore et rechargés au lancement.
- **Écran de connexion** (une seule fois) : champ IP du DWARF (défaut `192.168.88.1`), bouton Connecter, texte d'aide « connectez le téléphone au Wi-Fi DWARF\_xxxx d'abord ».

Direction visuelle : fond quasi noir (#0A0C10), accent cyan froid (#5EEAD4) pour les éléments actifs, ambre (#F5B942) pour les alertes (tracking perdu, déconnexion). Typo monospace pour toutes les valeurs numériques, sans-serif géométrique pour les boutons. Coins arrondis 12 px, surfaces translucides avec blur léger. Pas de cartes, pas d'ombres portées, pas d'icônes décoratives : l'écran doit se lire au soleil.

## Enregistrement vidéo et métadonnées

Chaque session crée un dossier `Movies/ZebraTelescope/session_YYYYMMDD_HHMMSS/` dans le stockage externe de l'app (visible par USB et dans Fichiers). La vidéo est enregistrée **sans** overlay ; tout ce qui permet de la redessiner est dans les métadonnées.

| Fichier | Contenu |
| --- | --- |
| `video.mp4` | Frames du flux DWARF réencodées en H.264 via `MediaCodec`, résolution native du flux, 30 fps cible (ou le fps réel du flux). Une seule vidéo continue par session. |
| `frames.jsonl` | Une ligne par frame traitée : `{frame, t_ms, phase, pan_deg, tilt_deg, lens, detections:[{id, x, y, w, h, conf}]}`. Coordonnées normalisées 0–1. |
| `events.jsonl` | Une ligne par changement d'état ou d'ordre envoyé au DWARF : `{t_ms, event, payload}` (ex. `phase_change`, `motor_slew`, `track_start {target_id, bbox}`, `track_lost`, `area_selected {center_deg, width_deg}`). |
| `scan.json` | La carte de densité angulaire finale : 72 bins de 5°, somme des confiances et nb de détections. |
| `settings.json` | Copie des réglages au moment du Démarrer. |
| `summary.json` | Écrit à DONE : durée, nb d'individus trackés, durée de track réelle par ID, taille des fichiers. |

Les `t_ms` sont tous relatifs au premier frame de `video.mp4`, pour pouvoir rejouer vidéo + overlay dans un script Python ensuite. `frames.jsonl` et `events.jsonl` sont écrits en append avec flush toutes les 2 s, pour ne rien perdre si l'app plante. Un bouton dans les réglages ouvre le dossier des sessions.

## Réglages exposés

Tous modifiables dans la feuille de réglages, appliqués au prochain Démarrer (sauf `detectionThreshold`, appliqué en direct).

| Groupe | Clé | Défaut | Plage | Rôle |
| --- | --- | --- | --- | --- |
| Scan | `scanSpeedDegPerSec` | 10 | 2–30 | Vitesse de rotation pan pendant SCAN\_360 |
| Scan | `scanBinDeg` | 5 | 2–15 | Largeur des bins de la carte de densité |
| Scan | `rescanDelaySec` | 30 | 5–300 | Attente avant un nouveau scan si rien détecté |
| Zone | `workingAreaDeg` | 19 | 5–40 | Largeur angulaire de la working area |
| Détection | `detectionThreshold` | 0,40 | 0,10–0,90 | Confiance minimale MegaDetector |
| Détection | `inputSizePx` | 640 | 320/416/640 | Taille d'entrée du modèle |
| Détection | `maxFps` | 8 | 2–15 | Plafond d'inférences par seconde |
| ByteTrack | `trackThresh` | 0,50 | 0,2–0,9 | Seuil haute confiance |
| ByteTrack | `matchThresh` | 0,80 | 0,5–0,95 | IoU minimal pour associer |
| ByteTrack | `trackBufferFrames` | 30 | 5–120 | Frames avant d'oublier un track perdu |
| Groupe | `groupWindowSec` | 10 | 3–60 | Durée d'observation wide avant de figer le group sighting |
| Individu | `trackDurationSec` | 60 | 10–600 | Durée de tracking tele par individu |
| Individu | `lostTimeoutSec` | 5 | 1–30 | Sans détection pendant ce délai → individu suivant |
| Individu | `maxIndividuals` | 10 | 1–20 | Plafond d'individus trackés par session |
| Enregistrement | `recordVideo` | on | on/off | Désactivable pour les tests de mécanique |
| Enregistrement | `videoFps` | 30 | 10–30 | Fps cible de l'encodeur |
| Connexion | `dwarfIp` | 192.168.88.1 | — | IP du DWARF en mode hotspot |

## Contraintes, hors scope, critères de réussite

L'app est réussie si, demain après-midi, une session complète tourne de SCAN\_360 à DONE sans intervention et laisse un dossier rejouable. Rien d'autre ne compte.

**Contraintes de code**

- Kotlin, Jetpack Compose, une seule `Activity`, un `ViewModel`, pas d'injection de dépendances, pas de module multi-projet.
- Au plus 6 fichiers source : `MainActivity`, `ZebraViewModel` (machine à états), `DwarfClient` (WebSocket + flux), `Detector` (TFLite), `ByteTracker`, `SessionWriter`. Compose UI dans `MainActivity` ou un `Screen.kt`.
- Aucun test unitaire, aucune abstraction « pour plus tard ». Les logs `Log.d` abondants sont bienvenus.
- Mode dégradé obligatoire : si le DWARF ne répond pas, l'app fonctionne quand même avec la caméra du téléphone (CameraX) comme source, pour tester détection, tracking et enregistrement. Un switch « Source : DWARF / Caméra téléphone » dans les réglages.
- Tous les appels DWARF ont un timeout de 3 s et ne bloquent jamais l'UI ; un échec affiche une ligne ambre en bas gauche et continue.

**Hors scope**

- Re-ID des zèbres, quelle qu'en soit la forme.
- Astronomie, goto, calibration, Bluetooth (on suppose le téléphone déjà sur le Wi-Fi du DWARF).
- Édition ou lecture des sessions dans l'app.
- Multi-télescopes, cloud, comptes.

**Critères de réussite, dans l'ordre**

1. L'app s'installe sur le Pixel et affiche le flux DWARF en moins de 10 s après Connecter.
2. MegaDetector dessine des bboxes sur un zèbre (ou un chien, ou une photo de zèbre à l'écran) à ≥ 5 fps.
3. SCAN\_360 fait tourner le DWARF d'un tour et affiche la jauge.
4. TRACK\_INDIVIDUAL déclenche le tracker du DWARF sur la bonne bbox.
5. Le dossier de session contient `video.mp4` lisible et des `.jsonl` cohérents.

## Prompt pour Claude Code (VS Code)

Exporter ce doc en Markdown sous le nom `SPEC.md` à la racine d'un dossier vide, ouvrir Claude Code dedans, puis coller le prompt ci-dessous. Il est en anglais parce que les dépôts et la doc API le sont.

```markdown
You are building a single-purpose Android app called ZebraTelescope. Read SPEC.md in this folder first; it is the full specification and it wins over anything you assume. I am a field researcher, not an Android developer. I deploy this tomorrow afternoon on a Google Pixel 6 running Android 17 with a DWARF 3 telescope and five zebras. I will not have time to read the code. It must just work.

Ground rules
- Simplest possible code. Kotlin + Jetpack Compose, one Activity, one ViewModel, no DI, no tests, at most the six source files named in SPEC.md.
- Build with Gradle (Kotlin DSL), minSdk 31, targetSdk 35 (the Pixel 6 runs Android 17; if the installed AGP does not know SDK 36+, targetSdk 35 is fine). Prefer the DWARF 3 code paths in dwarf_python_api wherever it branches by model. The project must compile with `./gradlew assembleDebug` and the APK must install with `adb install`.
- Never block the UI thread. Every DWARF call has a 3 s timeout and a visible fallback.
- Degraded mode is mandatory: a settings switch to use the phone camera (CameraX) instead of the DWARF stream, so I can test detection, tracking and recording tonight without the telescope.

Step 1 — DWARF protocol research (do this before writing any app code)
Clone https://github.com/stevejcl/dwarf_python_api and check out its V3 branch. Also read https://github.com/TherealJoeyw/dwarf-ii-research (ports, WebSocket on 9900, HTTP streams on 8092, keep-alive rules). From the .proto files and the Python code, write me a short DWARF_API_NOTES.md listing exactly: (a) how to open the WebSocket and keep it alive, (b) the command to slew the pan axis at a constant speed and to stop, (c) whether pan/tilt position can be read back, (d) the command to start and stop the built-in tracker on a bounding box, and what it reports on loss, (e) the command to switch between tele and wide lens or stream, (f) the exact URL and format of the live video stream. Flag anything you could not confirm. Then compile the needed .proto files for Kotlin with protobuf-lite and write DwarfClient.kt.

Step 2 — ML
Add TensorFlow Lite with the GPU delegate. Tell me exactly which MegaDetector TFLite file to download (or how to export MegaDetector v5a with `ultralytics export` to INT8 TFLite at 640) and where to put it (app/src/main/assets/megadetector.tflite). Write Detector.kt (letterbox, NMS, keep class animal above threshold) and ByteTracker.kt (ByteTrack: Kalman constant-velocity, two-stage IoU matching with Hungarian, track buffer).

Step 3 — State machine, UI, recording
Implement the six states from SPEC.md in ZebraViewModel, the single-screen UI with the overlay, the bottom-left phase sentence, the three round buttons and the settings sheet with every setting in the table, and SessionWriter.kt producing exactly the files in the recording section (video without overlay via MediaCodec, frames.jsonl, events.jsonl, scan.json, settings.json, summary.json, times relative to the first video frame, flush every 2 s).

Visual direction
Near-black background, cool cyan accent, amber for warnings, monospace for all numbers, translucent rounded controls, no cards, no shadows, readable in direct sunlight. Elegant and slightly futuristic, but restrained.

Workflow
Work in the order above. After each step, build, fix every compile error yourself, and give me a two-line status: what works, what is unconfirmed. At the end, give me a README with: how to connect the phone to the DWARF Wi-Fi, how to install the APK, the three things most likely to fail in the field and what to do about each. Ask me at most three questions total, and only if a decision truly cannot be guessed from SPEC.md.
```
