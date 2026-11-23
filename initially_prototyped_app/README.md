# ZebraTelescope — field guide

Android app (Pixel 6) that drives a DWARF 3 over Wi-Fi and runs the 5-phase protocol: SCAN 360° → SELECT AREA → DETECT GROUP → TRACK INDIVIDUAL → DONE, with MegaDetector v6 + ByteTrack running on the phone and video + metadata recording. Specification: `spec.md`. DWARF protocol and what is still unconfirmed: `DWARF_API_NOTES.md`.

The app UI is in French; on-screen labels are quoted as they appear (e.g. **Démarrer**) with their meaning. In Réglages, every setting shows a plain-language name with its technical name (used below) underneath.

## 1. Connect the phone to the DWARF

1. Power on the DWARF 3 and wait for the LED to be steady (≈ 40 s).
2. On the Pixel: Settings → Network & internet → Wi-Fi → network **`DWARF3_xxxxxx`** (default password **`12345678`**).
3. Android will say "this network has no internet access" → choose **"Stay connected"** / "Always use this network". The app binds itself to the Wi-Fi, but to be safe **turn off mobile data** during the session (Settings → Network → SIM → Mobile data off).
4. **Fully close the official DwarfLab app** on every phone: the DWARF accepts a single client and rejects the others (code 4409 "busy").
5. Open ZebraTelescope → IP `192.168.88.1` (hotspot default) → **CONNECTER** (connect). The wide stream should appear within 10 s. Otherwise see §4.

## 2. Install the APK

The APK is `app/build/outputs/apk/debug/app-debug.apk` (≈ 93 MB, three model sizes included). It is **already installed on the Pixel 6** plugged in on Oct 13, 2026, with default settings (DWARF source). Tested on this phone in camera mode: detector on GPU at 8 fps (≈ 90 ms/frame), full session SCAN → DONE with a playable `video.mp4`, `frames.jsonl`, `events.jsonl`, `scan.json`, `settings.json`, `summary.json`.

```sh
# rebuild (JDK 17 and Android SDK installed in ~/Library by the assistant, nothing else to configure)
cd /Users/antoine/Desktop/MIT/ZebraTelescope/First_app
./gradlew assembleDebug

# install (phone over USB, USB debugging enabled, tap "Allow" on the phone screen)
~/Library/Android/sdk/platform-tools/adb install -r app/build/outputs/apk/debug/app-debug.apk
```

Without a cable: copy `app-debug.apk` to the phone (AirDrop/Drive), open it in Files, accept "install from this source".

## 3. Usage

- Single landscape screen. Top left: one status chip (green dot = DWARF connected, red = disconnected, sand = phone camera), DWARF battery, analysed frames per second, and "Enregistrement" while recording.
- Bottom right: **Démarrer** (start; becomes **Arrêter** during a session), **Passer l'étape** (skip: forces the next transition), **Réglages** (settings).
- Bottom left: the current step ("Étape 1 sur 4 · Tour d'horizon") and a sentence saying what the app is doing ("Je cherche la butée de départ…", "Je fais le tour de l'horizon : 214°, 3 animaux repérés."). Warnings appear above it for 7 s.
- During the scan: circular gauge top right (current angle, density histogram, chosen area).
- Settings → every parameter in §7 + **Source DWARF / phone camera** (degraded mode for testing without the telescope) + **Pan motor id** (see §4).
- Each session is saved in `Android/data/org.zebratelescope/files/Movies/ZebraTelescope/session_YYYYMMDD_HHMMSS/`: `video.mp4` (no overlay), `frames.jsonl`, `events.jsonl`, `scan.json`, `settings.json`, `summary.json`. Visible over USB (Finder/Android File Transfer); "Ouvrir le dossier des sessions" (open sessions folder) button in the settings (also copies the path to the clipboard). Bulk retrieval:

```sh
~/Library/Android/sdk/platform-tools/adb pull /sdcard/Android/data/org.zebratelescope/files/Movies/ZebraTelescope ./sessions
```

- Detailed logs (every DWARF command, every response): `adb logcat -s DwarfClient ZebraVM Detector SessionWriter`.

## 4. The three most likely failures in the field

### A. The video stream does not show (cyan dot but black screen, or red dot)

- Red dot + "DWARF injoignable" (unreachable): the phone is not on the DWARF Wi-Fi, or Android routes through 4G → check Wi-Fi, turn off mobile data, then RÉGLAGES → tap the IP → CONNECTER.
- "DWARF occupé (code 4409)" (busy): the official app is connected somewhere → close it (swipe it away), wait 10 s, reconnect.
- Cyan dot, black screen, warning "Flux wide sans image" (wide stream without image): the DWARF 3 (fw 1.4.11) streams **RTSP H.265 1920×1080 at 30 fps** on `rtsp://192.168.88.1:554/ch0/stream0` (tele) and `/ch1/stream0` (wide); the Dwarf II MJPEG URLs on :8092 answer but never send a frame. The app tries RTSP first, then the MJPEG URLs as a fallback, and resends the camera-open command every other failure. Frames are decoded in hardware and converted to 960×540 (≈ 15 fps in the debug build). Check with `adb logcat -s RtspH265`: `playing … session=…` then `frame 960x540, conversion N ms`. If nothing after 30 s: restart the DWARF (hold button 3 s), reconnect. As a last resort, switch to **Source: phone camera** to at least record detection + tracking by hand.

### B. SCAN 360° does not rotate the telescope (or tilts it instead)

- On the DWARF 3, **motor 1 = pan (azimuth), 2 = tilt**; id 0 answers `-14504` (invalid id). Both axes answer `-14520 NEED_RESET` until homed: at the start of each SCAN the app homes the pan axis if needed ("INITIALISATION MOTEUR", ≈ 1 s), then **rewinds to the low end stop** at 20 °/s ("RETOUR EN BUTÉE") and scans upward. If it tilts instead of panning: RÉGLAGES → **Pan motor id** → 2.
- **The pan axis has an end stop: a scan covers ≈ 300°, not 360°.** The app stops the scan when the measured position stops increasing (the axis backs off ≈ 9° after the stop), shows "Butée du moteur à N°", and only picks working areas inside the covered range. `scan_done` in `events.jsonl` records `range_deg` and `limit_hit`.
- It does not move at all and the warning "MOTOR_RUN refusé (code …)" (refused) appears: the app falls back to the joystick command on its own (jerky, angle estimated by time). If nothing moves, PASSER skips the scan; area selection will use whatever the camera sees without rotating.
- It rotates but too fast/slow: the gauge is an estimate (speed × time) if the position readback does not respond; `scan.json` records `pan_source`. Lower `scanSpeedDegPerSec` to 5 if detections are missed during the scan.

### C. TRACK INDIVIDUAL does not follow (the DWARF does not move toward the zebra, or "TRACK_START refusé")

- Code `-14901` (tracker failed) or refusal: the box sent is in pixels of the wide camera's native resolution; if the DWARF expects another scale, its tracker starts at the wrong place. In `events.jsonl` each `track_start` records `px` and `frame_w/h`. Immediate fallback: PASSER moves to the next individual; after `lostTimeoutSec` s without detection the app moves on by itself.
- If the tracker starts but the tele stream stays empty: the zebra is not in the tele field of view (3.3°); raise `lostTimeoutSec` to 10 s to give the motor time to center.
- If the DWARF never follows: set `trackDurationSec` to 20 s to at least cycle through the individuals and keep the wide video + ByteTrack tracks (everything is in `frames.jsonl`).

## 5. Detection model

`app/src/main/assets/megadetector.tflite` (640), `megadetector_416.tflite`, `megadetector_320.tflite` = **MegaDetector v6 "yolov10-compact"** (`MDV6-yolov10-c.pt`, Microsoft PyTorch-Wildlife, Zenodo record 15398270), exported to FP32 TFLite with `ultralytics 8.4` (`yolo export model=MDV6-yolov10-c.pt format=tflite imgsz=640`), end-to-end output `[1,300,6]`, classes animal/person/vehicle, only `animal` is kept. Checked on 3 zebra photos: confidence 0.87–0.96. On the Pixel 6 the GPU delegate is used if it accepts the graph, otherwise CPU with 4 threads (shown top left). If inference exceeds 200 ms: RÉGLAGES → `inputSizePx` 416 or 320.

To redo the export (MegaDetector v5a is too large for 5 fps on a phone; v6 compact is recommended):

```sh
pip install ultralytics
curl -L -o MDV6-yolov10-c.pt https://zenodo.org/records/15398270/files/MDV6-yolov10-c.pt
yolo export model=MDV6-yolov10-c.pt format=tflite imgsz=640     # → MDV6-yolov10-c.tflite, rename to megadetector.tflite
```

## 6. Testing without the telescope

1. Connection screen → "Utiliser la caméra du téléphone" (use the phone camera), or RÉGLAGES → Source.
2. Point the phone at a dog, a screen showing a zebra photo, etc. Boxes `#id · conf` appear.
3. DÉMARRER: SCAN 360° lasts 36 s (speed × time, no motor), then SELECT, then GROUP 10 s, then TRACKING 60 s per individual, then DONE with the summary. **PASSER** forces each transition, even when no animal was seen (useful to check recording in 30 s).
4. To go back to the DWARF: RÉGLAGES → Source: DWARF, then tap the IP to get back to the connection screen.

Note: the first lines of `frames.jsonl` can have a negative `t_ms`: they precede the first encoded frame, which defines time zero.

## 7. Parameters

All parameters are in RÉGLAGES and persist across app restarts. **Detection and tracker parameters (`cibles`, `detectionThreshold`, `inputSizePx`, `trackThresh`, `matchThresh`, `trackBufferFrames`) apply immediately**, even mid-session. All others are read when you press DÉMARRER. `settings.json` stores the values at DÉMARRER, so live changes made during a session are not in it.

### Protocol

| Parameter | Default | Values | Effect |
|---|---|---|---|
| `protocol` | Busiest area (`DENSEST_AREA`) | Busiest area / Visit every track (`VISIT_TRACKS`) | What happens after the scan. **Busiest area:** turn to the `workingAreaDeg` window with the most scan tracks, watch the group for `groupWindowSec`, then follow each individual. **Visit every track:** go to the average pan angle of every scan track (nearest first, at most `maxIndividuals`), re-centre on the detection closest to the image centre, then follow it for `trackDurationSec`. |

The scan counts **tracks, not detections**. Each ByteTrack id seen in at least 3 analysed frames becomes one scan target, placed at the average pan angle of its box centre (ids closer than 3° are merged). The pan angle of each frame is interpolated from position reads every 200 ms, at the frame's decode time minus an estimated 150 ms of stream latency. All moves after the scan use a closed loop: run toward the target while reading the position, stop early by the braking distance, then finish slowly (target within 0.3°). `pan_goto` events in `events.jsonl` record the final error.

### Hardware / geometry

| Parameter | Default | Range | Effect |
|---|---|---|---|
| `source` | DWARF | DWARF / phone | Video source. Phone mode runs the whole protocol without motors (pan is simulated as speed × time). |
| `dwarfIp` | 192.168.88.1 | — | DWARF address. Only change it if the DWARF is on another network (STA mode). |
| `panMotorId` | 1 | 1 / 2 | Motor axis used for panning (DWARF 3: 1 = azimuth, 2 = altitude; 0 is invalid and is migrated to 1). Switch to 2 only if SCAN tilts instead of rotating (§4.B). |
| `showHorizonLine` | off | on / off | Draws a dashed line through the image centre. On a level tripod, the camera is horizontal when the horizon sits on it; the scan never changes the tilt. |
| `wideHFovDeg` | 40.8° | 20–90° | Horizontal field of view of the wide camera. Used to convert a detection's x position into a compass angle during SCAN. Wrong value → animals land in the wrong histogram bins and the selected area is offset. |

### Scan and area selection

| Parameter | Default | Range | Effect |
|---|---|---|---|
| `scanSpeedDegPerSec` | 10 °/s | 2–30 | Rotation speed during SCAN only (the rewind to the start end stop and the slew to the selected area run at 20 °/s). SCAN lasts up to 360 / speed (36 s at 10 °/s); on a DWARF 3 it ends earlier at the pan end stop (≈ 300°). Slower = more frames per degree, fewer missed animals, less motion blur. |
| `scanBinDeg` | 5° | 2–15 | Width of a histogram bin (360 / bin = number of bins). Small bins = finer but noisier; large bins = smoother. |
| `workingAreaDeg` | 19° | 5–40 | Width of the window chosen in SELECT AREA (the window whose bins have the highest summed confidence). Roughly half the wide field of view by default. |
| `rescanDelaySec` | 30 s | 5–300 | Wait time before a new SCAN when nothing was detected. |

### Detection (MegaDetector)

| Parameter | Default | Range | Effect |
|---|---|---|---|
| `cibles` (`targetAnimals`, `targetPeople`, `targetVehicles`) | animals | any combination, at least one | MegaDetector classes kept: ANIMAUX, HUMAINS, VÉHICULES. Everything downstream (SCAN histogram, ByteTrack, group, tracking) uses only the selected classes. Boxes are not labelled by class. |
| `detectionThreshold` | 0.40 | 0.10–0.90 | Minimum confidence for an `animal` box to leave the detector. **Everything below is discarded before ByteTrack sees it** (see §8). Also controls what counts in the SCAN histogram. Lower = more animals found, more false positives (rocks, bushes). |
| `inputSizePx` | 640 | 320 / 416 / 640 | Model input size. 640 = best for small/distant animals; 416/320 = faster (higher fps) but misses small animals. |
| `maxFps` | 8 | 2–15 | Cap on inference rate. The real rate (top left) may be lower if inference is slower. **The tracker advances one step per inference, so this also changes tracker timing.** |

NMS between overlapping boxes is fixed at IoU 0.5 in `Detector.kt` (`NMS_IOU`).

### ByteTrack

| Parameter | Default | Range | Effect |
|---|---|---|---|
| `trackThresh` | 0.50 | 0.20–0.90 | Splits detections into **high** (≥ trackThresh) and **low** (< trackThresh) confidence. Only high detections can create a new track or recover a lost one. Low detections can only keep an existing track alive. |
| `matchThresh` | 0.80 | 0.50–0.95 | Maximum association **cost**, with cost = 1 − IoU, for high detections. A pair is accepted if IoU ≥ 1 − matchThresh: 0.80 → IoU ≥ 0.20. **Higher = more permissive** (counter-intuitive: this is not a minimum IoU). Same convention as the reference implementation. |
| `trackBufferFrames` | 30 | 5–120 | How many **tracker steps** (= processed frames, not video frames) a lost track keeps its ID before being deleted. In seconds: trackBufferFrames ÷ actual inference fps (30 frames = 3.75 s at 8 fps, 7.5 s at 4 fps). |

### Protocol timing

| Parameter | Default | Range | Effect |
|---|---|---|---|
| `groupWindowSec` | 10 s | 3–60 | Duration of DETECT GROUP. The tracker is reset at the start; the group is **the tracks visible on the last frame** of the window. |
| `maxIndividuals` | 10 | 1–20 | Maximum number of group members tracked in TRACK INDIVIDUAL (lowest IDs first). |
| `trackDurationSec` | 60 s | 10–600 | Time spent tracking each individual. |
| `lostTimeoutSec` | 5 s | 1–30 | During TRACK INDIVIDUAL, move to the next individual after this long with no visible ByteTrack track and no DWARF tracker update. This is an app timeout, separate from ByteTrack's `trackBufferFrames`. |

### Recording

| Parameter | Default | Range | Effect |
|---|---|---|---|
| `recordVideo` | on | on / off | Records `video.mp4` (no overlay). The JSON logs are always written. |
| `videoFps` | 30 | 10–30 | Video frame rate. Does not affect detection or tracking. |

## 8. Tuning ByteTrack: symptom → parameter

### How the tracker actually works here

These details are what makes tuning confusing. They come from `ByteTracker.kt` and `Detector.kt`:

1. **The detector filters first.** ByteTrack only receives boxes with conf ≥ `detectionThreshold`. Its "low" band is therefore `[detectionThreshold, trackThresh)`, not `[0.1, trackThresh)` as in the paper. With the defaults (0.40 / 0.50) that band is narrow, so the second ByteTrack stage rarely helps. **If `detectionThreshold ≥ trackThresh`, the low stage is off** and ByteTrack behaves like plain SORT.
2. **Stage 1:** active and lost tracks are matched to high detections (Hungarian on 1 − IoU, accepted if cost ≤ `matchThresh`). The Kalman filter predicts each track's box first (constant velocity, in image coordinates).
3. **Stage 2:** active tracks still unmatched are matched to low detections, with a **fixed** IoU ≥ 0.5.
4. **Track still unmatched → lost.** A lost track is **hidden**: it is not drawn, not written to `frames.jsonl`, and not counted. It keeps its ID for `trackBufferFrames` steps and can only be recovered by a **high** detection in stage 1. While lost, its box keeps drifting at its last velocity.
5. **New tracks** are created from leftover high detections, but stay hidden ("unconfirmed") until a high detection matches them again **on the next processed frame** (fixed IoU ≥ 0.3). Otherwise they are deleted. So an animal needs **two consecutive high detections** before a box with an ID appears. The exception is the first frame after a reset.
6. **One tracker step = one inference.** Frame-to-frame motion grows when fps drops. All "frame" counts become longer in seconds at low fps.
7. **Camera motion looks like animal motion.** When the DWARF pans (SCAN, slew to area) or switches lens (wide → tele at TRACK INDIVIDUAL), every box jumps. IDs are not expected to survive that. The SCAN histogram uses raw detections, not tracks, so IDs during SCAN don't matter.

### Diagnostic table

Before changing anything, look at the inference fps (top left) or `inference_ms` in `frames.jsonl`. Many tracking problems are really fps problems.

| Symptom | Likely cause | What to change |
|---|---|---|
| Animal clearly detected but its box/ID appears late or blinks on and off | New tracks need 2 consecutive high detections (point 5); confidence hovers around `trackThresh` | Lower `trackThresh` (0.35–0.45). If fps is low, raise it first (`inputSizePx` 416). |
| ID changes every time a zebra is briefly hidden (behind another zebra, a bush) | Its confidence drops below `detectionThreshold` during occlusion, so the track goes lost, then re-appears as a new track | Lower `detectionThreshold` to 0.20–0.25 (keeps `trackThresh` at 0.5) so the occluded box keeps the track alive via stage 2. Raise `trackBufferFrames` (60–90) for longer occlusions. |
| ID changes when a zebra walks/runs, or whenever fps drops | Predicted and detected boxes overlap too little between two inferences | Raise `matchThresh` (0.85–0.90). Raise the fps: `inputSizePx` 416 or 320, `maxFps` up. |
| Two zebras crossing or standing close swap IDs | Matching is too permissive; IoU alone can't tell zebras apart | Lower `matchThresh` (0.65–0.70, i.e. IoU ≥ 0.30–0.35). Raise the fps. IoU-only tracking cannot fully fix this: there is no appearance model. |
| An old ID reappears on a different animal a few seconds later | A lost track drifted and was recovered by another animal's detection | Lower `trackBufferFrames` (15–20), and/or lower `matchThresh`. |
| Persistent boxes on rocks, termite mounds, bushes | False positives above `trackThresh` create tracks | Raise `trackThresh` (0.6–0.7). Raise `detectionThreshold` too only if they also pollute the SCAN histogram. |
| Group count (DETECT GROUP) lower than the zebras visible | The group is a snapshot of the **last frame**. Any zebra lost or not yet confirmed on that exact frame is left out (`trackBufferFrames` does not help, lost tracks are hidden) | Lower `detectionThreshold` (0.25) and `trackThresh` (0.4) so tracks stay visible. Check `group_sighting` in `events.jsonl`. |
| Group count higher than the zebras visible | False-positive tracks, or the detector outputs two boxes for one animal (body + head; NMS is fixed at 0.5) | Raise `trackThresh`. If the double boxes persist, it's the detector: raise `detectionThreshold` or use `inputSizePx` 640. |
| "Tracking #N perdu (no_detection_5s)" while the zebra is on the tele view | Nothing visible in ByteTrack for `lostTimeoutSec`. On tele, the zebra fills the frame or is cut off, so confidence drops. New tele tracks also need 2 frames. | Raise `lostTimeoutSec` (10 s). Lower `detectionThreshold`. ByteTrack parameters barely matter here. |
| IDs scramble during SCAN 360° or right after the lens switch | Camera motion (point 7) | Expected. Don't tune for it. |
| Too many unique IDs over a session (far more than animals) | Some mix of the ID-change rows above | Check fps first, then the occlusion and fast-motion rows. |

### Starting presets

| Situation | `detectionThreshold` | `trackThresh` | `matchThresh` | `trackBufferFrames` |
|---|---|---|---|---|
| Default | 0.40 | 0.50 | 0.80 | 30 |
| Dense herd, frequent occlusions, fps ≥ 6 | 0.25 | 0.50 | 0.70 | 60 |
| Low fps (≤ 4) or fast-moving animals | 0.30 | 0.50 | 0.90 | 30 |
| Lots of vegetation / false positives | 0.45 | 0.65 | 0.80 | 30 |

Keep `detectionThreshold` clearly below `trackThresh` (at least 0.1 apart). Otherwise ByteTrack loses its second stage.

### Checking a session from its logs

`frames.jsonl` has one line per processed frame: `phase`, `raw_detections` (detector output count), `detections` (visible tracks with `id`/`conf`), and `inference_ms`. To get a quick summary of a session:

```sh
python3 - session_YYYYMMDD_HHMMSS/frames.jsonl <<'EOF'
import json, sys, collections
rows = [json.loads(l) for l in open(sys.argv[1])]
for phase in sorted({r["phase"] for r in rows}):
    rs = [r for r in rows if r["phase"] == phase]
    life = collections.Counter(d["id"] for r in rs for d in r["detections"])
    ms = sorted(r["inference_ms"] for r in rs)
    print(f"{phase:18} frames={len(rs):5}  median_ms={ms[len(ms)//2]:4}  unique_ids={len(life):3}  "
          f"short_ids(<5 frames)={sum(c < 5 for c in life.values()):3}  "
          f"frames_detected_but_no_track={sum(r['raw_detections'] > 0 and not r['detections'] for r in rs)}")
EOF
```

How to read it:
- `median_ms` above ~200: you are below 5 fps. Fix fps before tuning anything else.
- Many `short_ids`: ID fragmentation. See the occlusion and fast-motion rows.
- Many `frames_detected_but_no_track`: tracks are slow to confirm or are being lost. Lower `trackThresh`, widen the low band.
- `unique_ids` in DETECT_GROUP much larger than the real group: fragmentation or false positives.
