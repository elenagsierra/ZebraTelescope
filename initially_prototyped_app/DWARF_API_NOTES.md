# DWARF API notes for ZebraTelescope (DWARF 3, protobuf / WebSocket "V3")

Sources read on 2026-10-13:
- `stevejcl/dwarf_python_api`, branch **V3** (`proto/*.proto`, `lib/websockets_utils.py`, `lib/dwarf_utils.py`, `MIGRATION_V3.md`, and the bundled `dwarf_ble_connect/dist_js/src/*.js` which carries the official API-V2 doc comments).
- `TherealJoeyw/dwarf-ii-research` README (last updated 2026-09-26, Dwarf II firmware 2.2.18, APK decompile of `com.convergence.dwarflab`) and its `dwarf_stream.py`.
- `DwarfTelescopeUsers/dwarfii_api` (old V1 JSON API, only used to cross-check motor ids).

Legend: **CONFIRMED** = seen working in one of the repos on real hardware. **ASSUMED** = derived from the .proto / doc comments, not seen running. **UNCONFIRMED** = flagged, the app has a fallback.

---

## (a) Opening the WebSocket and keeping it alive

| Item | Value | Status |
| --- | --- | --- |
| URL | `ws://<ip>:9900/?client_id=<uuid-v4>` (default ip `192.168.88.1` on the DWARF hotspot). Generate one UUID and reuse it. | CONFIRMED (research + python) |
| Frame | Binary frames carry a `WsPacket` protobuf (`base.proto`): `major_version=1`, `minor_version=20`, `device_id=4`, `module_id`, `cmd`, `type=0` (request), `data` (serialized command message), `client_id`. | CONFIRMED. `minor=20 / device_id=4` is what the python V3 branch sends for DWARF 3 / Mini (taken from the dwarfAlp driver). Dwarf II clients send `minor=9 / device_id=1`; the firmware accepted both in the repos. |
| `module_id` | derived from the cmd range: 1 tele camera (10xxx), 2 wide camera (12xxx), 4 system (13xxx), 6 motor (14000–14499), 7 track (14800–14899), 9 notify (152xx), 14 task center / device config (164xx). | CONFIRMED |
| Reply | Same `cmd`, `type=1` or `3`, `data` = the response message (usually `ComResponse{code}`; `code=0` is OK, negative = error). Notifications arrive with `type=2` and a `CMD_NOTIFY_*` cmd. | CONFIRMED |
| Keep-alive | Send the **text** message `"ping"` every 5 s; device answers text `"pong"`. Also send a WebSocket **ping frame**; the python client sends both every 5 s, the research README says the app's protocol-level ping interval is 40 s. The app sends both every 5 s. | CONFIRMED |
| Close codes | `4409` = `DEVICE_OCCUPIED`: another client (the official DWARF app) holds the device → close the official app, reconnect. `4410` = STA-mode IP rejected, do not retry. | CONFIRMED (python, field log Aug 2026) |
| Handshake used by the app | 1. `16405 CMD_GLOBAL_TASK_GET_DEVICE_STATE_INFO` (module 14, empty `ReqGetDeviceStateInfo`) → `ResGetDeviceStateInfo` with tele/wide `resolution_width/height`, `h_fov/v_fov`, `battery_info.percentage`. 2. `16402 SWITCH_SHOOTING_MODE {mode:1}` (photo mode, best effort). 3. `16404 CMD_GLOBAL_TASK_MANAGER_ENTER_CAMERA` with `ReqEnterCamera{client_param{encode_type:1}}` — **the critical step**, without it camera commands and the stream do not respond. 4. `16403 SWITCH_SHOOTING_TECH {tech:1}` (best effort). 5. Stream activation per camera, see (f). | Steps 1,3 CONFIRMED (research on fw 2.2.18, python on Dwarf Mini). Steps 2 and 4 with mode/tech = 1 are the python repo's untested "photo mode" hypothesis; failures are ignored. |
| Master lock | `13004 CMD_SYSTEM_SET_MASTER` still exists; in V3 the device instead closes with 4409 when occupied. The app sends SET_MASTER once, ignores the answer. | ASSUMED |
| Battery | Notification `15201 CMD_NOTIFY_ELE` → `ComResWithInt{value=%}`; also `battery_info.percentage` in the state-info reply. | CONFIRMED (python) |

## (b) Slewing the pan axis at constant speed, and stopping

| Item | Value | Status |
| --- | --- | --- |
| Start | `14000 CMD_STEP_MOTOR_RUN` (module 6), `ReqMotorRun{id, speed, direction, speed_ramping, resolution_level}`. `speed` is a double in **degrees per second** (doc comment: "5 gears 0.1, 1, 5, 10, 30 °/s, max 32 °/s"). `direction` bool: `true` = right/up, `false` = left/down. `speed_ramping` 0–1000 (acceleration gear, the doc says "100 gears"; the app uses 100). `resolution_level` microstep level, doc says "5 = 1/32 subdivision"; the app uses 5. Reply `ResMotor{id, code}`. | ASSUMED from `motor_control.proto` + the official doc comments in `dist_js/src/motor.js`. The python V3 branch decodes the `ResMotor` reply of 14000, so the message shapes are right; nobody in the repos has run a constant-speed pan on a DWARF 3. |
| Stop | `14002 CMD_STEP_MOTOR_STOP`, `ReqMotorStop{id}` → `ResMotor`. | ASSUMED (same source) |
| **Motor id** | Official API-V2 doc comment: `id 0 = rotation (pan) axis, 1 = pitch (tilt)`. The old V1 JSON API and the firmware's internal UART log use `1 = azimuth, 2 = altitude`. | **UNCONFIRMED CONFLICT.** The app defaults to pan = 0 and exposes "Pan motor id" (0 or 1) in the settings sheet, Connexion group. If the scan does not rotate, flip it. |
| Fallback | `14006 CMD_STEP_MOTOR_SERVICE_JOYSTICK` `ReqMotorServiceJoystick{vector_angle (deg, 0 = +x i.e. pan right, CCW positive), vector_length 0–1}` sent repeatedly, then `14008 CMD_STEP_MOTOR_SERVICE_JOYSTICK_STOP` (empty). This is what the official app sends when you drag the joystick, captured on a DWARF 3 in Aug 2026. The V3 proto has **no speed field** on the joystick, so the speed is whatever the device defaults to. | CONFIRMED packet shape (python, network capture). The app uses it automatically if `MOTOR_RUN` answers with an error or does not answer in 3 s; the scan angle is then estimated by time only. |
| Error codes | `-14500 IS_RUNNING`, `-14501 IS_STOPPED`, `-14506 INVALID_SPEED`, `-14519 LIMIT_POSITION_HIT`, `-14520 NEED_RESET` (then `14003 CMD_STEP_MOTOR_RESET {id, direction}`). | CONFIRMED names (protocol.proto) |

## (c) Reading back pan / tilt position

| Item | Value | Status |
| --- | --- | --- |
| Read | `14011 CMD_STEP_MOTOR_GET_POSITION`, `ReqMotorGetPosition{id}` → `ResMotorPosition{id, code, position (double)}`. The python V3 branch has a decoder for this reply. | CONFIRMED message shape; **UNCONFIRMED units** (assumed degrees) and whether it answers while the motor is running. |
| Go to | `14001 CMD_STEP_MOTOR_RUN_TO`, `ReqMotorRunTo{id, end_position, speed, speed_ramping, resolution_level}` → `ResMotorPosition`. | ASSUMED |
| App behaviour | At Start the app reads the position (zero reference), reads it again every second during SCAN_360 and at every phase change. If the read fails or returns the same value while slewing, it falls back to `pan = scanSpeed × elapsed` and writes `pan_source: "estimated"` in `events.jsonl`. SELECT_AREA uses `RUN_TO` when a position read worked, otherwise a timed slew. | — |
| Attitude | `notify.DeviceAttitude{pitch, yaw, roll}` exists in `notify.proto` with `ReqMotorStartDeviceAttitudeNotify`, but **no cmd number** for it exists in `protocol.proto`. Not used. | UNCONFIRMED |

## (d) Built-in tracker: start / stop on a bounding box, loss reporting

| Item | Value | Status |
| --- | --- | --- |
| Start | `14800 CMD_TRACK_START_TRACK` (module 7), `ReqStartTrack{x, y, w, h, cam_id}`. `x,y` = top-left corner in pixels, `w,h` in pixels (official doc comment). `cam_id`: `0 = tele, 1 = wide` (same convention as `StreamType.cam_id`). Reply `ComResponse{code}`: `0` OK, `-14900 CODE_TRACK_TRACKER_INITING`, `-14901 CODE_TRACK_TRACKER_FAILED`. | ASSUMED from `track.proto` + doc comments; `cam_id` is new in V3 and nobody in the repos has used it. |
| Pixel frame | **UNCONFIRMED.** The app assumes the box is expressed in the camera's native preview resolution as returned by `ResGetDeviceStateInfo.<tele|wide>_camera_state_info.resolution_width/height`; if that reply is missing it uses the MJPEG frame size. Both numbers are logged in `events.jsonl` (`track_start.frame_w/h`). | — |
| Stop | `14801 CMD_TRACK_STOP_TRACK`, `ReqStopTrack{}` → `ComResponse`. | ASSUMED |
| Progress | Notification `15225 CMD_NOTIFY_TRACK_RESULT` → `TrackResult{x, y, w, h}` (box of the tracked object, each frame). | CONFIRMED cmd/message pairing (cmd_mapping.js) |
| Loss | **No explicit "lost" notification was found.** `notify.NormalTrackState{state, camera_type}` exists but has no cmd number. The app declares a DWARF loss when: the start reply code is negative, or a `TrackResult` with `w == 0 && h == 0` arrives, or no `TrackResult` *and* no ByteTrack detection for `lostTimeoutSec`. | UNCONFIRMED |
| Motion | SiamRPN tracking on the NPU is what the official app calls "Auto Tracking"; it moves the mount by itself. The app only sends start/stop and never slews during TRACK_INDIVIDUAL. | CONFIRMED (research README, models in `/oem/model/siamrpn_*.rknn`) |
| Click variant | `ReqStartTrackClick{x, y, cam_id}` exists in `track.proto` with no cmd number found. Not used. | UNCONFIRMED |

## (e) Switching between tele and wide

There is **no "switch lens" command**. Tele and wide are two independent camera modules (tele = module 1, cmds `10xxx`; wide = module 2, cmds `12xxx`) with two independent HTTP streams. "Switching" means activating the other camera's stream and opening the other URL; tracking picks the camera with `cam_id`.

Per-camera activation sequence (what the official app sends, research README, fw 2.2.18):

| Step | Tele | Wide |
| --- | --- | --- |
| Bitrate type `{bitrate_type:1}` | `10042 CMD_CAMERA_TELE_SET_RTSP_BITRATE_TYPE` | `12032 CMD_CAMERA_WIDE_SET_RTSP_BITRATE_TYPE` |
| Poke | `10039 CMD_CAMERA_TELE_GET_SYSTEM_WORKING_STATE` | `12003 CMD_CAMERA_WIDE_GET_EXP_MODE` |
| Preview quality `{level:1}` | `10050 CMD_CAMERA_TELE_SET_PREVIEW_QUALITY` | `12036 CMD_CAMERA_WIDE_SET_PREVIEW_QUALITY` |
| Legacy open (fallback only, if no frame arrives in 5 s) | `10000 CMD_CAMERA_TELE_OPEN_CAMERA {binning:false, rtsp_encode_type:0}` | `12000 CMD_CAMERA_WIDE_OPEN_CAMERA` |

Status: CONFIRMED on Dwarf II fw 2.2.18 (both cameras), ASSUMED identical on DWARF 3. The device announces the active stream with notification `15234 CMD_NOTIFY_STREAM_TYPE` → `StreamType{stream_type (1 = RTSP, 2 = JPEG/MJPEG), cam_id}`.

## (f) Live video stream URL and format

| Item | Value | Status |
| --- | --- | --- |
| Tele | `http://<ip>:8092/mainstream` | CONFIRMED |
| Wide | `http://<ip>:8092/secondstream` (the spec's `/thirdstream` returned an empty body without an official-app session on fw 2.2.18; the app tries `/secondstream` first, then `/thirdstream`). | CONFIRMED (secondstream) |
| Format | HTTP `multipart/x-mixed-replace`, boundary `--dwarf`, each part a JPEG (`Content-Type: image/jpeg`, `Content-Length` present). Decode each part with `BitmapFactory`. | CONFIRMED |
| Precondition | A WebSocket session with the handshake in (a) and the per-camera activation in (e) must be alive; the stream stops when the WebSocket closes. | CONFIRMED |
| Resolution | Dwarf II: mainstream 480×270 @ 30 fps. **DWARF 3 resolution UNCONFIRMED**; the app reads it from the JPEG and never assumes it. `ReqSetPreviewQuality{level, quality}` may select a larger preview; the app sends level 1 like the official app. | UNCONFIRMED |
| RTSP | `rtsp_encode_type` / `SET_RTSP_BITRATE_TYPE` naming suggests an RTSP path, but no working RTSP URL was found in any repo (research README: "served over HTTP, not RTSP"). Not used. | UNCONFIRMED |
| Other endpoints | `http://<ip>:8092/date?date=` (time sync), `http://<ip>:8082/firmwareVersion` and `/getDefaultParamsConfig` (REST, no auth), `/rawstream` (dead in V2). | CONFIRMED |

## Things I could not confirm (field checklist, in order of likelihood to bite)

1. **Pan motor id (0 vs 1)** for `CMD_STEP_MOTOR_RUN`. Settings → Connexion → "Pan motor id". If the mount tilts instead of panning, flip it.
2. **Speed unit of `ReqMotorRun.speed`** is degrees per second per the doc comment; if a 10 °/s scan completes far faster or slower than 36 s, the gauge still uses the timed estimate, and `scan.json` records the measured positions if `GET_POSITION` works.
3. **Units of `ResMotorPosition.position`** (degrees assumed).
4. **Pixel frame of `ReqStartTrack`** (native camera resolution assumed; MJPEG frame size otherwise).
5. **Loss signal of the built-in tracker** (no explicit notification; timeout-based fallback).
6. **DWARF 3 MJPEG resolution / fps** and whether `/secondstream` is the wide stream on DWARF 3 as on Dwarf II.
7. `SWITCH_SHOOTING_MODE {mode:1}` / `SWITCH_SHOOTING_TECH {tech:1}` as "photo mode" (untested hypothesis from the python repo; ignored on failure).

Everything the app sends and receives from the DWARF is logged with `Log.d("DwarfClient", …)` (`adb logcat -s DwarfClient`) and every command is also written to `events.jsonl`, so a failed field step can be diagnosed afterwards.
