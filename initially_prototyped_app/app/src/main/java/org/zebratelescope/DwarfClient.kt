package org.zebratelescope

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.ConnectivityManager
import android.net.Network
import android.net.NetworkCapabilities
import android.net.NetworkRequest
import android.os.SystemClock
import android.util.Log
import com.google.protobuf.MessageLite
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withTimeoutOrNull
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okio.ByteString
import org.zebratelescope.proto.BaseProto
import org.zebratelescope.proto.CameraProto
import org.zebratelescope.proto.MotorControlProto
import org.zebratelescope.proto.NotifyProto
import org.zebratelescope.proto.SystemProto
import org.zebratelescope.proto.TaskCenterProto
import org.zebratelescope.proto.TrackProto
import java.io.ByteArrayOutputStream
import java.io.InputStream
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.TimeUnit

/**
 * DWARF 3 client: WebSocket control (port 9900, protobuf WsPacket) + RTSP/H.265 stream (port 554),
 * with the Dwarf II MJPEG stream (port 8092) kept as a fallback.
 * See DWARF_API_NOTES.md for every command number used here and its confirmation status.
 * Every call times out after 3 s and never throws; failures are logged and surfaced in [status].
 */
class DwarfClient(private val context: Context, private val scope: CoroutineScope) {

    companion object {
        const val TAG = "DwarfClient"
        const val TIMEOUT_MS = 3000L
        const val CAM_TELE = 0
        const val CAM_WIDE = 1

        const val MODULE_TELE = 1
        const val MODULE_WIDE = 2
        const val MODULE_SYSTEM = 4
        const val MODULE_MOTOR = 6
        const val MODULE_TRACK = 7
        const val MODULE_TASK = 14

        const val CMD_TELE_OPEN = 10000
        const val CMD_TELE_GET_WORKING_STATE = 10039
        const val CMD_TELE_SET_RTSP_BITRATE = 10042
        const val CMD_TELE_SET_PREVIEW_QUALITY = 10050
        const val CMD_WIDE_OPEN = 12000
        const val CMD_WIDE_GET_EXP_MODE = 12003
        const val CMD_WIDE_SET_RTSP_BITRATE = 12032
        const val CMD_WIDE_SET_PREVIEW_QUALITY = 12036
        const val CMD_SYSTEM_SET_MASTER = 13004
        const val CMD_MOTOR_RUN = 14000
        const val CMD_MOTOR_RUN_TO = 14001
        const val CMD_MOTOR_STOP = 14002
        const val CMD_MOTOR_RESET = 14003
        const val CMD_MOTOR_JOYSTICK = 14006
        const val CMD_MOTOR_JOYSTICK_STOP = 14008
        const val CMD_MOTOR_GET_POSITION = 14011
        const val CMD_TRACK_START = 14800
        const val CMD_TRACK_STOP = 14801
        const val CMD_NOTIFY_ELE = 15201
        const val CMD_NOTIFY_TRACK_RESULT = 15225
        const val CMD_NOTIFY_STREAM_TYPE = 15234
        const val CMD_TASK_SWITCH_MODE = 16402
        const val CMD_TASK_SWITCH_TECH = 16403
        const val CMD_TASK_ENTER_CAMERA = 16404
        const val CMD_TASK_GET_STATE = 16405
    }

    enum class Lens { TELE, WIDE }

    class Frame(val bitmap: Bitmap, val tMs: Long, val lens: Lens, val seq: Long)

    data class TrackResult(val x: Int, val y: Int, val w: Int, val h: Int, val tMs: Long)

    data class Status(
        val ip: String = "192.168.88.1",
        val connected: Boolean = false,
        val connecting: Boolean = false,
        val battery: Int? = null,
        val streaming: Lens? = null,
        val streamFps: Float = 0f,
        val lastError: String? = null,
        val lastErrorTMs: Long = 0L,
        val teleRes: Pair<Int, Int>? = null,
        val wideRes: Pair<Int, Int>? = null,
        val teleHFov: Double? = null,
        val wideHFov: Double? = null,
        val handshakeOk: Boolean = false,
    )

    val status = MutableStateFlow(Status())
    val frame = MutableStateFlow<Frame?>(null)
    val trackResult = MutableStateFlow<TrackResult?>(null)

    /** Called for every command sent / reply received, so the session log can record it. */
    var onEvent: ((String, Map<String, Any?>) -> Unit)? = null

    private val clientId = UUID.randomUUID().toString()
    private val http = OkHttpClient.Builder()
        .connectTimeout(3, TimeUnit.SECONDS)
        .readTimeout(0, TimeUnit.SECONDS)
        .pingInterval(5, TimeUnit.SECONDS)
        .build()

    private var ws: WebSocket? = null
    private var wsGeneration = 0
    private var wantConnected = false
    private var pingJob: Job? = null
    private val pending = ConcurrentHashMap<Int, CompletableDeferred<ByteArray>>()

    private var streamJob: Job? = null
    private var wantLens: Lens? = null
    private var frameSeq = 0L
    private var netCallback: ConnectivityManager.NetworkCallback? = null

    // ---------------------------------------------------------------- connection

    fun connect(ip: String) {
        wantConnected = true
        status.value = status.value.copy(ip = ip, connecting = true, lastError = null)
        scope.launch(Dispatchers.IO) {
            bindToWifi()
            openSocket()
        }
    }

    fun disconnect() {
        wantConnected = false
        stopStream()
        pingJob?.cancel()
        try { ws?.close(1000, "bye") } catch (_: Exception) {}
        ws = null
        failAllPending()
        status.value = status.value.copy(connected = false, connecting = false, streaming = null, handshakeOk = false)
        try {
            val cm = context.getSystemService(ConnectivityManager::class.java)
            cm.bindProcessToNetwork(null)
            netCallback?.let { cm.unregisterNetworkCallback(it) }
        } catch (_: Exception) {}
        netCallback = null
    }

    /** The DWARF hotspot has no internet, so Android would route sockets through mobile data. Bind to Wi-Fi. */
    private suspend fun bindToWifi() {
        try {
            val cm = context.getSystemService(ConnectivityManager::class.java)
            netCallback?.let { runCatching { cm.unregisterNetworkCallback(it) } }
            val ready = CompletableDeferred<Network?>()
            val cb = object : ConnectivityManager.NetworkCallback() {
                override fun onAvailable(network: Network) {
                    Log.d(TAG, "wifi network available: $network, binding process")
                    cm.bindProcessToNetwork(network)
                    if (!ready.isCompleted) ready.complete(network)
                }
                override fun onLost(network: Network) {
                    Log.d(TAG, "wifi network lost")
                }
            }
            netCallback = cb
            val req = NetworkRequest.Builder()
                .addTransportType(NetworkCapabilities.TRANSPORT_WIFI)
                .removeCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)
                .build()
            cm.requestNetwork(req, cb)
            val n = withTimeoutOrNull(2000) { ready.await() }
            if (n == null) Log.w(TAG, "no wifi network within 2 s, continuing unbound")
        } catch (e: Exception) {
            Log.w(TAG, "bindToWifi failed: $e")
        }
    }

    private fun openSocket() {
        val gen = ++wsGeneration
        val ip = status.value.ip
        val url = "ws://$ip:9900/?client_id=$clientId"
        Log.d(TAG, "opening $url")
        val req = Request.Builder().url(url).build()
        ws = http.newWebSocket(req, object : WebSocketListener() {
            override fun onOpen(webSocket: WebSocket, response: Response) {
                if (gen != wsGeneration) return
                Log.d(TAG, "ws open")
                status.value = status.value.copy(connected = true, connecting = false, lastError = null)
                onEvent?.invoke("ws_open", mapOf("ip" to ip))
                startPing()
                scope.launch(Dispatchers.IO) { handshake() }
            }

            override fun onMessage(webSocket: WebSocket, text: String) {
                if (text != "pong") Log.d(TAG, "ws text: $text")
            }

            override fun onMessage(webSocket: WebSocket, bytes: ByteString) {
                handlePacket(bytes.toByteArray())
            }

            override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
                Log.w(TAG, "ws closing $code $reason")
                webSocket.close(1000, null)
            }

            override fun onClosed(webSocket: WebSocket, code: Int, reason: String) {
                if (gen != wsGeneration) return
                Log.w(TAG, "ws closed $code $reason")
                val msg = when (code) {
                    4409 -> "DWARF busy (is the official app connected?) code 4409"
                    4410 -> "DWARF refused the connection (STA) code 4410"
                    else -> "WebSocket closed ($code $reason)"
                }
                onClosedOrFailed(gen, msg, retry = code != 4410)
            }

            override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) {
                if (gen != wsGeneration) return
                Log.w(TAG, "ws failure: $t")
                onClosedOrFailed(gen, "DWARF unreachable: ${t.message ?: t.javaClass.simpleName}", retry = true)
            }
        })
    }

    private fun onClosedOrFailed(gen: Int, msg: String, retry: Boolean) {
        failAllPending()
        pingJob?.cancel()
        status.value = status.value.copy(connected = false, connecting = wantConnected && retry, lastError = msg,
            lastErrorTMs = SystemClock.elapsedRealtime(), handshakeOk = false)
        onEvent?.invoke("ws_closed", mapOf("reason" to msg))
        if (wantConnected && retry) {
            scope.launch(Dispatchers.IO) {
                delay(3000)
                if (wantConnected && gen == wsGeneration) openSocket()
            }
        }
    }

    private fun startPing() {
        pingJob?.cancel()
        pingJob = scope.launch(Dispatchers.IO) {
            while (isActive) {
                delay(5000)
                try { ws?.send("ping") } catch (_: Exception) {}
            }
        }
    }

    private fun failAllPending() {
        for ((_, d) in pending) d.cancel()
        pending.clear()
    }

    private fun reportError(msg: String) {
        Log.w(TAG, msg)
        status.value = status.value.copy(lastError = msg, lastErrorTMs = SystemClock.elapsedRealtime())
    }

    // ---------------------------------------------------------------- packets

    private fun packet(cmd: Int, module: Int, msg: MessageLite?): ByteArray {
        val b = BaseProto.WsPacket.newBuilder()
            .setMajorVersion(1).setMinorVersion(20).setDeviceId(4)
            .setModuleId(module).setCmd(cmd).setType(0).setClientId(clientId)
        if (msg != null) b.data = msg.toByteString()
        return b.build().toByteArray()
    }

    /** Sends a request and waits (max 3 s) for the reply payload of the same cmd. Null on timeout / not connected. */
    private suspend fun send(cmd: Int, module: Int, msg: MessageLite?, name: String, quiet: Boolean = false): ByteArray? {
        val socket = ws
        if (socket == null || !status.value.connected) {
            reportError("$name: DWARF not connected")
            return null
        }
        val d = CompletableDeferred<ByteArray>()
        pending[cmd] = d
        val ok = try { socket.send(ByteString.of(*packet(cmd, module, msg))) } catch (e: Exception) { false }
        Log.d(TAG, "TX $name ($cmd) sent=$ok ${msg?.toString()?.replace('\n', ' ')}")
        onEvent?.invoke("dwarf_tx", mapOf("cmd" to cmd, "name" to name, "msg" to msg?.toString()?.replace('\n', ' ')))
        if (!ok) { pending.remove(cmd); reportError("$name: send failed"); return null }
        val res = withTimeoutOrNull(TIMEOUT_MS) { runCatching { d.await() }.getOrNull() }
        pending.remove(cmd)
        if (res == null) {
            if (quiet) Log.d(TAG, "$name: no reply within 3 s (best effort)") else reportError("$name: no reply within 3 s")
            onEvent?.invoke("dwarf_timeout", mapOf("cmd" to cmd, "name" to name))
        }
        return res
    }

    private fun handlePacket(bytes: ByteArray) {
        val pkt = try { BaseProto.WsPacket.parseFrom(bytes) } catch (e: Exception) {
            Log.w(TAG, "bad packet: $e"); return
        }
        val data = pkt.data.toByteArray()
        if (pkt.type == 2) { handleNotify(pkt.cmd, data); return }
        Log.d(TAG, "RX cmd=${pkt.cmd} type=${pkt.type} len=${data.size} hex=${hex(data)}")
        val code = runCatching { BaseProto.ComResponse.parseFrom(data).code }.getOrNull()
        onEvent?.invoke("dwarf_rx", mapOf("cmd" to pkt.cmd, "type" to pkt.type, "code" to code, "hex" to hex(data)))
        pending[pkt.cmd]?.complete(data)
    }

    private fun handleNotify(cmd: Int, data: ByteArray) {
        when (cmd) {
            CMD_NOTIFY_TRACK_RESULT -> {
                val r = runCatching { NotifyProto.TrackResult.parseFrom(data) }.getOrNull() ?: return
                trackResult.value = TrackResult(r.x, r.y, r.w, r.h, SystemClock.elapsedRealtime())
            }
            CMD_NOTIFY_ELE -> {
                val v = runCatching { BaseProto.ComResWithInt.parseFrom(data).value }.getOrNull() ?: return
                status.value = status.value.copy(battery = v)
            }
            CMD_NOTIFY_STREAM_TYPE -> {
                val s = runCatching { NotifyProto.StreamType.parseFrom(data) }.getOrNull()
                Log.d(TAG, "notify stream type: ${s?.streamType} cam=${s?.camId}")
                onEvent?.invoke("dwarf_stream_type", mapOf("stream_type" to s?.streamType, "cam_id" to s?.camId))
            }
            else -> Log.d(TAG, "notify cmd=$cmd len=${data.size} hex=${hex(data)}")
        }
    }

    private fun hex(b: ByteArray): String {
        val n = minOf(b.size, 64)
        val sb = StringBuilder()
        for (i in 0 until n) sb.append(String.format("%02x", b[i]))
        if (b.size > n) sb.append("…")
        return sb.toString()
    }

    // ---------------------------------------------------------------- handshake

    private suspend fun handshake() {
        // 1. device state: resolutions, FOV, battery
        val st = send(CMD_TASK_GET_STATE, MODULE_TASK, TaskCenterProto.ReqGetDeviceStateInfo.getDefaultInstance(), "GET_DEVICE_STATE_INFO")
        if (st != null) {
            runCatching { TaskCenterProto.ResGetDeviceStateInfo.parseFrom(st) }.onSuccess { r ->
                val tele = r.teleCameraStateInfo
                val wide = r.wideCameraStateInfo
                val bat = if (r.hasDeviceStateInfo() && r.deviceStateInfo.hasBatteryInfo()) r.deviceStateInfo.batteryInfo.percentage else null
                status.value = status.value.copy(
                    teleRes = if (tele.resolutionWidth > 0) tele.resolutionWidth to tele.resolutionHeight else null,
                    wideRes = if (wide.resolutionWidth > 0) wide.resolutionWidth to wide.resolutionHeight else null,
                    teleHFov = if (tele.hFov > 0) tele.hFov else null,
                    wideHFov = if (wide.hFov > 0) wide.hFov else null,
                    battery = bat ?: status.value.battery,
                )
                Log.d(TAG, "device state: mode=${r.shootingMode} tele=${tele.resolutionWidth}x${tele.resolutionHeight} hfov=${tele.hFov} wide=${wide.resolutionWidth}x${wide.resolutionHeight} hfov=${wide.hFov} bat=$bat code=${r.code}")
                onEvent?.invoke("dwarf_state", mapOf("shooting_mode" to r.shootingMode,
                    "tele_w" to tele.resolutionWidth, "tele_h" to tele.resolutionHeight, "tele_hfov" to tele.hFov,
                    "wide_w" to wide.resolutionWidth, "wide_h" to wide.resolutionHeight, "wide_hfov" to wide.hFov, "battery" to bat))
            }.onFailure { Log.w(TAG, "state parse failed: $it") }
        }
        // 2. master (best effort; V3 closes with 4409 instead when occupied)
        send(CMD_SYSTEM_SET_MASTER, MODULE_SYSTEM, SystemProto.ReqsetMasterLock.newBuilder().setLock(true).build(), "SET_MASTER")
        // 3. photo mode (hypothesis, best effort)
        send(CMD_TASK_SWITCH_MODE, MODULE_TASK, TaskCenterProto.ReqSwitchShootingMode.newBuilder().setMode(1).build(), "SWITCH_SHOOTING_MODE(1)")
        // 4. enter camera: the critical V3 step
        val ec = send(CMD_TASK_ENTER_CAMERA, MODULE_TASK,
            TaskCenterProto.ReqEnterCamera.newBuilder()
                .setClientParam(TaskCenterProto.ClientParams.newBuilder().setEncodeType(1)).build(), "ENTER_CAMERA")
        if (ec != null) {
            val r = runCatching { TaskCenterProto.ResEnterCamera.parseFrom(ec) }.getOrNull()
            Log.d(TAG, "enter camera: code=${r?.code} mode=${r?.shootingModeId}")
        }
        // 5. tech (hypothesis, best effort)
        send(CMD_TASK_SWITCH_TECH, MODULE_TASK, TaskCenterProto.ReqSwitchShootingTech.newBuilder().setTech(1).build(), "SWITCH_SHOOTING_TECH(1)")
        // 6. motor id probe (read-only): DWARF 3 fw 1.4.11 answers -14504 INVALID_PARAMETER_ID for id 0
        val probe = (0..2).associateWith { id ->
            val d = send(CMD_MOTOR_GET_POSITION, MODULE_MOTOR, MotorControlProto.ReqMotorGetPosition.newBuilder().setId(id).build(), "MOTOR_GET_POSITION($id)", quiet = true)
            d?.let { runCatching { MotorControlProto.ResMotorPosition.parseFrom(it) }.getOrNull() }
        }
        Log.i(TAG, "motor probe: " + probe.entries.joinToString { (id, r) -> "id $id → code ${r?.code} pos ${r?.position}" })
        onEvent?.invoke("motor_probe", probe.mapKeys { "id_${it.key}" }.mapValues { mapOf("code" to it.value?.code, "pos" to it.value?.position) })
        status.value = status.value.copy(handshakeOk = true)
        onEvent?.invoke("dwarf_handshake_done", emptyMap())
        // resume the stream if one was wanted before a reconnect
        wantLens?.let { if (streamJob?.isActive != true) startStream(it) }
    }

    // ---------------------------------------------------------------- stream

    fun startStream(lens: Lens) {
        wantLens = lens
        streamJob?.cancel()
        streamJob = scope.launch(Dispatchers.IO) {
            status.value = status.value.copy(streaming = lens)
            var attempt = 0
            val alive = { isActive && wantLens == lens }
            while (alive()) {
                // even attempts: RTSP (DWARF 3); odd attempts: Dwarf II MJPEG fallback
                val rtsp = attempt % 2 == 0
                val path = when {
                    rtsp -> if (lens == Lens.TELE) "/ch0/stream0" else "/ch1/stream0"
                    lens == Lens.TELE -> "/mainstream"
                    else -> if (attempt % 4 == 1) "/secondstream" else "/thirdstream"
                }
                val ip = status.value.ip
                if (!rtsp && attempt == 1) activateCamera(lens)  // MJPEG fallback only: RTSP does not need it
                val got = if (rtsp) readRtsp("rtsp://$ip:554$path", lens, alive) else readMjpeg("http://$ip:8092$path", lens)
                if (!alive()) break
                attempt++
                if (!got) {
                    reportError("No image on the ${lens.name.lowercase()} stream ($path), retrying")
                    if (attempt % 2 == 0) {
                        // legacy V2 open-camera fallback
                        if (lens == Lens.TELE)
                            send(CMD_TELE_OPEN, MODULE_TELE, CameraProto.ReqOpenCamera.newBuilder().setBinning(false).setRtspEncodeType(0).build(), "TELE_OPEN_CAMERA")
                        else
                            send(CMD_WIDE_OPEN, MODULE_WIDE, CameraProto.ReqOpenCamera.newBuilder().setBinning(false).setRtspEncodeType(0).build(), "WIDE_OPEN_CAMERA")
                        activateCamera(lens)
                    }
                }
                delay(1500)
            }
        }
    }

    fun stopStream() {
        wantLens = null
        streamJob?.cancel()
        streamJob = null
        status.value = status.value.copy(streaming = null, streamFps = 0f)
    }

    private suspend fun activateCamera(lens: Lens) {
        if (!status.value.connected) return
        if (lens == Lens.TELE) {
            send(CMD_TELE_SET_RTSP_BITRATE, MODULE_TELE, CameraProto.ReqSetRtspBitRateType.newBuilder().setBitrateType(1).build(), "TELE_SET_RTSP_BITRATE_TYPE", quiet = true)
            send(CMD_TELE_GET_WORKING_STATE, MODULE_TELE, CameraProto.ReqGetSystemWorkingState.getDefaultInstance(), "TELE_GET_SYSTEM_WORKING_STATE", quiet = true)
            send(CMD_TELE_SET_PREVIEW_QUALITY, MODULE_TELE, CameraProto.ReqSetPreviewQuality.newBuilder().setLevel(1).build(), "TELE_SET_PREVIEW_QUALITY", quiet = true)
        } else {
            send(CMD_WIDE_SET_RTSP_BITRATE, MODULE_WIDE, CameraProto.ReqSetRtspBitRateType.newBuilder().setBitrateType(1).build(), "WIDE_SET_RTSP_BITRATE_TYPE", quiet = true)
            send(CMD_WIDE_GET_EXP_MODE, MODULE_WIDE, CameraProto.ReqGetExpMode.getDefaultInstance(), "WIDE_GET_EXP_MODE", quiet = true)
            send(CMD_WIDE_SET_PREVIEW_QUALITY, MODULE_WIDE, CameraProto.ReqSetPreviewQuality.newBuilder().setLevel(1).build(), "WIDE_SET_PREVIEW_QUALITY", quiet = true)
        }
    }

    /** Reads one RTSP session until it ends. Returns true if at least one frame was decoded. */
    private fun readRtsp(url: String, lens: Lens, alive: () -> Boolean): Boolean {
        Log.d(TAG, "stream RTSP $url")
        var fpsCount = 0
        var fpsT0 = SystemClock.elapsedRealtime()
        return RtspH265Client(url).run(alive) { bmp, decodedAt ->
            frame.value = Frame(bmp, decodedAt, lens, ++frameSeq)
            fpsCount++
            val now = SystemClock.elapsedRealtime()
            if (now - fpsT0 >= 1000) {
                status.value = status.value.copy(streamFps = fpsCount * 1000f / (now - fpsT0))
                fpsCount = 0; fpsT0 = now
            }
        }
    }

    /** Reads one MJPEG connection until it ends. Returns true if at least one frame was decoded. */
    private suspend fun readMjpeg(url: String, lens: Lens): Boolean {
        Log.d(TAG, "stream GET $url")
        var gotFrame = false
        val client = http.newBuilder().readTimeout(5, TimeUnit.SECONDS).build()
        val call = client.newCall(Request.Builder().url(url).build())
        try {
            call.execute().use { resp ->
                if (!resp.isSuccessful) { Log.w(TAG, "stream http ${resp.code}"); return false }
                Log.d(TAG, "stream content-type: ${resp.header("Content-Type")}")
                val ins = resp.body?.byteStream() ?: return false
                var fpsCount = 0
                var fpsT0 = SystemClock.elapsedRealtime()
                val opts = BitmapFactory.Options().apply { inPreferredConfig = Bitmap.Config.ARGB_8888 }
                while (scope.isActive && wantLens == lens) {
                    val jpeg = nextJpeg(ins) ?: break
                    val bmp = BitmapFactory.decodeByteArray(jpeg, 0, jpeg.size, opts) ?: continue
                    gotFrame = true
                    frame.value = Frame(bmp, SystemClock.elapsedRealtime(), lens, ++frameSeq)
                    fpsCount++
                    val now = SystemClock.elapsedRealtime()
                    if (now - fpsT0 >= 1000) {
                        status.value = status.value.copy(streamFps = fpsCount * 1000f / (now - fpsT0))
                        fpsCount = 0; fpsT0 = now
                    }
                }
            }
        } catch (e: Exception) {
            Log.w(TAG, "stream ended: $e")
        } finally {
            call.cancel()
        }
        return gotFrame
    }

    private fun readLine(ins: InputStream): String? {
        val sb = StringBuilder()
        while (true) {
            val c = ins.read()
            if (c < 0) return if (sb.isEmpty()) null else sb.toString()
            if (c == '\n'.code) return sb.toString().trimEnd('\r')
            sb.append(c.toChar())
            if (sb.length > 4096) return sb.toString()
        }
    }

    /** Parses one multipart part (boundary + headers + JPEG body). Falls back to SOI/EOI scanning. */
    private fun nextJpeg(ins: InputStream): ByteArray? {
        var contentLength = -1
        var sawHeader = false
        while (true) {
            val line = readLine(ins) ?: return null
            if (line.isEmpty()) { if (sawHeader) break else continue }
            if (line.startsWith("--")) { sawHeader = true; continue }
            sawHeader = true
            val idx = line.indexOf(':')
            if (idx > 0 && line.substring(0, idx).equals("Content-Length", ignoreCase = true)) {
                contentLength = line.substring(idx + 1).trim().toIntOrNull() ?: -1
            }
        }
        if (contentLength > 0) {
            val buf = ByteArray(contentLength)
            var off = 0
            while (off < contentLength) {
                val n = ins.read(buf, off, contentLength - off)
                if (n < 0) return null
                off += n
            }
            return buf
        }
        // no Content-Length: scan for FFD8 ... FFD9
        val out = ByteArrayOutputStream(256 * 1024)
        var prev = -1
        var started = false
        while (true) {
            val c = ins.read()
            if (c < 0) return null
            if (!started) {
                if (prev == 0xFF && c == 0xD8) { started = true; out.write(0xFF); out.write(0xD8) }
            } else {
                out.write(c)
                if (prev == 0xFF && c == 0xD9) return out.toByteArray()
            }
            prev = c
        }
    }

    // ---------------------------------------------------------------- motor

    /** Constant-speed slew. speed in °/s (doc: 0.1–30, max 32). positive = right/up. Returns device code (0 = OK) or null. */
    suspend fun motorRun(axisId: Int, speedDegPerSec: Double, positive: Boolean): Int? {
        val msg = MotorControlProto.ReqMotorRun.newBuilder()
            .setId(axisId).setSpeed(speedDegPerSec).setDirection(positive)
            .setSpeedRamping(100).setResolutionLevel(5).build()
        val d = send(CMD_MOTOR_RUN, MODULE_MOTOR, msg, "MOTOR_RUN") ?: return null
        return motorCode(d)
    }

    suspend fun motorStop(axisId: Int): Int? {
        val d = send(CMD_MOTOR_STOP, MODULE_MOTOR, MotorControlProto.ReqMotorStop.newBuilder().setId(axisId).build(), "MOTOR_STOP") ?: return null
        return motorCode(d)
    }

    suspend fun motorRunTo(axisId: Int, endPositionDeg: Double, speedDegPerSec: Double): Int? {
        val msg = MotorControlProto.ReqMotorRunTo.newBuilder()
            .setId(axisId).setEndPosition(endPositionDeg).setSpeed(speedDegPerSec)
            .setSpeedRamping(100).setResolutionLevel(5).build()
        val d = send(CMD_MOTOR_RUN_TO, MODULE_MOTOR, msg, "MOTOR_RUN_TO") ?: return null
        return runCatching { MotorControlProto.ResMotorPosition.parseFrom(d).code }.getOrNull()
    }

    /** Position readback (assumed degrees). Null if unsupported / error / timeout. */
    suspend fun motorGetPosition(axisId: Int): Double? {
        val r = motorPosition(axisId) ?: return null
        return if (r.code == 0) r.position else null
    }

    /** Raw position reply, with its code (-14520 NEED_RESET until the axis has been homed). Null on timeout. */
    suspend fun motorPosition(axisId: Int): MotorControlProto.ResMotorPosition? {
        val d = send(CMD_MOTOR_GET_POSITION, MODULE_MOTOR, MotorControlProto.ReqMotorGetPosition.newBuilder().setId(axisId).build(), "MOTOR_GET_POSITION") ?: return null
        val r = runCatching { MotorControlProto.ResMotorPosition.parseFrom(d) }.getOrNull() ?: return null
        Log.d(TAG, "position axis=${r.id} code=${r.code} pos=${r.position}")
        return r
    }

    /** Homes an axis against its limit switch (the telescope moves). The reply may only come once done, so it can time out. */
    suspend fun motorReset(axisId: Int, direction: Boolean): Int? {
        val d = send(CMD_MOTOR_RESET, MODULE_MOTOR, MotorControlProto.ReqMotorReset.newBuilder().setId(axisId).setDirection(direction).build(), "MOTOR_RESET", quiet = true) ?: return null
        return motorCode(d)
    }

    /** Joystick fallback: angle 0 = pan right (CCW positive), length 0–1. Must be repeated; stop with joystickStop(). */
    suspend fun joystick(angleDeg: Double, length: Double): Int? {
        val msg = MotorControlProto.ReqMotorServiceJoystick.newBuilder().setVectorAngle(angleDeg).setVectorLength(length).build()
        val d = send(CMD_MOTOR_JOYSTICK, MODULE_MOTOR, msg, "MOTOR_JOYSTICK") ?: return null
        return runCatching { BaseProto.ComResponse.parseFrom(d).code }.getOrNull()
    }

    suspend fun joystickStop(): Int? {
        val d = send(CMD_MOTOR_JOYSTICK_STOP, MODULE_MOTOR, MotorControlProto.ReqMotorServiceJoystickStop.getDefaultInstance(), "MOTOR_JOYSTICK_STOP") ?: return null
        return runCatching { BaseProto.ComResponse.parseFrom(d).code }.getOrNull()
    }

    private fun motorCode(d: ByteArray): Int? =
        runCatching { MotorControlProto.ResMotor.parseFrom(d).code }.getOrNull()

    // ---------------------------------------------------------------- tracker

    /** Starts the on-device SiamRPN tracker on a pixel box (top-left x,y + w,h) of camera camId (0 tele, 1 wide). */
    suspend fun startTrack(x: Int, y: Int, w: Int, h: Int, camId: Int): Int? {
        trackResult.value = null
        val msg = TrackProto.ReqStartTrack.newBuilder().setX(x).setY(y).setW(w).setH(h).setCamId(camId).build()
        val d = send(CMD_TRACK_START, MODULE_TRACK, msg, "TRACK_START") ?: return null
        return runCatching { BaseProto.ComResponse.parseFrom(d).code }.getOrNull()
    }

    suspend fun stopTrack(): Int? {
        val d = send(CMD_TRACK_STOP, MODULE_TRACK, TrackProto.ReqStopTrack.getDefaultInstance(), "TRACK_STOP") ?: return null
        return runCatching { BaseProto.ComResponse.parseFrom(d).code }.getOrNull()
    }
}
