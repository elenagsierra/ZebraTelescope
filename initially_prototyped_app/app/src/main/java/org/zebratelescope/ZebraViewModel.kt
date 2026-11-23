package org.zebratelescope

import android.app.Application
import android.graphics.Bitmap
import android.os.SystemClock
import android.util.Log
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.floatPreferencesKey
import androidx.datastore.preferences.core.intPreferencesKey
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.newSingleThreadContext
import kotlinx.coroutines.withContext
import org.json.JSONObject
import kotlin.math.abs
import kotlin.math.roundToInt

private val Application.dataStore by preferencesDataStore(name = "zebra_settings")

/** One ViewModel: settings, frame source, inference loop, the six-phase state machine and the session recording. */
private const val FAST_PAN_SPEED = 20.0     // °/s (doc max 30): rewind to the end stop and slews after the scan
private const val STREAM_LATENCY_MS = 150L  // DWARF encoder + network + decoder, between capture and decoded frame (estimate)
private const val MIN_SCAN_FRAMES = 3       // a scan track must be seen in at least this many analysed frames
private const val MERGE_DEG = 3.0           // scan tracks closer than this are the same target (fragmented ids)
private const val PAN_TOLERANCE_DEG = 0.3   // goToPan stops within this of the target
private const val BRAKE_S = 0.15            // goToPan stops early by speed × BRAKE_S to absorb the stop latency
const val IDLE_TEXT = "Press Start to scan the horizon."

class ZebraViewModel(app: Application) : AndroidViewModel(app) {

    companion object { const val TAG = "ZebraVM" }

    enum class Phase { IDLE, SCAN_360, SELECT_AREA, DETECT_GROUP, TRACK_INDIVIDUAL, DONE }
    enum class Source { DWARF, PHONE }

    /** DENSEST_AREA: scan → densest area → group → each individual. VISIT_TRACKS: scan → visit every track seen during the scan. */
    enum class Protocol { DENSEST_AREA, VISIT_TRACKS }

    data class Settings(
        val scanSpeedDegPerSec: Float = 10f,
        val scanBinDeg: Float = 5f,
        val rescanDelaySec: Float = 30f,
        val workingAreaDeg: Float = 19f,
        val detectionThreshold: Float = 0.40f,
        val inputSizePx: Int = 640,
        val maxFps: Float = 8f,
        val trackThresh: Float = 0.50f,
        val matchThresh: Float = 0.80f,
        val trackBufferFrames: Float = 30f,
        val groupWindowSec: Float = 10f,
        val trackDurationSec: Float = 60f,
        val lostTimeoutSec: Float = 5f,
        val maxIndividuals: Float = 10f,
        val recordVideo: Boolean = true,
        val videoFps: Float = 30f,
        val dwarfIp: String = "192.168.88.1",
        val source: Source = Source.DWARF,
        val panMotorId: Int = 1,  // DWARF 3: 1 = azimuth, 2 = altitude (0 answers -14504 INVALID_PARAMETER_ID)
        val wideHFovDeg: Float = 40.8f,
        val targetAnimals: Boolean = true,
        val targetPeople: Boolean = false,
        val targetVehicles: Boolean = false,
        /** Dashed line through the image centre: on a level tripod the camera is horizontal when the horizon sits on it. */
        val showHorizonLine: Boolean = false,
        val protocol: Protocol = Protocol.DENSEST_AREA,
    ) {
        /** Word used in the status sentences for what is being looked for. */
        val targetNoun get() = when {
            targetAnimals && !targetPeople && !targetVehicles -> "animals"
            targetPeople && !targetAnimals && !targetVehicles -> "people"
            targetVehicles && !targetAnimals && !targetPeople -> "vehicles"
            else -> "targets"
        }

        fun toJson(): JSONObject = JSONObject().apply {
            put("scanSpeedDegPerSec", scanSpeedDegPerSec); put("scanBinDeg", scanBinDeg); put("rescanDelaySec", rescanDelaySec)
            put("workingAreaDeg", workingAreaDeg); put("detectionThreshold", detectionThreshold); put("inputSizePx", inputSizePx)
            put("maxFps", maxFps); put("trackThresh", trackThresh); put("matchThresh", matchThresh); put("trackBufferFrames", trackBufferFrames)
            put("groupWindowSec", groupWindowSec); put("trackDurationSec", trackDurationSec); put("lostTimeoutSec", lostTimeoutSec)
            put("maxIndividuals", maxIndividuals); put("recordVideo", recordVideo); put("videoFps", videoFps); put("dwarfIp", dwarfIp)
            put("source", source.name); put("panMotorId", panMotorId); put("wideHFovDeg", wideHFovDeg)
            put("targetAnimals", targetAnimals); put("targetPeople", targetPeople); put("targetVehicles", targetVehicles)
            put("showHorizonLine", showHorizonLine); put("protocol", protocol.name)
        }
    }

    data class GroupMember(val id: Int, val x: Float, val y: Float, val w: Float, val h: Float)

    data class UiState(
        val phase: Phase = Phase.IDLE,
        val phaseText: String = IDLE_TEXT,
        val warning: String? = null,
        val warningTMs: Long = 0L,
        val recording: Boolean = false,
        val tracks: List<ByteTracker.Output> = emptyList(),
        val panDeg: Double = 0.0,
        val scanBins: FloatArray = FloatArray(72),
        val scanDone: Boolean = false,
        val selectedCenterDeg: Double? = null,
        val selectedWidthDeg: Double = 19.0,
        val inferenceFps: Float = 0f,
        val inferenceMs: Long = 0L,
        val backend: String = "",
        val modelName: String = "",
        val trackTargetId: Int = -1,
        val trackRemainingSec: Int = 0,
        val individualIndex: Int = 0,
        val individualTotal: Int = 0,
        val groupCount: Int = 0,
        val summary: JSONObject? = null,
        val sessionDir: String? = null,
        val connectScreen: Boolean = true,
        val detectorReady: Boolean = false,
        val lens: DwarfClient.Lens = DwarfClient.Lens.WIDE,
        val tiltDeg: Double? = null,
    )

    val settings = MutableStateFlow(Settings())
    val ui = MutableStateFlow(UiState())
    val dwarf = DwarfClient(app, viewModelScope)
    val dwarfStatus: StateFlow<DwarfClient.Status> get() = dwarf.status

    /** Latest frame to display (from the DWARF stream or the phone camera). */
    val frame = MutableStateFlow<DwarfClient.Frame?>(null)

    private val detector = Detector(app)
    private val tracker = ByteTracker()
    private val inferDispatcher = newSingleThreadContext("zt-infer")
    private var writer: SessionWriter? = null
    private var sessionJob: Job? = null
    @Volatile private var skipRequested = false
    private var phoneSeq = 0L

    // scan accumulation
    private var scanConf = DoubleArray(72)
    private var scanCounts = IntArray(72)
    @Volatile private var scanActive = false
    @Volatile private var currentPan = 0.0
    @Volatile private var currentTilt = 0.0
    private var panSource = "estimated"
    /** Pan range actually covered by the last SCAN (deg). The DWARF 3 azimuth has an end stop ≈ 300° after homing. */
    private var scanRangeDeg = 360.0
    @Volatile private var lastDetectionTMs = 0L
    @Volatile private var processedFrames = 0L
    @Volatile private var lastVideoFrame = -1L

    init {
        viewModelScope.launch { loadSettings() }
        viewModelScope.launch(Dispatchers.IO) { collectDwarfFrames() }
        viewModelScope.launch(inferDispatcher) { inferenceLoop() }
        viewModelScope.launch(Dispatchers.IO) { while (isActive) { delay(2000); writer?.flush() } }
        viewModelScope.launch {
            dwarf.status.collect { s ->
                if (s.lastError != null && SystemClock.elapsedRealtime() - s.lastErrorTMs < 500) warn(s.lastError)
                if (s.connected && ui.value.connectScreen && settings.value.source == Source.DWARF) ui.update { it.copy(connectScreen = false) }
            }
        }
        dwarf.onEvent = { name, payload -> writer?.logEvent(name, payload) }
    }

    // ------------------------------------------------------------------ settings

    private object K {
        val scanSpeed = floatPreferencesKey("scanSpeedDegPerSec"); val scanBin = floatPreferencesKey("scanBinDeg"); val rescan = floatPreferencesKey("rescanDelaySec")
        val area = floatPreferencesKey("workingAreaDeg"); val thr = floatPreferencesKey("detectionThreshold"); val input = intPreferencesKey("inputSizePx")
        val maxFps = floatPreferencesKey("maxFps"); val trackThresh = floatPreferencesKey("trackThresh"); val matchThresh = floatPreferencesKey("matchThresh")
        val buffer = floatPreferencesKey("trackBufferFrames"); val group = floatPreferencesKey("groupWindowSec"); val trackDur = floatPreferencesKey("trackDurationSec")
        val lost = floatPreferencesKey("lostTimeoutSec"); val maxInd = floatPreferencesKey("maxIndividuals"); val record = booleanPreferencesKey("recordVideo")
        val videoFps = floatPreferencesKey("videoFps"); val ip = stringPreferencesKey("dwarfIp"); val source = stringPreferencesKey("source")
        val panId = intPreferencesKey("panMotorId"); val hfov = floatPreferencesKey("wideHFovDeg")
        val tAnimals = booleanPreferencesKey("targetAnimals"); val tPeople = booleanPreferencesKey("targetPeople"); val tVehicles = booleanPreferencesKey("targetVehicles")
        val horizonLine = booleanPreferencesKey("showHorizonLine"); val protocol = stringPreferencesKey("protocol")
    }

    private suspend fun loadSettings() {
        val p = getApplication<Application>().dataStore.data.first()
        val d = Settings()
        settings.value = Settings(
            p[K.scanSpeed] ?: d.scanSpeedDegPerSec, p[K.scanBin] ?: d.scanBinDeg, p[K.rescan] ?: d.rescanDelaySec, p[K.area] ?: d.workingAreaDeg,
            p[K.thr] ?: d.detectionThreshold, p[K.input] ?: d.inputSizePx, p[K.maxFps] ?: d.maxFps, p[K.trackThresh] ?: d.trackThresh,
            p[K.matchThresh] ?: d.matchThresh, p[K.buffer] ?: d.trackBufferFrames, p[K.group] ?: d.groupWindowSec, p[K.trackDur] ?: d.trackDurationSec,
            p[K.lost] ?: d.lostTimeoutSec, p[K.maxInd] ?: d.maxIndividuals, p[K.record] ?: d.recordVideo, p[K.videoFps] ?: d.videoFps,
            p[K.ip] ?: d.dwarfIp, runCatching { Source.valueOf(p[K.source] ?: "DWARF") }.getOrDefault(Source.DWARF), (p[K.panId] ?: d.panMotorId).let { if (it == 0) 1 else it }, p[K.hfov] ?: d.wideHFovDeg,
            p[K.tAnimals] ?: d.targetAnimals, p[K.tPeople] ?: d.targetPeople, p[K.tVehicles] ?: d.targetVehicles,
            p[K.horizonLine] ?: d.showHorizonLine,
            runCatching { Protocol.valueOf(p[K.protocol] ?: d.protocol.name) }.getOrDefault(d.protocol),
        )
        applyLiveSettings()
        if (settings.value.source == Source.PHONE) ui.update { it.copy(connectScreen = false) }
        Log.d(TAG, "settings loaded: ${settings.value}")
    }

    fun updateSettings(f: (Settings) -> Settings) {
        val s = f(settings.value)
        settings.value = s
        applyLiveSettings()
        viewModelScope.launch(Dispatchers.IO) {
            getApplication<Application>().dataStore.edit { p: androidx.datastore.preferences.core.MutablePreferences ->
                p[K.scanSpeed] = s.scanSpeedDegPerSec; p[K.scanBin] = s.scanBinDeg; p[K.rescan] = s.rescanDelaySec; p[K.area] = s.workingAreaDeg
                p[K.thr] = s.detectionThreshold; p[K.input] = s.inputSizePx; p[K.maxFps] = s.maxFps; p[K.trackThresh] = s.trackThresh
                p[K.matchThresh] = s.matchThresh; p[K.buffer] = s.trackBufferFrames; p[K.group] = s.groupWindowSec; p[K.trackDur] = s.trackDurationSec
                p[K.lost] = s.lostTimeoutSec; p[K.maxInd] = s.maxIndividuals; p[K.record] = s.recordVideo; p[K.videoFps] = s.videoFps
                p[K.ip] = s.dwarfIp; p[K.source] = s.source.name; p[K.panId] = s.panMotorId; p[K.hfov] = s.wideHFovDeg
                p[K.tAnimals] = s.targetAnimals; p[K.tPeople] = s.targetPeople; p[K.tVehicles] = s.targetVehicles
                p[K.horizonLine] = s.showHorizonLine; p[K.protocol] = s.protocol.name
            }
        }
    }

    fun resetSettings() {
        val keep = settings.value
        updateSettings { Settings(dwarfIp = keep.dwarfIp, source = keep.source) }
    }

    private fun applyLiveSettings() {
        val s = settings.value
        detector.threshold = s.detectionThreshold
        detector.targets = buildSet {
            if (s.targetAnimals) add(Detector.Target.ANIMAL)
            if (s.targetPeople) add(Detector.Target.PERSON)
            if (s.targetVehicles) add(Detector.Target.VEHICLE)
        }
        tracker.trackThresh = s.trackThresh
        tracker.matchThresh = s.matchThresh
        tracker.trackBuffer = s.trackBufferFrames.roundToInt()
        if (detector.loaded && detector.inputSize != s.inputSizePx) requestedInputSize = s.inputSizePx
    }

    @Volatile private var requestedInputSize = 0

    // ------------------------------------------------------------------ sources

    fun connectDwarf(ip: String) {
        updateSettings { it.copy(dwarfIp = ip.trim(), source = Source.DWARF) }
        dwarf.connect(ip.trim())
        viewModelScope.launch {
            // wait for the handshake, then show the wide stream
            var waited = 0
            while (!dwarf.status.value.handshakeOk && waited < 15000) { delay(200); waited += 200 }
            if (dwarf.status.value.connected) dwarf.startStream(DwarfClient.Lens.WIDE)
        }
    }

    fun setSource(src: Source) {
        updateSettings { it.copy(source = src) }
        if (src == Source.PHONE) {
            dwarf.stopStream()
            ui.update { it.copy(connectScreen = false) }
        } else {
            ui.update { it.copy(connectScreen = !dwarf.status.value.connected) }
            if (dwarf.status.value.connected) dwarf.startStream(ui.value.lens)
        }
    }

    fun showConnectScreen() { ui.update { it.copy(connectScreen = true) } }

    private suspend fun collectDwarfFrames() {
        dwarf.frame.collect { f ->
            if (f != null && settings.value.source == Source.DWARF) onFrame(f)
        }
    }

    /** Called by MainActivity's CameraX analyzer (phone camera mode). */
    fun onPhoneFrame(bitmap: Bitmap) {
        if (settings.value.source != Source.PHONE) return
        onFrame(DwarfClient.Frame(bitmap, SystemClock.elapsedRealtime(), DwarfClient.Lens.WIDE, ++phoneSeq))
    }

    private fun onFrame(f: DwarfClient.Frame) {
        frame.value = f
        val w = writer
        if (w != null && !w.finished) {
            val vf = w.submitFrame(f.bitmap, f.tMs)
            if (vf >= 0) lastVideoFrame = vf
        }
    }

    // ------------------------------------------------------------------ inference loop

    private suspend fun inferenceLoop() {
        var ok = detector.loadBest(settings.value.inputSizePx)
        if (!ok) {
            // settings may not be loaded yet; retry once
            delay(500); ok = detector.loadBest(settings.value.inputSizePx)
        }
        ui.update { it.copy(detectorReady = ok, backend = detector.backend, modelName = detector.modelName) }
        if (!ok) warn("megadetector.tflite is missing from the app assets.")
        var lastSeq = -1L
        var fpsCount = 0
        var fpsT0 = SystemClock.elapsedRealtime()
        var lastRun = 0L
        while (currentCoroutineIsActive()) {
            if (requestedInputSize != 0 && requestedInputSize != detector.inputSize) {
                val size = requestedInputSize; requestedInputSize = 0
                ok = detector.loadBest(size)
                ui.update { it.copy(detectorReady = ok, backend = detector.backend, modelName = detector.modelName) }
            }
            val f = frame.value
            val now = SystemClock.elapsedRealtime()
            val minInterval = (1000f / settings.value.maxFps.coerceAtLeast(1f)).toLong()
            if (f == null || f.seq == lastSeq || !ok || now - lastRun < minInterval) { delay(5); continue }
            lastSeq = f.seq
            lastRun = now
            val dets = detector.detect(f.bitmap)
            val tracks = tracker.update(dets)
            processedFrames++
            if (processedFrames % 20 == 0L) Log.d(TAG, "frame $processedFrames: ${dets.size} dets, ${tracks.size} tracks, ${detector.lastInferenceMs} ms on ${detector.backend}")
            if (tracks.isNotEmpty()) lastDetectionTMs = now
            if (scanActive) accumulateScan(tracks, f.tMs)
            fpsCount++
            val fps = if (now - fpsT0 >= 1000) { val v = fpsCount * 1000f / (now - fpsT0); fpsCount = 0; fpsT0 = now; v } else ui.value.inferenceFps
            ui.update { it.copy(tracks = tracks, inferenceFps = fps, inferenceMs = detector.lastInferenceMs) }
            val w = writer
            if (w != null && !w.finished) {
                w.logFrame(processedFrames, lastVideoFrame, w.relMs(f.tMs), ui.value.phase.name, currentPan, currentTilt, f.lens.name.lowercase(), tracks, dets.size, detector.lastInferenceMs)
            }
        }
    }

    private fun currentCoroutineIsActive() = viewModelScope.isActive

    /**
     * One ByteTrack id seen during the scan, with the (pan, box centre x) of every frame it was visible in.
     * Measured on the DWARF 3: a higher pan position moves the scene to the RIGHT in the wide image, so a box at x points at
     * pan − (x − 0.5) × FOV. The FOV in pan units is estimated from the scan itself (see [estimateHfov]).
     */
    class ScanTrack(val id: Int) {
        val pans = ArrayList<Double>(); val xs = ArrayList<Double>()
        var maxConf = 0f
        val n get() = pans.size
        var meanDeg = 0.0  // set by scanTargets()
        fun angle(hfov: Double) = pans.average() - (xs.average() - 0.5) * hfov
        /** Boxes that do not move across the image while the mount pans are fixed to the camera (reflections, frame-wide false positives). */
        val movesWithScene get() = (pans.max() - pans.min()) < 3.0 || (xs.max() - xs.min()) > 0.02
        fun copy() = ScanTrack(id).also { it.pans.addAll(pans); it.xs.addAll(xs); it.maxConf = maxConf }
    }

    /** Wide FOV in pan units, estimated at the end of each scan (falls back to the wideHFovDeg setting). */
    @Volatile private var effectiveHfov = 40.8

    private val scanTracks = LinkedHashMap<Int, ScanTrack>()
    /** (elapsedRealtime, pan relative to the scan start) samples, to date each frame's pan angle. */
    private val panSamples = ArrayList<Pair<Long, Double>>()
    /** Absolute pan motor position at the start of the scan; null when the position cannot be read. */
    @Volatile private var scanPan0: Double? = null

    private fun addPanSample(rel: Double) {
        synchronized(panSamples) { panSamples.add(SystemClock.elapsedRealtime() to rel) }
    }

    /** Pan (relative) at time [tMs], interpolated between position samples (extrapolated ≤ 1 s past the last one). */
    private fun panAt(tMs: Long): Double = synchronized(panSamples) {
        if (panSamples.isEmpty()) return currentPan
        val i = panSamples.indexOfFirst { it.first >= tMs }
        when {
            i == 0 -> panSamples[0].second
            i < 0 -> {
                val (t1, p1) = panSamples.last()
                if (panSamples.size < 2) p1 else {
                    val (t0, p0) = panSamples[panSamples.size - 2]
                    p1 + (p1 - p0) / maxOf(1L, t1 - t0) * minOf(tMs - t1, 1000L)
                }
            }
            else -> {
                val (t0, p0) = panSamples[i - 1]; val (t1, p1) = panSamples[i]
                p0 + (p1 - p0) * (tMs - t0).toDouble() / maxOf(1L, t1 - t0)
            }
        }
    }

    /**
     * SCAN: every visible track contributes the pan angle of its box centre at the frame's capture time. While the mount pans,
     * a still animal crosses the whole image, so the average of (centre − 0.5) × FOV is ≈ 0 and FOV errors cancel out.
     */
    private fun accumulateScan(tracks: List<ByteTracker.Output>, frameTMs: Long) {
        val pan = panAt(frameTMs - STREAM_LATENCY_MS)
        synchronized(scanTracks) {
            for (t in tracks) {
                val st = scanTracks.getOrPut(t.id) { ScanTrack(t.id) }
                st.pans.add(pan); st.xs.add((t.x + t.w / 2).toDouble())
                st.maxConf = maxOf(st.maxConf, t.conf)
            }
        }
        rebuildScanBins()
    }

    /**
     * FOV in pan units from the tracks that crossed the image during the scan: least-squares slope of box x against pan,
     * using the central part of the image (x in 0.15–0.85); median over tracks. Null when no track is usable.
     */
    private fun estimateHfov(): Double? {
        val ests = synchronized(scanTracks) { scanTracks.values.map { it.copy() } }.mapNotNull { t ->
            val pts = t.pans.indices.filter { t.xs[it] in 0.15..0.85 }.map { t.pans[it] to t.xs[it] }
            if (pts.size < 8 || pts.maxOf { it.second } - pts.minOf { it.second } < 0.25) return@mapNotNull null
            val mp = pts.map { it.first }.average(); val mx = pts.map { it.second }.average()
            val slope = pts.sumOf { (it.first - mp) * (it.second - mx) } / pts.sumOf { (it.first - mp) * (it.first - mp) }
            if (slope > 0) 1.0 / slope else null
        }.filter { it in 20.0..90.0 }.sorted()
        return if (ests.isEmpty()) null else ests[ests.size / 2]
    }

    /** Scan targets: tracks seen in ≥ MIN_SCAN_FRAMES frames that move with the scene, merged when closer than MERGE_DEG. */
    private fun scanTargets(): List<ScanTrack> {
        val hfov = effectiveHfov
        val ts = synchronized(scanTracks) { scanTracks.values.filter { it.n >= MIN_SCAN_FRAMES }.map { it.copy() } }
            .filter { it.movesWithScene }
            .onEach { it.meanDeg = it.angle(hfov) }
        val merged = ArrayList<ScanTrack>()
        for (t in ts.sortedBy { it.meanDeg }) {
            val last = merged.lastOrNull()
            if (last != null && t.meanDeg - last.meanDeg < MERGE_DEG) {
                last.pans.addAll(t.pans); last.xs.addAll(t.xs); last.maxConf = maxOf(last.maxConf, t.maxConf)
                last.meanDeg = last.angle(hfov)
            } else merged.add(t)
        }
        return merged
    }

    /** The gauge histogram and the area selection count tracks (one per target at its mean angle), not detections. */
    private fun rebuildScanBins() {
        val bins = scanConf.size
        val binDeg = 360.0 / bins
        val c = DoubleArray(bins); val n = IntArray(bins)
        for (t in scanTargets()) {
            val i = ((((t.meanDeg % 360) + 360) % 360) / binDeg).toInt().coerceIn(0, bins - 1)
            c[i] += 1.0; n[i]++
        }
        scanConf = c; scanCounts = n
        ui.update { it.copy(scanBins = FloatArray(bins) { i -> c[i].toFloat() }) }
    }

    // ------------------------------------------------------------------ buttons

    fun startOrReset() {
        if (ui.value.phase == Phase.IDLE) start() else reset()
    }

    fun start() {
        if (sessionJob?.isActive == true) return
        skipRequested = false
        sessionJob = viewModelScope.launch(Dispatchers.Default) { runSession() }
    }

    fun skip() { skipRequested = true; Log.d(TAG, "skip requested") }

    fun reset() {
        val job = sessionJob
        sessionJob = null
        viewModelScope.launch(Dispatchers.Default) {
            job?.cancel()
            job?.join()
            cleanupAfterSession(aborted = true)
            setPhase(Phase.IDLE, IDLE_TEXT)
            ui.update { it.copy(summary = null, trackTargetId = -1, scanDone = false, selectedCenterDeg = null, recording = false) }
        }
    }

    fun restart() { // from DONE
        ui.update { it.copy(summary = null, scanBins = FloatArray(72), scanDone = false, selectedCenterDeg = null) }
        setPhase(Phase.IDLE, IDLE_TEXT)
    }

    // ------------------------------------------------------------------ helpers

    private fun warn(msg: String?) {
        if (msg == null) return
        Log.w(TAG, "WARN $msg")
        ui.update { it.copy(warning = msg, warningTMs = SystemClock.elapsedRealtime()) }
    }

    private val phasesVisited = ArrayList<String>()

    private fun setPhase(p: Phase, text: String) {
        val prev = ui.value.phase
        ui.update { it.copy(phase = p, phaseText = text) }
        if (prev != p) {
            phasesVisited.add(p.name)
            writer?.logEvent("phase_change", mapOf("from" to prev.name, "to" to p.name))
            Log.i(TAG, "phase $prev -> $p")
        }
    }

    private fun phaseText(text: String) { ui.update { it.copy(phaseText = text) } }

    private val useDwarf get() = settings.value.source == Source.DWARF && dwarf.status.value.connected

    /** Waits up to [ms] (100 ms steps) or until skip is pressed or [until] returns true. Returns true if skipped. */
    private suspend fun waitFor(ms: Long, until: (() -> Boolean)? = null, tick: ((elapsed: Long) -> Unit)? = null): Boolean {
        val t0 = SystemClock.elapsedRealtime()
        while (true) {
            val el = SystemClock.elapsedRealtime() - t0
            tick?.invoke(el)
            if (skipRequested) { skipRequested = false; writer?.logEvent("skip"); return true }
            if (el >= ms) return false
            if (until != null && until()) return false
            delay(100)
        }
    }

    private fun switchLens(lens: DwarfClient.Lens) {
        ui.update { it.copy(lens = lens) }
        if (settings.value.source == Source.DWARF) dwarf.startStream(lens)
        writer?.logEvent("lens", mapOf("lens" to lens.name.lowercase()))
    }

    private var joystickJob: Job? = null

    /** Starts a constant pan slew. Returns the method used ("motor_run", "joystick", "none"). */
    private suspend fun slewPan(speed: Double, positive: Boolean): String {
        val s = settings.value
        if (!useDwarf) { writer?.logEvent("motor_slew", mapOf("skipped" to "no_dwarf", "speed" to speed)); return "none" }
        val code = dwarf.motorRun(s.panMotorId, speed, positive)
        writer?.logEvent("motor_slew", mapOf("axis" to s.panMotorId, "speed" to speed, "positive" to positive, "code" to code))
        if (code == 0) return "motor_run"
        warn("The motor refused a continuous move (code $code): using the joystick instead.")
        joystickJob?.cancel()
        joystickJob = viewModelScope.launch(Dispatchers.IO) {
            while (isActive) { dwarf.joystick(if (positive) 0.0 else 180.0, 1.0); delay(200) }
        }
        return "joystick"
    }

    private suspend fun stopPan(method: String) {
        joystickJob?.cancel(); joystickJob = null
        if (!useDwarf) return
        val s = settings.value
        if (method == "joystick") dwarf.joystickStop()
        val code = dwarf.motorStop(s.panMotorId)
        writer?.logEvent("motor_stop", mapOf("axis" to s.panMotorId, "code" to code))
    }

    /** A DWARF 3 axis answers -14520 NEED_RESET until it has been homed (the official app does it at startup): home it once. */
    private suspend fun ensurePanReady() = ensureAxisReady(settings.value.panMotorId)

    private suspend fun ensureAxisReady(id: Int) {
        if (!useDwarf) return
        val code = dwarf.motorPosition(id)?.code
        if (code != -14520) return
        phaseText("Initialising the rotation motor…")
        lastPositionCode = null; lastPositionPoll = 0L
        val rc = dwarf.motorReset(id, false)
        writer?.logEvent("motor_reset", mapOf("axis" to id, "code" to rc))
        val t0 = SystemClock.elapsedRealtime()
        var last: Int? = null
        val skipped = waitFor(90_000, until = {
            if (SystemClock.elapsedRealtime() - t0 < 1000) false
            else { last = pollPositionCode(id); last == 0 }
        }, tick = { el -> phaseText("Initialising the rotation motor… ${el / 1000} s") })
        writer?.logEvent("motor_reset_done", mapOf("axis" to id, "code" to last, "after_ms" to SystemClock.elapsedRealtime() - t0, "skipped" to skipped))
        if (last != 0) warn("Motor $id initialisation was not confirmed (code $last).")
    }

    /**
     * Sends the pan axis back to its low end stop so that the scan covers the whole travel (≈ 300° on a DWARF 3).
     * Stops when the position no longer decreases (the axis backs off a few degrees after hitting the stop).
     */
    private suspend fun rewindPan() {
        if (!useDwarf) return
        var last = readPan() ?: return
        val start = last
        phaseText("Looking for the end stop to start the scan from…")
        val method = slewPan(FAST_PAN_SPEED, false)
        val t0 = SystemClock.elapsedRealtime()
        var still = 0
        while (SystemClock.elapsedRealtime() - t0 < 30_000 && !skipRequested) {
            delay(500)
            val p = readPan() ?: break
            if (p >= last - 0.2) { if (++still >= 2) break } else still = 0
            last = p
            phaseText("Looking for the end stop to start the scan from… ${p.roundToInt()}°")
        }
        stopPan(method)
        writer?.logEvent("pan_rewind", mapOf("from" to start, "to" to last, "after_ms" to SystemClock.elapsedRealtime() - t0))
        delay(500)
    }

    private var lastPositionPoll = 0L
    private var lastPositionCode: Int? = null

    /** Polls the position code at most once per second without blocking waitFor's 100 ms loop. */
    private fun pollPositionCode(id: Int): Int? {
        val now = SystemClock.elapsedRealtime()
        if (now - lastPositionPoll >= 1000) {
            lastPositionPoll = now
            viewModelScope.launch(Dispatchers.IO) { lastPositionCode = dwarf.motorPosition(id)?.code }
        }
        return lastPositionCode
    }

    /**
     * Closed-loop pan move to [targetRel] (degrees relative to the scan start): MOTOR_RUN toward the target while reading the
     * position every ~80 ms, stop early by the braking distance, then finish at lower speed (up to 4 passes).
     * Replaces MOTOR_RUN_TO, which never answered within 3 s and, combined with the timed fallback, made the mount overshoot.
     * Without position readback it falls back to a timed move from [currentPan]. Returns the final error in degrees (or null).
     */
    private suspend fun goToPan(targetRel: Double): Double? {
        val pan0 = scanPan0
        if (!useDwarf) { currentPan = targetRel; ui.update { it.copy(panDeg = currentPan) }; waitFor(1000); return null }
        if (pan0 == null) {
            val delta = targetRel - currentPan
            val method = slewPan(FAST_PAN_SPEED, delta >= 0)
            waitFor((abs(delta) / FAST_PAN_SPEED * 1000).toLong())
            stopPan(method)
            currentPan = targetRel; ui.update { it.copy(panDeg = currentPan) }
            writer?.logEvent("pan_goto", mapOf("target_rel" to targetRel, "mode" to "timed"))
            return null
        }
        val target = pan0 + targetRel
        var p = readPan() ?: return null
        val start = p
        for (pass in 0 until 4) {
            val err = target - p
            if (abs(err) <= PAN_TOLERANCE_DEG) break
            val speed = when { abs(err) > 15 -> FAST_PAN_SPEED; abs(err) > 3 -> 5.0; else -> 1.0 }
            val up = err > 0
            val method = slewPan(speed, up)
            val t0 = SystemClock.elapsedRealtime()
            val maxMs = (abs(err) / speed * 2000).toLong() + 2000
            while (SystemClock.elapsedRealtime() - t0 < maxMs && !skipRequested) {
                delay(80)
                p = readPan() ?: break
                currentPan = p - pan0
                ui.update { it.copy(panDeg = currentPan) }
                val remaining = (target - p) * (if (up) 1 else -1)
                if (remaining <= speed * BRAKE_S) break
            }
            stopPan(method)
            delay(400)
            p = readPan() ?: break
        }
        currentPan = p - pan0
        ui.update { it.copy(panDeg = currentPan) }
        val error = p - target
        Log.i(TAG, "goToPan: ${"%.1f".format(start)} → ${"%.1f".format(p)} (target ${"%.1f".format(target)}, error ${"%.2f".format(error)})")
        writer?.logEvent("pan_goto", mapOf("from" to start, "target" to target, "final" to p, "error" to error))
        return error
    }

    private suspend fun readPan(): Double? {
        if (!useDwarf) return null
        return dwarf.motorGetPosition(settings.value.panMotorId)
    }

    // ------------------------------------------------------------------ the session

    private suspend fun runSession() {
        val s = settings.value
        val app = getApplication<Application>()
        val w = SessionWriter(app)
        try {
            w.start(s.toJson(), s.recordVideo, s.videoFps.roundToInt())
        } catch (e: Exception) {
            warn("Could not create the session folder: $e"); return
        }
        writer = w
        phasesVisited.clear()
        lastVideoFrame = -1
        ui.update { it.copy(recording = true, sessionDir = w.dir.absolutePath, summary = null) }
        w.logEvent("session_start", mapOf("source" to s.source.name, "dwarf_connected" to dwarf.status.value.connected))
        val trackDurations = LinkedHashMap<Int, Double>()
        var individuals = 0
        try {
            switchLens(DwarfClient.Lens.WIDE)
            var group: List<GroupMember> = emptyList()
            var targets: List<ScanTrack> = emptyList()
            // ---- SCAN (+ SELECT / DETECT for DENSEST_AREA), repeated while nothing is found
            while (currentCoroutineIsActive()) {
                val found = scan360(s)
                if (s.protocol == Protocol.VISIT_TRACKS) {
                    targets = scanTargets()
                    writer?.writeScan(360.0 / scanConf.size, scanConf, scanCounts, null, s.workingAreaDeg.toDouble(), panSource)
                    if (targets.isEmpty() && !waitRescan(s)) continue
                    break
                }
                val center = selectArea(s, found)
                if (center == null) {
                    if (!waitRescan(s)) continue
                    writer?.logEvent("area_forced", mapOf("center_deg" to currentPan))
                }
                val (members, forcedGroup) = detectGroup(s)
                group = members
                if (group.isEmpty() && !forcedGroup) { warn("Nothing left to follow after observing the group: scanning again."); continue }
                break
            }
            if (s.protocol == Protocol.VISIT_TRACKS) {
                individuals = visitTracks(s, targets, trackDurations)
            } else {
                // ---- TRACK_INDIVIDUAL
                setPhase(Phase.TRACK_INDIVIDUAL, "Starting to follow the individuals…")
                val members = group.take(s.maxIndividuals.roundToInt())
                ui.update { it.copy(individualTotal = members.size) }
                for ((i, m) in members.withIndex()) {
                    ui.update { it.copy(individualIndex = i + 1, trackTargetId = m.id) }
                    val dur = trackIndividual(s, m, i + 1, members.size)
                    trackDurations[m.id] = dur
                    individuals++
                }
            }
            switchLens(DwarfClient.Lens.WIDE)
            // ---- DONE
            setPhase(Phase.DONE, "Session complete.")
            val sum = w.finish(individuals, trackDurations, phasesVisited, aborted = false)
            ui.update { it.copy(recording = false, summary = sum, trackTargetId = -1) }
            phaseText("Session complete: ${sum.optDouble("duration_s", 0.0).roundToInt()} s, $individuals individual${if (individuals == 1) "" else "s"} followed.")
        } catch (e: kotlinx.coroutines.CancellationException) {
            Log.i(TAG, "session cancelled")
            throw e
        } catch (e: Exception) {
            Log.e(TAG, "session crashed: $e", e)
            warn("The session stopped on an error: ${e.message}")
            cleanupAfterSession(aborted = true)
            setPhase(Phase.IDLE, IDLE_TEXT)
        }
    }

    private suspend fun cleanupAfterSession(aborted: Boolean) {
        scanActive = false
        joystickJob?.cancel(); joystickJob = null
        if (useDwarf) {
            withContext(Dispatchers.IO) {
                runCatching { dwarf.motorStop(settings.value.panMotorId) }
                runCatching { dwarf.stopTrack() }
            }
        }
        val w = writer
        if (w != null && !w.finished) {
            w.logEvent("session_abort")
            val sum = w.finish(0, emptyMap(), phasesVisited, aborted)
            ui.update { it.copy(summary = if (aborted) null else sum) }
        }
        ui.update { it.copy(recording = false) }
        if (settings.value.source == Source.DWARF && dwarf.status.value.connected) switchLens(DwarfClient.Lens.WIDE)
    }

    /** Shows the "nothing found" countdown. Returns true if the user skipped it (go on anyway), false to scan again. */
    private suspend fun waitRescan(s: Settings): Boolean {
        val total = (s.rescanDelaySec * 1000).toLong()
        setPhase(Phase.SELECT_AREA, "Nothing found during the scan. Scanning again in ${s.rescanDelaySec.roundToInt()} s.")
        return waitFor(total, tick = { el -> phaseText("Nothing found during the scan. Scanning again in ${((total - el) / 1000).toInt().coerceAtLeast(0)} s.") })
    }

    /**
     * SCAN: rewinds to the low end stop, then pans up to the high end stop (≈ 300 motor degrees on a DWARF 3) while the
     * position is read every 200 ms to date each frame. Returns the number of scan targets (tracks, not detections).
     */
    private suspend fun scan360(s: Settings): Int {
        val bins = (360f / s.scanBinDeg).roundToInt().coerceIn(8, 360)
        scanConf = DoubleArray(bins); scanCounts = IntArray(bins)
        synchronized(scanTracks) { scanTracks.clear() }
        synchronized(panSamples) { panSamples.clear() }
        ui.update { it.copy(scanBins = FloatArray(bins), scanDone = false, selectedCenterDeg = null, selectedWidthDeg = s.workingAreaDeg.toDouble()) }
        setPhase(Phase.SCAN_360, "Getting ready to scan the horizon…")
        switchLens(DwarfClient.Lens.WIDE)
        delay(300)
        val speed = s.scanSpeedDegPerSec.toDouble()
        ensurePanReady()
        rewindPan()
        val pan0 = readPan()
        scanPan0 = pan0
        panSource = if (pan0 != null) "measured" else "estimated"
        currentPan = 0.0
        effectiveHfov = s.wideHFovDeg.toDouble()
        tracker.reset()
        addPanSample(0.0)
        val method = slewPan(speed, true)
        val t0 = SystemClock.elapsedRealtime()
        var measuredWorks = pan0 != null
        var maxRel = 0.0
        var limitHit = false
        scanActive = true
        val poller = if (pan0 == null) null else viewModelScope.launch(Dispatchers.IO) {
            var last: Double = pan0
            var still = 0
            while (isActive && !limitHit) {
                delay(200)
                val p = readPan()
                if (p == null) { measuredWorks = false; panSource = "estimated"; break }
                val rel = p - pan0
                still = if (abs(p - last) < 0.05) still + 1 else 0
                last = p
                addPanSample(rel)
                currentPan = rel
                if (maxRel > 30.0 && (still >= 3 || rel < maxRel - 1.0)) {
                    // end stop: the DWARF 3 stops, then backs off a few degrees
                    limitHit = true
                    Log.w(TAG, "pan end stop at ${"%.1f".format(maxRel)}° (position ${"%.1f".format(p)})")
                } else if (still >= 15 && SystemClock.elapsedRealtime() - t0 > 4000) {
                    measuredWorks = false; panSource = "estimated"
                    Log.w(TAG, "position readback does not move, using the time estimate")
                    break
                }
                maxRel = maxOf(maxRel, rel)
            }
        }
        try {
            waitFor(((360.0 / speed) * 1000).toLong() + 3000, until = { limitHit || (!measuredWorks && currentPan >= 360.0) }, tick = { el ->
                if (!measuredWorks) { currentPan = (speed * el / 1000.0).coerceAtMost(360.0); addPanSample(currentPan) }
                ui.update { it.copy(panDeg = currentPan) }
                phaseText("Scanning the horizon: ${currentPan.roundToInt()}°, ${scanTargets().size} ${s.targetNoun} found so far.")
            })
        } finally {
            poller?.cancel()
            scanActive = false
            stopPan(method)
        }
        if (measuredWorks && pan0 != null) readPan()?.let { currentPan = it - pan0 }
        scanRangeDeg = if (limitHit) maxRel else currentPan.coerceIn(1.0, 360.0)
        val hfovEst = estimateHfov()
        if (hfovEst != null && panSource == "measured") effectiveHfov = hfovEst
        Log.i(TAG, "scan FOV: estimated ${hfovEst?.let { "%.1f".format(it) } ?: "n/a"}, using ${"%.1f".format(effectiveHfov)} pan units")
        rebuildScanBins()
        ui.update { it.copy(scanDone = true, panDeg = currentPan) }
        val targets = scanTargets()
        writer?.logEvent("scan_done", mapOf("targets" to targets.size, "raw_track_ids" to synchronized(scanTracks) { scanTracks.size },
            "pan_source" to panSource, "pan_deg" to currentPan, "range_deg" to scanRangeDeg, "limit_hit" to limitHit,
            "hfov_estimated" to hfovEst, "hfov_used" to effectiveHfov,
            "tracks" to targets.map { mapOf("id" to it.id, "deg" to it.meanDeg, "frames" to it.n, "max_conf" to it.maxConf) }))
        return targets.size
    }

    /** SELECT_AREA: picks the densest window, points the DWARF to it. Returns the center angle or null when nothing was seen. */
    private suspend fun selectArea(s: Settings, found: Int): Double? {
        setPhase(Phase.SELECT_AREA, "Looking for the area with the most ${s.targetNoun}…")
        val bins = scanConf.size
        val binDeg = 360.0 / bins
        val width = s.workingAreaDeg.toDouble()
        var bestCenter = 0.0; var bestSum = -1.0
        if (found > 0) {
            val fullTurn = scanRangeDeg >= 359.0
            for (c in 0..scanRangeDeg.toInt().coerceAtMost(359)) {
                var sum = 0.0
                for (i in 0 until bins) {
                    val bc = (i + 0.5) * binDeg
                    var d = abs(bc - c); if (fullTurn && d > 180) d = 360 - d
                    if (d <= width / 2) sum += scanConf[i]
                }
                if (sum > bestSum) { bestSum = sum; bestCenter = c.toDouble() }
            }
        }
        writer?.writeScan(binDeg, scanConf, scanCounts, if (found > 0) bestCenter else null, width, panSource)
        if (found <= 0) { ui.update { it.copy(selectedCenterDeg = null) }; return null }
        ui.update { it.copy(selectedCenterDeg = bestCenter, selectedWidthDeg = width) }
        writer?.logEvent("area_selected", mapOf("center_deg" to bestCenter, "width_deg" to width, "density" to bestSum))
        setPhase(Phase.SELECT_AREA, "Turning to the busiest area, at ${bestCenter.roundToInt()}°…")
        goToPan(bestCenter)
        waitFor(1000) // settle
        return bestCenter
    }

    /** DETECT_GROUP: observes the working area for groupWindowSec and freezes the live tracks. */
    private suspend fun detectGroup(s: Settings): Pair<List<GroupMember>, Boolean> {
        setPhase(Phase.DETECT_GROUP, "Watching the group to count the individuals…")
        tracker.reset()
        val ms = (s.groupWindowSec * 1000).toLong()
        val forced = waitFor(ms, tick = { el ->
            val n = ui.value.tracks.size
            phaseText("Watching the group: $n ${s.targetNoun} in view, ${((ms - el) / 1000).toInt().coerceAtLeast(0)} s left.")
        })
        val tracks = ui.value.tracks.sortedBy { it.id }
        val members = tracks.map { GroupMember(it.id, it.x, it.y, it.w, it.h) }
        ui.update { it.copy(groupCount = members.size) }
        writer?.logEvent("group_sighting", mapOf("count" to members.size, "ids" to members.map { it.id },
            "boxes" to members.map { mapOf("id" to it.id, "x" to it.x, "y" to it.y, "w" to it.w, "h" to it.h) }, "forced" to forced))
        return members to forced
    }

    /**
     * VISIT_TRACKS protocol: goes to the mean angle of every scan target (from the high end stop downwards, i.e. nearest
     * first), centres the closest detection, then follows it like TRACK_INDIVIDUAL. Returns the number of targets followed.
     */
    private suspend fun visitTracks(s: Settings, targets: List<ScanTrack>, trackDurations: MutableMap<Int, Double>): Int {
        val list = targets.sortedByDescending { it.meanDeg }.take(s.maxIndividuals.roundToInt())
        setPhase(Phase.TRACK_INDIVIDUAL, "Visiting ${list.size} track${if (list.size == 1) "" else "s"} from the scan…")
        ui.update { it.copy(individualTotal = list.size) }
        var followed = 0
        for ((i, t) in list.withIndex()) {
            ui.update { it.copy(individualIndex = i + 1, trackTargetId = t.id) }
            switchLens(DwarfClient.Lens.WIDE)
            phaseText("Going to track #${t.id} at ${t.meanDeg.roundToInt()}° (${i + 1} of ${list.size})…")
            val error = goToPan(t.meanDeg)
            writer?.logEvent("visit", mapOf("track_id" to t.id, "deg" to t.meanDeg, "frames" to t.n, "pan_error" to error))
            val m = centreOnTarget(s, t, i + 1, list.size)
            if (m == null) {
                warn("Nothing in view at #${t.id}'s position: moving on.")
                writer?.logEvent("visit_empty", mapOf("track_id" to t.id))
                continue
            }
            trackDurations[t.id] = trackIndividual(s, m, i + 1, list.size)
            followed++
        }
        return followed
    }

    /** Waits for a fresh wide frame with a track, re-centres once if the closest one is off-centre, and returns it. */
    private suspend fun centreOnTarget(s: Settings, t: ScanTrack, index: Int, total: Int): GroupMember? {
        repeat(2) { pass ->
            tracker.reset()
            val since = SystemClock.elapsedRealtime()
            phaseText("Looking for track #${t.id} (${index} of $total)…")
            var best: ByteTracker.Output? = null
            waitFor(maxOf((s.lostTimeoutSec * 1000).toLong(), 4000L), until = {
                val f = frame.value
                best = if (f != null && f.lens == DwarfClient.Lens.WIDE && f.tMs > since) ui.value.tracks.minByOrNull { abs(it.x + it.w / 2 - 0.5f) } else null
                best != null
            })
            val b = best ?: return null
            // a box right of centre is at a LOWER pan position (see ScanTrack)
            val offset = (b.x + b.w / 2 - 0.5) * effectiveHfov
            if (pass == 1 || abs(offset) < 1.5) return GroupMember(b.id, b.x, b.y, b.w, b.h)
            phaseText("Centring on track #${t.id}…")
            goToPan(currentPan - offset)
        }
        return null
    }

    /** TRACK_INDIVIDUAL for one member. Returns the real tracked duration in seconds. */
    private suspend fun trackIndividual(s: Settings, m: GroupMember, index: Int, total: Int): Double {
        val st = dwarf.status.value
        val f = frame.value
        val frameW = st.wideRes?.first ?: f?.bitmap?.width ?: 1920
        val frameH = st.wideRes?.second ?: f?.bitmap?.height ?: 1080
        val px = (m.x * frameW).roundToInt(); val py = (m.y * frameH).roundToInt()
        val pw = (m.w * frameW).roundToInt().coerceAtLeast(2); val ph = (m.h * frameH).roundToInt().coerceAtLeast(2)
        var code: Int? = null
        if (useDwarf) {
            code = dwarf.startTrack(px, py, pw, ph, DwarfClient.CAM_WIDE)
        }
        writer?.logEvent("track_start", mapOf("target_id" to m.id, "bbox" to mapOf("x" to m.x, "y" to m.y, "w" to m.w, "h" to m.h),
            "px" to mapOf("x" to px, "y" to py, "w" to pw, "h" to ph), "frame_w" to frameW, "frame_h" to frameH, "cam_id" to DwarfClient.CAM_WIDE, "code" to code,
            "index" to index, "total" to total))
        val t0 = SystemClock.elapsedRealtime()
        if (useDwarf && (code == null || code < 0)) {
            warn("The DWARF refused to follow #${m.id} (code $code).")
            writer?.logEvent("track_lost", mapOf("target_id" to m.id, "reason" to "start_refused", "code" to code))
            waitFor(1000)
            return 0.0
        }
        switchLens(DwarfClient.Lens.TELE)
        lastDetectionTMs = SystemClock.elapsedRealtime() + 2000 // grace period while the stream switches
        dwarf.trackResult.value = null
        var lostReason: String? = null
        val durMs = (s.trackDurationSec * 1000).toLong()
        val lostMs = (s.lostTimeoutSec * 1000).toLong()
        waitFor(durMs, until = {
            val now = SystemClock.elapsedRealtime()
            val tr = dwarf.trackResult.value
            val lastSignal = maxOf(lastDetectionTMs, tr?.tMs ?: 0L)
            if (tr != null && tr.w == 0 && tr.h == 0) { lostReason = "dwarf_zero_box"; true }
            else if (now - lastSignal > lostMs) { lostReason = "no_detection_${s.lostTimeoutSec.roundToInt()}s"; true }
            else false
        }, tick = { el ->
            val rem = ((durMs - el) / 1000).toInt().coerceAtLeast(0)
            ui.update { it.copy(trackRemainingSec = rem) }
            phaseText("Following #${m.id} ($index of $total), $rem s left.")
        })
        val dur = (SystemClock.elapsedRealtime() - t0) / 1000.0
        if (lostReason != null) {
            warn("Lost sight of #${m.id} ($lostReason).")
            writer?.logEvent("track_lost", mapOf("target_id" to m.id, "reason" to lostReason, "after_s" to dur))
        }
        if (useDwarf) {
            val sc = dwarf.stopTrack()
            writer?.logEvent("track_stop", mapOf("target_id" to m.id, "code" to sc, "duration_s" to dur))
        } else writer?.logEvent("track_stop", mapOf("target_id" to m.id, "duration_s" to dur, "skipped" to "no_dwarf"))
        return dur
    }

    override fun onCleared() {
        super.onCleared()
        dwarf.disconnect()
        runCatching { detector.close() }
    }
}
