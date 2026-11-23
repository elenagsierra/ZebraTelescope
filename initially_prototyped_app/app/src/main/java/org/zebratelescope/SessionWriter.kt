package org.zebratelescope

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Paint
import android.graphics.Rect
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaMuxer
import android.os.Environment
import android.os.SystemClock
import android.util.Log
import android.view.Surface
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedWriter
import java.io.File
import java.io.FileWriter
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * One recording session = one folder Movies/ZebraTelescope/session_YYYYMMDD_HHMMSS under the app's external files dir
 * (visible over USB and in the Files app, no storage permission needed).
 * Files: video.mp4 (H.264, no overlay), frames.jsonl, events.jsonl, scan.json, settings.json, summary.json.
 * All t_ms are relative to the first frame handed to the video encoder (or to start() when video is off).
 * frames.jsonl / events.jsonl are flushed at least every 2 s.
 */
class SessionWriter(context: Context) {

    companion object {
        const val TAG = "SessionWriter"
        const val FLUSH_INTERVAL_MS = 2000L
        fun sessionsRoot(context: Context): File =
            File(context.getExternalFilesDir(Environment.DIRECTORY_MOVIES), "ZebraTelescope")
    }

    val dir: File = File(sessionsRoot(context), "session_" + SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date()))
    private val framesFile = File(dir, "frames.jsonl")
    private val eventsFile = File(dir, "events.jsonl")
    private var framesOut: BufferedWriter? = null
    private var eventsOut: BufferedWriter? = null
    private var lastFlush = 0L
    private val lock = Any()

    @Volatile var t0Ms: Long = -1L; private set   // elapsedRealtime of the first video frame
    private val startedAt = SystemClock.elapsedRealtime()
    var recordVideo = true; private set
    var finished = false; private set

    // video
    private var codec: MediaCodec? = null
    private var surface: Surface? = null
    private var muxer: MediaMuxer? = null
    private var trackIndex = -1
    private var muxerStarted = false
    private var drainThread: Thread? = null
    @Volatile private var encoding = false
    private var videoW = 0
    private var videoH = 0
    private var targetFps = 30
    private var lastSubmitMs = 0L
    private var firstPtsUs = -1L
    var videoFrames = 0L; private set
    private var videoError: String? = null

    fun relMs(nowMs: Long = SystemClock.elapsedRealtime()): Long = nowMs - (if (t0Ms >= 0) t0Ms else startedAt)

    fun start(settingsJson: JSONObject, recordVideo: Boolean, videoFps: Int) {
        dir.mkdirs()
        this.recordVideo = recordVideo
        this.targetFps = videoFps.coerceIn(1, 60)
        File(dir, "settings.json").writeText(settingsJson.toString(2))
        framesOut = BufferedWriter(FileWriter(framesFile, true), 1 shl 16)
        eventsOut = BufferedWriter(FileWriter(eventsFile, true), 1 shl 16)
        lastFlush = SystemClock.elapsedRealtime()
        Log.i(TAG, "session started in $dir (video=$recordVideo fps=$targetFps)")
    }

    // ------------------------------------------------------------------ video

    private fun startEncoder(w: Int, h: Int) {
        videoW = (w / 2) * 2
        videoH = (h / 2) * 2
        try {
            val format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, videoW, videoH)
            format.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
            val bitrate = (videoW * videoH * targetFps * 0.3).toInt().coerceIn(1_000_000, 20_000_000)
            format.setInteger(MediaFormat.KEY_BIT_RATE, bitrate)
            format.setInteger(MediaFormat.KEY_FRAME_RATE, targetFps)
            format.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
            val c = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
            c.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            surface = c.createInputSurface()
            c.start()
            codec = c
            muxer = MediaMuxer(File(dir, "video.mp4").absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
            encoding = true
            drainThread = Thread({ drainLoop() }, "zt-encoder-drain").also { it.start() }
            Log.i(TAG, "encoder started ${videoW}x$videoH @$targetFps ${bitrate / 1000} kbps")
        } catch (e: Exception) {
            Log.e(TAG, "encoder start failed: $e")
            videoError = e.toString()
            runCatching { codec?.release() }; codec = null; surface = null
            runCatching { muxer?.release() }; muxer = null
        }
    }

    /**
     * Hands a stream frame to the video encoder (throttled to the target fps). Returns the video frame index of the
     * frame actually encoded, or -1 if it was dropped / video is off. The first call defines t0.
     */
    fun submitFrame(bitmap: Bitmap, nowMs: Long = SystemClock.elapsedRealtime()): Long {
        if (finished) return -1
        if (!recordVideo) { if (t0Ms < 0) t0Ms = nowMs; return -1 }
        synchronized(lock) {
            if (codec == null && videoError == null) startEncoder(bitmap.width, bitmap.height)
            val s = surface ?: run { if (t0Ms < 0) t0Ms = nowMs; return -1 }
            val minInterval = 1000L / targetFps
            if (lastSubmitMs != 0L && nowMs - lastSubmitMs < minInterval - 2) return -1
            lastSubmitMs = nowMs
            try {
                val canvas = s.lockCanvas(null)
                try {
                    canvas.drawBitmap(bitmap, null, Rect(0, 0, videoW, videoH), Paint(Paint.FILTER_BITMAP_FLAG))
                } finally {
                    s.unlockCanvasAndPost(canvas)
                }
            } catch (e: Exception) {
                Log.w(TAG, "submitFrame failed: $e")
                return -1
            }
            if (t0Ms < 0) t0Ms = nowMs
            return videoFrames++
        }
    }

    private fun drainLoop() {
        val info = MediaCodec.BufferInfo()
        val c = codec ?: return
        try {
            while (true) {
                val idx = c.dequeueOutputBuffer(info, 10_000)
                when {
                    idx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                        val m = muxer ?: break
                        trackIndex = m.addTrack(c.outputFormat)
                        m.start()
                        muxerStarted = true
                    }
                    idx >= 0 -> {
                        val buf = c.getOutputBuffer(idx)
                        if (buf != null && info.size > 0 && muxerStarted && (info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0) {
                            if (firstPtsUs < 0) firstPtsUs = info.presentationTimeUs
                            info.presentationTimeUs = maxOf(0L, info.presentationTimeUs - firstPtsUs)
                            buf.position(info.offset); buf.limit(info.offset + info.size)
                            muxer?.writeSampleData(trackIndex, buf, info)
                        }
                        c.releaseOutputBuffer(idx, false)
                        if ((info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) break
                    }
                    else -> if (!encoding) {
                        // no output pending and we are stopping: give the encoder a moment, then exit
                        if (idx == MediaCodec.INFO_TRY_AGAIN_LATER && !encoding && c.dequeueOutputBuffer(info, 200_000) < 0) break
                    }
                }
            }
        } catch (e: Exception) {
            Log.w(TAG, "drain loop ended: $e")
        }
    }

    private fun stopEncoder() {
        val c = codec ?: return
        try { c.signalEndOfInputStream() } catch (e: Exception) { Log.w(TAG, "EOS failed: $e") }
        encoding = false
        try { drainThread?.join(3000) } catch (_: Exception) {}
        runCatching { c.stop() }; runCatching { c.release() }
        runCatching { surface?.release() }
        runCatching { if (muxerStarted) muxer?.stop() }
        runCatching { muxer?.release() }
        codec = null; surface = null; muxer = null
        Log.i(TAG, "encoder stopped, $videoFrames frames")
    }

    // ------------------------------------------------------------------ logs

    fun logFrame(frameIdx: Long, videoFrame: Long, tMs: Long, phase: String, panDeg: Double, tiltDeg: Double, lens: String,
                 tracks: List<ByteTracker.Output>, rawCount: Int, inferenceMs: Long) {
        val o = JSONObject()
        o.put("frame", frameIdx)
        o.put("video_frame", videoFrame)
        o.put("t_ms", tMs)
        o.put("phase", phase)
        o.put("pan_deg", round3(panDeg))
        o.put("tilt_deg", round3(tiltDeg))
        o.put("lens", lens)
        o.put("raw_detections", rawCount)
        o.put("inference_ms", inferenceMs)
        val arr = JSONArray()
        for (t in tracks) {
            val d = JSONObject()
            d.put("id", t.id); d.put("x", round4(t.x)); d.put("y", round4(t.y)); d.put("w", round4(t.w)); d.put("h", round4(t.h)); d.put("conf", round3(t.conf.toDouble()))
            arr.put(d)
        }
        o.put("detections", arr)
        write(framesOut, o)
    }

    fun logEvent(event: String, payload: Map<String, Any?> = emptyMap(), tMs: Long = relMs()) {
        val o = JSONObject()
        o.put("t_ms", tMs)
        o.put("event", event)
        val p = JSONObject()
        for ((k, v) in payload) p.put(k, when (v) {
            null -> JSONObject.NULL
            is Float -> round4(v)
            is Double -> round3(v)
            is Map<*, *> -> JSONObject(v as Map<*, *>)
            is List<*> -> JSONArray(v)
            else -> v
        })
        o.put("payload", p)
        write(eventsOut, o)
        Log.d(TAG, "event $event $p")
    }

    private fun write(w: BufferedWriter?, o: JSONObject) {
        synchronized(lock) {
            try {
                w?.write(o.toString()); w?.newLine()
                val now = SystemClock.elapsedRealtime()
                if (now - lastFlush >= FLUSH_INTERVAL_MS) flush()
            } catch (e: Exception) { Log.w(TAG, "write failed: $e") }
        }
    }

    fun flush() {
        synchronized(lock) {
            runCatching { framesOut?.flush() }
            runCatching { eventsOut?.flush() }
            lastFlush = SystemClock.elapsedRealtime()
        }
    }

    fun writeScan(binDeg: Double, confSum: DoubleArray, counts: IntArray, selectedCenter: Double?, widthDeg: Double, panSource: String) {
        val o = JSONObject()
        o.put("bin_deg", binDeg)
        o.put("bins", confSum.size)
        o.put("pan_source", panSource)
        val arr = JSONArray()
        for (i in confSum.indices) {
            val b = JSONObject()
            b.put("start_deg", i * binDeg); b.put("conf_sum", round3(confSum[i])); b.put("count", counts[i])
            arr.put(b)
        }
        o.put("histogram", arr)
        if (selectedCenter != null) { o.put("selected_center_deg", round3(selectedCenter)); o.put("selected_width_deg", widthDeg) }
        File(dir, "scan.json").writeText(o.toString(2))
    }

    /** Closes everything and writes summary.json. Safe to call twice. Returns the summary. */
    fun finish(individualsTracked: Int, trackDurations: Map<Int, Double>, phasesVisited: List<String>, aborted: Boolean): JSONObject {
        if (finished) return JSONObject()
        finished = true
        stopEncoder()
        flush()
        runCatching { framesOut?.close() }; runCatching { eventsOut?.close() }
        val sum = JSONObject()
        sum.put("session_dir", dir.absolutePath)
        sum.put("duration_s", round3(relMs() / 1000.0))
        sum.put("aborted", aborted)
        sum.put("individuals_tracked", individualsTracked)
        val td = JSONObject(); for ((k, v) in trackDurations) td.put(k.toString(), round3(v)); sum.put("track_duration_s", td)
        sum.put("video_frames", videoFrames)
        sum.put("video_error", videoError ?: JSONObject.NULL)
        sum.put("phases", JSONArray(phasesVisited))
        val files = JSONObject()
        dir.listFiles()?.sortedBy { it.name }?.forEach { files.put(it.name, it.length()) }
        sum.put("file_sizes", files)
        File(dir, "summary.json").writeText(sum.toString(2))
        Log.i(TAG, "session finished: $sum")
        return sum
    }

    private fun round3(v: Double) = Math.round(v * 1000.0) / 1000.0
    private fun round4(v: Float) = Math.round(v * 10000.0) / 10000.0
}
