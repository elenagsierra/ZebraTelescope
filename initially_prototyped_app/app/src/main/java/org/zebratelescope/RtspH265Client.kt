package org.zebratelescope

import android.graphics.Bitmap
import android.media.Image
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.os.SystemClock
import android.util.Base64
import android.util.Log
import java.io.BufferedInputStream
import java.io.ByteArrayOutputStream
import java.io.InputStream
import java.io.OutputStream
import java.net.InetSocketAddress
import java.net.Socket
import java.net.URI
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Minimal RTSP client for the DWARF 3 preview: rtsp://<ip>:554/ch0/stream0 (tele) and /ch1/stream0 (wide),
 * H.265 1920x1080, RTP interleaved over the RTSP TCP connection. Confirmed on DWARF 3 fw 1.4.11, where the
 * Dwarf II MJPEG endpoints on :8092 answer with headers but never send a frame.
 *
 * The server ("rtsp_demo") hands out a new session id on every SETUP ("1234567D"), so it is parsed, never assumed.
 * Frames are decoded by MediaCodec (hardware HEVC) and converted to ARGB bitmaps subsampled by [step]
 * (2 → 960x540), which is plenty for the 640 px detector and keeps the YUV→RGB conversion at a few ms.
 */
class RtspH265Client(private val url: String, private val step: Int = 2) {

    companion object {
        const val TAG = "RtspH265"
        private val START_CODE = byteArrayOf(0, 0, 0, 1)
        private const val STRIPES = 4  // conversion threads (the Pixel 6 has 8 cores; inference uses the GPU)
    }

    private var cseq = 0
    private var session: String? = null
    private lateinit var ins: InputStream
    private lateinit var out: OutputStream

    private class Response(val code: Int, val headers: Map<String, String>, val body: String)

    /** Blocks until [alive] returns false or the stream fails. Returns true if at least one frame was delivered. */
    fun run(alive: () -> Boolean, onFrame: (Bitmap, Long) -> Unit): Boolean {
        val uri = URI(url)
        val socket = Socket()
        var codec: MediaCodec? = null
        try {
            socket.connect(InetSocketAddress(uri.host, if (uri.port > 0) uri.port else 554), 3000)
            socket.soTimeout = 5000
            socket.tcpNoDelay = true
            ins = BufferedInputStream(socket.getInputStream(), 256 * 1024)
            out = socket.getOutputStream()

            val desc = request("DESCRIBE", url, "Accept: application/sdp\r\n")
            if (desc.code != 200) { Log.w(TAG, "DESCRIBE $url → ${desc.code}"); return false }
            val sdp = desc.body
            val control = sdp.lineSequence().dropWhile { !it.startsWith("m=video") }
                .firstOrNull { it.startsWith("a=control:") }?.substringAfter("a=control:")?.trim()
            val trackUrl = when {
                control == null -> url
                control.startsWith("rtsp://") -> control
                else -> url.trimEnd('/') + "/" + control
            }
            val setup = request("SETUP", trackUrl, "Transport: RTP/AVP/TCP;unicast;interleaved=0-1\r\n")
            if (setup.code != 200) { Log.w(TAG, "SETUP $trackUrl → ${setup.code}"); return false }
            val sessionHeader = setup.headers["session"] ?: ""
            session = sessionHeader.substringBefore(';').trim()
            val timeoutS = Regex("timeout=(\\d+)").find(sessionHeader)?.groupValues?.get(1)?.toIntOrNull() ?: 60
            val play = request("PLAY", url, "Range: npt=0.000-\r\n")
            if (play.code != 200) { Log.w(TAG, "PLAY $url → ${play.code}"); return false }
            Log.d(TAG, "playing $url session=$session timeout=$timeoutS")

            codec = createDecoder(sdp)
            val depack = Depacketizer()
            val info = MediaCodec.BufferInfo()
            var lastKeepAlive = SystemClock.elapsedRealtime()
            var frames = 0L
            val buf = ByteArray(65536)
            while (alive()) {
                val b = ins.read()
                if (b < 0) break
                if (b != '$'.code) {
                    // RTSP reply to a keep-alive, interleaved with the RTP data
                    if (b == 'R'.code) readResponseAfterFirstByte()
                    continue
                }
                val channel = ins.read()
                val len = (ins.read() shl 8) or ins.read()
                if (channel < 0 || len < 0) break
                readFully(buf, len)
                if (channel != 0) continue
                for (au in depack.push(buf, len)) {
                    // never drop an access unit (it would corrupt every frame that references it): wait for a buffer
                    var idx = -1
                    while (idx < 0 && alive()) { drain(codec, info, onFrame); idx = codec.dequeueInputBuffer(5_000) }
                    if (idx < 0) break
                    val ib = codec.getInputBuffer(idx)!!
                    ib.clear()
                    if (au.size <= ib.capacity()) {
                        ib.put(au)
                        codec.queueInputBuffer(idx, 0, au.size, frames++ * 33_333L, 0)
                    } else codec.queueInputBuffer(idx, 0, 0, 0, 0)
                }
                drain(codec, info, onFrame)
                val now = SystemClock.elapsedRealtime()
                if (now - lastKeepAlive > timeoutS * 500L) {
                    lastKeepAlive = now
                    send("OPTIONS", url, "")
                }
            }
        } catch (e: Exception) {
            Log.w(TAG, "stream ended: $e")
        } finally {
            runCatching { if (session != null) send("TEARDOWN", url, "") }
            runCatching { codec?.stop() }
            runCatching { codec?.release() }
            runCatching { socket.close() }
            converter.shutdown()
            stripes.shutdown()
        }
        return delivered
    }

    /**
     * Returns every decoded frame to the codec. A frame is converted to a bitmap only when the converter thread is
     * idle, so a slow conversion lowers the delivered fps instead of stalling the network read (which would add latency).
     */
    private fun drain(codec: MediaCodec, info: MediaCodec.BufferInfo, onFrame: (Bitmap, Long) -> Unit) {
        while (true) {
            val o = codec.dequeueOutputBuffer(info, 0)
            if (o < 0) break
            if (!converting.get()) {
                val img = codec.getOutputImage(o)
                if (img != null) {
                    val decodedAt = SystemClock.elapsedRealtime()  // frame time, before the (slower) colour conversion
                    try { snapshot(img) } finally { img.close() }
                    converting.set(true)
                    converter.execute {
                        try {
                            val t0 = SystemClock.elapsedRealtime()
                            val bmp = convert()
                            if (++converted % 150 == 0L) Log.d(TAG, "frame ${bmp.width}x${bmp.height}, conversion ${SystemClock.elapsedRealtime() - t0} ms")
                            onFrame(bmp, decodedAt)
                            delivered = true
                        } catch (e: Exception) {
                            Log.w(TAG, "conversion failed: $e")
                        } finally {
                            converting.set(false)
                        }
                    }
                }
            }
            codec.releaseOutputBuffer(o, false)
        }
    }

    // ---------------------------------------------------------------- RTSP

    private fun send(method: String, uri: String, extra: String) {
        val sb = StringBuilder("$method $uri RTSP/1.0\r\nCSeq: ${++cseq}\r\nUser-Agent: ZebraTelescope\r\n")
        session?.let { sb.append("Session: $it\r\n") }
        sb.append(extra).append("\r\n")
        out.write(sb.toString().toByteArray())
        out.flush()
    }

    private fun request(method: String, uri: String, extra: String): Response {
        send(method, uri, extra)
        val status = readLine() ?: throw IllegalStateException("no reply to $method")
        return readHeadersAndBody(status)
    }

    private fun readResponseAfterFirstByte() {
        val status = "R" + (readLine() ?: return)
        readHeadersAndBody(status)
    }

    private fun readHeadersAndBody(status: String): Response {
        val code = status.split(' ').getOrNull(1)?.toIntOrNull() ?: -1
        val headers = HashMap<String, String>()
        while (true) {
            val line = readLine() ?: break
            if (line.isEmpty()) break
            val i = line.indexOf(':')
            if (i > 0) headers[line.substring(0, i).trim().lowercase()] = line.substring(i + 1).trim()
        }
        val len = headers["content-length"]?.toIntOrNull() ?: 0
        val body = if (len > 0) ByteArray(len).also { readFully(it, len) }.toString(Charsets.UTF_8) else ""
        return Response(code, headers, body)
    }

    private fun readLine(): String? {
        val sb = StringBuilder()
        while (true) {
            val c = ins.read()
            if (c < 0) return if (sb.isEmpty()) null else sb.toString()
            if (c == '\n'.code) return sb.toString().trimEnd('\r')
            sb.append(c.toChar())
            if (sb.length > 4096) return sb.toString()
        }
    }

    private fun readFully(buf: ByteArray, len: Int) {
        var off = 0
        while (off < len) {
            val n = ins.read(buf, off, len - off)
            if (n < 0) throw IllegalStateException("eof")
            off += n
        }
    }

    // ---------------------------------------------------------------- H.265

    private fun createDecoder(sdp: String): MediaCodec {
        val format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_HEVC, 1920, 1080)
        format.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible)
        val fmtp = sdp.lineSequence().firstOrNull { it.startsWith("a=fmtp:") } ?: ""
        val csd = ByteArrayOutputStream()
        for (key in listOf("sprop-vps", "sprop-sps", "sprop-pps")) {
            val v = Regex("$key=([^;\\s]+)").find(fmtp)?.groupValues?.get(1) ?: continue
            csd.write(START_CODE); csd.write(Base64.decode(v, Base64.DEFAULT))
        }
        if (csd.size() > 0) format.setByteBuffer("csd-0", java.nio.ByteBuffer.wrap(csd.toByteArray()))
        val codec = MediaCodec.createDecoderByType(MediaFormat.MIMETYPE_VIDEO_HEVC)
        codec.configure(format, null, null, 0)
        codec.start()
        Log.d(TAG, "decoder ${codec.name}, csd ${csd.size()} bytes")
        return codec
    }

    /** Rebuilds Annex-B access units from RTP/H.265 packets (RFC 7798: single NAL, AP = 48, FU = 49). */
    private class Depacketizer {
        private val au = ByteArrayOutputStream(512 * 1024)
        private var ts = -1L
        private var inFu = false

        /** Returns the access units completed by this packet (usually zero or one). */
        fun push(p: ByteArray, len: Int): List<ByteArray> {
            if (len < 14) return emptyList()
            val cc = p[0].toInt() and 0x0f
            val hasExt = p[0].toInt() and 0x10 != 0
            val hasPad = p[0].toInt() and 0x20 != 0
            val marker = p[1].toInt() and 0x80 != 0
            val stamp = ((p[4].toLong() and 0xff) shl 24) or ((p[5].toLong() and 0xff) shl 16) or
                ((p[6].toLong() and 0xff) shl 8) or (p[7].toLong() and 0xff)
            var off = 12 + 4 * cc
            if (hasExt) off += 4 + 4 * (((p[off + 2].toInt() and 0xff) shl 8) or (p[off + 3].toInt() and 0xff))
            val end = if (hasPad) len - (p[len - 1].toInt() and 0xff) else len
            if (off + 2 > end) return emptyList()

            val done = ArrayList<ByteArray>(1)
            if (ts != -1L && stamp != ts && au.size() > 0) { done.add(au.toByteArray()); au.reset(); inFu = false }
            ts = stamp

            when ((p[off].toInt() shr 1) and 0x3f) {
                48 -> {
                    var i = off + 2
                    while (i + 2 <= end) {
                        val sz = ((p[i].toInt() and 0xff) shl 8) or (p[i + 1].toInt() and 0xff)
                        i += 2
                        if (i + sz > end) break
                        au.write(START_CODE); au.write(p, i, sz)
                        i += sz
                    }
                }
                49 -> {
                    if (off + 3 > end) return done
                    val fu = p[off + 2].toInt()
                    if (fu and 0x80 != 0) {
                        au.write(START_CODE)
                        au.write((p[off].toInt() and 0x81) or ((fu and 0x3f) shl 1))
                        au.write(p[off + 1].toInt())
                        inFu = true
                    }
                    if (inFu) au.write(p, off + 3, end - off - 3)
                    if (fu and 0x40 != 0) inFu = false
                }
                else -> { au.write(START_CODE); au.write(p, off, end - off) }
            }
            if (marker && au.size() > 0) { done.add(au.toByteArray()); au.reset(); inFu = false }
            return done
        }
    }

    // ---------------------------------------------------------------- YUV → ARGB

    private val converter = Executors.newSingleThreadExecutor()
    private val stripes = Executors.newFixedThreadPool(STRIPES)
    private val converting = AtomicBoolean(false)
    @Volatile private var delivered = false
    private var converted = 0L

    // last snapshot of a decoded image, written by the network thread while the converter is idle
    private var yBytes = ByteArray(0)
    private var uBytes = ByteArray(0)
    private var vBytes = ByteArray(0)
    private var cropLeft = 0; private var cropTop = 0; private var cropW = 0; private var cropH = 0
    private var yRow = 0; private var yPix = 1; private var uvRow = 0; private var uvPix = 1
    private var pixels = IntArray(0)

    private fun snapshot(img: Image) {
        val crop = img.cropRect
        cropLeft = crop.left; cropTop = crop.top; cropW = crop.width(); cropH = crop.height()
        val (yp, up, vp) = img.planes
        yRow = yp.rowStride; yPix = yp.pixelStride; uvRow = up.rowStride; uvPix = up.pixelStride
        yBytes = copy(yp.buffer, yBytes); uBytes = copy(up.buffer, uBytes); vBytes = copy(vp.buffer, vBytes)
    }

    /** BT.601 limited range, subsampled by [step], split in horizontal stripes across [STRIPES] threads. */
    private fun convert(): Bitmap {
        val w = cropW / step
        val h = cropH / step
        if (pixels.size != w * h) pixels = IntArray(w * h)
        val rows = (h + STRIPES - 1) / STRIPES
        stripes.invokeAll((0 until STRIPES).map { i ->
            java.util.concurrent.Callable { convertRows(i * rows, minOf(h, (i + 1) * rows), w) }
        })
        return Bitmap.createBitmap(pixels, w, h, Bitmap.Config.ARGB_8888)
    }

    private fun convertRows(from: Int, to: Int, w: Int) {
        val ys = yBytes; val us = uBytes; val vs = vBytes; val px = pixels
        for (oy in from until to) {
            val sy = cropTop + oy * step
            val yBase = sy * yRow
            val uvBase = (sy shr 1) * uvRow
            var o = oy * w
            for (ox in 0 until w) {
                val sx = cropLeft + ox * step
                var y = (ys[yBase + sx * yPix].toInt() and 0xff) - 16
                if (y < 0) y = 0
                y *= 1192
                val uvi = uvBase + (sx shr 1) * uvPix
                val u = (us[uvi].toInt() and 0xff) - 128
                val v = (vs[uvi].toInt() and 0xff) - 128
                var r = (y + 1634 * v) shr 10; if (r < 0) r = 0 else if (r > 255) r = 255
                var g = (y - 833 * v - 400 * u) shr 10; if (g < 0) g = 0 else if (g > 255) g = 255
                var b = (y + 2066 * u) shr 10; if (b < 0) b = 0 else if (b > 255) b = 255
                px[o++] = (0xff shl 24) or (r shl 16) or (g shl 8) or b
            }
        }
    }

    private fun copy(src: java.nio.ByteBuffer, dst: ByteArray): ByteArray {
        val b = if (dst.size == src.remaining()) dst else ByteArray(src.remaining())
        src.get(b)
        return b
    }
}
