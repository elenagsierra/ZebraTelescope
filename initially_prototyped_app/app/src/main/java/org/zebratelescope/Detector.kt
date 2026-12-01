package org.zebratelescope

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.os.SystemClock
import android.util.Log
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.gpu.GpuDelegate
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel

/**
 * MegaDetector (or any YOLO-family) TFLite detector.
 * Input: letterboxed RGB square. Output layouts handled automatically:
 *  - [1, N, 6]            end-to-end (YOLOv10 / NMS exported): x1 y1 x2 y2 conf cls
 *  - [1, 4+nc, N] / [1, N, 4+nc]   YOLOv8/9/11 raw: cx cy w h + class scores (NMS here)
 *  - [1, N, 5+nc]         YOLOv5 raw: cx cy w h obj + class scores (NMS here)
 * Only the "animal" class is kept (class 0 for MegaDetector's 3 classes, class 22 "zebra" for COCO-80).
 * All calls (load / detect / close) must happen on the same thread (GPU delegate requirement).
 */
class Detector(private val context: Context) {

    companion object {
        const val TAG = "Detector"
        const val NMS_IOU = 0.5f
    }

    data class Detection(val x: Float, val y: Float, val w: Float, val h: Float, val conf: Float, val cls: Int)

    @Volatile var threshold = 0.4f

    enum class Target { ANIMAL, PERSON, VEHICLE }

    /** Classes kept by [detect] (the settings sheet's "cibles"). */
    @Volatile var targets: Set<Target> = setOf(Target.ANIMAL)
    var backend = "none"; private set
    var inputSize = 640; private set
    var modelName = ""; private set
    var lastInferenceMs = 0L; private set
    var lastPreMs = 0L; private set
    var lastRunMs = 0L; private set
    var numClasses = 0; private set
    val loaded get() = interpreter != null

    private var interpreter: Interpreter? = null
    private var gpuDelegate: GpuDelegate? = null
    private var inputBuffer: ByteBuffer? = null
    private var inputIsFloat = true
    private var inputNchw = false
    private var inputQuantScale = 1f
    private var inputQuantZero = 0
    private var outputShape = intArrayOf()
    private var outputIsFloat = true
    private var outputQuantScale = 1f
    private var outputQuantZero = 0
    private var outputBuffer: ByteBuffer? = null
    private var canvasBitmap: Bitmap? = null
    private var pixels = IntArray(0)
    private var floatInput = FloatArray(0)
    private var byteInput = ByteArray(0)

    /** Loads megadetector_<size>.tflite (falls back to megadetector.tflite). Returns false if no model is present. */
    fun load(requestedSize: Int, useGpu: Boolean = true): Boolean {
        close()
        val candidates = listOf("megadetector_$requestedSize.tflite", "megadetector.tflite", "megadetector_640.tflite", "megadetector_416.tflite", "megadetector_320.tflite")
        val assets = context.assets.list("")?.toSet() ?: emptySet()
        val name = candidates.firstOrNull { it in assets }
        if (name == null) {
            Log.e(TAG, "no model in assets (looked for ${candidates.joinToString()})")
            return false
        }
        val model = try {
            context.assets.openFd(name).use { fd ->
                FileInputStream(fd.fileDescriptor).channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
            }
        } catch (e: Exception) {
            Log.e(TAG, "model open failed: $e"); return false
        }
        var interp: Interpreter? = null
        if (useGpu) {
            try {
                val compat = CompatibilityList()
                if (compat.isDelegateSupportedOnThisDevice) {
                    val opts = compat.bestOptionsForThisDevice
                    opts.setPrecisionLossAllowed(true)
                    opts.setInferencePreference(GpuDelegate.Options.INFERENCE_PREFERENCE_SUSTAINED_SPEED)
                    val gpu = GpuDelegate(opts)
                    interp = Interpreter(model, Interpreter.Options().addDelegate(gpu))
                    gpuDelegate = gpu
                    backend = "GPU"
                } else {
                    Log.w(TAG, "GPU delegate not supported on this device")
                }
            } catch (e: Throwable) {
                Log.w(TAG, "GPU delegate failed, falling back to CPU: $e")
                runCatching { gpuDelegate?.close() }; gpuDelegate = null
                interp = null
            }
        }
        if (interp == null) {
            interp = try {
                Interpreter(model, Interpreter.Options().setNumThreads(4).setUseXNNPACK(true))
            } catch (e: Throwable) {
                Log.e(TAG, "CPU interpreter failed: $e"); return false
            }
            backend = "CPU"
        }
        interpreter = interp
        modelName = name
        val inT = interp.getInputTensor(0)
        val inShape = inT.shape() // [1, S, S, 3] (NHWC) or [1, 3, S, S] (NCHW)
        inputNchw = inShape.size == 4 && inShape[1] == 3 && inShape[3] != 3
        inputSize = if (inputNchw) inShape[2] else inShape[1]
        inputIsFloat = inT.dataType() == DataType.FLOAT32
        inputQuantScale = inT.quantizationParams().scale
        inputQuantZero = inT.quantizationParams().zeroPoint
        val bytesPerPixel = if (inputIsFloat) 4 else 1
        inputBuffer = ByteBuffer.allocateDirect(inputSize * inputSize * 3 * bytesPerPixel).order(ByteOrder.nativeOrder())
        val outT = interp.getOutputTensor(0)
        outputShape = outT.shape()
        outputIsFloat = outT.dataType() == DataType.FLOAT32
        outputQuantScale = outT.quantizationParams().scale
        outputQuantZero = outT.quantizationParams().zeroPoint
        val outCount = outputShape.fold(1) { a, b -> a * b }
        outputBuffer = ByteBuffer.allocateDirect(outCount * (if (outputIsFloat) 4 else 1)).order(ByteOrder.nativeOrder())
        canvasBitmap = Bitmap.createBitmap(inputSize, inputSize, Bitmap.Config.ARGB_8888)
        pixels = IntArray(inputSize * inputSize)
        floatInput = if (inputIsFloat) FloatArray(inputSize * inputSize * 3) else FloatArray(0)
        byteInput = if (inputIsFloat) ByteArray(0) else ByteArray(inputSize * inputSize * 3)
        numClasses = guessNumClasses()
        Log.i(TAG, "loaded $name on $backend, nchw=$inputNchw, input ${inShape.joinToString("x")} ${inT.dataType()}, output ${outputShape.joinToString("x")} ${outT.dataType()}, classes=$numClasses")
        return true
    }

    /** Runs [n] inferences on a blank frame and returns the mean time of the last ones (first ones are shader warm-up). */
    fun benchmark(n: Int = 4): Long {
        val blank = Bitmap.createBitmap(inputSize, inputSize, Bitmap.Config.ARGB_8888)
        var total = 0L; var counted = 0
        for (i in 0 until n) {
            detect(blank)
            if (i >= n / 2) { total += lastInferenceMs; counted++ }
        }
        val mean = if (counted > 0) total / counted else lastInferenceMs
        Log.i(TAG, "benchmark $backend: $mean ms/frame (last: pre=$lastPreMs run=$lastRunMs total=$lastInferenceMs)")
        return mean
    }

    /** Loads on GPU, measures, and falls back to CPU when the GPU path is slower than [maxGpuMs]. */
    fun loadBest(requestedSize: Int, maxGpuMs: Long = 250): Boolean {
        if (!load(requestedSize, useGpu = true)) return false
        if (backend != "GPU") return true
        val gpuMs = benchmark()
        if (gpuMs <= maxGpuMs) return true
        Log.w(TAG, "GPU too slow ($gpuMs ms), trying CPU")
        if (!load(requestedSize, useGpu = false)) return load(requestedSize, useGpu = true)
        val cpuMs = benchmark()
        if (cpuMs <= gpuMs) return true
        Log.w(TAG, "CPU slower ($cpuMs ms) than GPU ($gpuMs ms), back to GPU")
        return load(requestedSize, useGpu = true)
    }

    private fun guessNumClasses(): Int {
        if (outputShape.size != 3) return 0
        val a = outputShape[1]; val b = outputShape[2]
        if (b == 6 && a > 6) return -1 // end-to-end: class is a column
        val c = if (a < b) a else b   // channels dimension
        return when {
            c - 5 == 3 || c - 5 == 80 -> c - 5
            else -> c - 4
        }
    }

    private fun keepClass(cls: Int): Boolean {
        val target = when (numClasses) {
            3 -> when (cls) {    // MegaDetector: 0 animal, 1 person, 2 vehicle
                0 -> Target.ANIMAL; 1 -> Target.PERSON; 2 -> Target.VEHICLE; else -> null
            }
            80 -> when (cls) {   // COCO: 0 person, 1–8 vehicles (bicycle … boat), 14–23 animals (bird … giraffe)
                0 -> Target.PERSON; in 1..8 -> Target.VEHICLE; in 14..23 -> Target.ANIMAL; else -> null
            }
            else -> return true
        }
        return target != null && target in targets
    }

    fun close() {
        runCatching { interpreter?.close() }
        runCatching { gpuDelegate?.close() }
        interpreter = null
        gpuDelegate = null
        backend = "none"
    }

    /** Runs detection. Returned boxes are normalized (0–1) to the source bitmap, x,y = top-left. */
    fun detect(src: Bitmap): List<Detection> {
        val interp = interpreter ?: return emptyList()
        val t0 = SystemClock.elapsedRealtime()
        val s = inputSize
        // letterbox
        val scale = minOf(s.toFloat() / src.width, s.toFloat() / src.height)
        val nw = (src.width * scale).toInt().coerceAtLeast(1)
        val nh = (src.height * scale).toInt().coerceAtLeast(1)
        val padX = (s - nw) / 2
        val padY = (s - nh) / 2
        val cb = canvasBitmap!!
        val canvas = Canvas(cb)
        canvas.drawColor(Color.rgb(114, 114, 114))
        canvas.drawBitmap(src, null, Rect(padX, padY, padX + nw, padY + nh), Paint(Paint.FILTER_BITMAP_FLAG))
        cb.getPixels(pixels, 0, s, 0, 0, s, s)
        val inBuf = inputBuffer!!
        inBuf.rewind()
        val k = 1f / 255f
        if (inputIsFloat) {
            val fa = floatInput
            if (inputNchw) {
                val plane = s * s
                for (idx in pixels.indices) {
                    val p = pixels[idx]
                    fa[idx] = ((p shr 16) and 0xFF) * k
                    fa[plane + idx] = ((p shr 8) and 0xFF) * k
                    fa[2 * plane + idx] = (p and 0xFF) * k
                }
            } else {
                var j = 0
                for (p in pixels) {
                    fa[j] = ((p shr 16) and 0xFF) * k; fa[j + 1] = ((p shr 8) and 0xFF) * k; fa[j + 2] = (p and 0xFF) * k
                    j += 3
                }
            }
            inBuf.asFloatBuffer().put(fa)
        } else {
            val ba = byteInput
            val inv = 1f / (255f * inputQuantScale)
            val z = inputQuantZero
            if (inputNchw) {
                val plane = s * s
                for (idx in pixels.indices) {
                    val p = pixels[idx]
                    ba[idx] = (((p shr 16) and 0xFF) * inv + z).toInt().coerceIn(-128, 255).toByte()
                    ba[plane + idx] = (((p shr 8) and 0xFF) * inv + z).toInt().coerceIn(-128, 255).toByte()
                    ba[2 * plane + idx] = ((p and 0xFF) * inv + z).toInt().coerceIn(-128, 255).toByte()
                }
            } else {
                var j = 0
                for (p in pixels) {
                    ba[j] = (((p shr 16) and 0xFF) * inv + z).toInt().coerceIn(-128, 255).toByte()
                    ba[j + 1] = (((p shr 8) and 0xFF) * inv + z).toInt().coerceIn(-128, 255).toByte()
                    ba[j + 2] = ((p and 0xFF) * inv + z).toInt().coerceIn(-128, 255).toByte()
                    j += 3
                }
            }
            inBuf.put(ba)
        }
        inBuf.rewind()
        val outBuf = outputBuffer!!
        outBuf.rewind()
        val t1 = SystemClock.elapsedRealtime()
        lastPreMs = t1 - t0
        try {
            interp.run(inBuf, outBuf)
            lastRunMs = SystemClock.elapsedRealtime() - t1
        } catch (e: Throwable) {
            Log.e(TAG, "inference failed: $e")
            return emptyList()
        }
        outBuf.rewind()
        val out = readOutput(outBuf)
        val raw = parse(out)
        val thr = threshold
        // map back from letterbox to source-normalized coordinates
        val result = ArrayList<Detection>()
        for (d in raw) {
            if (d.conf < thr || !keepClass(d.cls)) continue
            val x1 = ((d.x * s) - padX) / nw
            val y1 = ((d.y * s) - padY) / nh
            val x2 = (((d.x + d.w) * s) - padX) / nw
            val y2 = (((d.y + d.h) * s) - padY) / nh
            val cx1 = x1.coerceIn(0f, 1f); val cy1 = y1.coerceIn(0f, 1f)
            val cx2 = x2.coerceIn(0f, 1f); val cy2 = y2.coerceIn(0f, 1f)
            if (cx2 - cx1 < 0.005f || cy2 - cy1 < 0.005f) continue
            result.add(Detection(cx1, cy1, cx2 - cx1, cy2 - cy1, d.conf, d.cls))
        }
        lastInferenceMs = SystemClock.elapsedRealtime() - t0
        return result
    }

    private fun readOutput(buf: ByteBuffer): FloatArray {
        val n = outputShape.fold(1) { a, b -> a * b }
        val f = FloatArray(n)
        if (outputIsFloat) {
            buf.asFloatBuffer().get(f)
        } else {
            for (i in 0 until n) f[i] = (buf.get().toInt() - outputQuantZero) * outputQuantScale
        }
        return f
    }

    /** Returns detections in letterboxed-input normalized coords (x,y top-left, 0–1). */
    private fun parse(out: FloatArray): List<Detection> {
        if (outputShape.size != 3) return emptyList()
        val s = inputSize.toFloat()
        val a = outputShape[1]; val b = outputShape[2]
        val dets = ArrayList<Detection>()
        if (b == 6 && a > 6) {
            // end-to-end [1, N, 6]: x1 y1 x2 y2 conf cls
            var maxV = 0f
            for (i in 0 until a) { val base = i * 6; maxV = maxOf(maxV, out[base + 2], out[base + 3]) }
            val norm = if (maxV > 1.5f) 1f / s else 1f
            for (i in 0 until a) {
                val base = i * 6
                val conf = out[base + 4]
                if (conf < 0.05f) continue
                val x1 = out[base] * norm; val y1 = out[base + 1] * norm
                val x2 = out[base + 2] * norm; val y2 = out[base + 3] * norm
                dets.add(Detection(x1, y1, x2 - x1, y2 - y1, conf, out[base + 5].toInt()))
            }
            return dets
        }
        val channelsFirst = a < b
        val c = if (channelsFirst) a else b
        val n = if (channelsFirst) b else a
        val hasObj = (c - 5 == 3 || c - 5 == 80)
        val nc = if (hasObj) c - 5 else c - 4
        fun v(i: Int, ch: Int) = if (channelsFirst) out[ch * n + i] else out[i * c + ch]
        var maxV = 0f
        for (i in 0 until n step maxOf(1, n / 200)) maxV = maxOf(maxV, v(i, 2), v(i, 3))
        val norm = if (maxV > 1.5f) 1f / s else 1f
        val cand = ArrayList<Detection>()
        for (i in 0 until n) {
            val obj = if (hasObj) v(i, 4) else 1f
            if (obj < 0.05f) continue
            var best = -1; var bestScore = 0f
            val off = if (hasObj) 5 else 4
            for (k in 0 until nc) {
                val sc = v(i, off + k) * obj
                if (sc > bestScore) { bestScore = sc; best = k }
            }
            if (bestScore < 0.05f) continue
            val cx = v(i, 0) * norm; val cy = v(i, 1) * norm
            val w = v(i, 2) * norm; val h = v(i, 3) * norm
            cand.add(Detection(cx - w / 2, cy - h / 2, w, h, bestScore, best))
        }
        return nms(cand)
    }

    private fun nms(cand: List<Detection>): List<Detection> {
        val sorted = cand.sortedByDescending { it.conf }
        val keep = ArrayList<Detection>()
        val removed = BooleanArray(sorted.size)
        for (i in sorted.indices) {
            if (removed[i]) continue
            val a = sorted[i]
            keep.add(a)
            for (j in i + 1 until sorted.size) {
                if (removed[j]) continue
                if (iou(a, sorted[j]) > NMS_IOU) removed[j] = true
            }
        }
        return keep
    }

    private fun iou(a: Detection, b: Detection): Float {
        val x1 = maxOf(a.x, b.x); val y1 = maxOf(a.y, b.y)
        val x2 = minOf(a.x + a.w, b.x + b.w); val y2 = minOf(a.y + a.h, b.y + b.h)
        val inter = maxOf(0f, x2 - x1) * maxOf(0f, y2 - y1)
        val union = a.w * a.h + b.w * b.h - inter
        return if (union <= 0f) 0f else inter / union
    }
}
