package org.zebratelescope

import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * ByteTrack (Zhang et al. 2022) in plain Kotlin.
 * Constant-velocity Kalman filter on [cx, cy, aspect, h, vx, vy, va, vh], two-stage IoU association
 * (high-confidence detections first, then low-confidence ones), Hungarian assignment, lost-track buffer.
 * Coordinates are normalized (0–1), boxes are x,y top-left + w,h.
 *
 * matchThresh is the ByteTrack cost threshold: a pair is accepted when 1 - IoU <= matchThresh
 * (0.8 → IoU >= 0.2), exactly like the reference implementation.
 */
class ByteTracker(
    var trackThresh: Float = 0.5f,
    var matchThresh: Float = 0.8f,
    var trackBuffer: Int = 30,
) {
    data class Output(val id: Int, val x: Float, val y: Float, val w: Float, val h: Float, val conf: Float, val age: Int)

    private enum class State { NEW, TRACKED, LOST, REMOVED }

    private inner class Track(det: Detector.Detection) {
        var id = 0
        var state = State.NEW
        var activated = false
        var conf = det.conf
        var startFrame = frameId
        var lastFrame = frameId
        var hits = 0
        val mean = DoubleArray(8)
        val cov = Array(8) { DoubleArray(8) }

        init { initiate(det) }

        fun initiate(det: Detector.Detection) {
            val m = toXYAH(det)
            for (i in 0 until 4) mean[i] = m[i]
            for (i in 4 until 8) mean[i] = 0.0
            val h = m[3]
            val std = doubleArrayOf(2 * WP * h, 2 * WP * h, 1e-2, 2 * WP * h, 10 * WV * h, 10 * WV * h, 1e-5, 10 * WV * h)
            for (i in 0 until 8) { for (j in 0 until 8) cov[i][j] = 0.0; cov[i][i] = std[i] * std[i] }
        }

        fun predict() {
            if (state != State.TRACKED) mean[7] = 0.0
            val h = mean[3]
            val std = doubleArrayOf(WP * h, WP * h, 1e-2, WP * h, WV * h, WV * h, 1e-5, WV * h)
            // mean = F mean (F = I + dt on velocities)
            for (i in 0 until 4) mean[i] += mean[i + 4]
            // cov = F cov F' + Q
            val fc = Array(8) { DoubleArray(8) }
            for (i in 0 until 8) for (j in 0 until 8) {
                var v = cov[i][j]
                if (i < 4) v += cov[i + 4][j]
                fc[i][j] = v
            }
            for (i in 0 until 8) for (j in 0 until 8) {
                var v = fc[i][j]
                if (j < 4) v += fc[i][j + 4]
                cov[i][j] = v
            }
            for (i in 0 until 8) cov[i][i] += std[i] * std[i]
        }

        fun update(det: Detector.Detection) {
            val z = toXYAH(det)
            val h = mean[3]
            val r = doubleArrayOf(WP * h, WP * h, 1e-1, WP * h)
            // S = H P H' + R  (top-left 4x4 of cov + R)
            val s = Array(4) { i -> DoubleArray(4) { j -> cov[i][j] + if (i == j) r[i] * r[i] else 0.0 } }
            val sInv = inv4(s) ?: return
            // K = P H' S^-1  (8x4)
            val k = Array(8) { DoubleArray(4) }
            for (i in 0 until 8) for (j in 0 until 4) {
                var v = 0.0
                for (l in 0 until 4) v += cov[i][l] * sInv[l][j]
                k[i][j] = v
            }
            val y = DoubleArray(4) { z[it] - mean[it] }
            for (i in 0 until 8) { var v = 0.0; for (j in 0 until 4) v += k[i][j] * y[j]; mean[i] += v }
            // P = P - K S K'
            val ks = Array(8) { DoubleArray(4) }
            for (i in 0 until 8) for (j in 0 until 4) { var v = 0.0; for (l in 0 until 4) v += k[i][l] * s[l][j]; ks[i][j] = v }
            for (i in 0 until 8) for (j in 0 until 8) { var v = 0.0; for (l in 0 until 4) v += ks[i][l] * k[j][l]; cov[i][j] -= v }
            conf = det.conf
            lastFrame = frameId
            hits++
        }

        fun box(): FloatArray {
            val w = (mean[2] * mean[3]).toFloat()
            val h = mean[3].toFloat()
            return floatArrayOf((mean[0] - w / 2).toFloat(), (mean[1] - h / 2).toFloat(), w, h)
        }
    }

    companion object {
        private const val WP = 1.0 / 20   // std_weight_position
        private const val WV = 1.0 / 160  // std_weight_velocity
        private const val LOW_CONF_MIN = 0.1f

        private fun toXYAH(d: Detector.Detection): DoubleArray {
            val h = max(d.h, 1e-4f).toDouble()
            return doubleArrayOf(d.x + d.w / 2.0, d.y + d.h / 2.0, d.w / h, h)
        }

        private fun inv4(a: Array<DoubleArray>): Array<DoubleArray>? {
            val n = 4
            val m = Array(n) { i -> DoubleArray(2 * n) { j -> if (j < n) a[i][j] else if (j - n == i) 1.0 else 0.0 } }
            for (c in 0 until n) {
                var piv = c
                for (r in c + 1 until n) if (kotlin.math.abs(m[r][c]) > kotlin.math.abs(m[piv][c])) piv = r
                if (kotlin.math.abs(m[piv][c]) < 1e-12) return null
                val tmp = m[c]; m[c] = m[piv]; m[piv] = tmp
                val d = m[c][c]
                for (j in 0 until 2 * n) m[c][j] /= d
                for (r in 0 until n) if (r != c) {
                    val f = m[r][c]
                    if (f != 0.0) for (j in 0 until 2 * n) m[r][j] -= f * m[c][j]
                }
            }
            return Array(n) { i -> DoubleArray(n) { j -> m[i][j + n] } }
        }

        fun iou(a: FloatArray, b: FloatArray): Float {
            val x1 = max(a[0], b[0]); val y1 = max(a[1], b[1])
            val x2 = min(a[0] + a[2], b[0] + b[2]); val y2 = min(a[1] + a[3], b[1] + b[3])
            val inter = max(0f, x2 - x1) * max(0f, y2 - y1)
            val union = a[2] * a[3] + b[2] * b[3] - inter
            return if (union <= 0f) 0f else inter / union
        }

        /**
         * Hungarian algorithm (Kuhn–Munkres, O(n^3)) on a rows x cols cost matrix.
         * Returns assignment[row] = col or -1. Rectangular matrices are padded with zeros.
         */
        fun hungarian(cost: Array<FloatArray>, rows: Int, cols: Int): IntArray {
            val n = max(rows, cols)
            if (n == 0) return IntArray(0)
            val a = Array(n + 1) { i -> DoubleArray(n + 1) { j -> if (i in 1..rows && j in 1..cols) cost[i - 1][j - 1].toDouble() else 0.0 } }
            val u = DoubleArray(n + 1); val v = DoubleArray(n + 1)
            val p = IntArray(n + 1); val way = IntArray(n + 1)
            for (i in 1..n) {
                p[0] = i
                var j0 = 0
                val minv = DoubleArray(n + 1) { Double.MAX_VALUE }
                val used = BooleanArray(n + 1)
                do {
                    used[j0] = true
                    val i0 = p[j0]
                    var delta = Double.MAX_VALUE
                    var j1 = 0
                    for (j in 1..n) if (!used[j]) {
                        val cur = a[i0][j] - u[i0] - v[j]
                        if (cur < minv[j]) { minv[j] = cur; way[j] = j0 }
                        if (minv[j] < delta) { delta = minv[j]; j1 = j }
                    }
                    for (j in 0..n) {
                        if (used[j]) { u[p[j]] += delta; v[j] -= delta } else minv[j] -= delta
                    }
                    j0 = j1
                } while (p[j0] != 0)
                do { val j1 = way[j0]; p[j0] = p[j1]; j0 = j1 } while (j0 != 0)
            }
            val result = IntArray(rows) { -1 }
            for (j in 1..n) if (p[j] in 1..rows && j <= cols) result[p[j] - 1] = j - 1
            return result
        }
    }

    private var frameId = 0
    private var nextId = 1
    private val tracked = ArrayList<Track>()
    private val lost = ArrayList<Track>()

    fun reset() {
        frameId = 0; nextId = 1
        tracked.clear(); lost.clear()
    }

    /** Association helper: returns matches (trackIdx, detIdx), unmatched track indices, unmatched det indices. */
    private fun associate(tracks: List<Track>, dets: List<Detector.Detection>, thresh: Float): Triple<List<Pair<Int, Int>>, List<Int>, List<Int>> {
        if (tracks.isEmpty() || dets.isEmpty()) return Triple(emptyList(), tracks.indices.toList(), dets.indices.toList())
        val cost = Array(tracks.size) { FloatArray(dets.size) }
        val boxes = tracks.map { it.box() }
        for (i in tracks.indices) for (j in dets.indices) {
            val d = dets[j]
            cost[i][j] = 1f - iou(boxes[i], floatArrayOf(d.x, d.y, d.w, d.h))
        }
        val assign = hungarian(cost, tracks.size, dets.size)
        val matches = ArrayList<Pair<Int, Int>>()
        val uT = ArrayList<Int>(); val uD = dets.indices.toMutableSet()
        for (i in tracks.indices) {
            val j = assign[i]
            if (j >= 0 && cost[i][j] <= thresh) { matches.add(i to j); uD.remove(j) } else uT.add(i)
        }
        return Triple(matches, uT, uD.sorted())
    }

    fun update(detections: List<Detector.Detection>): List<Output> {
        frameId++
        val high = detections.filter { it.conf >= trackThresh }
        val low = detections.filter { it.conf < trackThresh && it.conf >= LOW_CONF_MIN }

        val unconfirmed = tracked.filter { !it.activated }
        val confirmed = tracked.filter { it.activated }
        val pool = ArrayList<Track>(confirmed); pool.addAll(lost)
        for (t in pool) t.predict()
        for (t in unconfirmed) t.predict()

        val activatedNow = ArrayList<Track>()
        val refind = ArrayList<Track>()
        val lostNow = ArrayList<Track>()
        val removedNow = ArrayList<Track>()

        // stage 1: pool vs high detections
        val (m1, uT1, uD1) = associate(pool, high, matchThresh)
        for ((ti, di) in m1) {
            val t = pool[ti]
            t.update(high[di])
            if (t.state == State.TRACKED) { activatedNow.add(t) } else { t.state = State.TRACKED; refind.add(t) }
        }
        // stage 2: remaining tracked (not lost) vs low detections
        val remaining = uT1.map { pool[it] }.filter { it.state == State.TRACKED }
        val (m2, uT2, _) = associate(remaining, low, 0.5f)
        for ((ti, di) in m2) {
            val t = remaining[ti]
            t.update(low[di])
            activatedNow.add(t)
        }
        for (ti in uT2) {
            val t = remaining[ti]
            t.state = State.LOST
            lostNow.add(t)
        }
        // unconfirmed tracks vs leftover high detections
        val leftHigh = uD1.map { high[it] }
        val (m3, uT3, uD3) = associate(unconfirmed, leftHigh, 0.7f)
        for ((ti, di) in m3) {
            val t = unconfirmed[ti]
            t.update(leftHigh[di])
            t.state = State.TRACKED
            t.activated = true
            activatedNow.add(t)
        }
        for (ti in uT3) { unconfirmed[ti].state = State.REMOVED; removedNow.add(unconfirmed[ti]) }
        // new tracks
        for (di in uD3) {
            val d = leftHigh[di]
            val t = Track(d)
            t.id = nextId++
            t.state = State.TRACKED
            t.activated = frameId == 1
            t.hits = 1
            activatedNow.add(t)
        }
        // expire lost tracks
        for (t in lost) if (frameId - t.lastFrame > trackBuffer) { t.state = State.REMOVED; removedNow.add(t) }

        // rebuild lists
        val newTracked = ArrayList<Track>()
        for (t in tracked) if (t.state == State.TRACKED) newTracked.add(t)
        for (t in activatedNow) if (!newTracked.contains(t)) newTracked.add(t)
        for (t in refind) if (!newTracked.contains(t)) newTracked.add(t)
        val newLost = ArrayList<Track>()
        for (t in lost) if (t.state == State.LOST && !refind.contains(t)) newLost.add(t)
        for (t in lostNow) if (!newLost.contains(t)) newLost.add(t)
        newLost.removeAll { it.state == State.REMOVED }
        newTracked.removeAll { it.state != State.TRACKED }
        // a track cannot be both
        newTracked.removeAll { newLost.contains(it) }
        tracked.clear(); tracked.addAll(newTracked)
        lost.clear(); lost.addAll(newLost)

        return tracked.filter { it.activated }.map {
            val b = it.box()
            Output(it.id, b[0].coerceIn(0f, 1f), b[1].coerceIn(0f, 1f), b[2].coerceIn(0f, 1f), b[3].coerceIn(0f, 1f), it.conf, frameId - it.startFrame)
        }
    }

    /** Smallest positive distance helper for the UI (unused by the tracker itself). */
    fun size() = tracked.size + lost.size
}
