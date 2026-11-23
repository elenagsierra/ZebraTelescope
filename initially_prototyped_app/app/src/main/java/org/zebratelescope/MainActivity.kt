package org.zebratelescope

import android.Manifest
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.net.Uri
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import android.view.WindowManager
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.animation.slideInHorizontally
import androidx.compose.animation.slideOutHorizontally
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import java.util.concurrent.Executors
import kotlin.math.min
import kotlin.math.roundToInt


// ---------------------------------------------------------------- palette (warm, Claude-like)
val Bg = Color(0xFF1A1917)             // warm near-black
val Surface = Color(0xFF262624)        // panels
val Veil = Color(0xB31F1E1C)           // chips over the video
val Ink = Color(0xFFF5F4EE)            // text
val Muted = Color(0xFFA8A39A)          // secondary text
val Hairline = Color(0x24F5F4EE)       // borders, tracks
val Coral = Color(0xFFD97757)          // accent
val CoralSoft = Color(0x29D97757)
val Sage = Color(0xFF8DBF8B)           // connected
val Sand = Color(0xFFE6C38A)           // warnings, selected area
val Rec = Color(0xFFE5534B)
val TrackPalette = listOf(
    Color(0xFFD97757), Color(0xFFE6C38A), Color(0xFF8DBF8B), Color(0xFF8FB8DE),
    Color(0xFFC9A0DC), Color(0xFFE59A9A), Color(0xFF7FC4B8), Color(0xFFF0D97A),
)
val Serif = FontFamily.Serif
val Sans = FontFamily.SansSerif

class MainActivity : ComponentActivity() {

    private val vm: ZebraViewModel by viewModels()
    private val cameraExecutor = Executors.newSingleThreadExecutor()
    private var cameraProvider: ProcessCameraProvider? = null
    private var cameraBound = false

    private val permissionLauncher = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) bindCamera() else Toast.makeText(this, "Camera permission denied", Toast.LENGTH_LONG).show()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        WindowCompat.setDecorFitsSystemWindows(window, false)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        val c = WindowInsetsControllerCompat(window, window.decorView)
        c.hide(WindowInsetsCompat.Type.systemBars())
        c.systemBarsBehavior = WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
        setContent {
            MaterialTheme(colorScheme = darkColorScheme(primary = Coral, background = Bg, surface = Bg, onBackground = Ink, onSurface = Ink)) {
                ZebraApp(vm, onOpenSessions = { openSessionsFolder() })
            }
        }
        lifecycleScope.launch {
            vm.settings.collect { s ->
                if (s.source == ZebraViewModel.Source.PHONE) ensureCamera() else unbindCamera()
            }
        }
    }

    private fun ensureCamera() {
        if (cameraBound) return
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) bindCamera()
        else permissionLauncher.launch(Manifest.permission.CAMERA)
    }

    private fun bindCamera() {
        if (cameraBound) return
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            try {
                val provider = future.get()
                cameraProvider = provider
                val analysis = ImageAnalysis.Builder()
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setResolutionSelector(ResolutionSelector.Builder()
                        .setResolutionStrategy(ResolutionStrategy(android.util.Size(1280, 720), ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER)).build())
                    .build()
                analysis.setAnalyzer(cameraExecutor) { image ->
                    try {
                        val plane = image.planes[0]
                        val w = image.width; val h = image.height
                        val stride = plane.rowStride / plane.pixelStride
                        val bmp = Bitmap.createBitmap(stride, h, Bitmap.Config.ARGB_8888)
                        plane.buffer.rewind()
                        bmp.copyPixelsFromBuffer(plane.buffer)
                        var out = if (stride != w) Bitmap.createBitmap(bmp, 0, 0, w, h) else bmp
                        val rot = image.imageInfo.rotationDegrees
                        if (rot != 0) {
                            val m = Matrix(); m.postRotate(rot.toFloat())
                            out = Bitmap.createBitmap(out, 0, 0, out.width, out.height, m, true)
                        }
                        vm.onPhoneFrame(out)
                    } catch (e: Exception) {
                        Log.w("MainActivity", "analyzer: $e")
                    } finally {
                        image.close()
                    }
                }
                provider.unbindAll()
                provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, analysis)
                cameraBound = true
                Log.i("MainActivity", "phone camera bound")
            } catch (e: Exception) {
                Log.e("MainActivity", "camera bind failed: $e")
                Toast.makeText(this, "Phone camera unavailable: $e", Toast.LENGTH_LONG).show()
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun unbindCamera() {
        if (!cameraBound) return
        runCatching { cameraProvider?.unbindAll() }
        cameraBound = false
    }

    private fun openSessionsFolder() {
        val root = SessionWriter.sessionsRoot(this)
        root.mkdirs()
        val rel = "Android/data/$packageName/files/Movies/ZebraTelescope"
        val uri = Uri.parse("content://com.android.externalstorage.documents/document/primary%3A" + Uri.encode(rel))
        val intent = Intent(Intent.ACTION_VIEW).setDataAndType(uri, "vnd.android.document/directory").addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        val cm = getSystemService(ClipboardManager::class.java)
        cm.setPrimaryClip(ClipData.newPlainText("sessions", root.absolutePath))
        try {
            startActivity(intent)
        } catch (e: Exception) {
            Toast.makeText(this, "Folder (path copied to the clipboard): ${root.absolutePath}", Toast.LENGTH_LONG).show()
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
    }
}

// ---------------------------------------------------------------- app root

@Composable
fun ZebraApp(vm: ZebraViewModel, onOpenSessions: () -> Unit) {
    val ui by vm.ui.collectAsStateWithLifecycle()
    val settings by vm.settings.collectAsStateWithLifecycle()
    val dwarf by vm.dwarfStatus.collectAsStateWithLifecycle()
    Box(Modifier.fillMaxSize().background(Bg)) {
        if (ui.connectScreen) ConnectScreen(vm, settings, dwarf) else MainScreen(vm, ui, settings, dwarf, onOpenSessions)
    }
}

// ---------------------------------------------------------------- connect screen

@Composable
fun ConnectScreen(vm: ZebraViewModel, settings: ZebraViewModel.Settings, dwarf: DwarfClient.Status) {
    var ip by remember(settings.dwarfIp) { mutableStateOf(settings.dwarfIp) }
    Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
        Column(
            Modifier.width(460.dp).clip(RoundedCornerShape(28.dp)).background(Surface).border(1.dp, Hairline, RoundedCornerShape(28.dp)).padding(horizontal = 32.dp, vertical = 22.dp),
            horizontalAlignment = Alignment.Start,
        ) {
            Text("ZebraTelescope", color = Ink, fontFamily = Serif, fontSize = 30.sp)
            Spacer(Modifier.height(6.dp))
            Text("Automatic wildlife spotting and tracking with the DWARF 3.", color = Muted, fontFamily = Sans, fontSize = 14.sp, lineHeight = 19.sp)
            Spacer(Modifier.height(16.dp))
            OutlinedTextField(
                value = ip, onValueChange = { ip = it }, singleLine = true,
                label = { Text("DWARF address", fontFamily = Sans) },
                textStyle = TextStyle(fontFamily = Sans, fontSize = 17.sp, color = Ink),
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Uri),
                shape = RoundedCornerShape(14.dp),
                colors = OutlinedTextFieldDefaults.colors(focusedBorderColor = Coral, unfocusedBorderColor = Hairline, focusedLabelColor = Coral, unfocusedLabelColor = Muted, cursorColor = Coral),
                modifier = Modifier.fillMaxWidth(),
            )
            Spacer(Modifier.height(16.dp))
            PrimaryButton(if (dwarf.connecting) "Connecting…" else "Connect", Modifier.fillMaxWidth()) { vm.connectDwarf(ip) }
            val err = dwarf.lastError
            if (err != null && !dwarf.connected) {
                Spacer(Modifier.height(10.dp))
                Text(err, color = Sand, fontFamily = Sans, fontSize = 13.sp)
            }
            Spacer(Modifier.height(12.dp))
            Text("First join the DWARF3_xxxx Wi-Fi on this phone (password 12345678) and close the official app.",
                color = Muted, fontFamily = Sans, fontSize = 13.sp, lineHeight = 18.sp)
            Spacer(Modifier.height(6.dp))
            Text("Try it without the telescope, with the phone camera →", color = Coral, fontFamily = Sans, fontSize = 13.sp,
                modifier = Modifier.clip(RoundedCornerShape(8.dp)).clickable { vm.setSource(ZebraViewModel.Source.PHONE) }.padding(vertical = 6.dp))
        }
    }
}

// ---------------------------------------------------------------- main screen

fun stepLabel(p: ZebraViewModel.Phase, protocol: ZebraViewModel.Protocol): String =
    if (protocol == ZebraViewModel.Protocol.VISIT_TRACKS) when (p) {
        ZebraViewModel.Phase.IDLE -> "Ready"
        ZebraViewModel.Phase.SCAN_360, ZebraViewModel.Phase.SELECT_AREA, ZebraViewModel.Phase.DETECT_GROUP -> "Step 1 of 2 · Horizon scan"
        ZebraViewModel.Phase.TRACK_INDIVIDUAL -> "Step 2 of 2 · Visiting each track"
        ZebraViewModel.Phase.DONE -> "Done"
    } else when (p) {
        ZebraViewModel.Phase.IDLE -> "Ready"
        ZebraViewModel.Phase.SCAN_360 -> "Step 1 of 4 · Horizon scan"
        ZebraViewModel.Phase.SELECT_AREA -> "Step 2 of 4 · Choosing the area"
        ZebraViewModel.Phase.DETECT_GROUP -> "Step 3 of 4 · Watching the group"
        ZebraViewModel.Phase.TRACK_INDIVIDUAL -> "Step 4 of 4 · Following individuals"
        ZebraViewModel.Phase.DONE -> "Done"
    }

@Composable
fun MainScreen(vm: ZebraViewModel, ui: ZebraViewModel.UiState, settings: ZebraViewModel.Settings, dwarf: DwarfClient.Status, onOpenSessions: () -> Unit) {
    val frame by vm.frame.collectAsStateWithLifecycle()
    var showSettings by remember { mutableStateOf(false) }
    val now by produceState(SystemClock.elapsedRealtime()) { while (true) { value = SystemClock.elapsedRealtime(); delay(250) } }
    val idle = ui.phase == ZebraViewModel.Phase.IDLE

    Box(Modifier.fillMaxSize().background(Bg)) {
        VideoWithOverlay(frame, ui.tracks, Modifier.fillMaxSize(), showHorizon = settings.showHorizonLine)

        // top-left: one quiet status chip
        Row(Modifier.align(Alignment.TopStart).padding(14.dp).clip(RoundedCornerShape(50)).background(Veil).padding(horizontal = 14.dp, vertical = 8.dp),
            verticalAlignment = Alignment.CenterVertically) {
            val phone = settings.source == ZebraViewModel.Source.PHONE
            val dot = if (phone) Sand else if (dwarf.connected) Sage else Rec
            Box(Modifier.size(8.dp).clip(CircleShape).background(dot))
            Spacer(Modifier.width(8.dp))
            val label = when {
                phone -> "Phone camera"
                dwarf.connected -> "DWARF connected"
                dwarf.connecting -> "Reconnecting…"
                else -> "DWARF disconnected"
            }
            Text(label, color = Ink, fontFamily = Sans, fontSize = 13.sp)
            if (!phone && dwarf.battery != null) Meta("${dwarf.battery} %", if (dwarf.battery!! < 15) Sand else Muted)
            Meta(String.format("%.0f fps", ui.inferenceFps))
            if (!ui.detectorReady) Meta("model missing", Sand)
            if (ui.recording) {
                val t = rememberInfiniteTransition(label = "rec")
                val a by t.animateFloat(0.35f, 1f, infiniteRepeatable(tween(800), RepeatMode.Reverse), label = "recA")
                Spacer(Modifier.width(12.dp))
                Box(Modifier.size(7.dp).clip(CircleShape).background(Rec.copy(alpha = a)))
                Spacer(Modifier.width(6.dp))
                Text("Recording", color = Ink.copy(alpha = 0.85f), fontFamily = Sans, fontSize = 13.sp)
            }
        }

        // top-right: scan gauge
        if (ui.phase == ZebraViewModel.Phase.SCAN_360 || ui.phase == ZebraViewModel.Phase.SELECT_AREA || (ui.scanDone && !idle)) {
            Box(Modifier.align(Alignment.TopEnd).padding(14.dp).clip(CircleShape).background(Veil).padding(8.dp)) {
                ScanGauge(ui, Modifier.size(92.dp))
            }
        }

        // bottom-left: what I'm doing right now
        Column(Modifier.align(Alignment.BottomStart).padding(start = 14.dp, bottom = 14.dp, end = 360.dp)
            .clip(RoundedCornerShape(20.dp)).background(Veil).padding(horizontal = 18.dp, vertical = 12.dp)) {
            if (ui.warning != null && now - ui.warningTMs < 7000) {
                Text(ui.warning!!, color = Sand, fontFamily = Sans, fontSize = 13.sp, lineHeight = 17.sp, modifier = Modifier.padding(bottom = 6.dp))
            }
            Text(stepLabel(ui.phase, settings.protocol), color = if (idle) Muted else Coral, fontFamily = Sans, fontSize = 12.sp, fontWeight = FontWeight.Medium)
            Spacer(Modifier.height(2.dp))
            Text(ui.phaseText, color = Ink, fontFamily = Sans, fontSize = 16.sp, lineHeight = 21.sp)
        }

        // bottom-right: actions
        Row(Modifier.align(Alignment.BottomEnd).padding(14.dp), verticalAlignment = Alignment.CenterVertically) {
            GhostButton("Settings") { showSettings = !showSettings }
            Spacer(Modifier.width(8.dp))
            if (!idle && ui.phase != ZebraViewModel.Phase.DONE) {
                GhostButton("Skip step") { vm.skip() }
                Spacer(Modifier.width(8.dp))
            }
            if (idle) PrimaryButton("Start") { vm.startOrReset() } else GhostButton("Stop", accent = true) { vm.startOrReset() }
        }

        if (ui.phase == ZebraViewModel.Phase.DONE && ui.summary != null) DoneOverlay(vm, ui, Modifier.align(Alignment.Center))

        AnimatedVisibility(visible = showSettings, enter = slideInHorizontally { it }, exit = slideOutHorizontally { it }, modifier = Modifier.align(Alignment.CenterEnd)) {
            SettingsSheet(vm, settings, ui, dwarf, onClose = { showSettings = false }, onOpenSessions = onOpenSessions)
        }
    }
}

@Composable
fun Meta(text: String, color: Color = Muted) {
    Spacer(Modifier.width(10.dp))
    Text("·", color = Muted.copy(alpha = 0.6f), fontFamily = Sans, fontSize = 13.sp)
    Spacer(Modifier.width(10.dp))
    Text(text, color = color, fontFamily = Sans, fontSize = 13.sp)
}

@Composable
fun VideoWithOverlay(frame: DwarfClient.Frame?, tracks: List<ByteTracker.Output>, modifier: Modifier, showHorizon: Boolean = false) {
    val measurer = rememberTextMeasurer()
    val labelStyle = TextStyle(fontFamily = Sans, fontSize = 12.sp, fontWeight = FontWeight.Medium, color = Bg)
    Canvas(modifier) {
        val bmp = frame?.bitmap ?: return@Canvas
        if (bmp.isRecycled) return@Canvas
        val scale = min(size.width / bmp.width, size.height / bmp.height)
        val dw = bmp.width * scale; val dh = bmp.height * scale
        val ox = (size.width - dw) / 2f; val oy = (size.height - dh) / 2f
        drawImage(bmp.asImageBitmap(), srcSize = IntSize(bmp.width, bmp.height), dstOffset = IntOffset(ox.roundToInt(), oy.roundToInt()), dstSize = IntSize(dw.roundToInt(), dh.roundToInt()))
        if (showHorizon) {
            // optical axis: on a level tripod the camera is horizontal when the horizon sits on this line
            drawLine(Ink.copy(alpha = 0.7f), Offset(ox, oy + dh / 2f), Offset(ox + dw, oy + dh / 2f), strokeWidth = 1.5f,
                pathEffect = androidx.compose.ui.graphics.PathEffect.dashPathEffect(floatArrayOf(14f, 10f)))
        }
        for (t in tracks) {
            val col = TrackPalette[t.id % TrackPalette.size]
            val x = ox + t.x * dw; val y = oy + t.y * dh; val w = t.w * dw; val h = t.h * dh
            val r = androidx.compose.ui.geometry.CornerRadius(10f, 10f)
            drawRoundRect(col, topLeft = Offset(x, y), size = Size(w, h), cornerRadius = r, style = Stroke(width = 2.5f))
            val layout = measurer.measure(String.format("#%d  %.0f %%", t.id, t.conf * 100), labelStyle)
            val lh = layout.size.height + 6f
            val ly = (y - lh - 4f).coerceAtLeast(0f)
            drawRoundRect(col, topLeft = Offset(x, ly), size = Size(layout.size.width + 16f, lh), cornerRadius = androidx.compose.ui.geometry.CornerRadius(lh / 2, lh / 2))
            drawText(layout, topLeft = Offset(x + 8f, ly + 3f))
        }
    }
}

@Composable
fun ScanGauge(ui: ZebraViewModel.UiState, modifier: Modifier) {
    val measurer = rememberTextMeasurer()
    val style = TextStyle(fontFamily = Serif, fontSize = 18.sp, color = Ink)
    val bins = ui.scanBins
    val maxBin = bins.maxOrNull()?.takeIf { it > 0f } ?: 1f
    Canvas(modifier) {
        val stroke = 4f
        val r = size.minDimension / 2 - stroke
        val c = Offset(size.width / 2, size.height / 2)
        drawCircle(Hairline, radius = r, center = c, style = Stroke(stroke))
        val n = bins.size
        for (i in 0 until n) {
            val v = bins[i] / maxBin
            if (v <= 0f) continue
            val am = Math.toRadians(-90.0 + (i + 0.5) * 360.0 / n)
            val inner = r - stroke - 3f; val outer = inner - 14f * v
            drawLine(Coral.copy(alpha = 0.3f + 0.7f * v), Offset(c.x + inner * Math.cos(am).toFloat(), c.y + inner * Math.sin(am).toFloat()),
                Offset(c.x + outer * Math.cos(am).toFloat(), c.y + outer * Math.sin(am).toFloat()), strokeWidth = 3f, cap = StrokeCap.Round)
        }
        val sweep = ui.panDeg.toFloat().coerceIn(0f, 360f)
        drawArc(Coral, startAngle = -90f, sweepAngle = sweep, useCenter = false, topLeft = Offset(c.x - r, c.y - r), size = Size(2 * r, 2 * r), style = Stroke(stroke, cap = StrokeCap.Round))
        ui.selectedCenterDeg?.let { sc ->
            val w = ui.selectedWidthDeg.toFloat()
            drawArc(Sand, startAngle = -90f + sc.toFloat() - w / 2, sweepAngle = w, useCenter = false, topLeft = Offset(c.x - r, c.y - r), size = Size(2 * r, 2 * r), style = Stroke(stroke + 4f, cap = StrokeCap.Round))
        }
        val layout = measurer.measure("${ui.panDeg.roundToInt()}°", style)
        drawText(layout, topLeft = Offset(c.x - layout.size.width / 2f, c.y - layout.size.height / 2f))
    }
}

@Composable
fun DoneOverlay(vm: ZebraViewModel, ui: ZebraViewModel.UiState, modifier: Modifier) {
    val s = ui.summary ?: return
    Column(modifier.width(380.dp).clip(RoundedCornerShape(28.dp)).background(Surface).border(1.dp, Hairline, RoundedCornerShape(28.dp)).padding(28.dp)) {
        Text("Session complete", color = Ink, fontFamily = Serif, fontSize = 26.sp)
        Spacer(Modifier.height(16.dp))
        val files = s.optJSONObject("file_sizes")
        val total = files?.keys()?.asSequence()?.sumOf { files.optLong(it) } ?: 0L
        SummaryLine("Duration", String.format("%.0f s", s.optDouble("duration_s", 0.0)))
        SummaryLine("Individuals followed", s.optInt("individuals_tracked", 0).toString())
        SummaryLine("Video frames", s.optLong("video_frames", 0).toString())
        SummaryLine("Size", String.format("%.1f MB", total / 1e6))
        val td = s.optJSONObject("track_duration_s")
        if (td != null) for (k in td.keys()) SummaryLine("Individual #$k", String.format("%.0f s", td.optDouble(k)))
        Text(ui.sessionDir ?: "", color = Muted, fontFamily = Sans, fontSize = 11.sp, modifier = Modifier.padding(top = 10.dp))
        Spacer(Modifier.height(20.dp))
        PrimaryButton("Start over", Modifier.fillMaxWidth()) { vm.restart() }
    }
}

@Composable
fun SummaryLine(k: String, v: String) {
    Row(Modifier.fillMaxWidth().padding(vertical = 5.dp), horizontalArrangement = Arrangement.SpaceBetween) {
        Text(k, color = Muted, fontFamily = Sans, fontSize = 14.sp)
        Text(v, color = Ink, fontFamily = Sans, fontSize = 14.sp, fontWeight = FontWeight.Medium)
    }
}

// ---------------------------------------------------------------- controls

@Composable
fun PrimaryButton(label: String, modifier: Modifier = Modifier, onClick: () -> Unit) {
    Box(modifier.height(48.dp).clip(RoundedCornerShape(50)).background(Coral).clickable(onClick = onClick).padding(horizontal = 26.dp),
        contentAlignment = Alignment.Center) {
        Text(label, color = Color(0xFF1A1917), fontFamily = Sans, fontSize = 15.sp, fontWeight = FontWeight.SemiBold)
    }
}

@Composable
fun GhostButton(label: String, accent: Boolean = false, modifier: Modifier = Modifier, onClick: () -> Unit) {
    Box(modifier.height(48.dp).clip(RoundedCornerShape(50)).background(Veil).border(1.dp, if (accent) Coral else Hairline, RoundedCornerShape(50))
        .clickable(onClick = onClick).padding(horizontal = 22.dp), contentAlignment = Alignment.Center) {
        Text(label, color = if (accent) Coral else Ink, fontFamily = Sans, fontSize = 15.sp, fontWeight = FontWeight.Medium)
    }
}

@Composable
fun SettingsSheet(vm: ZebraViewModel, s: ZebraViewModel.Settings, ui: ZebraViewModel.UiState, dwarf: DwarfClient.Status, onClose: () -> Unit, onOpenSessions: () -> Unit) {
    Column(
        Modifier.fillMaxHeight().width(420.dp).clip(RoundedCornerShape(topStart = 28.dp, bottomStart = 28.dp)).background(Surface)
            .padding(horizontal = 24.dp, vertical = 20.dp).verticalScroll(rememberScrollState()),
    ) {
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
            Text("Settings", color = Ink, fontFamily = Serif, fontSize = 26.sp)
            Text("Close", color = Muted, fontFamily = Sans, fontSize = 14.sp, modifier = Modifier.clip(RoundedCornerShape(50)).clickable(onClick = onClose).padding(horizontal = 12.dp, vertical = 6.dp))
        }
        Text("Detection and tracking settings apply right away, the rest at the next Start.", color = Muted, fontFamily = Sans, fontSize = 12.sp, lineHeight = 16.sp)

        Section("Protocol")
        Label("What to do after the scan")
        Spacer(Modifier.height(8.dp))
        Row {
            Choice("Busiest area", s.protocol == ZebraViewModel.Protocol.DENSEST_AREA) { vm.updateSettings { it.copy(protocol = ZebraViewModel.Protocol.DENSEST_AREA) } }
            Spacer(Modifier.width(8.dp))
            Choice("Visit every track", s.protocol == ZebraViewModel.Protocol.VISIT_TRACKS) { vm.updateSettings { it.copy(protocol = ZebraViewModel.Protocol.VISIT_TRACKS) } }
        }
        Spacer(Modifier.height(6.dp))
        Text(if (s.protocol == ZebraViewModel.Protocol.DENSEST_AREA)
                "Turn to the area with the most tracks, watch the group, then follow each individual."
            else "Go to the average position of every track seen during the scan, centre it, then follow it.",
            color = Muted, fontFamily = Sans, fontSize = 12.sp, lineHeight = 16.sp)

        Section("Telescope")
        SwitchRow("Use the DWARF", if (s.source == ZebraViewModel.Source.DWARF) "otherwise the phone camera" else "using the phone camera now", s.source == ZebraViewModel.Source.DWARF) {
            vm.setSource(if (it) ZebraViewModel.Source.DWARF else ZebraViewModel.Source.PHONE)
        }
        Row(Modifier.fillMaxWidth().padding(vertical = 8.dp), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
            Label("DWARF address", "dwarfIp")
            Text(s.dwarfIp, color = Coral, fontFamily = Sans, fontSize = 14.sp, modifier = Modifier.clip(RoundedCornerShape(8.dp)).clickable { vm.showConnectScreen(); onClose() }.padding(6.dp))
        }
        Row(Modifier.fillMaxWidth().padding(vertical = 8.dp), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
            Label("Pan motor", "panMotorId · DWARF 3: 1 = pan, 2 = tilt")
            Row { Choice("1", s.panMotorId == 1) { vm.updateSettings { it.copy(panMotorId = 1) } }; Spacer(Modifier.width(6.dp)); Choice("2", s.panMotorId == 2) { vm.updateSettings { it.copy(panMotorId = 2) } } }
        }
        SwitchRow("Show the horizon line", "level tripod: the horizon should sit on the line", s.showHorizonLine) { c -> vm.updateSettings { it.copy(showHorizonLine = c) } }
        SettingSlider("Wide camera field of view", "wideHFovDeg", s.wideHFovDeg, 20f..90f, "%.1f°") { v -> vm.updateSettings { it.copy(wideHFovDeg = v) } }

        Section("Horizon scan")
        SettingSlider("Scan speed", "scanSpeedDegPerSec", s.scanSpeedDegPerSec, 2f..30f, "%.0f °/s") { v -> vm.updateSettings { it.copy(scanSpeedDegPerSec = v.roundToInt().toFloat()) } }
        SettingSlider("Histogram bin width", "scanBinDeg", s.scanBinDeg, 2f..15f, "%.0f°") { v -> vm.updateSettings { it.copy(scanBinDeg = v.roundToInt().toFloat()) } }
        SettingSlider("Area width", "workingAreaDeg · busiest-area protocol", s.workingAreaDeg, 5f..40f, "%.0f°") { v -> vm.updateSettings { it.copy(workingAreaDeg = v.roundToInt().toFloat()) } }
        SettingSlider("Wait before scanning again", "rescanDelaySec", s.rescanDelaySec, 5f..300f, "%.0f s") { v -> vm.updateSettings { it.copy(rescanDelaySec = v.roundToInt().toFloat()) } }

        Section("Detection")
        Label("Targets", "what the model should look for")
        Spacer(Modifier.height(8.dp))
        Row {
            // at least one target stays selected
            val n = listOf(s.targetAnimals, s.targetPeople, s.targetVehicles).count { it }
            Choice("Animals", s.targetAnimals) { if (!s.targetAnimals || n > 1) vm.updateSettings { it.copy(targetAnimals = !it.targetAnimals) } }
            Spacer(Modifier.width(8.dp))
            Choice("People", s.targetPeople) { if (!s.targetPeople || n > 1) vm.updateSettings { it.copy(targetPeople = !it.targetPeople) } }
            Spacer(Modifier.width(8.dp))
            Choice("Vehicles", s.targetVehicles) { if (!s.targetVehicles || n > 1) vm.updateSettings { it.copy(targetVehicles = !it.targetVehicles) } }
        }
        Spacer(Modifier.height(8.dp))
        SettingSlider("Minimum confidence", "detectionThreshold", s.detectionThreshold, 0.10f..0.90f, "%.2f") { v -> vm.updateSettings { it.copy(detectionThreshold = (v * 100).roundToInt() / 100f) } }
        Row(Modifier.fillMaxWidth().padding(vertical = 8.dp), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
            Label("Model input size", "inputSizePx · smaller is faster")
            Row { for (sz in listOf(320, 416, 640)) { Spacer(Modifier.width(6.dp)); Choice(sz.toString(), s.inputSizePx == sz) { vm.updateSettings { it.copy(inputSizePx = sz) } } } }
        }
        SettingSlider("Analysed frames per second (max)", "maxFps", s.maxFps, 2f..15f, "%.0f") { v -> vm.updateSettings { it.copy(maxFps = v.roundToInt().toFloat()) } }

        Section("Tracking (ByteTrack)")
        SettingSlider("High-confidence threshold", "trackThresh", s.trackThresh, 0.2f..0.9f, "%.2f") { v -> vm.updateSettings { it.copy(trackThresh = (v * 100).roundToInt() / 100f) } }
        SettingSlider("Matching tolerance", "matchThresh · max cost 1 − IoU", s.matchThresh, 0.5f..0.95f, "%.2f") { v -> vm.updateSettings { it.copy(matchThresh = (v * 100).roundToInt() / 100f) } }
        SettingSlider("Memory of a lost track", "trackBufferFrames · in analysed frames", s.trackBufferFrames, 5f..120f, "%.0f") { v -> vm.updateSettings { it.copy(trackBufferFrames = v.roundToInt().toFloat()) } }

        Section("Group and individuals")
        SettingSlider("Group watching time", "groupWindowSec", s.groupWindowSec, 3f..60f, "%.0f s") { v -> vm.updateSettings { it.copy(groupWindowSec = v.roundToInt().toFloat()) } }
        SettingSlider("Time following each individual", "trackDurationSec", s.trackDurationSec, 10f..600f, "%.0f s") { v -> vm.updateSettings { it.copy(trackDurationSec = v.roundToInt().toFloat()) } }
        SettingSlider("Give up after losing sight for", "lostTimeoutSec", s.lostTimeoutSec, 1f..30f, "%.0f s") { v -> vm.updateSettings { it.copy(lostTimeoutSec = v.roundToInt().toFloat()) } }
        SettingSlider("Maximum individuals", "maxIndividuals", s.maxIndividuals, 1f..20f, "%.0f") { v -> vm.updateSettings { it.copy(maxIndividuals = v.roundToInt().toFloat()) } }

        Section("Recording")
        SwitchRow("Record video", "recordVideo · without the boxes", s.recordVideo) { c -> vm.updateSettings { it.copy(recordVideo = c) } }
        SettingSlider("Video frames per second", "videoFps", s.videoFps, 10f..30f, "%.0f") { v -> vm.updateSettings { it.copy(videoFps = v.roundToInt().toFloat()) } }
        Spacer(Modifier.height(12.dp))
        GhostButton("Open the sessions folder", modifier = Modifier.fillMaxWidth()) { onOpenSessions() }
        Spacer(Modifier.height(8.dp))
        GhostButton("Reset to defaults", modifier = Modifier.fillMaxWidth()) { vm.resetSettings() }

        Section("Technical info")
        Text("Model ${ui.modelName.ifEmpty { "missing" }} on ${ui.backend.ifEmpty { "?" }}, ${ui.inferenceMs} ms per frame", color = Muted, fontFamily = Sans, fontSize = 12.sp)
        Text(String.format("%s stream: %.0f fps", dwarf.streaming?.name?.lowercase() ?: "no", dwarf.streamFps), color = Muted, fontFamily = Sans, fontSize = 12.sp)
        Spacer(Modifier.height(24.dp))
    }
}

@Composable
fun Section(title: String) {
    Spacer(Modifier.height(22.dp))
    Text(title, color = Coral, fontFamily = Sans, fontSize = 13.sp, fontWeight = FontWeight.SemiBold)
    Spacer(Modifier.height(4.dp))
    Box(Modifier.fillMaxWidth().height(1.dp).background(Hairline))
    Spacer(Modifier.height(6.dp))
}

@Composable
fun Label(title: String, hint: String? = null) {
    Column {
        Text(title, color = Ink, fontFamily = Sans, fontSize = 14.sp)
        if (hint != null) Text(hint, color = Muted, fontFamily = Sans, fontSize = 11.sp)
    }
}

@Composable
fun SwitchRow(title: String, hint: String?, checked: Boolean, onChange: (Boolean) -> Unit) {
    Row(Modifier.fillMaxWidth().padding(vertical = 6.dp), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
        Box(Modifier.weight(1f)) { Label(title, hint) }
        Switch(checked = checked, onCheckedChange = onChange, colors = switchColors())
    }
}

@Composable
fun Choice(label: String, selected: Boolean, onClick: () -> Unit) {
    Box(Modifier.clip(RoundedCornerShape(50)).background(if (selected) CoralSoft else Color.Transparent)
        .border(1.dp, if (selected) Coral else Hairline, RoundedCornerShape(50)).clickable(onClick = onClick).padding(horizontal = 14.dp, vertical = 7.dp)) {
        Text(label, color = if (selected) Coral else Ink, fontFamily = Sans, fontSize = 13.sp, fontWeight = if (selected) FontWeight.Medium else FontWeight.Normal)
    }
}

@Composable
fun SettingSlider(label: String, hint: String, value: Float, range: ClosedFloatingPointRange<Float>, fmt: String, onChange: (Float) -> Unit) {
    var local by remember(value) { mutableStateOf(value) }
    Column(Modifier.fillMaxWidth().padding(top = 8.dp)) {
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.Bottom) {
            Box(Modifier.weight(1f)) { Label(label, hint) }
            Text(String.format(fmt, local), color = Coral, fontFamily = Sans, fontSize = 14.sp, fontWeight = FontWeight.Medium)
        }
        Slider(value = local, onValueChange = { local = it }, onValueChangeFinished = { onChange(local) }, valueRange = range,
            colors = SliderDefaults.colors(thumbColor = Coral, activeTrackColor = Coral, inactiveTrackColor = Hairline), modifier = Modifier.height(30.dp))
    }
}

@Composable
fun switchColors() = SwitchDefaults.colors(checkedThumbColor = Ink, checkedTrackColor = Coral, checkedBorderColor = Coral,
    uncheckedThumbColor = Muted, uncheckedTrackColor = Color.Transparent, uncheckedBorderColor = Hairline)
