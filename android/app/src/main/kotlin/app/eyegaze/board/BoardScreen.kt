package app.eyegaze.board

import android.Manifest
import android.content.pm.PackageManager
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import androidx.hilt.navigation.compose.hiltViewModel
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import app.eyegaze.R
import app.eyegaze.aac.SpeechStatus
import app.eyegaze.calibration.CalibrationRoute
import app.eyegaze.domain.aac.AacAction
import app.eyegaze.domain.aac.Cell
import app.eyegaze.domain.interaction.BlinkPhase
import app.eyegaze.profiles.ProfilesRoute
import app.eyegaze.ui.CameraEffect
import java.util.Locale

/** Top-level screens; a tiny state-based navigation is enough for three screens. */
private sealed interface Screen {
    data object Board : Screen

    data object Profiles : Screen

    data class Calibrate(
        val profileId: String,
    ) : Screen
}

@Composable
fun AppRoot() {
    val context = LocalContext.current
    var granted by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED,
        )
    }
    val launcher = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted = it }
    if (!granted) {
        Message(
            title = stringResource(R.string.camera_permission_title),
            body = stringResource(R.string.camera_permission_body),
            action =
                stringResource(
                    R.string.camera_permission_grant,
                ) to { launcher.launch(Manifest.permission.CAMERA) },
        )
        return
    }
    var screenKey by rememberSaveable { mutableStateOf("board") }
    val screen: Screen =
        when {
            screenKey == "profiles" -> Screen.Profiles
            screenKey.startsWith("calibrate:") -> Screen.Calibrate(screenKey.removePrefix("calibrate:"))
            else -> Screen.Board
        }
    when (screen) {
        Screen.Board -> BoardRoute(onOpenProfiles = { screenKey = "profiles" })
        Screen.Profiles -> {
            BackHandler { screenKey = "board" }
            ProfilesRoute(onBack = { screenKey = "board" }, onCalibrate = { id -> screenKey = "calibrate:$id" })
        }
        is Screen.Calibrate -> {
            BackHandler { screenKey = "profiles" }
            CalibrationRoute(profileId = screen.profileId, onClose = { screenKey = "profiles" }, onSaved = {
                screenKey =
                    "board"
            })
        }
    }
}

@Composable
fun BoardRoute(
    onOpenProfiles: () -> Unit,
    viewModel: BoardViewModel = hiltViewModel(),
) {
    val state by viewModel.state.collectAsStateWithLifecycle()
    LaunchedEffect(Unit) { viewModel.onShown() }
    CameraEffect(
        enabled = state is BoardUiState.Ready,
        onFrame = viewModel::onFrame,
        onError = viewModel::onCameraError,
    )
    when (val s = state) {
        BoardUiState.Loading -> Loading()
        is BoardUiState.NoModel ->
            Message(
                stringResource(R.string.no_model_title),
                stringResource(R.string.no_model_body, s.reason),
            )
        is BoardUiState.Failed -> Message(stringResource(R.string.failed_title), s.reason)
        is BoardUiState.Ready -> Board(s, onOpenProfiles)
    }
}

@Composable
private fun Board(
    state: BoardUiState.Ready,
    onOpenProfiles: () -> Unit,
) {
    var showDiagnostics by rememberSaveable { mutableStateOf(false) }
    val selection = state.selection
    val flash = remember { Animatable(0f) }
    LaunchedEffect(state.selectionCount) {
        if (state.selectionCount > 0) {
            flash.snapTo(1f)
            flash.animateTo(0f, tween(durationMillis = 700))
        }
    }
    val colors = MaterialTheme.colorScheme
    val flashColor = if (state.lastSelectionAccepted) colors.tertiary else colors.error
    val board = state.aac.board
    val grid = state.grid
    val face = state.frame?.face
    Box(
        Modifier
            .fillMaxSize()
            .background(Color.White)
            .pointerInput(Unit) { detectTapGestures(onLongPress = { showDiagnostics = !showDiagnostics }) },
    ) {
        // Header and grid use the same split as CellGrid(top = HEADER_FRACTION), so drawn and gaze cells coincide.
        Column(Modifier.fillMaxSize()) {
            Header(state, onOpenProfiles, Modifier.fillMaxWidth().weight(HEADER_FRACTION.toFloat()))
            Column(Modifier.fillMaxWidth().weight((1.0 - HEADER_FRACTION).toFloat())) {
                for (row in 0 until grid.rows) {
                    Row(Modifier.fillMaxWidth().weight(1f)) {
                        for (col in 0 until grid.cols) {
                            val index = row * grid.cols + col
                            CellView(
                                cell = board.cells.getOrNull(index),
                                hovered = selection?.hoverCell == index,
                                locked = selection?.lockedCell == index,
                                blinkProgress =
                                    selection
                                        ?.takeIf { it.lockedCell == index && it.phase != BlinkPhase.TRACKING }
                                        ?.blinkProgress,
                                flash = if (state.lastSelection == index) flash.value else 0f,
                                flashColor = flashColor,
                                modifier = Modifier.weight(1f).fillMaxSize(),
                            )
                        }
                    }
                }
            }
        }
        face?.let { f ->
            // Cursor radius = predicted 1σ at its physical size on this screen (ADR-0011).
            val sigmaPx = (f.sigmaCm * state.info.pxPerCm).toFloat().coerceIn(24f, 240f)
            val cursor = if (f.reliable) colors.primary else colors.error
            Canvas(Modifier.fillMaxSize()) {
                val center =
                    androidx.compose.ui.geometry.Offset(
                        (f.gaze.x * size.width).toFloat(),
                        (
                            f.gaze.y *
                                size.height
                        ).toFloat(),
                    )
                drawCircle(cursor.copy(alpha = 0.18f), radius = sigmaPx, center = center)
                drawCircle(cursor, radius = sigmaPx, center = center, style = Stroke(width = 3f))
                drawCircle(cursor, radius = 8f, center = center)
            }
        }
        Column(
            Modifier.align(Alignment.BottomCenter).padding(16.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            when {
                state.frame != null && face == null -> Banner(stringResource(R.string.no_face), colors.error)
                face?.reliable == false -> Banner(stringResource(R.string.gaze_unreliable), colors.error)
            }
        }
        if (showDiagnostics) Diagnostics(state, Modifier.align(Alignment.TopStart))
    }
}

@Composable
private fun Header(
    state: BoardUiState.Ready,
    onOpenProfiles: () -> Unit,
    modifier: Modifier,
) {
    val aac = state.aac
    Column(
        modifier.background(MaterialTheme.colorScheme.secondary).padding(horizontal = 16.dp, vertical = 8.dp),
        verticalArrangement = Arrangement.Center,
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(
                aac.board.title,
                color = Color.White,
                fontSize = 22.sp,
                fontWeight = FontWeight.SemiBold,
                maxLines = 1,
                modifier = Modifier.weight(1f),
            )
            CalibrationChip(state)
            Spacer(Modifier.width(8.dp))
            OutlinedButton(
                onClick = onOpenProfiles,
            ) { Text(stringResource(R.string.profiles_button), color = Color.White) }
        }
        if (aac.board.showMessage || aac.message.isNotEmpty()) {
            Spacer(Modifier.height(6.dp))
            Text(
                aac.message.ifEmpty { stringResource(R.string.message_placeholder) },
                color = if (aac.message.isEmpty()) Color(0x99FFFFFF) else Color.White,
                fontSize = 26.sp,
                maxLines = 2,
                overflow = TextOverflow.Ellipsis,
                modifier =
                    Modifier
                        .fillMaxWidth()
                        .background(
                            Color(0x33FFFFFF),
                            MaterialTheme.shapes.small,
                        ).padding(8.dp),
            )
        } else {
            Text(stringResource(R.string.hint), color = Color(0xCCFFFFFF), fontSize = 14.sp, maxLines = 2)
        }
        when (state.speech) {
            SpeechStatus.MISSING_VOICE ->
                Text(
                    stringResource(R.string.tts_missing),
                    color = Color(0xFFFFD166),
                    fontSize = 13.sp,
                )
            SpeechStatus.UNAVAILABLE ->
                Text(
                    stringResource(R.string.tts_unavailable),
                    color = Color(0xFFFFD166),
                    fontSize = 13.sp,
                )
            else -> Unit
        }
    }
}

@Composable
private fun CalibrationChip(state: BoardUiState.Ready) {
    val c = state.calibration
    val (text, color) =
        when {
            c.calibrated ->
                stringResource(R.string.calibrated_chip, c.profileName.orEmpty(), c.validationErrorCm ?: 0.0) to
                    Color(0xFF7BE0A6)
            c.stale -> stringResource(R.string.calibration_stale_chip) to Color(0xFFFFD166)
            else -> stringResource(R.string.uncalibrated_chip) to Color(0xFFFFD166)
        }
    Text(
        text,
        color = color,
        fontSize = 13.sp,
        maxLines = 1,
        overflow = TextOverflow.Ellipsis,
        modifier = Modifier.width(150.dp),
    )
}

@Composable
private fun CellView(
    cell: Cell?,
    hovered: Boolean,
    locked: Boolean,
    blinkProgress: Double?,
    flash: Float,
    flashColor: Color,
    modifier: Modifier,
) {
    val primary = MaterialTheme.colorScheme.primary
    val background =
        when {
            cell == null -> Color.Transparent
            flash > 0f -> flashColor.copy(alpha = 0.25f + 0.6f * flash)
            hovered -> primary.copy(alpha = 0.22f)
            else -> Color(0xFFF4F6F9)
        }
    Box(modifier.padding(6.dp), contentAlignment = Alignment.Center) {
        if (cell == null) return@Box
        Box(
            Modifier
                .fillMaxSize()
                .background(background, MaterialTheme.shapes.large)
                .border(
                    if (locked) 5.dp else 1.dp,
                    if (locked) primary else Color(0xFFD5DBE3),
                    MaterialTheme.shapes.large,
                ),
            contentAlignment = Alignment.Center,
        ) {
            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                cell.icon?.let { Text(it, fontSize = 44.sp) }
                Text(
                    cell.label + if (cell.action is AacAction.Navigate) " ›" else "",
                    fontSize = 26.sp,
                    fontWeight = FontWeight.Medium,
                    color = MaterialTheme.colorScheme.secondary,
                    textAlign = TextAlign.Center,
                    modifier = Modifier.padding(horizontal = 8.dp),
                )
            }
            if (blinkProgress != null) {
                CircularProgressIndicator(
                    progress = { blinkProgress.toFloat() },
                    modifier = Modifier.size(132.dp),
                    strokeWidth = 8.dp,
                )
            }
        }
    }
}

@Composable
private fun Diagnostics(
    state: BoardUiState.Ready,
    modifier: Modifier,
) {
    val m = state.frame?.metrics
    val face = state.frame?.face
    val lines =
        listOfNotNull(
            with(state.info) { "model $modelRun @$modelEpoch · $accelerator · spec ${specSha256.take(8)}" },
            m?.let {
                String.format(
                    Locale.US,
                    "%.1f fps · landmarks %.1f ms · gaze %.1f ms · total %.1f ms",
                    it.fps,
                    it.landmarkMs,
                    it.gazeMs,
                    it.totalMs,
                )
            },
            face?.let {
                String.format(
                    Locale.US,
                    "pose pitch %.2f yaw %.2f roll %.2f rad",
                    it.pose.pitch,
                    it.pose.yaw,
                    it.pose.roll,
                )
            },
            face?.let { String.format(Locale.US, "raw gaze %.3f, %.3f", it.rawGaze.x, it.rawGaze.y) },
            face?.let {
                String.format(
                    Locale.US,
                    "sigma %.2f cm · %s",
                    it.sigmaCm,
                    if (it.reliable) "reliable" else "UNRELIABLE",
                )
            },
            state.selection?.let { "phase ${it.phase} · hover ${it.hoverCell} · locked ${it.lockedCell}" },
            "board ${state.aac.board.id} · speech ${state.speech} · calibrated ${state.calibration.calibrated}",
            "frame errors ${state.frameErrors}",
        )
    Column(modifier.padding(12.dp).background(Color(0xCC0B1F33), MaterialTheme.shapes.small).padding(10.dp)) {
        lines.forEach { Text(it, color = Color.White, fontFamily = FontFamily.Monospace, fontSize = 12.sp) }
    }
}

@Composable
internal fun Banner(
    text: String,
    color: Color,
) {
    Text(
        text,
        color = Color.White,
        textAlign = TextAlign.Center,
        modifier =
            Modifier
                .background(
                    color.copy(alpha = 0.9f),
                    MaterialTheme.shapes.medium,
                ).padding(horizontal = 16.dp, vertical = 10.dp),
    )
}

@Composable
private fun Loading() {
    Column(
        Modifier.fillMaxSize(),
        verticalArrangement = Arrangement.Center,
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        CircularProgressIndicator()
        Spacer(Modifier.height(16.dp))
        Text(stringResource(R.string.loading))
    }
}

@Composable
internal fun Message(
    title: String,
    body: String,
    action: Pair<String, () -> Unit>? = null,
    secondary: Pair<String, () -> Unit>? = null,
) {
    Column(
        Modifier.fillMaxSize().background(Color.White).padding(32.dp),
        verticalArrangement = Arrangement.Center,
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Text(title, style = MaterialTheme.typography.headlineSmall, textAlign = TextAlign.Center)
        Spacer(Modifier.height(12.dp))
        Text(body, style = MaterialTheme.typography.bodyLarge, textAlign = TextAlign.Center)
        action?.let { (label, onClick) ->
            Spacer(Modifier.height(24.dp))
            Button(onClick = onClick) { Text(label) }
        }
        secondary?.let { (label, onClick) ->
            Spacer(Modifier.height(8.dp))
            OutlinedButton(onClick = onClick) { Text(label) }
        }
    }
}
