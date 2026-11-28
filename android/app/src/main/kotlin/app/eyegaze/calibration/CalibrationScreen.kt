package app.eyegaze.calibration

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import androidx.hilt.navigation.compose.hiltViewModel
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import app.eyegaze.R
import app.eyegaze.board.Banner
import app.eyegaze.board.Message
import app.eyegaze.ui.CameraEffect

/**
 * Full-screen calibration: no header, so the target positions are the same normalized screen coordinates the
 * calibration model maps to (ADR-0007).
 */
@Composable
fun CalibrationRoute(
    profileId: String,
    onClose: () -> Unit,
    onSaved: () -> Unit,
    viewModel: CalibrationViewModel = hiltViewModel(),
) {
    val state by viewModel.state.collectAsStateWithLifecycle()
    LaunchedEffect(profileId) { viewModel.start(profileId) }
    CameraEffect(
        enabled = state is CalibrationUiState.Running || state is CalibrationUiState.Intro,
        onFrame = viewModel::onFrame,
        onError = { viewModel.cancel() },
    )
    val close = {
        viewModel.cancel()
        onClose()
    }
    when (val s = state) {
        CalibrationUiState.Idle -> Unit
        is CalibrationUiState.Intro ->
            Message(
                title = stringResource(R.string.calibration_title, s.profileName),
                body = stringResource(R.string.calibration_intro),
                action = stringResource(R.string.start) to viewModel::begin,
                secondary = stringResource(R.string.cancel) to close,
            )
        is CalibrationUiState.Running -> Target(s)
        is CalibrationUiState.Result -> {
            val o = s.outcome
            Message(
                title = stringResource(if (o.accepted) R.string.calibration_done else R.string.calibration_poor),
                body =
                    stringResource(
                        R.string.calibration_result,
                        o.validationErrorCm,
                        o.uncalibratedErrorCm,
                        o.cvErrorCm,
                        o.calibrationSamples,
                    ),
                action = stringResource(R.string.save) to { viewModel.save(onSaved) },
                secondary = stringResource(R.string.redo) to viewModel::begin,
            )
        }
        is CalibrationUiState.Failed ->
            Message(
                title = stringResource(R.string.calibration_failed),
                body = s.reason,
                action = stringResource(R.string.redo) to viewModel::begin,
                secondary = stringResource(R.string.cancel) to close,
            )
    }
}

@Composable
private fun Target(state: CalibrationUiState.Running) {
    val p = state.progress
    val accent = if (p.collecting) MaterialTheme.colorScheme.tertiary else MaterialTheme.colorScheme.primary
    Box(Modifier.fillMaxSize().background(Color.White)) {
        Canvas(Modifier.fillMaxSize()) {
            val center = Offset((p.target.point.x * size.width).toFloat(), (p.target.point.y * size.height).toFloat())
            // The ring shrinks onto the dot, drawing the eyes to its centre.
            val outer = 70.dp.toPx() * (1f - 0.75f * p.progress.toFloat())
            drawCircle(accent.copy(alpha = 0.2f), radius = outer, center = center)
            drawCircle(accent, radius = outer, center = center, style = Stroke(width = 4.dp.toPx()))
            drawCircle(Color(0xFF0B1F33), radius = 6.dp.toPx(), center = center)
        }
        Text(
            stringResource(
                if (p.target.validation) R.string.calibration_checking else R.string.calibration_point,
                p.number,
                p.total,
            ),
            modifier = Modifier.align(Alignment.TopCenter).padding(16.dp),
            color = Color(0xFF6B7785),
        )
        if (!p.faceVisible) {
            Box(Modifier.align(Alignment.BottomCenter).padding(24.dp)) {
                Banner(stringResource(R.string.no_face), MaterialTheme.colorScheme.error)
            }
        }
    }
}
