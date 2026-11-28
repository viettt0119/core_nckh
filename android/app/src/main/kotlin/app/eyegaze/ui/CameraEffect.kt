package app.eyegaze.ui

import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.remember
import androidx.compose.ui.platform.LocalContext
import androidx.lifecycle.compose.LocalLifecycleOwner
import app.eyegaze.camera.FrontCameraSource
import app.eyegaze.domain.pipeline.CameraFrame
import kotlinx.coroutines.awaitCancellation

/** Streams front-camera frames to [onFrame] while [enabled] and this composable is on screen. */
@Composable
fun CameraEffect(
    enabled: Boolean,
    onFrame: (CameraFrame) -> Unit,
    onError: (Throwable) -> Unit,
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val camera = remember { FrontCameraSource(context.applicationContext) }
    LaunchedEffect(enabled, lifecycleOwner) {
        if (!enabled) return@LaunchedEffect
        val handle =
            try {
                camera.bind(lifecycleOwner, onFrame, onError)
            } catch (e: Exception) {
                onError(e)
                return@LaunchedEffect
            }
        try {
            awaitCancellation()
        } finally {
            handle.close()
        }
    }
}
