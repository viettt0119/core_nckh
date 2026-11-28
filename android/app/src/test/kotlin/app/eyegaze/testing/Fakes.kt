package app.eyegaze.testing

import app.eyegaze.calibration.CalibrationState
import app.eyegaze.calibration.CalibrationStatus
import app.eyegaze.domain.face.HeadPose
import app.eyegaze.domain.gaze.GazePrediction
import app.eyegaze.domain.gaze.ScreenMapper
import app.eyegaze.domain.geometry.GazeCm
import app.eyegaze.domain.geometry.ScreenGeometry
import app.eyegaze.domain.geometry.ScreenPoint
import app.eyegaze.domain.pipeline.CameraFrame
import app.eyegaze.domain.pipeline.FaceGaze
import app.eyegaze.domain.pipeline.GazeFrame
import app.eyegaze.domain.pipeline.PipelineMetrics
import app.eyegaze.domain.profile.ProfileRegistry
import app.eyegaze.domain.profile.ProfileStore
import app.eyegaze.runtime.GazeRuntime
import app.eyegaze.runtime.RuntimeInfo
import kotlinx.coroutines.flow.MutableStateFlow

val TEST_SCREEN: ScreenGeometry = ScreenGeometry.fromDpi(1080, 2340, 400.0, 400.0)

fun testInfo(model: String = "a".repeat(64)) = RuntimeInfo("base", 3, model, "b".repeat(64), "CPU", TEST_SCREEN)

val METRICS = PipelineMetrics(30.0, 10.0, 5.0, 16.0)

fun faceAt(
    point: ScreenPoint,
    gaze: GazeCm = TEST_SCREEN.screenToCameraCm(point),
    blink: Double = 0.05,
): FaceGaze =
    FaceGaze(
        point,
        point,
        0.8,
        true,
        HeadPose(0.0, 0.0, 0.0),
        GazePrediction(gaze, doubleArrayOf(-0.5, -0.5), floatArrayOf(0.1f, 0.2f)),
        blink,
        blink,
    )

/** Scriptable runtime: [next] decides each frame's result from the frame index. */
class FakeRuntime(
    override val info: RuntimeInfo = testInfo(),
    var next: (Int) -> Any = { GazeFrame(it * 33L, null, METRICS) },
) : GazeRuntime {
    var frames = 0
    var appliedMapper: ScreenMapper? = null
    var closed = false

    override fun process(frame: CameraFrame): GazeFrame =
        when (val r = next(frames++)) {
            is Exception -> throw r
            else -> r as GazeFrame
        }

    override fun setMapper(mapper: ScreenMapper) {
        appliedMapper = mapper
    }

    override fun close() {
        closed = true
    }
}

class FakeCalibrationState : CalibrationState {
    override val status = MutableStateFlow(CalibrationStatus())
    var refreshes = 0

    override fun refresh() {
        refreshes++
    }
}

class MemoryProfileStore : ProfileStore {
    var registry = ProfileRegistry()

    override fun load() = registry

    override fun save(registry: ProfileRegistry) {
        this.registry = registry
    }
}
