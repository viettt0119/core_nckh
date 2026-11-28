package app.eyegaze.domain.pipeline

import app.eyegaze.domain.face.FaceObservation
import app.eyegaze.domain.face.HeadPose
import app.eyegaze.domain.gaze.GazeEstimator
import app.eyegaze.domain.gaze.GazePrediction
import app.eyegaze.domain.gaze.ScreenMapper
import app.eyegaze.domain.geometry.ScreenPoint
import app.eyegaze.domain.interaction.FrameSignal
import app.eyegaze.domain.preprocess.RgbImage

/** One upright, un-mirrored camera frame. */
public class CameraFrame(
    public val image: RgbImage,
    public val timestampNanos: Long,
)

/** Landmarker output for one frame. */
public class FaceDetection(
    public val observation: FaceObservation,
    public val blinkLeft: Double,
    public val blinkRight: Double,
)

/** Port implemented by the MediaPipe adapter (`:core:ml`). */
public fun interface FaceLandmarkerPort {
    public fun detect(frame: CameraFrame): FaceDetection?
}

/** Exponential moving average of a duration in milliseconds. */
public class LatencyTracker(
    private val smoothing: Double = 0.1,
) {
    init {
        require(smoothing in 0.0..1.0 && smoothing > 0.0) { "smoothing must be in (0, 1]" }
    }

    public var averageMs: Double = 0.0
        private set
    private var initialized = false

    public fun record(nanos: Long) {
        val ms = nanos / 1e6
        averageMs = if (initialized) averageMs + smoothing * (ms - averageMs) else ms
        initialized = true
    }
}

public data class PipelineMetrics(
    val fps: Double,
    val landmarkMs: Double,
    val gazeMs: Double,
    val totalMs: Double,
)

/** Gaze estimate for a frame in which a face was found. */
public class FaceGaze(
    /** Smoothed gaze, normalized screen coordinates. */
    public val gaze: ScreenPoint,
    public val rawGaze: ScreenPoint,
    /** Predicted gaze uncertainty in cm (ADR-0011). */
    public val sigmaCm: Double,
    public val reliable: Boolean,
    public val pose: HeadPose,
    /** Raw network output (needed by calibration). */
    public val prediction: GazePrediction,
    public val blinkLeft: Double,
    public val blinkRight: Double,
) {
    /** Either eye noticeably closed: the gaze estimate of this frame is not trustworthy for calibration. */
    public fun eyesClosing(threshold: Double = 0.5): Boolean = maxOf(blinkLeft, blinkRight) > threshold
}

/** Perception result for one camera frame; [face] is null when no face was found. */
public class GazeFrame(
    public val timeMs: Long,
    public val face: FaceGaze?,
    public val metrics: PipelineMetrics,
) {
    /** Input for [app.eyegaze.domain.interaction.GazeSelectionEngine]. */
    public fun toSignal(): FrameSignal =
        face?.let { FrameSignal(timeMs, it.gaze, it.blinkLeft, it.blinkRight, it.reliable) }
            ?: FrameSignal(timeMs, null, 0.0, 0.0)
}

/**
 * Per-frame perception: landmarks → gaze estimate (with uncertainty). Interaction (selection, calibration)
 * is left to the screens, so one pipeline — one loaded model — serves them all.
 * Runs on the camera analysis thread; frames that arrive while it is busy are dropped upstream
 * (CameraX KEEP_ONLY_LATEST), which keeps latency bounded instead of queueing.
 */
public class FramePipeline(
    private val landmarker: FaceLandmarkerPort,
    private val estimator: GazeEstimator,
    private val clockNanos: () -> Long = System::nanoTime,
) {
    private val landmarkLatency = LatencyTracker()
    private val gazeLatency = LatencyTracker()
    private val totalLatency = LatencyTracker()
    private var lastFrameNanos: Long? = null
    private var fps = 0.0

    /** Screen mapping used from the next frame on (uncalibrated or a user's calibration). */
    public var mapper: ScreenMapper
        get() = estimator.mapper
        set(value) {
            estimator.mapper = value
            estimator.reset()
        }

    public fun process(frame: CameraFrame): GazeFrame {
        val start = clockNanos()
        lastFrameNanos?.let { previous ->
            val dt = (frame.timestampNanos - previous) / 1e9
            if (dt > 0) fps = if (fps == 0.0) 1.0 / dt else fps + 0.1 * (1.0 / dt - fps)
        }
        lastFrameNanos = frame.timestampNanos
        val timeMs = frame.timestampNanos / 1_000_000

        val detection = landmarker.detect(frame)
        val afterLandmarks = clockNanos()
        landmarkLatency.record(afterLandmarks - start)

        if (detection == null) {
            estimator.reset()
            totalLatency.record(clockNanos() - start)
            return GazeFrame(timeMs, null, metrics())
        }
        val estimate = estimator.estimate(frame.image, detection.observation, frame.timestampNanos)
        gazeLatency.record(clockNanos() - afterLandmarks)
        totalLatency.record(clockNanos() - start)
        val face =
            FaceGaze(
                gaze = estimate.smoothedScreen,
                rawGaze = estimate.rawScreen,
                sigmaCm = estimate.sigmaCm,
                reliable = estimate.reliable,
                pose = estimate.keypoints.pose,
                prediction = estimate.prediction,
                blinkLeft = detection.blinkLeft,
                blinkRight = detection.blinkRight,
            )
        return GazeFrame(timeMs, face, metrics())
    }

    private fun metrics() =
        PipelineMetrics(fps, landmarkLatency.averageMs, gazeLatency.averageMs, totalLatency.averageMs)
}
