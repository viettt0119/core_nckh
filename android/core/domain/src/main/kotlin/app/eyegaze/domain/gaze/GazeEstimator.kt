package app.eyegaze.domain.gaze

import app.eyegaze.domain.calibration.RidgeModel
import app.eyegaze.domain.face.FaceKeypoints
import app.eyegaze.domain.face.FaceObservation
import app.eyegaze.domain.face.HeadPose
import app.eyegaze.domain.filter.PointFilter
import app.eyegaze.domain.geometry.GazeCm
import app.eyegaze.domain.geometry.ScreenCm
import app.eyegaze.domain.geometry.ScreenGeometry
import app.eyegaze.domain.geometry.ScreenPoint
import app.eyegaze.domain.preprocess.ModelInputs
import app.eyegaze.domain.preprocess.Preprocessor
import app.eyegaze.domain.preprocess.RgbImage
import kotlin.math.exp
import kotlin.math.sqrt

/**
 * Output of the network for one frame (contracts/model_io.v2.json).
 *
 * @property logVar per-axis log-variance of the gaze error in cm² (ADR-0011).
 */
public class GazePrediction(
    public val gazeCm: GazeCm,
    public val logVar: DoubleArray,
    public val embedding: FloatArray,
) {
    init {
        require(logVar.size == 2 && logVar.all { it.isFinite() }) { "logVar must hold 2 finite values" }
    }

    /** Scalar uncertainty in cm: RMS of the per-axis standard deviations (same as `sigma_from_log_var`). */
    public val sigmaCm: Double get() = sqrt((exp(logVar[0]) + exp(logVar[1])) / 2.0)
}

/**
 * How the predicted uncertainty is used at runtime (ADR-0011).
 *
 * @property maxSigmaCm frames above this σ do not move the hover cell (and cannot be selected).
 * @property referenceSigmaCm σ at or below which a frame is smoothed normally; noisier frames are smoothed more.
 * @property minCutoffScale lower bound of the smoothing cutoff scale for very noisy frames.
 */
public data class UncertaintyPolicy(
    val maxSigmaCm: Double = 4.0,
    val referenceSigmaCm: Double = 1.5,
    val minCutoffScale: Double = 0.25,
) {
    init {
        require(maxSigmaCm > 0 && referenceSigmaCm > 0) { "σ thresholds must be positive" }
        require(minCutoffScale > 0 && minCutoffScale <= 1) { "minCutoffScale must be in (0, 1]" }
    }

    public fun isReliable(sigmaCm: Double): Boolean = sigmaCm <= maxSigmaCm

    public fun cutoffScale(sigmaCm: Double): Double = (referenceSigmaCm / sigmaCm).coerceIn(minCutoffScale, 1.0)
}

/** Port implemented by the LiteRT adapter (`:core:ml`). */
public interface GazeModel {
    public val embeddingDim: Int

    public fun predict(inputs: ModelInputs): GazePrediction
}

/**
 * Calibration features, identical to `research/.../evaluate.py::calibration_features`:
 * `[embedding…, gaze_cm.x, gaze_cm.y, pitch, yaw, roll]`.
 */
public fun calibrationFeatures(
    prediction: GazePrediction,
    pose: HeadPose,
): DoubleArray {
    val e = prediction.embedding
    val out = DoubleArray(e.size + 5)
    for (i in e.indices) out[i] = e[i].toDouble()
    out[e.size] = prediction.gazeCm.x
    out[e.size + 1] = prediction.gazeCm.y
    out[e.size + 2] = pose.pitch
    out[e.size + 3] = pose.yaw
    out[e.size + 4] = pose.roll
    return out
}

/** Maps a network prediction to normalized screen coordinates. */
public fun interface ScreenMapper {
    public fun map(
        prediction: GazePrediction,
        pose: HeadPose,
    ): ScreenPoint
}

/** Before calibration: physical geometry only (camera assumed centred above the screen). */
public class UncalibratedMapper(
    private val screen: ScreenGeometry,
) : ScreenMapper {
    override fun map(
        prediction: GazePrediction,
        pose: HeadPose,
    ): ScreenPoint = screen.cameraCmToScreen(prediction.gazeCm)
}

/**
 * After calibration: the per-user ridge model maps features straight to the screen plane in cm (top-left
 * origin), which absorbs this device's camera position; cm keep calibration errors physical and isotropic.
 */
public class CalibratedMapper(
    private val model: RidgeModel,
    private val screen: ScreenGeometry,
) : ScreenMapper {
    init {
        require(model.targetDim == 2) { "Calibration model must predict 2 screen coordinates" }
    }

    public fun mapCm(
        prediction: GazePrediction,
        pose: HeadPose,
    ): ScreenCm {
        val p = model.predict(calibrationFeatures(prediction, pose))
        return ScreenCm(p[0], p[1])
    }

    override fun map(
        prediction: GazePrediction,
        pose: HeadPose,
    ): ScreenPoint = screen.fromScreenCm(mapCm(prediction, pose))
}

public class GazeEstimate(
    public val keypoints: FaceKeypoints,
    public val prediction: GazePrediction,
    public val rawScreen: ScreenPoint,
    public val smoothedScreen: ScreenPoint,
    public val reliable: Boolean,
) {
    public val sigmaCm: Double get() = prediction.sigmaCm
}

/** Frame → preprocessing → network → screen mapping → smoothing. */
public class GazeEstimator(
    private val preprocessor: Preprocessor,
    private val model: GazeModel,
    @Volatile public var mapper: ScreenMapper,
    private val filter: PointFilter = PointFilter(),
    public val uncertainty: UncertaintyPolicy = UncertaintyPolicy(),
) {
    public fun estimate(
        image: RgbImage,
        observation: FaceObservation,
        timeNanos: Long,
    ): GazeEstimate {
        val keypoints = preprocessor.keypoints(observation)
        val prediction = model.predict(preprocessor.process(image, keypoints))
        val raw = mapper.map(prediction, keypoints.pose)
        val sigma = prediction.sigmaCm
        val smoothed = filter.filter(raw, timeNanos, uncertainty.cutoffScale(sigma))
        return GazeEstimate(keypoints, prediction, raw, smoothed, uncertainty.isReliable(sigma))
    }

    /** Call when tracking is interrupted (face lost) so smoothing does not bridge the gap. */
    public fun reset() {
        filter.reset()
    }
}
