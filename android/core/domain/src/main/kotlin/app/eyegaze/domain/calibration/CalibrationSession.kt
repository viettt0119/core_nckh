package app.eyegaze.domain.calibration

import app.eyegaze.domain.gaze.CalibratedMapper
import app.eyegaze.domain.gaze.calibrationFeatures
import app.eyegaze.domain.geometry.ScreenCm
import app.eyegaze.domain.geometry.ScreenGeometry
import app.eyegaze.domain.geometry.ScreenPoint
import app.eyegaze.domain.pipeline.FaceGaze
import kotlin.math.hypot
import kotlin.random.Random

/** Parameters of the on-device calibration (ADR-0007). */
public data class CalibrationConfig(
    val rounds: Int = 3,
    val margin: Double = 0.1,
    val settleMs: Long = 500,
    val collectMs: Long = 1_000,
    val minSamplesPerTarget: Int = 6,
    val maxRetriesPerTarget: Int = 2,
    val maxBlink: Double = 0.5,
    val maxAcceptedErrorCm: Double = 3.0,
    val validationPoints: List<ScreenPoint> = DEFAULT_VALIDATION_POINTS,
    val seed: Long = 0,
) {
    init {
        require(rounds in 1..10) { "rounds must be in 1..10" }
        require(margin in 0.0..0.4) { "margin must be in [0, 0.4]" }
        require(settleMs >= 0 && collectMs > 0) { "durations must be positive" }
        require(minSamplesPerTarget >= 1 && maxRetriesPerTarget >= 0) { "invalid sample/retry limits" }
        require(validationPoints.isNotEmpty()) { "need at least one validation point" }
    }

    public companion object {
        /** Off the calibration grid on purpose, so validation measures generalization, not memorization. */
        public val DEFAULT_VALIDATION_POINTS: List<ScreenPoint> =
            listOf(
                ScreenPoint(0.3, 0.3),
                ScreenPoint(0.7, 0.3),
                ScreenPoint(0.5, 0.55),
                ScreenPoint(0.3, 0.8),
                ScreenPoint(0.7, 0.8),
            )
    }
}

/** One dot to look at. [group] identifies the calibration position (0..8) for leave-one-target-out CV. */
public data class CalibrationTarget(
    val group: Int,
    val point: ScreenPoint,
    val validation: Boolean,
)

public object CalibrationPlan {
    /** 3×3 grid × [CalibrationConfig.rounds], each round in a new random order. */
    public fun calibrationTargets(config: CalibrationConfig): List<CalibrationTarget> {
        val coords = listOf(config.margin, 0.5, 1.0 - config.margin)
        val grid = coords.flatMap { y -> coords.map { x -> ScreenPoint(x, y) } }
        val random = Random(config.seed)
        return (0 until config.rounds).flatMap {
            grid.indices.shuffled(random).map { g -> CalibrationTarget(g, grid[g], validation = false) }
        }
    }

    public fun validationTargets(config: CalibrationConfig): List<CalibrationTarget> =
        config.validationPoints.mapIndexed { i, p -> CalibrationTarget(i, p, validation = true) }
}

public data class PointError(
    val point: ScreenPoint,
    val calibratedCm: Double,
    val uncalibratedCm: Double,
    val samples: Int,
)

public data class CalibrationOutcome(
    val model: RidgeModel,
    /** Leave-one-target-out CV error on the calibration data (cm). */
    val cvErrorCm: Double,
    /** Mean error on the validation points with the new calibration (cm) — the number shown to the user. */
    val validationErrorCm: Double,
    /** Same validation frames mapped without calibration (cm), to show what calibration bought. */
    val uncalibratedErrorCm: Double,
    val perPoint: List<PointError>,
    val calibrationSamples: Int,
    val accepted: Boolean,
)

public sealed interface CalibrationProgress {
    /** Looking at [target]; [progress] runs 0→1 over settle + collect. */
    public data class Running(
        val target: CalibrationTarget,
        val number: Int,
        val total: Int,
        val progress: Double,
        val collecting: Boolean,
        val faceVisible: Boolean,
    ) : CalibrationProgress

    public data class Done(
        val outcome: CalibrationOutcome,
    ) : CalibrationProgress

    public data class Failed(
        val reason: String,
    ) : CalibrationProgress
}

/**
 * Drives a calibration from camera frames: for each target, wait [CalibrationConfig.settleMs] for the eyes to
 * land, then collect frames with a visible face and open eyes for [CalibrationConfig.collectMs]. Targets with
 * too few frames are repeated (up to [CalibrationConfig.maxRetriesPerTarget]). Then fit a σ-weighted ridge
 * model in screen cm and measure it on validation points it has never seen. Pure and single-threaded.
 */
public class CalibrationSession(
    private val config: CalibrationConfig,
    private val screen: ScreenGeometry,
) {
    private val queue = ArrayDeque(CalibrationPlan.calibrationTargets(config))
    private var total = queue.size
    private var done = 0
    private val retries = mutableMapOf<CalibrationTarget, Int>()
    private var targetStart: Long? = null
    private var targetSamples = 0

    private val features = mutableListOf<DoubleArray>()
    private val targetsCm = mutableListOf<DoubleArray>()
    private val groups = mutableListOf<Int>()
    private val logVars = mutableListOf<DoubleArray>()

    private var model: RidgeModel? = null
    private var mapper: CalibratedMapper? = null
    private val validationErrors = mutableMapOf<CalibrationTarget, MutableList<Pair<Double, Double>>>()

    public var progress: CalibrationProgress = running(queue.first(), 0.0, faceVisible = true)
        private set

    public fun onFrame(
        timeMs: Long,
        face: FaceGaze?,
    ): CalibrationProgress {
        val target = (progress as? CalibrationProgress.Running)?.target ?: return progress
        val start = targetStart ?: timeMs.also { targetStart = it }
        val elapsed = timeMs - start
        val collecting = elapsed >= config.settleMs
        if (collecting &&
            elapsed < config.settleMs + config.collectMs &&
            face != null &&
            !face.eyesClosing(config.maxBlink)
        ) {
            record(target, face)
            targetSamples++
        }
        if (elapsed >= config.settleMs + config.collectMs) {
            progress = finishTarget(target)
            return progress
        }
        val fraction = (elapsed.toDouble() / (config.settleMs + config.collectMs)).coerceIn(0.0, 1.0)
        progress = running(target, fraction, face != null, collecting)
        return progress
    }

    private fun record(
        target: CalibrationTarget,
        face: FaceGaze,
    ) {
        val targetCm = screen.toScreenCm(target.point)
        if (!target.validation) {
            features += calibrationFeatures(face.prediction, face.pose)
            targetsCm += doubleArrayOf(targetCm.x, targetCm.y)
            groups += target.group
            logVars += face.prediction.logVar.copyOf()
        } else {
            val calibrated = checkNotNull(mapper).mapCm(face.prediction, face.pose)
            val uncalibrated = screen.toScreenCm(screen.cameraCmToScreen(face.prediction.gazeCm))
            validationErrors.getOrPut(target) { mutableListOf() } +=
                distance(calibrated, targetCm) to distance(uncalibrated, targetCm)
        }
    }

    private fun finishTarget(target: CalibrationTarget): CalibrationProgress {
        queue.removeFirst()
        done++
        if (targetSamples < config.minSamplesPerTarget) {
            val used = retries.getOrDefault(target, 0)
            if (used < config.maxRetriesPerTarget) {
                retries[target] = used + 1
                queue.addLast(target)
                total++
            }
        }
        targetStart = null
        targetSamples = 0
        if (queue.isNotEmpty()) return running(queue.first(), 0.0, faceVisible = true)
        return if (!target.validation) fitThenValidate() else conclude()
    }

    private fun fitThenValidate(): CalibrationProgress {
        val perGroup = groups.groupingBy { it }.eachCount()
        val missing = (0 until 9).filter { perGroup.getOrDefault(it, 0) < config.minSamplesPerTarget }
        if (missing.isNotEmpty()) {
            return CalibrationProgress.Failed("Not enough frames for calibration points ${missing.map { it + 1 }}")
        }
        val fitted =
            try {
                RidgeCalibrator.fit(
                    features,
                    targetsCm,
                    groups.toIntArray(),
                    sampleWeights = RidgeCalibrator.inverseVarianceWeights(logVars),
                )
            } catch (e: CalibrationException) {
                return CalibrationProgress.Failed(e.message ?: "calibration fit failed")
            }
        model = fitted
        mapper = CalibratedMapper(fitted, screen)
        val validation = CalibrationPlan.validationTargets(config)
        queue.addAll(validation)
        total += validation.size
        return running(queue.first(), 0.0, faceVisible = true)
    }

    private fun conclude(): CalibrationProgress {
        val fitted = checkNotNull(model)
        val perPoint =
            CalibrationPlan.validationTargets(config).mapNotNull { target ->
                val errors =
                    validationErrors[target]?.takeIf { it.size >= config.minSamplesPerTarget } ?: return@mapNotNull null
                PointError(
                    target.point,
                    errors.map { it.first }.average(),
                    errors.map { it.second }.average(),
                    errors.size,
                )
            }
        if (perPoint.isEmpty()) return CalibrationProgress.Failed("Not enough frames on the validation points")
        val validation = perPoint.map { it.calibratedCm }.average()
        return CalibrationProgress.Done(
            CalibrationOutcome(
                model = fitted,
                cvErrorCm = fitted.cvError,
                validationErrorCm = validation,
                uncalibratedErrorCm = perPoint.map { it.uncalibratedCm }.average(),
                perPoint = perPoint,
                calibrationSamples = features.size,
                accepted = validation <= config.maxAcceptedErrorCm,
            ),
        )
    }

    private fun running(
        target: CalibrationTarget,
        fraction: Double,
        faceVisible: Boolean,
        collecting: Boolean = false,
    ) = CalibrationProgress.Running(target, done + 1, total, fraction, collecting, faceVisible)

    private fun distance(
        a: ScreenCm,
        b: ScreenCm,
    ) = hypot(a.x - b.x, a.y - b.y)
}
