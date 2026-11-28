package app.eyegaze.domain.calibration

import app.eyegaze.domain.face.HeadPose
import app.eyegaze.domain.gaze.GazePrediction
import app.eyegaze.domain.geometry.GazeCm
import app.eyegaze.domain.geometry.ScreenGeometry
import app.eyegaze.domain.geometry.ScreenPoint
import app.eyegaze.domain.pipeline.FaceGaze
import org.junit.jupiter.api.Test
import kotlin.math.hypot
import kotlin.random.Random
import kotlin.test.assertEquals
import kotlin.test.assertIs
import kotlin.test.assertTrue

class CalibrationSessionTest {
    private val screen = ScreenGeometry.fromDpi(1080, 2340, 400.0, 400.0)
    private val bias = GazeCm(1.5, -1.0) // this user's systematic error: |bias| ≈ 1.8 cm

    /**
     * Simulated user: the uncalibrated model is off by [bias] plus a little noise. During the first [lagMs] of
     * a target the eyes are still on the previous target (saccade) — the session must not learn from that.
     */
    private fun run(
        config: CalibrationConfig = CalibrationConfig(seed = 7),
        lagMs: Long = 0,
        face: (target: CalibrationTarget, occurrence: Int, frame: Int) -> Boolean = { _, _, _ -> true },
        blink: (frame: Int) -> Double = { 0.05 },
    ): Pair<CalibrationProgress, CalibrationSession> {
        val session = CalibrationSession(config, screen)
        val rnd = Random(3)
        var t = 0L
        var frame = 0
        var previous = ScreenPoint(0.5, 0.5)
        var current: CalibrationTarget? = null
        var targetStart = 0L
        val occurrences = mutableMapOf<CalibrationTarget, Int>()
        while (frame < 20_000) {
            val running = session.progress as? CalibrationProgress.Running ?: break
            if (running.target != current) {
                current?.let { previous = it.point }
                current = running.target
                targetStart = t
                occurrences[running.target] = occurrences.getOrDefault(running.target, 0) + 1
            }
            val lookingAt = if (t - targetStart < lagMs) previous else running.target.point
            val truth = screen.screenToCameraCm(lookingAt)
            val gaze = GazeCm(truth.x + bias.x + rnd.nextDouble(-0.1, 0.1), truth.y + bias.y + rnd.nextDouble(-0.1, 0.1))
            val prediction = GazePrediction(gaze, doubleArrayOf(-1.0, -1.0), floatArrayOf(rnd.nextFloat(), rnd.nextFloat()))
            val visible = face(running.target, occurrences.getValue(running.target), frame)
            val f =
                if (visible) {
                    FaceGaze(lookingAt, lookingAt, 0.6, true, HeadPose(0.0, 0.0, 0.0), prediction, blink(frame), 0.05)
                } else {
                    null
                }
            session.onFrame(t, f)
            t += 33
            frame++
        }
        return session.progress to session
    }

    @Test
    fun `plan covers the 3x3 grid in every round, shuffled deterministically`() {
        val config = CalibrationConfig(seed = 1)
        val targets = CalibrationPlan.calibrationTargets(config)
        assertEquals(27, targets.size)
        targets.chunked(9).forEach { round -> assertEquals((0 until 9).toSet(), round.map { it.group }.toSet()) }
        assertEquals(targets, CalibrationPlan.calibrationTargets(config))
        assertTrue(targets.all { it.point.x in 0.1..0.9 && it.point.y in 0.1..0.9 })
        assertTrue(CalibrationPlan.validationTargets(config).none { v -> targets.any { it.point == v.point } })
    }

    @Test
    fun `calibration removes the user's bias and is validated on unseen points`() {
        val (result, _) = run()
        val outcome = assertIs<CalibrationProgress.Done>(result).outcome
        assertTrue(outcome.validationErrorCm < 0.3, "validation ${outcome.validationErrorCm}")
        assertEquals(hypot(bias.x, bias.y), outcome.uncalibratedErrorCm, 0.3)
        assertTrue(outcome.accepted)
        assertEquals(5, outcome.perPoint.size)
        assertTrue(outcome.calibrationSamples in 27 * 28..27 * 32, "samples ${outcome.calibrationSamples}")
        assertTrue(outcome.cvErrorCm < 0.3)
    }

    @Test
    fun `frames during the settle period are ignored`() {
        val (result, _) = run(lagMs = 450) // eyes arrive just before the 500 ms settle window ends
        val outcome = assertIs<CalibrationProgress.Done>(result).outcome
        assertTrue(outcome.validationErrorCm < 0.3, "validation ${outcome.validationErrorCm}")
    }

    @Test
    fun `a target without a face is repeated once and calibration still succeeds`() {
        val (result, _) = run(face = { target, occurrence, _ -> !(target.group == 4 && !target.validation && occurrence == 1) })
        assertIs<CalibrationProgress.Done>(result)
    }

    @Test
    fun `a position that never gets frames fails with a clear reason`() {
        val (result, _) = run(face = { target, _, _ -> target.validation || target.group != 4 })
        val failed = assertIs<CalibrationProgress.Failed>(result)
        assertTrue("[5]" in failed.reason, failed.reason)
    }

    @Test
    fun `frames with closing eyes are not used`() {
        val (all, _) = run()
        val (half, _) = run(blink = { frame -> if (frame % 2 == 0) 0.9 else 0.05 })
        val full = assertIs<CalibrationProgress.Done>(all).outcome.calibrationSamples
        val reduced = assertIs<CalibrationProgress.Done>(half).outcome.calibrationSamples
        assertTrue(reduced in full / 2 - 30..full / 2 + 30, "$reduced vs $full")
    }

    @Test
    fun `a poor calibration is reported as not accepted`() {
        val (result, _) = run(config = CalibrationConfig(seed = 7, maxAcceptedErrorCm = 1e-4))
        assertEquals(false, assertIs<CalibrationProgress.Done>(result).outcome.accepted)
    }

    @Test
    fun `progress reports the target number, total and collection phase`() {
        val session = CalibrationSession(CalibrationConfig(seed = 1), screen)
        val first = assertIs<CalibrationProgress.Running>(session.progress)
        assertEquals(1, first.number)
        assertEquals(27, first.total)
        val face =
            FaceGaze(
                ScreenPoint(0.5, 0.5),
                ScreenPoint(0.5, 0.5),
                1.0,
                true,
                HeadPose(0.0, 0.0, 0.0),
                GazePrediction(GazeCm(0.0, -5.0), doubleArrayOf(0.0, 0.0), FloatArray(2)),
                0.0,
                0.0,
            )
        session.onFrame(0, face)
        val settling = assertIs<CalibrationProgress.Running>(session.onFrame(200, face))
        assertEquals(false, settling.collecting)
        val collecting = assertIs<CalibrationProgress.Running>(session.onFrame(700, face))
        assertTrue(collecting.collecting)
        assertTrue(collecting.progress in 0.4..0.5)
        val next = assertIs<CalibrationProgress.Running>(session.onFrame(1_500, null))
        assertEquals(2, next.number)
    }
}
