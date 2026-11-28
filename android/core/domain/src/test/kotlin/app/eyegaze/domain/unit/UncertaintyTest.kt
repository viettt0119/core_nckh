package app.eyegaze.domain.unit

import app.eyegaze.domain.filter.OneEuroFilter
import app.eyegaze.domain.gaze.GazePrediction
import app.eyegaze.domain.gaze.UncertaintyPolicy
import app.eyegaze.domain.geometry.GazeCm
import app.eyegaze.domain.geometry.ScreenPoint
import app.eyegaze.domain.interaction.CellGrid
import app.eyegaze.domain.interaction.FrameSignal
import app.eyegaze.domain.interaction.GazeSelectionEngine
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.assertThrows
import kotlin.math.ln
import kotlin.math.sqrt
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

class UncertaintyTest {
    @Test
    fun `sigma is the rms of per axis standard deviations`() {
        val p = GazePrediction(GazeCm(0.0, 0.0), doubleArrayOf(ln(4.0), ln(4.0)), FloatArray(2))
        assertEquals(2.0, p.sigmaCm, 1e-12)
        val q = GazePrediction(GazeCm(0.0, 0.0), doubleArrayOf(ln(1.0), ln(9.0)), FloatArray(2))
        assertEquals(sqrt(5.0), q.sigmaCm, 1e-12)
        assertThrows<IllegalArgumentException> { GazePrediction(GazeCm(0.0, 0.0), doubleArrayOf(0.0), FloatArray(2)) }
        assertThrows<IllegalArgumentException> { GazePrediction(GazeCm(0.0, 0.0), doubleArrayOf(0.0, Double.NaN), FloatArray(2)) }
    }

    @Test
    fun `policy gates and scales smoothing by sigma`() {
        val policy = UncertaintyPolicy(maxSigmaCm = 4.0, referenceSigmaCm = 1.5, minCutoffScale = 0.25)
        assertTrue(policy.isReliable(4.0))
        assertFalse(policy.isReliable(4.01))
        assertEquals(1.0, policy.cutoffScale(1.0))
        assertEquals(0.5, policy.cutoffScale(3.0), 1e-12)
        assertEquals(0.25, policy.cutoffScale(100.0))
        assertThrows<IllegalArgumentException> { UncertaintyPolicy(minCutoffScale = 0.0) }
    }

    @Test
    fun `noisier samples move the filtered value less`() {
        val trusted = OneEuroFilter(minCutoff = 1.0, beta = 0.0)
        val doubted = OneEuroFilter(minCutoff = 1.0, beta = 0.0)
        trusted.filter(0.0, 0)
        doubted.filter(0.0, 0)
        val a = trusted.filter(1.0, 33_000_000, cutoffScale = 1.0)
        val b = doubted.filter(1.0, 33_000_000, cutoffScale = 0.25)
        assertTrue(b < a)
        assertThrows<IllegalArgumentException> { trusted.filter(1.0, 66_000_000, cutoffScale = 1.5) }
    }

    @Test
    fun `unreliable frames do not move the hover and a long unreliable spell clears it`() {
        val engine = GazeSelectionEngine(CellGrid(2, 2), staleHoverMs = 1_000)
        val topLeft = ScreenPoint(0.25, 0.25)
        val bottomRight = ScreenPoint(0.75, 0.75)
        var t = 0L
        while (t < 600) {
            engine.onFrame(FrameSignal(t, topLeft, 0.05, 0.05))
            t += 33
        }
        assertEquals(0, engine.onFrame(FrameSignal(t, topLeft, 0.05, 0.05)).hoverCell)
        // Unreliable estimates pointing elsewhere are ignored…
        var state = engine.onFrame(FrameSignal(t + 33, bottomRight, 0.05, 0.05, reliable = false))
        repeat(20) { state = engine.onFrame(FrameSignal(t + 66 + it * 33L, bottomRight, 0.05, 0.05, reliable = false)) }
        assertEquals(0, state.hoverCell)
        assertFalse(state.gazeReliable)
        // …and after a second of unreliable tracking the stale hover is dropped.
        state = engine.onFrame(FrameSignal(t + 1_200, bottomRight, 0.05, 0.05, reliable = false))
        assertNull(state.hoverCell)
    }
}
