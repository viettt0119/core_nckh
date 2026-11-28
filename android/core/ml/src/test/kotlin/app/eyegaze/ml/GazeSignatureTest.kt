package app.eyegaze.ml

import org.junit.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class GazeSignatureTest {
    private val inputs = listOf("face", "geometry", "left_eye", "right_eye")
    private val outputs = listOf("embedding", "gaze_cm", "gaze_log_var")

    @Test
    fun conformingSignatureHasNoViolations() {
        assertTrue(GazeSignature.violations(listOf("serving_default"), inputs, outputs).isEmpty())
    }

    @Test
    fun violationsAreListed() {
        assertEquals(1, GazeSignature.violations(listOf("other"), inputs, outputs).size)
        val problems = GazeSignature.violations(listOf("serving_default"), inputs - "face" + "extra", outputs - "embedding")
        assertTrue("missing input 'face'" in problems)
        assertTrue("unexpected input 'extra'" in problems)
        assertTrue("missing output 'embedding'" in problems)
        val v1Model = GazeSignature.violations(listOf("serving_default"), inputs, listOf("embedding", "gaze_cm"))
        assertEquals(listOf("missing output 'gaze_log_var'"), v1Model) // a model_io v1 export is refused
    }
}
