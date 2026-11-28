package app.eyegaze.board

import app.eyegaze.aac.AacOutput
import app.eyegaze.aac.SpeechStatus
import app.eyegaze.calibration.CalibrationStatus
import app.eyegaze.domain.aac.AacEffect
import app.eyegaze.domain.aac.BoardException
import app.eyegaze.domain.aac.BoardSet
import app.eyegaze.domain.bundle.BundleException
import app.eyegaze.domain.geometry.ScreenPoint
import app.eyegaze.domain.interaction.CellGrid
import app.eyegaze.domain.pipeline.CameraFrame
import app.eyegaze.domain.pipeline.GazeFrame
import app.eyegaze.domain.preprocess.RgbImage
import app.eyegaze.testing.FakeCalibrationState
import app.eyegaze.testing.FakeRuntime
import app.eyegaze.testing.METRICS
import app.eyegaze.testing.faceAt
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.test.UnconfinedTestDispatcher
import kotlinx.coroutines.test.resetMain
import kotlinx.coroutines.test.setMain
import org.junit.After
import org.junit.Before
import org.junit.Test
import kotlin.test.assertEquals
import kotlin.test.assertIs
import kotlin.test.assertNull
import kotlin.test.assertTrue

@OptIn(ExperimentalCoroutinesApi::class)
class BoardViewModelTest {
    private val dispatcher = UnconfinedTestDispatcher()
    private val frame = CameraFrame(RgbImage(1, 1, ByteArray(3)), 0)

    private val boards =
        BoardSet.parse(
            """
            {"version":1,"language":"vi-VN","rows":1,"cols":2,"start":"home","boards":[
              {"id":"home","title":"Trang chính","cells":[
                {"label":"Có","action":{"type":"speak","text":"Có"}},
                {"label":"Thêm","action":{"type":"navigate","board":"more"}}]},
              {"id":"more","title":"Thêm","cells":[null,{"label":"Quay lại","action":{"type":"back"}}]}
            ]}
            """.trimIndent(),
        )

    private class FakeOutput : AacOutput {
        override val speechStatus = MutableStateFlow(SpeechStatus.INITIALIZING)
        val performed = mutableListOf<List<AacEffect>>()

        override fun perform(effects: List<AacEffect>) {
            performed += effects
        }
    }

    @Before
    fun setUp() = Dispatchers.setMain(dispatcher)

    @After
    fun tearDown() = Dispatchers.resetMain()

    private fun vm(
        runtime: () -> app.eyegaze.runtime.GazeRuntime = { FakeRuntime() },
        boardSet: () -> BoardSet = { boards },
        output: AacOutput = FakeOutput(),
        calibration: FakeCalibrationState = FakeCalibrationState(),
    ) = BoardViewModel(runtime, boardSet, output, calibration, dispatcher)

    @Test
    fun missingBundleShowsNoModel() {
        val state = vm(runtime = { throw BundleException("No model bundle installed") }).state.value
        assertIs<BoardUiState.NoModel>(state)
        assertTrue("No model" in state.reason)
    }

    @Test
    fun invalidBoardsAndUnexpectedErrorsShowFailed() {
        assertEquals(BoardUiState.Failed("Boards: dead end"), vm(boardSet = { throw BoardException("dead end") }).state.value)
        assertEquals(BoardUiState.Failed("boom"), vm(runtime = { throw IllegalStateException("boom") }).state.value)
    }

    @Test
    fun startupAppliesTheActiveCalibrationAndUsesTheBoardGrid() {
        val calibration = FakeCalibrationState()
        val state = vm(calibration = calibration).state.value
        assertIs<BoardUiState.Ready>(state)
        assertEquals(1, calibration.refreshes)
        assertEquals(CellGrid(1, 2, top = HEADER_FRACTION), state.grid)
        calibration.status.value = CalibrationStatus("Lan", calibrated = true, validationErrorCm = 1.4)
        assertEquals("Lan", (vm(calibration = calibration).state.value as BoardUiState.Ready).calibration.profileName)
    }

    @Test
    fun lookingAndBlinkingSelectsCellsAndPerformsEffects() {
        // Left cell of a 1x2 grid below the header; look 600 ms, close both eyes 600 ms, reopen.
        val left = ScreenPoint(0.25, 0.6)
        val runtime =
            FakeRuntime(
                next = { i ->
                    val t = i * 33L
                    when {
                        i == 3 -> RuntimeException("bad frame")
                        t < 600 -> GazeFrame(t, faceAt(left), METRICS)
                        t < 1_200 -> GazeFrame(t, faceAt(left, blink = 0.9), METRICS)
                        else -> GazeFrame(t, faceAt(left), METRICS)
                    }
                },
            )
        val output = FakeOutput()
        val model = vm(runtime = { runtime }, output = output)
        repeat(45) { model.onFrame(frame) }
        val state = assertIs<BoardUiState.Ready>(model.state.value)
        assertEquals(listOf(listOf(AacEffect.Confirm, AacEffect.Speak("Có"))), output.performed)
        assertEquals(0, state.lastSelection)
        assertEquals(1, state.selectionCount)
        assertEquals(1, state.frameErrors)
    }

    @Test
    fun noFaceFramesAreShownAndOnShownResetsSelection() {
        val model = vm()
        model.onFrame(frame)
        val state = assertIs<BoardUiState.Ready>(model.state.value)
        assertNull(state.frame?.face)
        assertEquals(false, state.selection?.faceVisible)
        model.onShown()
    }

    @Test
    fun speechStatusIsReflectedAndCameraErrorsFail() {
        val output = FakeOutput()
        val model = vm(output = output)
        output.speechStatus.value = SpeechStatus.MISSING_VOICE
        assertEquals(SpeechStatus.MISSING_VOICE, (model.state.value as BoardUiState.Ready).speech)
        model.onCameraError(IllegalStateException("no camera"))
        assertEquals(BoardUiState.Failed("Camera: no camera"), model.state.value)
    }
}
