package app.eyegaze.board

import app.eyegaze.aac.AacOutput
import app.eyegaze.aac.SpeechStatus
import app.eyegaze.domain.aac.AacEffect
import app.eyegaze.domain.aac.BoardException
import app.eyegaze.domain.aac.BoardSet
import app.eyegaze.domain.bundle.BundleException
import app.eyegaze.domain.interaction.BlinkPhase
import app.eyegaze.domain.interaction.CellGrid
import app.eyegaze.domain.interaction.SelectionState
import app.eyegaze.domain.pipeline.CameraFrame
import app.eyegaze.domain.pipeline.GazeFrameResult
import app.eyegaze.domain.pipeline.PipelineMetrics
import app.eyegaze.domain.preprocess.RgbImage
import app.eyegaze.runtime.GazeRuntime
import app.eyegaze.runtime.RuntimeInfo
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

    private class FakeRuntime(
        override val info: RuntimeInfo,
        private val results: ArrayDeque<Any>,
    ) : GazeRuntime {
        var closed = false

        override fun process(frame: CameraFrame): GazeFrameResult =
            when (val next = results.removeFirst()) {
                is Exception -> throw next
                else -> next as GazeFrameResult
            }

        override fun close() {
            closed = true
        }
    }

    private class FakeOutput : AacOutput {
        override val speechStatus = MutableStateFlow(SpeechStatus.INITIALIZING)
        val performed = mutableListOf<List<AacEffect>>()

        override fun perform(effects: List<AacEffect>) {
            performed += effects
        }
    }

    private fun info(grid: CellGrid) = RuntimeInfo("base", 3, "CPU", "ab".repeat(32), grid, pxPerCm = 157.0)

    private fun result(selected: Int?) =
        GazeFrameResult(
            gaze = null,
            rawGaze = null,
            sigmaCm = 1.2,
            pose = null,
            selection = SelectionState(1, BlinkPhase.TRACKING, 0.0, null, selected, faceVisible = true),
            metrics = PipelineMetrics(30.0, 10.0, 5.0, 16.0),
        )

    @Before
    fun setUp() = Dispatchers.setMain(dispatcher)

    @After
    fun tearDown() = Dispatchers.resetMain()

    @Test
    fun missingBundleShowsNoModel() {
        val vm = BoardViewModel({ throw BundleException("No model bundle installed") }, { boards }, FakeOutput(), dispatcher)
        val state = vm.state.value
        assertIs<BoardUiState.NoModel>(state)
        assertTrue("No model" in state.reason)
    }

    @Test
    fun invalidBoardsAndUnexpectedErrorsShowFailed() {
        val badBoards = BoardViewModel({ error("unused") }, { throw BoardException("dead end") }, FakeOutput(), dispatcher)
        assertEquals(BoardUiState.Failed("Boards: dead end"), badBoards.state.value)
        val boom = BoardViewModel({ throw IllegalStateException("boom") }, { boards }, FakeOutput(), dispatcher)
        assertEquals(BoardUiState.Failed("boom"), boom.state.value)
    }

    @Test
    fun runtimeGetsTheBoardGridWithHeader() {
        var requested: CellGrid? = null
        val runtimeGrid = CellGrid(1, 2, top = HEADER_FRACTION)
        BoardViewModel({ grid ->
            requested = grid
            FakeRuntime(info(grid), ArrayDeque())
        }, { boards }, FakeOutput(), dispatcher)
        assertEquals(runtimeGrid, requested)
    }

    @Test
    fun selectionsDriveTheBoardsAndPerformEffects() {
        val output = FakeOutput()
        val runtime =
            FakeRuntime(
                info(CellGrid(1, 2)),
                ArrayDeque(listOf(result(null), result(0), RuntimeException("bad frame"), result(1), result(0), result(1))),
            )
        val vm = BoardViewModel({ runtime }, { boards }, output, dispatcher)
        repeat(6) { vm.onFrame(frame) }
        val state = vm.state.value
        assertIs<BoardUiState.Ready>(state)
        assertEquals(
            listOf(
                listOf(AacEffect.Confirm, AacEffect.Speak("Có")), // "Có" spoken
                listOf(AacEffect.Confirm), // → board "more"
                listOf(AacEffect.Rejected), // empty cell on "more"
                listOf(AacEffect.Confirm), // back
            ),
            output.performed,
        )
        assertEquals("home", state.aac.board.id)
        assertEquals(4, state.selectionCount)
        assertEquals(1, state.frameErrors)
        assertTrue(state.lastSelectionAccepted)
    }

    @Test
    fun speechStatusIsReflected() {
        val output = FakeOutput()
        val vm = BoardViewModel({ FakeRuntime(info(it), ArrayDeque()) }, { boards }, output, dispatcher)
        output.speechStatus.value = SpeechStatus.MISSING_VOICE
        assertEquals(SpeechStatus.MISSING_VOICE, (vm.state.value as BoardUiState.Ready).speech)
    }

    @Test
    fun cameraErrorFailsAndClearingClosesRuntime() {
        val runtime = FakeRuntime(info(CellGrid(1, 2)), ArrayDeque())
        val vm = BoardViewModel({ runtime }, { boards }, FakeOutput(), dispatcher)
        vm.onCameraError(IllegalStateException("no camera"))
        assertEquals(BoardUiState.Failed("Camera: no camera"), vm.state.value)
        val onCleared = BoardViewModel::class.java.getDeclaredMethod("onCleared").apply { isAccessible = true }
        onCleared.invoke(vm)
        assertTrue(runtime.closed)
    }
}
