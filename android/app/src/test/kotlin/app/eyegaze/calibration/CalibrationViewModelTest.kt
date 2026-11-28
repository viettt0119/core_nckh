package app.eyegaze.calibration

import app.eyegaze.domain.geometry.GazeCm
import app.eyegaze.domain.pipeline.CameraFrame
import app.eyegaze.domain.pipeline.GazeFrame
import app.eyegaze.domain.preprocess.RgbImage
import app.eyegaze.domain.profile.ProfileService
import app.eyegaze.testing.FakeCalibrationState
import app.eyegaze.testing.FakeRuntime
import app.eyegaze.testing.METRICS
import app.eyegaze.testing.MemoryProfileStore
import app.eyegaze.testing.TEST_SCREEN
import app.eyegaze.testing.faceAt
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.UnconfinedTestDispatcher
import kotlinx.coroutines.test.resetMain
import kotlinx.coroutines.test.setMain
import org.junit.After
import org.junit.Before
import org.junit.Test
import kotlin.test.assertEquals
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

@OptIn(ExperimentalCoroutinesApi::class)
class CalibrationViewModelTest {
    private val dispatcher = UnconfinedTestDispatcher()
    private val store = MemoryProfileStore()
    private val service = ProfileService(store)
    private val calibration = FakeCalibrationState()
    private val frame = CameraFrame(RgbImage(1, 1, ByteArray(3)), 0)

    @Before
    fun setUp() = Dispatchers.setMain(dispatcher)

    @After
    fun tearDown() = Dispatchers.resetMain()

    @Test
    fun fullCalibrationIsSavedAndActivated() {
        service.create("Lan")
        val minh = service.create("Minh")
        lateinit var vm: CalibrationViewModel
        // The simulated user looks at whatever target the session shows, with a +1.5 cm horizontal bias.
        val runtime =
            FakeRuntime(next = { i ->
                val target = (vm.state.value as? CalibrationUiState.Running)?.progress?.target?.point
                val face =
                    target?.let {
                        val truth = TEST_SCREEN.screenToCameraCm(it)
                        faceAt(it, GazeCm(truth.x + 1.5, truth.y + 0.01 * (i % 5)))
                    }
                GazeFrame(i * 33L, face, METRICS)
            })
        vm = CalibrationViewModel({ runtime }, service, calibration, dispatcher)
        vm.start(minh.id)
        assertEquals(CalibrationUiState.Intro("Minh"), vm.state.value)
        vm.onFrame(frame) // ignored before begin()
        assertEquals(0, runtime.frames)
        vm.begin()
        var guard = 0
        while (vm.state.value is CalibrationUiState.Running && guard++ < 5_000) vm.onFrame(frame)
        val result = assertIs<CalibrationUiState.Result>(vm.state.value)
        assertTrue(result.outcome.accepted)
        assertTrue(result.outcome.validationErrorCm < result.outcome.uncalibratedErrorCm)

        var saved = false
        vm.save { saved = true }
        assertTrue(saved)
        assertEquals(minh.id, store.registry.activeProfileId) // calibrating a profile makes it the active one
        val storedCalibration =
            assertNotNull(
                store.registry.profiles
                    .first { it.id == minh.id }
                    .calibration,
            )
        assertEquals("a".repeat(64), storedCalibration.modelSha256)
        assertEquals(1, calibration.refreshes)
        assertEquals(true, (vm.state.value as CalibrationUiState.Result).saved)
    }

    @Test
    fun unknownProfileFailsAndCancelStopsCollection() {
        val vm = CalibrationViewModel({ FakeRuntime() }, service, calibration, dispatcher)
        vm.start("nope")
        assertIs<CalibrationUiState.Failed>(vm.state.value)
        val lan = service.create("Lan")
        vm.start(lan.id)
        vm.begin()
        assertIs<CalibrationUiState.Running>(vm.state.value)
        vm.cancel()
        assertEquals(CalibrationUiState.Idle, vm.state.value)
    }
}
