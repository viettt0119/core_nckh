package app.eyegaze.profiles

import app.eyegaze.domain.bundle.BundleException
import app.eyegaze.domain.calibration.CalibrationOutcome
import app.eyegaze.domain.calibration.RidgeCalibrator
import app.eyegaze.domain.profile.ProfileService
import app.eyegaze.domain.profile.ScreenSignature
import app.eyegaze.domain.profile.StoredCalibration
import app.eyegaze.testing.FakeCalibrationState
import app.eyegaze.testing.FakeRuntime
import app.eyegaze.testing.MemoryProfileStore
import app.eyegaze.testing.TEST_SCREEN
import app.eyegaze.testing.testInfo
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.UnconfinedTestDispatcher
import kotlinx.coroutines.test.resetMain
import kotlinx.coroutines.test.setMain
import org.junit.After
import org.junit.Before
import org.junit.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull

@OptIn(ExperimentalCoroutinesApi::class)
class ProfilesViewModelTest {
    private val dispatcher = UnconfinedTestDispatcher()
    private val store = MemoryProfileStore()
    private val service = ProfileService(store)
    private val calibration = FakeCalibrationState()

    @Before
    fun setUp() = Dispatchers.setMain(dispatcher)

    @After
    fun tearDown() = Dispatchers.resetMain()

    private fun stored(model: String): StoredCalibration {
        val x = List(27) { i -> doubleArrayOf(i.toDouble(), (i % 9).toDouble()) }
        val ridge = RidgeCalibrator.fit(x, x.map { doubleArrayOf(it[0], it[1]) }, IntArray(27) { it % 9 })
        return StoredCalibration.from(
            CalibrationOutcome(ridge, 0.1, 1.3, 2.9, emptyList(), 27, true),
            model,
            "b".repeat(64),
            ScreenSignature.of(TEST_SCREEN),
            1L,
        )
    }

    @Test
    fun createActivateDeleteRefreshCalibrationAndShowBadges() {
        val vm = ProfilesViewModel(service, { FakeRuntime(testInfo(model = "a".repeat(64))) }, calibration, dispatcher)
        vm.create("Lan")
        vm.create("Minh")
        val lan = store.registry.profiles[0].id
        val minh = store.registry.profiles[1].id
        service.saveCalibration(lan, stored(model = "a".repeat(64)))
        service.saveCalibration(minh, stored(model = "c".repeat(64)))
        vm.load()
        val rows = vm.state.value.rows
        assertEquals(listOf(CalibrationBadge.VALID, CalibrationBadge.STALE), rows.map { it.badge })
        assertEquals(listOf(true, false), rows.map { it.active })

        vm.activate(minh)
        assertEquals(minh, store.registry.activeProfileId)
        vm.delete(minh)
        assertEquals(lan, store.registry.activeProfileId)
        assertEquals(5, calibration.refreshes) // every change re-applies the active calibration
    }

    @Test
    fun validationErrorsAreShownAndMissingModelIsTolerated() {
        val vm = ProfilesViewModel(service, { throw BundleException("no model") }, calibration, dispatcher)
        vm.create("Lan")
        vm.create("lan")
        assertNotNull(vm.state.value.error)
        vm.dismissError()
        assertNull(vm.state.value.error)
        assertEquals(1, vm.state.value.rows.size)
    }
}
