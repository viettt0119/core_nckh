package app.eyegaze.domain.profile

import app.eyegaze.domain.calibration.CalibrationOutcome
import app.eyegaze.domain.calibration.RidgeCalibrator
import app.eyegaze.domain.geometry.ScreenGeometry
import kotlinx.serialization.json.Json
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.assertThrows
import kotlin.random.Random
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull

class InMemoryProfileStore : ProfileStore {
    var registry = ProfileRegistry()

    override fun load() = registry

    override fun save(registry: ProfileRegistry) {
        this.registry = registry
    }
}

class ProfileServiceTest {
    private val store = InMemoryProfileStore()
    private var ids = 0
    private val service = ProfileService(store, clockMs = { 1_000L }, newId = { "p${++ids}" })
    private val screen = ScreenSignature.of(ScreenGeometry.fromDpi(1080, 2340, 400.0, 400.0))

    private fun calibration(model: String = "a".repeat(64)): StoredCalibration {
        val rnd = Random(0)
        val x = List(36) { DoubleArray(3) { rnd.nextDouble() } }
        val y = x.map { doubleArrayOf(it[0] * 2 + 1, it[1] - it[2]) }
        val ridge = RidgeCalibrator.fit(x, y, IntArray(36) { it % 9 })
        val outcome = CalibrationOutcome(ridge, ridge.cvError, 1.2, 2.5, emptyList(), 36, accepted = true)
        return StoredCalibration.from(outcome, model, "b".repeat(64), screen, createdAtMs = 5L)
    }

    @Test
    fun `first profile becomes active and names are validated`() {
        val a = service.create("  Lan ")
        assertEquals("Lan", a.name)
        assertEquals("p1", store.registry.activeProfileId)
        service.create("Minh")
        assertEquals("p1", store.registry.activeProfileId) // creating more does not steal focus
        assertThrows<ProfileException> { service.create("lan") } // case-insensitive duplicate
        assertThrows<ProfileException> { service.create("   ") }
        assertThrows<ProfileException> { service.create("x".repeat(41)) }
        service.rename("p2", "Minh Anh")
        assertEquals("Minh Anh", store.registry.profiles[1].name)
        assertThrows<ProfileException> { service.rename("p2", "LAN") }
        assertThrows<ProfileException> { service.rename("nope", "Hoa") }
    }

    @Test
    fun `deleting the active profile activates the next one`() {
        service.create("Lan")
        service.create("Minh")
        service.delete("p1")
        assertEquals("p2", store.registry.activeProfileId)
        service.delete("p2")
        assertNull(store.registry.activeProfileId)
        assertThrows<ProfileException> { service.delete("p2") }
        assertThrows<ProfileException> { service.setActive("p9") }
    }

    @Test
    fun `calibration is used only with the same model and screen`() {
        service.create("Lan")
        val stored = calibration()
        service.saveCalibration("p1", stored)
        assertNotNull(service.activeCalibration("A".repeat(64), screen)) // hash comparison ignores case
        assertNull(service.activeCalibration("c".repeat(64), screen)) // retrained model → recalibrate
        assertNull(service.activeCalibration("a".repeat(64), screen.copy(widthPx = 720)))
    }

    @Test
    fun `stored calibration round-trips through JSON and predicts identically`() {
        val stored = calibration()
        val json =
            Json.encodeToString(
                ProfileRegistry.serializer(),
                ProfileRegistry(profiles = listOf(UserProfile("p1", "Lan", 1, stored))),
            )
        val back =
            Json
                .decodeFromString(ProfileRegistry.serializer(), json)
                .profiles
                .single()
                .calibration!!
        assertEquals(stored, back)
        val probe = doubleArrayOf(0.3, 0.6, 0.1)
        assertContentEquals(stored.toRidgeModel().predict(probe), back.toRidgeModel().predict(probe))
    }
}
