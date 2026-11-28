package app.eyegaze.domain.profile

import app.eyegaze.domain.calibration.CalibrationOutcome
import app.eyegaze.domain.calibration.RidgeModel
import app.eyegaze.domain.geometry.ScreenGeometry
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable

/** Identifies the screen a calibration was made on (calibration targets are physical positions on it). */
@Serializable
public data class ScreenSignature(
    @SerialName("width_px") val widthPx: Int,
    @SerialName("height_px") val heightPx: Int,
    @SerialName("px_per_cm_x") val pxPerCmX: Double,
    @SerialName("px_per_cm_y") val pxPerCmY: Double,
) {
    public companion object {
        public fun of(screen: ScreenGeometry): ScreenSignature =
            ScreenSignature(screen.widthPx, screen.heightPx, screen.pxPerCmX, screen.pxPerCmY)
    }
}

/**
 * A saved calibration. It is only valid for the exact model (embeddings change with every training run) and
 * screen it was made with; [isCompatible] enforces that.
 */
@Serializable
public data class StoredCalibration(
    @SerialName("created_at_ms") val createdAtMs: Long,
    @SerialName("model_sha256") val modelSha256: String,
    @SerialName("spec_sha256") val specSha256: String,
    val screen: ScreenSignature,
    val lambda: Double,
    @SerialName("cv_error_cm") val cvErrorCm: Double,
    @SerialName("validation_error_cm") val validationErrorCm: Double,
    @SerialName("uncalibrated_error_cm") val uncalibratedErrorCm: Double,
    @SerialName("sample_count") val sampleCount: Int,
    @SerialName("feature_mean") val featureMean: List<Double>,
    @SerialName("feature_std") val featureStd: List<Double>,
    /** (D + 1) × 2, last row is the bias. */
    val weights: List<List<Double>>,
) {
    public fun isCompatible(
        modelSha256: String,
        screen: ScreenSignature,
    ): Boolean = this.modelSha256.equals(modelSha256, ignoreCase = true) && this.screen == screen

    public fun toRidgeModel(): RidgeModel =
        RidgeModel(
            featureMean = featureMean.toDoubleArray(),
            featureStd = featureStd.toDoubleArray(),
            weights = weights.map { it.toDoubleArray() }.toTypedArray(),
            lambda = lambda,
            cvError = cvErrorCm,
        )

    public companion object {
        public fun from(
            outcome: CalibrationOutcome,
            modelSha256: String,
            specSha256: String,
            screen: ScreenSignature,
            createdAtMs: Long,
        ): StoredCalibration =
            StoredCalibration(
                createdAtMs = createdAtMs,
                modelSha256 = modelSha256,
                specSha256 = specSha256,
                screen = screen,
                lambda = outcome.model.lambda,
                cvErrorCm = outcome.cvErrorCm,
                validationErrorCm = outcome.validationErrorCm,
                uncalibratedErrorCm = outcome.uncalibratedErrorCm,
                sampleCount = outcome.calibrationSamples,
                featureMean = outcome.model.featureMean.toList(),
                featureStd = outcome.model.featureStd.toList(),
                weights = outcome.model.weights.map { it.toList() },
            )
    }
}

@Serializable
public data class UserProfile(
    val id: String,
    val name: String,
    @SerialName("created_at_ms") val createdAtMs: Long,
    val calibration: StoredCalibration? = null,
)

@Serializable
public data class ProfileRegistry(
    val version: Int = VERSION,
    @SerialName("active_profile_id") val activeProfileId: String? = null,
    val profiles: List<UserProfile> = emptyList(),
) {
    public val active: UserProfile? get() = profiles.firstOrNull { it.id == activeProfileId }

    public companion object {
        public const val VERSION: Int = 1
    }
}

/** Port: persistence of the profile registry (implemented in `:core:data`). */
public interface ProfileStore {
    public fun load(): ProfileRegistry

    public fun save(registry: ProfileRegistry)
}

public class ProfileException(
    message: String,
) : IllegalArgumentException(message)

/** Profile management rules. Synchronous; callers run it off the main thread. */
public class ProfileService(
    private val store: ProfileStore,
    private val clockMs: () -> Long = System::currentTimeMillis,
    private val newId: () -> String = {
        java.util.UUID
            .randomUUID()
            .toString()
    },
) {
    public fun registry(): ProfileRegistry = store.load()

    /** Creates a profile; the first profile becomes active. */
    public fun create(name: String): UserProfile {
        val registry = store.load()
        val clean = validName(name, registry, exceptId = null)
        val profile = UserProfile(newId(), clean, clockMs())
        store.save(
            registry.copy(
                profiles = registry.profiles + profile,
                activeProfileId = registry.activeProfileId ?: profile.id,
            ),
        )
        return profile
    }

    public fun rename(
        id: String,
        name: String,
    ) {
        val registry = store.load()
        require(id, registry)
        val clean = validName(name, registry, exceptId = id)
        store.save(registry.copy(profiles = registry.profiles.map { if (it.id == id) it.copy(name = clean) else it }))
    }

    /** Deletes a profile; if it was active, the first remaining profile (if any) becomes active. */
    public fun delete(id: String) {
        val registry = store.load()
        require(id, registry)
        val remaining = registry.profiles.filterNot { it.id == id }
        val active = if (registry.activeProfileId == id) remaining.firstOrNull()?.id else registry.activeProfileId
        store.save(registry.copy(profiles = remaining, activeProfileId = active))
    }

    public fun setActive(id: String) {
        val registry = store.load()
        require(id, registry)
        store.save(registry.copy(activeProfileId = id))
    }

    public fun saveCalibration(
        id: String,
        calibration: StoredCalibration,
    ) {
        val registry = store.load()
        require(id, registry)
        store.save(
            registry.copy(
                profiles =
                    registry.profiles.map {
                        if (it.id ==
                            id
                        ) {
                            it.copy(calibration = calibration)
                        } else {
                            it
                        }
                    },
            ),
        )
    }

    /** The active profile's calibration if it was made with this model on this screen, else null. */
    public fun activeCalibration(
        modelSha256: String,
        screen: ScreenSignature,
    ): StoredCalibration? =
        store
            .load()
            .active
            ?.calibration
            ?.takeIf { it.isCompatible(modelSha256, screen) }

    private fun require(
        id: String,
        registry: ProfileRegistry,
    ) {
        if (registry.profiles.none { it.id == id }) throw ProfileException("Unknown profile $id")
    }

    private fun validName(
        name: String,
        registry: ProfileRegistry,
        exceptId: String?,
    ): String {
        val clean = name.trim()
        if (clean.isEmpty() || clean.length > MAX_NAME) throw ProfileException("Name must be 1..$MAX_NAME characters")
        if (registry.profiles.any { it.id != exceptId && it.name.equals(clean, ignoreCase = true) }) {
            throw ProfileException("A profile named '$clean' already exists")
        }
        return clean
    }

    public companion object {
        public const val MAX_NAME: Int = 40
    }
}
