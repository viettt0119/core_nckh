package app.eyegaze.calibration

import android.util.Log
import app.eyegaze.domain.gaze.CalibratedMapper
import app.eyegaze.domain.gaze.UncalibratedMapper
import app.eyegaze.domain.profile.ProfileService
import app.eyegaze.domain.profile.ScreenSignature
import app.eyegaze.runtime.RuntimeProvider
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import javax.inject.Inject
import javax.inject.Singleton

/** What the board shows about the active user and their calibration. */
data class CalibrationStatus(
    val profileName: String? = null,
    val calibrated: Boolean = false,
    val validationErrorCm: Double? = null,
    /** The profile has a calibration, but for another model or screen: it must be redone. */
    val stale: Boolean = false,
)

interface CalibrationState {
    val status: StateFlow<CalibrationStatus>

    /** Re-reads the active profile and applies its calibration (or the uncalibrated mapping) to the runtime. */
    fun refresh()
}

@Singleton
class ActiveCalibration
    @Inject
    constructor(
        private val runtime: RuntimeProvider,
        private val profiles: ProfileService,
    ) : CalibrationState {
        private val _status = MutableStateFlow(CalibrationStatus())
        override val status: StateFlow<CalibrationStatus> = _status.asStateFlow()

        override fun refresh() {
            val rt = runtime.get()
            val screen = rt.info.screen
            val active = profiles.registry().active
            val compatible = profiles.activeCalibration(rt.info.modelSha256, ScreenSignature.of(screen))
            rt.setMapper(compatible?.let { CalibratedMapper(it.toRidgeModel(), screen) } ?: UncalibratedMapper(screen))
            _status.value =
                CalibrationStatus(
                    profileName = active?.name,
                    calibrated = compatible != null,
                    validationErrorCm = compatible?.validationErrorCm,
                    stale = active?.calibration != null && compatible == null,
                )
            Log.i(TAG, "Active calibration: ${_status.value}")
        }

        private companion object {
            const val TAG = "ActiveCalibration"
        }
    }
