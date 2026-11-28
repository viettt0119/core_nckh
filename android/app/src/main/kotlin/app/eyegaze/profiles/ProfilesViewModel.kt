package app.eyegaze.profiles

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import app.eyegaze.calibration.CalibrationState
import app.eyegaze.di.IoDispatcher
import app.eyegaze.domain.bundle.BundleException
import app.eyegaze.domain.profile.ProfileException
import app.eyegaze.domain.profile.ProfileRegistry
import app.eyegaze.domain.profile.ProfileService
import app.eyegaze.domain.profile.ScreenSignature
import app.eyegaze.domain.profile.UserProfile
import app.eyegaze.runtime.RuntimeProvider
import dagger.hilt.android.lifecycle.HiltViewModel
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import java.io.IOException
import javax.inject.Inject

enum class CalibrationBadge { NONE, VALID, STALE }

data class ProfileRow(
    val profile: UserProfile,
    val active: Boolean,
    val badge: CalibrationBadge,
)

data class ProfilesUiState(
    val rows: List<ProfileRow> = emptyList(),
    val error: String? = null,
    val busy: Boolean = false,
)

@HiltViewModel
class ProfilesViewModel
    @Inject
    constructor(
        private val profiles: ProfileService,
        private val runtimes: RuntimeProvider,
        private val calibration: CalibrationState,
        @IoDispatcher private val io: CoroutineDispatcher,
    ) : ViewModel() {
        private val _state = MutableStateFlow(ProfilesUiState())
        val state: StateFlow<ProfilesUiState> = _state.asStateFlow()

        /** Reloads the list (e.g. when the screen opens or after a calibration). */
        fun load() = run {}

        fun create(name: String) = run { profiles.create(name) }

        fun activate(id: String) = run { profiles.setActive(id) }

        fun delete(id: String) = run { profiles.delete(id) }

        fun dismissError() = _state.update { it.copy(error = null) }

        private fun run(action: () -> Unit) {
            viewModelScope.launch(io) {
                _state.update { it.copy(busy = true) }
                val error =
                    try {
                        action()
                        refreshCalibration()
                        null
                    } catch (e: ProfileException) {
                        e.message
                    } catch (e: IOException) {
                        e.message ?: "storage error"
                    }
                _state.value = ProfilesUiState(rows(profiles.registry()), error, busy = false)
            }
        }

        private fun refreshCalibration() {
            try {
                calibration.refresh()
            } catch (e: BundleException) {
                // No model installed: profiles can still be managed; nothing to apply.
            }
        }

        private fun rows(registry: ProfileRegistry): List<ProfileRow> {
            val info =
                try {
                    runtimes.get().info
                } catch (e: BundleException) {
                    null
                }
            return registry.profiles.map { profile ->
                val stored = profile.calibration
                val badge =
                    when {
                        stored == null -> CalibrationBadge.NONE
                        info != null &&
                            stored.isCompatible(
                                info.modelSha256,
                                ScreenSignature.of(info.screen),
                            ) -> CalibrationBadge.VALID
                        else -> CalibrationBadge.STALE
                    }
                ProfileRow(profile, profile.id == registry.activeProfileId, badge)
            }
        }
    }
