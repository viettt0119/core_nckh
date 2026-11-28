package app.eyegaze.calibration

import android.util.Log
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import app.eyegaze.di.IoDispatcher
import app.eyegaze.domain.bundle.BundleException
import app.eyegaze.domain.calibration.CalibrationConfig
import app.eyegaze.domain.calibration.CalibrationOutcome
import app.eyegaze.domain.calibration.CalibrationProgress
import app.eyegaze.domain.calibration.CalibrationSession
import app.eyegaze.domain.pipeline.CameraFrame
import app.eyegaze.domain.profile.ProfileService
import app.eyegaze.domain.profile.ScreenSignature
import app.eyegaze.domain.profile.StoredCalibration
import app.eyegaze.runtime.RuntimeProvider
import dagger.hilt.android.lifecycle.HiltViewModel
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.IOException
import javax.inject.Inject

sealed interface CalibrationUiState {
    data object Idle : CalibrationUiState

    data class Intro(
        val profileName: String,
    ) : CalibrationUiState

    data class Running(
        val progress: CalibrationProgress.Running,
    ) : CalibrationUiState

    data class Result(
        val outcome: CalibrationOutcome,
        val saved: Boolean = false,
    ) : CalibrationUiState

    data class Failed(
        val reason: String,
    ) : CalibrationUiState
}

@HiltViewModel
class CalibrationViewModel
    @Inject
    constructor(
        private val runtimes: RuntimeProvider,
        private val profiles: ProfileService,
        private val calibration: CalibrationState,
        @IoDispatcher private val io: CoroutineDispatcher,
    ) : ViewModel() {
        private val _state = MutableStateFlow<CalibrationUiState>(CalibrationUiState.Idle)
        val state: StateFlow<CalibrationUiState> = _state.asStateFlow()

        private val lock = Any()
        private var session: CalibrationSession? = null
        private var profileId: String? = null

        /** Shows the instructions for [id]'s calibration. */
        fun start(id: String) {
            synchronized(lock) {
                session = null
                profileId = id
            }
            val profile = profiles.registry().profiles.firstOrNull { it.id == id }
            _state.value =
                if (profile ==
                    null
                ) {
                    CalibrationUiState.Failed("Unknown profile")
                } else {
                    CalibrationUiState.Intro(profile.name)
                }
        }

        /** Starts collecting (the user is ready and looking at the screen). */
        fun begin() {
            val screen =
                try {
                    runtimes.get().info.screen
                } catch (e: BundleException) {
                    _state.value = CalibrationUiState.Failed(e.message ?: "no model")
                    return
                }
            val newSession = CalibrationSession(CalibrationConfig(seed = System.nanoTime()), screen)
            synchronized(lock) { session = newSession }
            _state.value = CalibrationUiState.Running(newSession.progress as CalibrationProgress.Running)
        }

        /** Called on the camera analysis thread. */
        fun onFrame(frame: CameraFrame) {
            val active = synchronized(lock) { session } ?: return
            val gaze =
                try {
                    runtimes.get().process(frame)
                } catch (e: Exception) {
                    Log.w(TAG, "Frame failed", e)
                    return
                }
            val progress =
                synchronized(lock) {
                    if (session ===
                        active
                    ) {
                        active.onFrame(gaze.timeMs, gaze.face)
                    } else {
                        return
                    }
                }
            _state.value =
                when (progress) {
                    is CalibrationProgress.Running -> CalibrationUiState.Running(progress)
                    is CalibrationProgress.Done -> CalibrationUiState.Result(progress.outcome)
                    is CalibrationProgress.Failed -> CalibrationUiState.Failed(progress.reason)
                }
            if (progress !is CalibrationProgress.Running) synchronized(lock) { session = null }
        }

        /** Saves the result for the profile and makes that profile active. */
        fun save(onSaved: () -> Unit) {
            val result = _state.value as? CalibrationUiState.Result ?: return
            val id = profileId ?: return
            viewModelScope.launch {
                val saved =
                    withContext(io) {
                        try {
                            persist(result, id)
                            true
                        } catch (e: IOException) {
                            _state.value = CalibrationUiState.Failed(e.message ?: "storage error")
                            false
                        }
                    }
                if (saved) {
                    _state.value = result.copy(saved = true)
                    onSaved()
                }
            }
        }

        private fun persist(
            result: CalibrationUiState.Result,
            id: String,
        ) {
            val info = runtimes.get().info
            val stored =
                StoredCalibration.from(
                    result.outcome,
                    info.modelSha256,
                    info.specSha256,
                    ScreenSignature.of(info.screen),
                    System.currentTimeMillis(),
                )
            profiles.saveCalibration(id, stored)
            profiles.setActive(id)
            calibration.refresh()
        }

        fun cancel() {
            synchronized(lock) { session = null }
            _state.value = CalibrationUiState.Idle
        }

        private companion object {
            const val TAG = "CalibrationViewModel"
        }
    }
