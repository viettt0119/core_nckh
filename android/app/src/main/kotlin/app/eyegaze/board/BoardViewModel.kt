package app.eyegaze.board

import android.util.Log
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import app.eyegaze.aac.AacOutput
import app.eyegaze.aac.BoardSource
import app.eyegaze.aac.SpeechStatus
import app.eyegaze.di.DefaultDispatcher
import app.eyegaze.domain.aac.AacEffect
import app.eyegaze.domain.aac.AacSession
import app.eyegaze.domain.aac.AacState
import app.eyegaze.domain.aac.BoardException
import app.eyegaze.domain.bundle.BundleException
import app.eyegaze.domain.interaction.CellGrid
import app.eyegaze.domain.pipeline.CameraFrame
import app.eyegaze.domain.pipeline.GazeFrameResult
import app.eyegaze.runtime.GazeRuntime
import app.eyegaze.runtime.GazeRuntimeFactory
import app.eyegaze.runtime.RuntimeInfo
import dagger.hilt.android.lifecycle.HiltViewModel
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import javax.inject.Inject

/** Share of the screen height used by the header (board title + message); not selectable. */
const val HEADER_FRACTION: Double = 0.16

sealed interface BoardUiState {
    data object Loading : BoardUiState

    data class NoModel(
        val reason: String,
    ) : BoardUiState

    data class Failed(
        val reason: String,
    ) : BoardUiState

    data class Ready(
        val info: RuntimeInfo,
        val aac: AacState,
        val speech: SpeechStatus = SpeechStatus.INITIALIZING,
        val frame: GazeFrameResult? = null,
        /** Last selected cell, whether it did something, and a counter so repeated selections still animate. */
        val lastSelection: Int? = null,
        val lastSelectionAccepted: Boolean = true,
        val selectionCount: Int = 0,
        val frameErrors: Int = 0,
    ) : BoardUiState
}

@HiltViewModel
class BoardViewModel
    @Inject
    constructor(
        private val factory: GazeRuntimeFactory,
        private val boards: BoardSource,
        private val output: AacOutput,
        @DefaultDispatcher private val dispatcher: CoroutineDispatcher,
    ) : ViewModel() {
        private val _state = MutableStateFlow<BoardUiState>(BoardUiState.Loading)
        val state: StateFlow<BoardUiState> = _state.asStateFlow()

        @Volatile private var runtime: GazeRuntime? = null
        private var session: AacSession? = null
        private val sessionLock = Any()

        init {
            viewModelScope.launch(dispatcher) {
                _state.value =
                    try {
                        val boardSet = boards.load()
                        val created = factory.create(CellGrid(boardSet.rows, boardSet.cols, top = HEADER_FRACTION))
                        val aac = AacSession(boardSet)
                        synchronized(sessionLock) { session = aac }
                        runtime = created
                        BoardUiState.Ready(created.info, aac.state, output.speechStatus.value)
                    } catch (e: BundleException) {
                        BoardUiState.NoModel(e.message ?: "invalid model bundle")
                    } catch (e: BoardException) {
                        BoardUiState.Failed("Boards: ${e.message}")
                    } catch (e: Exception) {
                        Log.e(TAG, "Failed to start the gaze runtime", e)
                        BoardUiState.Failed(e.message ?: e.javaClass.simpleName)
                    }
            }
            viewModelScope.launch {
                output.speechStatus.collect { status ->
                    _state.update { if (it is BoardUiState.Ready) it.copy(speech = status) else it }
                }
            }
        }

        /** Called on the camera analysis thread for every frame. */
        fun onFrame(frame: CameraFrame) {
            val current = runtime ?: return
            val result =
                try {
                    current.process(frame)
                } catch (e: Exception) {
                    // One bad frame must not stop tracking; count it for the diagnostics overlay.
                    Log.w(TAG, "Frame failed", e)
                    _state.update { if (it is BoardUiState.Ready) it.copy(frameErrors = it.frameErrors + 1) else it }
                    return
                }
            val selected = result.selection.selectedCell
            if (selected == null) {
                _state.update { if (it is BoardUiState.Ready) it.copy(frame = result) else it }
                return
            }
            val (effects, aac) =
                synchronized(sessionLock) {
                    val s = session ?: return
                    s.select(selected) to s.state
                }
            output.perform(effects)
            _state.update { state ->
                if (state !is BoardUiState.Ready) return@update state
                state.copy(
                    frame = result,
                    aac = aac,
                    lastSelection = selected,
                    lastSelectionAccepted = AacEffect.Confirm in effects,
                    selectionCount = state.selectionCount + 1,
                )
            }
        }

        fun onCameraError(error: Throwable) {
            Log.e(TAG, "Camera error", error)
            _state.value = BoardUiState.Failed("Camera: ${error.message ?: error.javaClass.simpleName}")
        }

        override fun onCleared() {
            runtime?.close()
            runtime = null
        }

        private companion object {
            const val TAG = "BoardViewModel"
        }
    }
