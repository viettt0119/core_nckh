package app.eyegaze.aac

import android.content.Context
import android.media.AudioManager
import android.media.ToneGenerator
import android.os.Build
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.speech.tts.TextToSpeech
import android.util.Log
import app.eyegaze.domain.aac.AacEffect
import app.eyegaze.domain.aac.BoardSet
import dagger.hilt.android.qualifiers.ApplicationContext
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.util.Locale
import java.util.concurrent.atomic.AtomicLong
import javax.inject.Inject
import javax.inject.Singleton

/** Where the communication boards come from. */
fun interface BoardSource {
    fun load(): BoardSet
}

class AssetBoardSource
    @Inject
    constructor(
        @ApplicationContext private val context: Context,
    ) : BoardSource {
        override fun load(): BoardSet =
            BoardSet.parse(context.assets.open(BOARDS_ASSET).use { it.readBytes().decodeToString() })

        private companion object {
            const val BOARDS_ASSET = "boards/vi.json"
        }
    }

enum class SpeechStatus { INITIALIZING, READY, MISSING_VOICE, UNAVAILABLE }

/** Performs the effects of a board selection on the device. */
interface AacOutput {
    val speechStatus: StateFlow<SpeechStatus>

    fun perform(effects: List<AacEffect>)
}

/**
 * Vietnamese speech with the device's TTS engine, **offline only**: an installed (embedded) Vietnamese voice is
 * required; network synthesis is never used, consistent with the app having no network access (ADR-0012).
 */
@Singleton
class TtsSpeaker
    @Inject
    constructor(
        @ApplicationContext context: Context,
    ) {
        private val _status = MutableStateFlow(SpeechStatus.INITIALIZING)
        val status: StateFlow<SpeechStatus> = _status.asStateFlow()
        private val utterances = AtomicLong()
        private lateinit var tts: TextToSpeech

        init {
            tts = TextToSpeech(context.applicationContext) { initStatus -> onInit(initStatus) }
        }

        private fun onInit(initStatus: Int) {
            if (initStatus != TextToSpeech.SUCCESS) {
                _status.value = SpeechStatus.UNAVAILABLE
                return
            }
            val offlineVoice =
                tts.voices
                    ?.filter { voice ->
                        voice.locale.language == VIETNAMESE.language &&
                            !voice.isNetworkConnectionRequired &&
                            TextToSpeech.Engine.KEY_FEATURE_NOT_INSTALLED !in voice.features
                    }?.maxByOrNull { it.quality }
            _status.value =
                if (offlineVoice != null && tts.setVoice(offlineVoice) == TextToSpeech.SUCCESS) {
                    SpeechStatus.READY
                } else {
                    when (tts.setLanguage(VIETNAMESE)) {
                        TextToSpeech.LANG_MISSING_DATA, TextToSpeech.LANG_NOT_SUPPORTED -> SpeechStatus.MISSING_VOICE
                        else ->
                            if (tts.voice?.isNetworkConnectionRequired ==
                                false
                            ) {
                                SpeechStatus.READY
                            } else {
                                SpeechStatus.MISSING_VOICE
                            }
                    }
                }
            Log.i(TAG, "TTS status ${_status.value}, voice ${tts.voice?.name}")
        }

        fun speak(text: String) {
            if (_status.value != SpeechStatus.READY) return
            tts.speak(text, TextToSpeech.QUEUE_FLUSH, null, "eyegaze-${utterances.incrementAndGet()}")
        }

        private companion object {
            const val TAG = "TtsSpeaker"
            val VIETNAMESE: Locale = Locale("vi", "VN")
        }
    }

/** Short haptic + tone feedback: one pulse for a confirmed selection, a double pulse for a rejected one. */
@Singleton
class SelectionFeedback
    @Inject
    constructor(
        @ApplicationContext context: Context,
    ) {
        private val vibrator: Vibrator? =
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                context.getSystemService(VibratorManager::class.java)?.defaultVibrator
            } else {
                @Suppress("DEPRECATION")
                context.getSystemService(Vibrator::class.java)
            }
        private val tones: ToneGenerator? =
            runCatching {
                ToneGenerator(
                    AudioManager.STREAM_NOTIFICATION,
                    70,
                )
            }.getOrNull()

        fun confirm() {
            vibrator?.vibrate(VibrationEffect.createOneShot(40, VibrationEffect.DEFAULT_AMPLITUDE))
            tones?.startTone(ToneGenerator.TONE_PROP_ACK, 120)
        }

        fun reject() {
            vibrator?.vibrate(VibrationEffect.createWaveform(longArrayOf(0, 30, 70, 30), -1))
            tones?.startTone(ToneGenerator.TONE_PROP_NACK, 150)
        }
    }

class DeviceAacOutput
    @Inject
    constructor(
        private val speaker: TtsSpeaker,
        private val feedback: SelectionFeedback,
    ) : AacOutput {
        override val speechStatus: StateFlow<SpeechStatus> = speaker.status

        override fun perform(effects: List<AacEffect>) {
            for (effect in effects) {
                when (effect) {
                    AacEffect.Confirm -> feedback.confirm()
                    AacEffect.Rejected -> feedback.reject()
                    is AacEffect.Speak -> speaker.speak(effect.text)
                }
            }
        }
    }
