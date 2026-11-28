package app.eyegaze.domain.aac

/** Side effects for the platform layer to perform (speech, feedback). */
public sealed interface AacEffect {
    public data class Speak(
        val text: String,
    ) : AacEffect

    /** The selection did something: confirm with haptic/sound feedback. */
    public data object Confirm : AacEffect

    /** The selection could not do anything (empty cell, nothing to delete…): softer feedback. */
    public data object Rejected : AacEffect
}

public data class AacState(
    val board: Board,
    val message: String,
    val canGoBack: Boolean,
)

/**
 * Navigation and editing state of the communication boards. Pure and synchronous: [select] returns the
 * effects to perform. Not thread-safe; the caller serializes access.
 */
public class AacSession(
    private val set: BoardSet,
    private val maxMessageLength: Int = BoardValidator.MAX_TEXT,
) {
    private val stack = ArrayDeque<String>()
    private var current: String = set.start
    private var message: String = ""

    public val state: AacState get() = AacState(set.board(current), message, stack.isNotEmpty())

    public fun select(cellIndex: Int): List<AacEffect> {
        val cell = set.board(current).cells.getOrNull(cellIndex) ?: return listOf(AacEffect.Rejected)
        return when (val action = cell.action) {
            is AacAction.Speak -> listOf(AacEffect.Confirm, AacEffect.Speak(action.text))
            is AacAction.Append -> {
                if (message.length + action.text.length > maxMessageLength) return listOf(AacEffect.Rejected)
                message += action.text
                after(action.then, action.returnTo)
                listOf(AacEffect.Confirm)
            }
            is AacAction.ToneMark -> {
                val toned = VietnameseText.applyTone(message, action.tone)
                if (toned == message) return listOf(AacEffect.Rejected)
                message = toned
                after(action.then, action.returnTo)
                listOf(AacEffect.Confirm)
            }
            AacAction.Backspace -> {
                if (message.isEmpty()) return listOf(AacEffect.Rejected)
                message = VietnameseText.dropLastCharacter(message)
                listOf(AacEffect.Confirm)
            }
            is AacAction.SpeakMessage -> {
                if (message.isBlank()) return listOf(AacEffect.Rejected)
                val text = message
                if (action.clearAfter) message = ""
                listOf(AacEffect.Confirm, AacEffect.Speak(text))
            }
            AacAction.Clear -> {
                if (message.isEmpty()) return listOf(AacEffect.Rejected)
                message = ""
                listOf(AacEffect.Confirm)
            }
            is AacAction.Navigate -> {
                stack.addLast(current)
                current = action.board
                listOf(AacEffect.Confirm)
            }
            AacAction.Back -> {
                if (stack.isEmpty()) return listOf(AacEffect.Rejected)
                current = stack.removeLast()
                listOf(AacEffect.Confirm)
            }
            AacAction.Home -> {
                stack.clear()
                current = set.start
                listOf(AacEffect.Confirm)
            }
        }
    }

    private fun after(
        then: After,
        returnTo: String?,
    ) {
        if (returnTo != null) {
            // Unwind to an ancestor if possible (keeps Back meaningful), otherwise jump there.
            if (returnTo != current && returnTo in stack) {
                while (stack.last() != returnTo) stack.removeLast()
                current = stack.removeLast()
            } else if (returnTo != current) {
                stack.addLast(current)
                current = returnTo
            }
            return
        }
        when (then) {
            After.STAY -> Unit
            After.BACK -> if (stack.isNotEmpty()) current = stack.removeLast()
            After.HOME -> {
                stack.clear()
                current = set.start
            }
        }
    }
}
