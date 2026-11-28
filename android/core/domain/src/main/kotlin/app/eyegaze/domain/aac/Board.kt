package app.eyegaze.domain.aac

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.SerializationException
import kotlinx.serialization.json.Json

/**
 * A set of communication boards (`assets/boards/<language>.json`). Every board has exactly `rows × cols`
 * cells, matching the gaze grid one to one; `null` cells are left empty.
 */
@Serializable
public data class BoardSet(
    val version: Int,
    val language: String,
    val rows: Int,
    val cols: Int,
    val start: String,
    val boards: List<Board>,
) {
    public fun board(id: String): Board =
        boards.firstOrNull { it.id == id } ?: throw BoardException("Unknown board '$id'")

    public companion object {
        public const val SUPPORTED_VERSION: Int = 1
        private val json = Json { ignoreUnknownKeys = false }

        /** Parses and validates; throws [BoardException] describing every problem found. */
        public fun parse(text: String): BoardSet {
            val set =
                try {
                    json.decodeFromString(serializer(), text)
                } catch (e: SerializationException) {
                    throw BoardException("Malformed board set: ${e.message}", e)
                } catch (e: IllegalArgumentException) {
                    throw BoardException("Invalid board set: ${e.message}", e)
                }
            val problems = BoardValidator.problems(set)
            if (problems.isNotEmpty()) throw BoardException("Invalid board set:\n- " + problems.joinToString("\n- "))
            return set
        }
    }
}

@Serializable
public data class Board(
    val id: String,
    val title: String,
    val cells: List<Cell?>,
    /** Show the message being typed (keyboard boards). */
    @SerialName("show_message") val showMessage: Boolean = false,
)

@Serializable
public data class Cell(
    val label: String,
    val icon: String? = null,
    val action: AacAction,
)

/** What to do after an editing action. */
@Serializable
public enum class After {
    @SerialName("stay")
    STAY,

    @SerialName("back")
    BACK,

    @SerialName("home")
    HOME,
}

/** Everything a cell can do. All actions are offline: speech uses the on-device TTS engine. */
@Serializable
public sealed interface AacAction {
    /** Says [text] aloud immediately. */
    @Serializable
    @SerialName("speak")
    public data class Speak(
        val text: String,
    ) : AacAction

    /** Adds [text] to the message; then stays, goes back/home, or returns to [returnTo]. */
    @Serializable
    @SerialName("append")
    public data class Append(
        val text: String,
        val then: After = After.STAY,
        @SerialName("return_to") val returnTo: String? = null,
    ) : AacAction

    /** Puts [tone] on the last word of the message. */
    @Serializable
    @SerialName("tone")
    public data class ToneMark(
        val tone: Tone,
        val then: After = After.STAY,
        @SerialName("return_to") val returnTo: String? = null,
    ) : AacAction

    @Serializable
    @SerialName("backspace")
    public data object Backspace : AacAction

    /** Says the whole message aloud, optionally clearing it. */
    @Serializable
    @SerialName("speak_message")
    public data class SpeakMessage(
        @SerialName("clear_after") val clearAfter: Boolean = false,
    ) : AacAction

    @Serializable
    @SerialName("clear")
    public data object Clear : AacAction

    @Serializable
    @SerialName("navigate")
    public data class Navigate(
        val board: String,
    ) : AacAction

    @Serializable
    @SerialName("back")
    public data object Back : AacAction

    @Serializable
    @SerialName("home")
    public data object Home : AacAction
}

public class BoardException(
    message: String,
    cause: Throwable? = null,
) : IllegalArgumentException(message, cause)

/** Structural checks that make a board set safe to use with gaze only (no dead ends, no broken links). */
public object BoardValidator {
    public const val MAX_LABEL: Int = 40
    public const val MAX_TEXT: Int = 500

    public fun problems(set: BoardSet): List<String> {
        val problems = mutableListOf<String>()
        if (set.version != BoardSet.SUPPORTED_VERSION) problems += "unsupported version ${set.version}"
        if (set.rows !in 1..12 || set.cols !in 1..12) problems += "grid ${set.rows}x${set.cols} out of range"
        if (set.language.isBlank()) problems += "language is blank"
        val ids = set.boards.map { it.id }
        ids
            .groupBy { it }
            .filter { it.value.size > 1 }
            .keys
            .forEach { problems += "duplicate board id '$it'" }
        if (set.start !in ids) problems += "start board '${set.start}' does not exist"
        val size = set.rows * set.cols
        for (board in set.boards) {
            val where = "board '${board.id}'"
            if (board.id.isBlank()) problems += "a board has a blank id"
            if (board.title.isBlank()) problems += "$where has a blank title"
            if (board.cells.size != size) problems += "$where has ${board.cells.size} cells, the grid has $size"
            if (board.cells.all { it == null }) problems += "$where has no cells"
            val canLeave = board.cells.any { it?.action is AacAction.Back || it?.action is AacAction.Home }
            if (board.id != set.start && !canLeave) problems += "$where is a dead end (needs a back or home cell)"
            board.cells.forEachIndexed { i, cell ->
                if (cell == null) return@forEachIndexed
                val at = "$where cell ${i + 1}"
                if (cell.label.isBlank() ||
                    cell.label.length > MAX_LABEL
                ) {
                    problems += "$at label must be 1..$MAX_LABEL characters"
                }
                when (val a = cell.action) {
                    is AacAction.Speak ->
                        if (a.text.isBlank() ||
                            a.text.length > MAX_TEXT
                        ) {
                            problems += "$at speak text invalid"
                        }
                    is AacAction.Append -> {
                        if (a.text.isEmpty() || a.text.length > MAX_TEXT) problems += "$at append text invalid"
                        if (a.returnTo != null &&
                            a.returnTo !in ids
                        ) {
                            problems += "$at returns to unknown board '${a.returnTo}'"
                        }
                    }
                    is AacAction.ToneMark ->
                        if (a.returnTo != null &&
                            a.returnTo !in ids
                        ) {
                            problems += "$at returns to unknown board '${a.returnTo}'"
                        }
                    is AacAction.Navigate ->
                        if (a.board !in
                            ids
                        ) {
                            problems += "$at navigates to unknown board '${a.board}'"
                        }
                    else -> Unit
                }
            }
        }
        if (set.start in ids) {
            val reachable = reachableFrom(set)
            (ids.toSet() - reachable).forEach { problems += "board '$it' is unreachable from '${set.start}'" }
        }
        return problems
    }

    private fun reachableFrom(set: BoardSet): Set<String> {
        val byId = set.boards.associateBy { it.id }
        val seen = mutableSetOf(set.start)
        val queue = ArrayDeque(listOf(set.start))
        while (queue.isNotEmpty()) {
            val board = byId[queue.removeFirst()] ?: continue
            for (cell in board.cells) {
                val target = (cell?.action as? AacAction.Navigate)?.board ?: continue
                if (seen.add(target)) queue.addLast(target)
            }
        }
        return seen
    }
}
