package app.eyegaze.domain.aac

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import java.text.Normalizer

/** The six Vietnamese tones; [mark] is the Unicode combining character (null for the level tone). */
@Serializable
public enum class Tone(
    public val mark: Char?,
) {
    @SerialName("ngang")
    NGANG(null),

    @SerialName("sac")
    SAC('́'),

    @SerialName("huyen")
    HUYEN('̀'),

    @SerialName("hoi")
    HOI('̉'),

    @SerialName("nga")
    NGA('̃'),

    @SerialName("nang")
    NANG('̣'),
}

/**
 * Tone placement for typing Vietnamese one letter at a time (the gaze keyboard types base letters such as
 * "ê" or "ơ", then a tone). Works on Unicode NFD so letters with hats/horns/breves keep them.
 *
 * Placement rules (traditional style for open syllables, e.g. "hòa", "thúy"):
 * 1. "qu" / "gi" + vowel: the u / i belongs to the consonant.
 * 2. A vowel carrying a circumflex, breve or horn takes the tone (the last one: "ươ" → on ơ).
 * 3. Otherwise one vowel → that vowel; three vowels → the middle one; two vowels → the second one when a
 *    final consonant follows ("toán"), else the first ("múa", "tái").
 */
public object VietnameseText {
    private val toneMarks: Set<Char> = Tone.entries.mapNotNull { it.mark }.toSet()
    private val vowelModifiers = setOf('̂', '̆', '̛') // circumflex, breve, horn
    private const val VOWELS = "aeiouy"

    private class Letter(
        val base: Char,
        val marks: MutableList<Char>,
    ) {
        val isVowel: Boolean get() = base.lowercaseChar() in VOWELS
        val hasModifier: Boolean get() = marks.any { it in vowelModifiers }
    }

    /**
     * Applies [tone] to the last word of [text] (replacing any tone it already has).
     * Returns [text] unchanged when the last word has no vowel to carry a tone.
     */
    public fun applyTone(
        text: String,
        tone: Tone,
    ): String {
        val nfc = Normalizer.normalize(text, Normalizer.Form.NFC)
        val end = nfc.indexOfLast { it.isLetter() } + 1
        if (end == 0) return text
        var start = end
        while (start > 0 && nfc[start - 1].isLetter()) start--
        val toned = toneWord(nfc.substring(start, end), tone) ?: return text
        val result = nfc.substring(0, start) + toned + nfc.substring(end)
        return if (result == nfc) text else result
    }

    private fun toneWord(
        word: String,
        tone: Tone,
    ): String? {
        val letters = decompose(word)
        letters.forEach { letter -> letter.marks.removeAll { it in toneMarks } }
        val vowelIdx = letters.indices.filter { letters[it].isVowel }.toMutableList()
        val lower = letters.joinToString("") { it.base.lowercase() }
        if (lower.startsWith("qu") && vowelIdx.size > 1) vowelIdx.remove(1)
        if (lower.startsWith("gi") && vowelIdx.size > 1 && vowelIdx.first() == 1) vowelIdx.remove(1)
        if (vowelIdx.isEmpty()) return null
        val target =
            vowelIdx.lastOrNull { letters[it].hasModifier }
                ?: when (vowelIdx.size) {
                    1 -> vowelIdx[0]
                    2 -> if (vowelIdx[1] < letters.lastIndex) vowelIdx[1] else vowelIdx[0]
                    else -> vowelIdx[1]
                }
        tone.mark?.let { letters[target].marks.add(it) }
        val rebuilt = buildString { letters.forEach { l -> append(l.base).append(l.marks.toCharArray()) } }
        return Normalizer.normalize(rebuilt, Normalizer.Form.NFC)
    }

    private fun decompose(word: String): List<Letter> {
        val nfd = Normalizer.normalize(word, Normalizer.Form.NFD)
        val letters = mutableListOf<Letter>()
        for (ch in nfd) {
            if (Character.getType(ch) == Character.NON_SPACING_MARK.toInt() && letters.isNotEmpty()) {
                letters.last().marks.add(ch)
            } else {
                letters.add(Letter(ch, mutableListOf()))
            }
        }
        return letters
    }

    /** Removes the last user-perceived character (handles surrogate pairs; NFC keeps Vietnamese letters whole). */
    public fun dropLastCharacter(text: String): String {
        if (text.isEmpty()) return text
        val nfc = Normalizer.normalize(text, Normalizer.Form.NFC)
        return nfc.substring(0, nfc.offsetByCodePoints(nfc.length, -1))
    }
}
