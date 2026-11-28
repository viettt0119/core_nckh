package app.eyegaze.domain.aac

import org.junit.jupiter.api.Test
import org.junit.jupiter.params.ParameterizedTest
import org.junit.jupiter.params.provider.CsvSource
import java.text.Normalizer
import kotlin.test.assertEquals

class VietnameseTextTest {
    @ParameterizedTest(name = "{0} + {1} = {2}")
    @CsvSource(
        // single vowel, hats, horns, breves
        "a, SAC, á",
        "ca, HUYEN, cà",
        "viêt, NANG, việt",
        "tiêng, SAC, tiếng",
        "ăn, SAC, ắn",
        "đâu, HUYEN, đầu",
        // horn pairs: tone on the last modified vowel
        "ngươi, HUYEN, người",
        "rươu, NANG, rượu",
        "mưa, SAC, mứa",
        // qu / gi belong to the consonant
        "quy, SAC, quý",
        "qua, HOI, quả",
        "quôc, SAC, quốc",
        "gia, SAC, giá",
        "gi, HUYEN, gì",
        "giư, NGA, giữ",
        "giương, HUYEN, giường",
        // two vowels: open syllable → first, closed syllable → second
        "mua, SAC, múa",
        "tai, SAC, tái",
        "hoa, SAC, hóa",
        "khoe, HOI, khỏe",
        "hoan, SAC, hoán",
        "toan, SAC, toán",
        // three vowels → middle (unless a modified vowel exists)
        "oai, NGA, oãi",
        "xoay, SAC, xoáy",
        "tuôi, HOI, tuổi",
        "khuyên, HUYEN, khuyền",
        // retoning and removing a tone
        "tá, HUYEN, tà",
        "tá, NGANG, ta",
        "người, SAC, ngưới",
        // case is preserved
        "Viêt, NANG, Việt",
        "ĐA, SAC, ĐÁ",
    )
    fun `places the tone on the right vowel`(
        word: String,
        tone: Tone,
        expected: String,
    ) {
        val actual = VietnameseText.applyTone(word, tone)
        assertEquals(expected, actual)
        assertEquals(Normalizer.normalize(actual, Normalizer.Form.NFC), actual) // always NFC
    }

    @Test
    fun `only the last word changes and trailing punctuation is kept`() {
        assertEquals("xin chào", VietnameseText.applyTone("xin chao", Tone.HUYEN))
        assertEquals("tôi khát!", VietnameseText.applyTone("tôi khat!", Tone.SAC))
        assertEquals("tôi khát ", VietnameseText.applyTone("tôi khat ", Tone.SAC))
    }

    @Test
    fun `nothing to tone leaves the text unchanged`() {
        assertEquals("", VietnameseText.applyTone("", Tone.SAC))
        assertEquals("bc", VietnameseText.applyTone("bc", Tone.SAC))
        assertEquals("123 ", VietnameseText.applyTone("123 ", Tone.SAC))
        assertEquals("ta", VietnameseText.applyTone("ta", Tone.NGANG)) // already level
    }

    @Test
    fun `decomposed input is handled`() {
        val nfd = Normalizer.normalize("viêt", Normalizer.Form.NFD)
        assertEquals("việt", VietnameseText.applyTone(nfd, Tone.NANG))
    }

    @Test
    fun `backspace removes whole letters`() {
        assertEquals("việ", VietnameseText.dropLastCharacter("việt"))
        assertEquals("vi", VietnameseText.dropLastCharacter(Normalizer.normalize("việ", Normalizer.Form.NFD)))
        assertEquals("a", VietnameseText.dropLastCharacter("a👍"))
        assertEquals("", VietnameseText.dropLastCharacter(""))
    }
}
