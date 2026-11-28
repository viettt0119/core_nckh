package app.eyegaze.domain.aac

import org.junit.jupiter.api.Test
import java.io.File
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class AacSessionTest {
    private val set = BoardSet.parse(File(System.getProperty("eyegaze.boards"), "vi.json").readText())

    private fun AacSession.cell(label: String): Int {
        val index = state.board.cells.indexOfFirst { it?.label == label }
        require(index >= 0) { "No cell '$label' on board '${state.board.id}'" }
        return index
    }

    private fun AacSession.tap(label: String): List<AacEffect> = select(cell(label))

    @Test
    fun `phrases are spoken immediately`() {
        val session = AacSession(set)
        assertEquals(listOf(AacEffect.Confirm, AacEffect.Speak("Có")), session.tap("Có"))
        session.tap("Nhu cầu")
        assertEquals("needs", session.state.board.id)
        assertEquals(listOf(AacEffect.Confirm, AacEffect.Speak("Tôi muốn uống nước.")), session.tap("Uống nước"))
    }

    @Test
    fun `back and home navigate, back at the root is rejected`() {
        val session = AacSession(set)
        assertEquals(listOf(AacEffect.Rejected), session.select(-1))
        assertFalse(session.state.canGoBack)
        session.tap("Cảm giác")
        session.tap("Đau")
        assertEquals("pain", session.state.board.id)
        assertEquals(listOf(AacEffect.Confirm, AacEffect.Speak("Tôi đau đầu.")), session.tap("Đầu"))
        session.tap("Quay lại")
        assertEquals("feelings", session.state.board.id)
        session.tap("Quay lại")
        assertEquals("home", session.state.board.id)
        session.tap("Bàn phím")
        session.tap("Trang chính")
        assertEquals("home", session.state.board.id)
        assertFalse(session.state.canGoBack)
    }

    @Test
    fun `typing, tone, backspace and speak message`() {
        val session = AacSession(set)
        session.tap("Bàn phím")
        // "việt": v (kb6 via Thêm…), i (kb3), ê (kb2), t (kb5 via Thêm…), then the heavy tone.
        session.tap("Thêm…")
        session.tap("ư v x y ␣")
        session.tap("v")
        assertEquals("keyboard", session.state.board.id)
        session.tap("h i k l m")
        session.tap("i")
        session.tap("d đ e ê g")
        session.tap("ê")
        session.tap("Thêm…")
        session.tap("q r s t u")
        session.tap("t")
        assertEquals("viêt", session.state.message)
        session.tap("Thêm…")
        session.tap("Dấu thanh")
        session.tap("Nặng ạ")
        assertEquals("việt", session.state.message)
        assertEquals("keyboard", session.state.board.id)

        session.tap("Thêm…")
        assertEquals(listOf(AacEffect.Confirm), session.tap("Xoá"))
        assertEquals("việ", session.state.message)
        assertEquals(listOf(AacEffect.Confirm, AacEffect.Speak("việ")), session.tap("Đọc to"))
        assertEquals("", session.state.message) // clear_after
        assertEquals(listOf(AacEffect.Rejected), session.tap("Xoá"))
        assertEquals(listOf(AacEffect.Rejected), session.tap("Đọc to"))
        session.tap("Dấu thanh")
        assertEquals(listOf(AacEffect.Rejected), session.tap("Sắc á")) // nothing to tone
        assertEquals("tones", session.state.board.id) // stays so the user can go back
    }

    @Test
    fun `message length is capped`() {
        val session = AacSession(set, maxMessageLength = 1)
        session.tap("Bàn phím")
        session.tap("a ă â b c")
        assertEquals(listOf(AacEffect.Confirm), session.tap("a"))
        session.tap("a ă â b c")
        assertEquals(listOf(AacEffect.Rejected), session.tap("b"))
        assertTrue(session.state.message == "a")
    }
}
