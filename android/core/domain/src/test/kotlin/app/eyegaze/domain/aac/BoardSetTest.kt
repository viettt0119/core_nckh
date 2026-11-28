package app.eyegaze.domain.aac

import org.junit.jupiter.api.Test
import org.junit.jupiter.api.assertThrows
import java.io.File
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class BoardSetTest {
    private val shipped = File(System.getProperty("eyegaze.boards"), "vi.json")

    @Test
    fun `the shipped Vietnamese boards are valid and match the 3x2 grid`() {
        val set = BoardSet.parse(shipped.readText())
        assertEquals("vi-VN", set.language)
        assertEquals(3, set.rows)
        assertEquals(2, set.cols)
        assertEquals("Trang chính", set.board(set.start).title)
        assertTrue(set.boards.all { it.cells.size == 6 })
        assertTrue(BoardValidator.problems(set).isEmpty())
    }

    private fun minimal(
        extraBoards: String = "",
        homeCells: String? = null,
    ): String {
        val home =
            homeCells ?: """
            {"label":"Có","action":{"type":"speak","text":"Có"}},
            {"label":"Thêm","action":{"type":"navigate","board":"more"}}"""
        return """
            {"version":1,"language":"vi-VN","rows":1,"cols":2,"start":"home","boards":[
              {"id":"home","title":"Trang chính","cells":[$home]},
              {"id":"more","title":"Thêm","cells":[null,{"label":"Quay lại","action":{"type":"back"}}]}
              $extraBoards
            ]}
            """.trimIndent()
    }

    @Test
    fun `a minimal valid set parses`() {
        val set = BoardSet.parse(minimal())
        assertEquals(2, set.boards.size)
    }

    @Test
    fun `structural problems are all reported`() {
        val broken =
            minimal(
                extraBoards = """,
                {"id":"more","title":"Dup","cells":[null,null]},
                {"id":"orphan","title":"Lạc","cells":[{"label":"x","action":{"type":"navigate","board":"nowhere"}},null]}""",
            )
        val e = assertThrows<BoardException> { BoardSet.parse(broken) }
        val text = e.message!!
        assertTrue("duplicate board id 'more'" in text, text)
        assertTrue("navigates to unknown board 'nowhere'" in text, text)
        assertTrue("board 'orphan' is a dead end" in text, text)
        assertTrue("board 'orphan' is unreachable" in text, text)
    }

    @Test
    fun `wrong cell count, bad references and malformed json are rejected`() {
        assertThrows<BoardException> {
            BoardSet.parse(minimal(homeCells = """{"label":"Có","action":{"type":"speak","text":"Có"}}"""))
        }
        assertThrows<BoardException> {
            BoardSet.parse(
                minimal(
                    homeCells = """
                    {"label":"a","action":{"type":"append","text":"a","return_to":"missing"}},
                    {"label":"Thêm","action":{"type":"navigate","board":"more"}}""",
                ),
            )
        }
        assertThrows<BoardException> {
            BoardSet.parse(minimal(homeCells = """{"label":"?","action":{"type":"teleport"}},null"""))
        }
        assertThrows<BoardException> { BoardSet.parse("{") }
    }
}
