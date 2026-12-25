from pathlib import Path
from zipfile import ZipFile

from core.pipeline.agentic import AgenticProject, initialize


def test_epub_snapshot_skips_structural_notes(tmp_path: Path) -> None:
    book = tmp_path / "story.epub"
    with ZipFile(book, "w") as archive:
        archive.writestr(
            "META-INF/container.xml",
            '<container><rootfiles><rootfile full-path="OPS/book.opf"/></rootfiles></container>',
        )
        archive.writestr(
            "OPS/book.opf",
            """
        <package><manifest>
        <item id="notes" href="notes.xhtml" media-type="application/xhtml+xml"/>
        <item id="chapter" href="chapter.xhtml" media-type="application/xhtml+xml"/>
        <item id="nav" href="nav.xhtml" properties="nav" media-type="application/xhtml+xml"/>
        </manifest><spine><itemref idref="nav"/><itemref idref="chapter"/><itemref idref="notes"/></spine></package>
        """,
        )
        archive.writestr(
            "OPS/chapter.xhtml",
            """
        <html xmlns:epub="http://www.idpf.org/2007/ops"><body>
        <h1>第一章</h1>
        <p>出发<a href="notes.xhtml#n1">[1]</a>！<a epub:type="noteref" href="notes.xhtml#n2">[2]</a>继续走。</p>
        <aside role="doc-footnote">章内脚注</aside>
        <p>Read<em> carefully</em> now.</p>
        </body></html>
        """,
        )
        archive.writestr(
            "OPS/notes.xhtml",
            """
        <html><body><p role="doc-endnote" id="n1">尾注一</p><p id="n2">尾注二</p></body></html>
        """,
        )
        archive.writestr("OPS/nav.xhtml", "<html><body><p>目录</p></body></html>")
    original = book.read_bytes()
    project_dir = tmp_path / "epub_story"
    initialize(book, project_dir)
    assert (
        AgenticProject(project_dir).text
        == "第一章\n出发！继续走。\nRead carefully now.\n"
    )
    assert book.read_bytes() == original
