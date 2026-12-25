"""Extract spoken body text from the reading order of an EPUB."""

from __future__ import annotations

import re
from pathlib import Path
from posixpath import dirname, join, normpath
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile

_EPUB_TYPE = "{http://www.idpf.org/2007/ops}type"
_NOTES = {"footnote", "footnotes", "endnote", "endnotes", "rearnote", "rearnotes"}
_SKIP = {"nav", "script", "style"}
_BLOCKS = {
    "p",
    "div",
    "section",
    "article",
    "li",
    "blockquote",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "tr",
    "br",
    "hr",
}


def _name(element: ET.Element) -> str:
    return element.tag.rsplit("}", 1)[-1]


def _semantics(element: ET.Element) -> set[str]:
    return set(element.get(_EPUB_TYPE, "").split()) | {
        role.removeprefix("doc-") for role in element.get("role", "").split()
    }


def _resolve(current: str, href: str) -> tuple[str, str] | None:
    url = urlsplit(href)
    if url.scheme or url.netloc:
        return None
    path = normpath(join(dirname(current), unquote(url.path))) if url.path else current
    if path.startswith(("/", "../")) or path == "..":
        return None
    return path, unquote(url.fragment)


def _xml(book: ZipFile, name: str) -> ET.Element:
    info = book.getinfo(name)
    if info.file_size > 32 * 1024 * 1024:
        raise ValueError(f"EPUB document is too large: {name}")
    return ET.fromstring(book.read(info))


def _render(
    element: ET.Element,
    path: str,
    note_targets: set[tuple[str, str]],
    output: list[str],
) -> None:
    name = _name(element)
    semantics = _semantics(element)
    if (
        name in _SKIP
        or semantics & (_NOTES | {"noteref", "backlink"})
        or "hidden" in element.attrib
        or (path, element.get("id", "")) in note_targets
        or (name == "a" and _resolve(path, element.get("href", "")) in note_targets)
    ):
        return
    if name in _BLOCKS:
        output.append("\n")
    output.append(re.sub(r"\s+", " ", element.text or ""))
    for child in element:
        _render(child, path, note_targets, output)
        output.append(re.sub(r"\s+", " ", child.tail or ""))
    if name in _BLOCKS:
        output.append("\n")


def extract_epub(path: Path) -> str:
    """Read local XHTML spine entries and omit semantically identified notes."""
    try:
        with ZipFile(path) as book:
            container = _xml(book, "META-INF/container.xml")
            package_path = container.find(".//{*}rootfile").attrib["full-path"]
            package = _xml(book, package_path)
            manifest = {
                item.attrib["id"]: item
                for item in package.findall("./{*}manifest/{*}item")
            }
            spine = package.findall("./{*}spine/{*}itemref")
            notes: set[tuple[str, str]] = set()
            documents = {}
            for item in manifest.values():
                if item.get("media-type") not in {"application/xhtml+xml", "text/html"}:
                    continue
                location = _resolve(package_path, item.attrib["href"])
                if location is None:
                    continue
                member, _ = location
                body = _xml(book, member).find(".//{*}body")
                if body is None:
                    continue
                documents[member] = body
                for node in body.iter():
                    semantics = _semantics(node)
                    if "noteref" in semantics and node.get("href"):
                        target = _resolve(member, node.attrib["href"])
                        if target and target[1]:
                            notes.add(target)
                    if semantics & _NOTES:
                        if node is body:
                            notes.add((member, ""))
                        for descendant in node.iter():
                            if identifier := descendant.get("id"):
                                notes.add((member, identifier))
            output: list[str] = []
            for entry in spine:
                item = manifest[entry.attrib["idref"]]
                if (
                    entry.get("linear") == "no"
                    or "nav" in item.get("properties", "").split()
                ):
                    continue
                location = _resolve(package_path, item.attrib["href"])
                if location is not None and location[0] in documents:
                    _render(documents[location[0]], location[0], notes, output)
                    output.append("\n")
    except (BadZipFile, ET.ParseError, KeyError, AttributeError, RuntimeError) as exc:
        raise ValueError(f"Cannot read EPUB package or XHTML: {exc}") from exc
    return (
        "\n".join(
            line
            for row in "".join(output).splitlines()
            if (line := " ".join(row.split()))
        )
        + "\n"
    )
