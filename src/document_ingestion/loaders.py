"""Load supported source formats into the shared document model."""

import csv
import hashlib
import re
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from document_ingestion.models import Document

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".csv", ".html", ".htm"}


class IngestionError(Exception):
    """Raised when a source cannot be read or parsed."""


def _document_id(source: str, locator: str, content: str) -> str:
    material = "\0".join((source, locator, content))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _identity_source(path: Path) -> str:
    """Use repository-relative identities for local files when possible."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return str(resolved)


def _make_document(
    *,
    source: str,
    locator: str,
    title: str,
    content: str,
    document_type: str,
    identity_source: str | None = None,
    section: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> Document:
    return Document(
        document_id=_document_id(identity_source or source, locator, content),
        title=title,
        content=content,
        source=source,
        section=section,
        document_type=document_type,
        metadata=metadata or {},
    )


def load_txt(path: str | Path) -> list[Document]:
    file_path = Path(path)
    source = str(file_path.resolve())
    try:
        content = file_path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        raise IngestionError(f"Unable to read text file {file_path}: {exc}") from exc

    return [
        _make_document(
            source=source,
            locator="",
            title=file_path.stem,
            content=content,
            document_type="txt",
            identity_source=_identity_source(file_path),
            metadata={"path": source},
        )
    ]


def load_csv(path: str | Path) -> list[Document]:
    file_path = Path(path)
    source = str(file_path.resolve())
    documents = []
    content_fields = ("content", "article", "text", "abstract")
    title_fields = ("title", "document_title", "name")
    section_fields = ("section", "section_name", "section_names")

    try:
        with file_path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames:
                raise IngestionError(f"CSV file has no header: {file_path}")
            fields = {name.casefold(): name for name in reader.fieldnames if name}
            content_field = next((fields[name] for name in content_fields if name in fields), None)
            title_field = next((fields[name] for name in title_fields if name in fields), None)
            section_field = next((fields[name] for name in section_fields if name in fields), None)

            if content_field is None:
                raise IngestionError(
                    f"CSV file needs one of these content columns: {', '.join(content_fields)}"
                )

            for row_number, row in enumerate(reader, start=2):
                content = row.get(content_field) or ""
                title = (row.get(title_field) if title_field else None) or f"{file_path.stem} - row {row_number}"
                section = (row.get(section_field) if section_field else None) or None
                metadata = {key: value for key, value in row.items() if key is not None}
                metadata["row_number"] = row_number
                documents.append(
                    _make_document(
                        source=source,
                        locator=str(row_number),
                        title=title,
                        content=content,
                        document_type="csv",
                        identity_source=_identity_source(file_path),
                        section=section,
                        metadata=metadata,
                    )
                )
    except IngestionError:
        raise
    except (OSError, UnicodeError, csv.Error) as exc:
        raise IngestionError(f"Unable to read CSV file {file_path}: {exc}") from exc
    return documents


def load_pdf(path: str | Path) -> list[Document]:
    file_path = Path(path)
    source = str(file_path.resolve())
    try:
        import pymupdf
    except ImportError as exc:
        raise IngestionError("PDF support requires PyMuPDF; install it with `pip install -r requirements.txt`.") from exc

    try:
        with pymupdf.open(file_path) as pdf:
            title = (pdf.metadata or {}).get("title") or file_path.stem
            page_count = len(pdf)
            documents = []
            for page_index, page in enumerate(pdf):
                documents.append(
                    _make_document(
                        source=source,
                        locator=str(page_index + 1),
                        title=title,
                        content=page.get_text("text"),
                        document_type="pdf",
                        identity_source=_identity_source(file_path),
                        section=f"Page {page_index + 1}",
                        metadata={"path": source, "page_number": page_index + 1, "page_count": page_count},
                    )
                )
            return documents
    except (OSError, RuntimeError, ValueError) as exc:
        raise IngestionError(f"Unable to read PDF file {file_path}: {exc}") from exc


class _PageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []
        self.headings: list[str] = []
        self._title_depth = 0
        self._head_depth = 0
        self._ignored_depth = 0
        self._heading_depth = 0
        self._current_heading: list[str] = []

    def handle_starttag(self, tag: str, _attrs: list[tuple[str, str | None]]) -> None:
        if tag == "head":
            self._head_depth += 1
        elif tag in {"script", "style", "noscript"}:
            self._ignored_depth += 1
        elif tag == "title":
            self._title_depth += 1
        elif re.fullmatch(r"h[1-6]", tag):
            self._heading_depth += 1
            self._current_heading = []
        elif tag in {"br", "p", "div", "li", "section", "article", "tr"}:
            self.text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag == "head" and self._head_depth:
            self._head_depth -= 1
        elif tag in {"script", "style", "noscript"} and self._ignored_depth:
            self._ignored_depth -= 1
        elif tag == "title" and self._title_depth:
            self._title_depth -= 1
        elif re.fullmatch(r"h[1-6]", tag) and self._heading_depth:
            heading = " ".join("".join(self._current_heading).split())
            if heading:
                self.headings.append(heading)
            self._heading_depth -= 1
            self.text_parts.append("\n")
        elif tag in {"p", "div", "li", "section", "article", "tr"}:
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._ignored_depth:
            return
        if self._title_depth:
            self.title_parts.append(data)
        if self._heading_depth and not self._head_depth:
            self._current_heading.append(data)
        if not self._head_depth:
            self.text_parts.append(data)


def load_html(source: str | Path, timeout: float = 15.0) -> list[Document]:
    source_text = str(source)
    parsed = urllib.parse.urlparse(source_text)
    is_url = parsed.scheme in {"http", "https"} and bool(parsed.netloc)
    if is_url:
        try:
            request = urllib.request.Request(source_text, headers={"User-Agent": "DocumentIngestion/1.0"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read()
                charset = response.headers.get_content_charset() or "utf-8"
            html = body.decode(charset, errors="replace")
            trace_source = source_text
        except (urllib.error.URLError, TimeoutError, UnicodeError, ValueError) as exc:
            raise IngestionError(f"Unable to fetch HTML page {source_text}: {exc}") from exc
    else:
        path = Path(source)
        trace_source = str(path.resolve())
        try:
            html = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError) as exc:
            raise IngestionError(f"Unable to read HTML file {path}: {exc}") from exc

    parser = _PageParser()
    try:
        parser.feed(html)
        parser.close()
    except (ValueError, AssertionError) as exc:
        raise IngestionError(f"Unable to parse HTML source {trace_source}: {exc}") from exc

    title = " ".join("".join(parser.title_parts).split())
    if not title:
        title = parser.headings[0] if parser.headings else Path(urllib.parse.urlparse(trace_source).path).stem or trace_source
    content = "\n".join(parser.text_parts)
    return [
        _make_document(
            source=trace_source,
            locator="",
            title=title,
            content=content,
            document_type="html",
            identity_source=(
                trace_source if is_url else _identity_source(Path(source))
            ),
            section=parser.headings[0] if parser.headings else None,
            metadata={"headings": parser.headings},
        )
    ]


def load_source(source: str | Path) -> list[Document]:
    source_text = str(source)
    parsed = urllib.parse.urlparse(source_text)
    if parsed.scheme in {"http", "https"} and parsed.netloc:
        return load_html(source_text)

    path = Path(source)
    suffix = path.suffix.casefold()
    if suffix == ".pdf":
        return load_pdf(path)
    if suffix == ".txt":
        return load_txt(path)
    if suffix == ".csv":
        return load_csv(path)
    if suffix in {".html", ".htm"}:
        return load_html(path)
    raise IngestionError(f"Unsupported source type: {source}")
