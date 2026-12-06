import csv
import json
from pathlib import Path

import pytest

from document_ingestion.cleaning import clean_documents
from document_ingestion.loaders import IngestionError, load_csv, load_html, load_pdf, load_txt
from document_ingestion.pipeline import ingest_sources


def test_txt_loader_keeps_source_and_cleaning_removes_artifacts(tmp_path: Path) -> None:
    text_file = tmp_path / "notes.txt"
    text_file.write_text("  A\u200b useful   sentence.\n\n\nNext line.\ufffd  ", encoding="utf-8")

    document = load_txt(text_file)[0]
    cleaned = clean_documents([document])

    assert len(cleaned) == 1
    assert cleaned[0].content == "A useful sentence.\n\nNext line."
    assert cleaned[0].source == str(text_file.resolve())
    assert cleaned[0].title == "notes"


def test_document_id_is_stable_for_relative_and_absolute_repository_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "source.txt").write_text("Stable content", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    relative = load_txt(Path("source.txt"))[0]
    absolute = load_txt(tmp_path / "source.txt")[0]

    assert relative.document_id == absolute.document_id
    assert relative.source == absolute.source


def test_csv_loader_retains_row_metadata_and_source(tmp_path: Path) -> None:
    csv_file = tmp_path / "papers.csv"
    with csv_file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["title", "article", "section", "authors"])
        writer.writeheader()
        writer.writerow(
            {"title": "Paper A", "article": "Research content", "section": "Methods", "authors": "A. Author"}
        )

    document = load_csv(csv_file)[0]

    assert document.content == "Research content"
    assert document.section == "Methods"
    assert document.source == str(csv_file.resolve())
    assert document.metadata["authors"] == "A. Author"
    assert document.metadata["row_number"] == 2


def test_local_html_loader_extracts_text_and_ignores_scripts(tmp_path: Path) -> None:
    html_file = tmp_path / "page.html"
    html_file.write_text(
        "<html><head><title>Local page</title><script>secret()</script></head>"
        "<body><h1>Overview</h1><p>Visible text</p></body></html>",
        encoding="utf-8",
    )

    document = load_html(html_file)[0]

    assert document.title == "Local page"
    assert "Visible text" in document.content
    assert "secret" not in document.content
    assert "Local page" not in document.content
    assert document.metadata["headings"] == ["Overview"]
    assert document.section == "Overview"
    assert document.source == str(html_file.resolve())


def test_html_url_loader_uses_response_charset(monkeypatch: pytest.MonkeyPatch) -> None:
    class Headers:
        def get_content_charset(self) -> str:
            return "utf-8"

    class Response:
        headers = Headers()

        def __enter__(self) -> "Response":
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def read(self) -> bytes:
            return "<title>Remote</title><p>Source text</p>".encode("utf-8")

    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: Response())

    document = load_html("https://example.test/article")[0]

    assert document.title == "Remote"
    assert document.source == "https://example.test/article"
    assert "Source text" in document.content


def test_pdf_loader_extracts_page_text_and_page_metadata(tmp_path: Path) -> None:
    pymupdf = pytest.importorskip("pymupdf")
    pdf_path = tmp_path / "paper.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 72), "First page")
        pdf.set_metadata({"title": "Test paper"})
        pdf.save(pdf_path)

    documents = load_pdf(pdf_path)

    assert len(documents) == 1
    assert documents[0].title == "Test paper"
    assert documents[0].content.strip() == "First page"
    assert documents[0].section == "Page 1"
    assert documents[0].metadata["page_number"] == 1
    assert documents[0].source == str(pdf_path.resolve())


def test_pipeline_loads_multiple_formats_together(tmp_path: Path) -> None:
    pymupdf = pytest.importorskip("pymupdf")
    txt_path = tmp_path / "notes.txt"
    txt_path.write_text("Text document", encoding="utf-8")
    csv_path = tmp_path / "papers.csv"
    csv_path.write_text("title,article\nCSV paper,CSV document\n", encoding="utf-8")
    html_path = tmp_path / "page.html"
    html_path.write_text("<title>HTML page</title><p>HTML document</p>", encoding="utf-8")
    pdf_path = tmp_path / "paper.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((72, 72), "PDF document")
        pdf.save(pdf_path)

    result = ingest_sources(
        [txt_path, csv_path, html_path, pdf_path],
        tmp_path / "processed.jsonl",
    )

    assert {document.document_type for document in result.documents} == {"txt", "csv", "html", "pdf"}
    assert len(result.documents) == 4
    assert result.errors == []
    assert {document.source for document in result.documents} == {
        str(txt_path.resolve()),
        str(csv_path.resolve()),
        str(html_path.resolve()),
        str(pdf_path.resolve()),
    }


def test_cleaning_drops_empty_documents_and_merges_duplicate_sources(tmp_path: Path) -> None:
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_text("  Same   content  ", encoding="utf-8")
    second.write_text("Same content", encoding="utf-8")

    result = ingest_sources([first, second], tmp_path / "processed" / "documents.jsonl")
    records = [json.loads(line) for line in result.output_path.read_text(encoding="utf-8").splitlines()]

    assert len(result.documents) == 1
    assert len(records) == 1
    assert records[0]["source"] == str(first.resolve())
    assert records[0]["metadata"]["duplicate_sources"][0]["source"] == str(second.resolve())
    assert all(record["content"].strip() for record in records)


def test_pipeline_drops_empty_content(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text(" \t\u200b\n ", encoding="utf-8")

    result = ingest_sources([empty_file], tmp_path / "out.jsonl")

    assert result.documents == []
    assert result.output_path.read_text(encoding="utf-8") == ""


def test_unreadable_format_is_reported_without_losing_valid_sources(tmp_path: Path) -> None:
    good_file = tmp_path / "good.txt"
    good_file.write_text("Kept content", encoding="utf-8")
    bad_file = tmp_path / "bad.pdf"
    bad_file.write_text("not a PDF", encoding="utf-8")

    result = ingest_sources([good_file, bad_file], tmp_path / "out.jsonl")

    assert len(result.documents) == 1
    assert len(result.errors) == 1
    assert "Unable to read PDF file" in result.errors[0]


def test_csv_without_content_column_raises_clear_error(tmp_path: Path) -> None:
    csv_file = tmp_path / "invalid.csv"
    csv_file.write_text("title,authors\nA,Someone\n", encoding="utf-8")

    with pytest.raises(IngestionError, match="content columns"):
        load_csv(csv_file)
