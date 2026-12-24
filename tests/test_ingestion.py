"""Offline tests for loading, chunking and chunk ids. No embedding calls."""

from types import SimpleNamespace

from triagedesk.chunking.chunker import split_markdown
from triagedesk.ingestion.loader import load_catalog, load_markdown, set_source
from triagedesk.vectordb.vector_store import make_ids


def build_chunks():
    markdown_chunks = split_markdown(set_source(load_markdown()))
    catalog_rows = set_source(load_catalog())
    return markdown_chunks, catalog_rows


def test_knowledge_base_sizes():
    markdown_chunks, catalog_rows = build_chunks()
    assert len(markdown_chunks) == 15
    assert len(catalog_rows) == 6


def test_sources_are_file_names_only():
    markdown_chunks, catalog_rows = build_chunks()
    sources = {doc.metadata["source"] for doc in markdown_chunks + catalog_rows}
    assert sources == {
        "loyalty.md",
        "products.csv",
        "returns.md",
        "shipping.md",
        "troubleshooting.md",
        "warranty.md",
    }


def test_chunks_respect_chunk_size():
    markdown_chunks, _ = build_chunks()
    assert max(len(chunk.page_content) for chunk in markdown_chunks) <= 300


def test_chunk_ids_are_unique_and_stable():
    markdown_chunks, catalog_rows = build_chunks()
    ids = make_ids(markdown_chunks + catalog_rows)
    assert len(ids) == len(set(ids)) == 21
    assert ids == make_ids(markdown_chunks + catalog_rows)


def test_make_ids_counts_per_source():
    docs = [SimpleNamespace(metadata={"source": source}) for source in ["a.md", "a.md", "b.md"]]
    assert make_ids(docs) == ["a.md-0", "a.md-1", "b.md-0"]
