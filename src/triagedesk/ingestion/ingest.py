from dotenv import load_dotenv

from triagedesk.chunking.chunker import split_markdown
from triagedesk.ingestion.loader import load_catalog, load_markdown, set_source
from triagedesk.vectordb.vector_store import build_store, make_ids

load_dotenv()

if __name__ == "__main__":
    markdown_docs = load_markdown()
    markdown_docs = set_source(markdown_docs)
    markdown_chunks = split_markdown(markdown_docs)

    catalog_docs = set_source(load_catalog())

    docs = markdown_chunks + catalog_docs
    ids = make_ids(docs)
    store = build_store(docs, ids)

    print("Markdown chunks:", len(markdown_chunks))
    print("Catalog rows:", len(catalog_docs))
    print("Total in store:", len(store.get()["ids"]))
