from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

load_dotenv()

vector_store = Chroma(
    collection_name="kestrel_kb",
    embedding_function=OpenAIEmbeddings(model="text-embedding-3-small"),
    persist_directory="kb_db",
)
retriever = vector_store.as_retriever(
    search_kwargs={"k": 3, "filter": {"source": {"$ne": "products.csv"}}}
)


def format_docs(docs):
    pieces = []
    for doc in docs:
        pieces.append(f"[source]: {doc.metadata['source']}\n{doc.page_content}")
    return "\n\n".join(pieces)


def unique_sources(docs):
    sources = []
    for doc in docs:
        if doc.metadata["source"] not in sources:
            sources.append(doc.metadata["source"])
    return sources
