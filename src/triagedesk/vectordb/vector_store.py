from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings


def make_ids(docs):
    counters = {}
    ids = []
    for doc in docs:
        source = doc.metadata['source']
        number = counters.get(source, 0)
        ids.append(f"{source}-{number}")
        counters[source] = number + 1
    return ids

def build_store(docs, ids):
    store = Chroma(
        collection_name = "kestrel_kb",
        embedding_function= OpenAIEmbeddings(model="text-embedding-3-small"),
        persist_directory = "kb_db"
    )
    store.add_documents(docs, ids = ids)
    return store
