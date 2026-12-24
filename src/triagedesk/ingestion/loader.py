import os

from langchain_community.document_loaders import CSVLoader, DirectoryLoader, TextLoader


def load_markdown():
    loader = DirectoryLoader(
        path="kb", glob="*.md", loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"}
    )
    docs = loader.load()
    return docs


def load_catalog():
    loader = CSVLoader(file_path="kb/products.csv", encoding="utf-8")
    docs = loader.load()
    return docs


def set_source(docs):
    for doc in docs:
        doc.metadata["source"] = os.path.basename(doc.metadata["source"])
    return docs
