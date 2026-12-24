from langchain_text_splitters import Language, RecursiveCharacterTextSplitter


def split_markdown(docs):
    splitter = RecursiveCharacterTextSplitter.from_language(
        language=Language.MARKDOWN, chunk_size=300, chunk_overlap=50
    )
    return splitter.split_documents(docs)
