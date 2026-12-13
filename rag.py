try:
    __import__("pysqlite3")
    import sys
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

from uuid import uuid4
from pathlib import Path
import os

from dotenv import load_dotenv
from huggingface_hub import login

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader
)

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_chroma import Chroma

from langchain_groq import ChatGroq

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import (
    create_stuff_documents_chain
)
from langchain_core.prompts import ChatPromptTemplate


load_dotenv()


CHUNK_SIZE = 1000
EMBEDDING_MODEL = "Alibaba-NLP/gte-base-en-v1.5"

VECTOR_STORE_DIR = Path(__file__).parent / "resources/vector_store"

COLLECTION_NAME = "real_estate"

hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")

if hf_token:
    login(token=hf_token)


llm = None
vector_store = None


def initialize_components():
    global llm, vector_store

    if llm is None:
        llm = ChatGroq(
            model="qwen/qwen3.8-27b",
            temperature=0.9,
            max_tokens=500
        )

    if vector_store is None:
        ef = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"trust_remote_code": True}
        )

        VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)

        vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=ef,
            persist_directory=str(VECTOR_STORE_DIR)
        )


def process_documents(file_paths):
    """
    Loads PDF, DOCX and TXT files,
    splits them into chunks and stores them in ChromaDB.
    """

    yield "Initializing components...✅"

    initialize_components()

    vector_store.reset_collection()

    yield "Resetting vector store...✅"

    data = []

    for file_path in file_paths:

        file_path = Path(file_path)
        ext = file_path.suffix.lower()

        if ext == ".pdf":
            loader = PyPDFLoader(str(file_path))

        elif ext == ".docx":
            loader = Docx2txtLoader(str(file_path))

        elif ext == ".txt":
            loader = TextLoader(
                str(file_path),
                encoding="utf-8"
            )

        else:
            yield f"⚠️ Skipping unsupported file type: {file_path.name}"
            continue

        data.extend(loader.load())

    if not data:
        yield "No supported documents found.❌"
        return

    yield "Splitting text into chunks...✅"

    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ".", " "],
        chunk_size=CHUNK_SIZE,
        chunk_overlap=150
    )

    docs = text_splitter.split_documents(data)

    if not docs:
        yield "No text chunks generated.❌"
        return

    yield "Adding chunks to vector database...✅"

    uuids = [str(uuid4()) for _ in range(len(docs))]

    vector_store.add_documents(
        docs,
        ids=uuids
    )

    yield "Done adding docs to vector database...✅"


def generate_answer(query):

    if vector_store is None:
        raise RuntimeError("Vector database is not initialized. Run process_documents first.")

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are a helpful real estate assistant.

            Answer the question using only the
            information provided in the context.

            If the answer is not available in the
            context, clearly state that you don't know.

            Do not make up information.

            Context:
            {context}
            """
        ),
        ("human", "{input}")
    ])

    document_chain = create_stuff_documents_chain(
        llm,
        prompt
    )

    retrieval_chain = create_retrieval_chain(
        vector_store.as_retriever(
            search_kwargs={"k": 4}
        ),
        document_chain
    )

    result = retrieval_chain.invoke({
        "input": query
    })

    answer = result["answer"]

    sources = list(set(
        doc.metadata.get("source", "Unknown")
        for doc in result.get("context", [])
    ))

    return answer, sources


if __name__ == "__main__":
    pdf_path = Path(__file__).parent / "sample_real_estate.pdf"

    for status in process_documents([pdf_path]):
        print(status)

    answer, sources = generate_answer("What properties are listed in the document?")

    print("\nAnswer:", answer)
    print("Sources:", sources)
