import argparse
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings

from app.config import settings
from app.redis_store import RedisStore


def ingest_pdf(path: Path, category: str, department: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    loader = PyPDFLoader(str(path))
    pages = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=3500, chunk_overlap=350)
    chunks = splitter.split_documents(pages)

    embeddings = OpenAIEmbeddings(model=settings.openai_embedding_model, api_key=settings.openai_api_key)
    store = RedisStore()
    probe_dim = len(embeddings.embed_query("dimension probe"))
    store.ensure_indexes(probe_dim)

    for chunk in chunks:
        text = chunk.page_content.strip()
        if not text:
            continue
        page = chunk.metadata.get("page", 0)
        title = path.stem
        vector = embeddings.embed_query(text)
        store.upsert_kb_chunk(
            chunk_text=text,
            embedding=vector,
            title=title,
            page=int(page),
            category=category,
            department=department,
        )

    print(f"Ingested {len(chunks)} chunks from {path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest PDF documents into Redis KB vector store.")
    parser.add_argument("--file", required=True, help="Path to PDF")
    parser.add_argument("--category", required=True, help="Metadata category tag (e.g., syllabus)")
    parser.add_argument("--department", default="general", help="Metadata department tag (e.g., ECE)")
    args = parser.parse_args()

    ingest_pdf(Path(args.file), args.category, args.department)


if __name__ == "__main__":
    main()
