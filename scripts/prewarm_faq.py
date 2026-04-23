import json
from pathlib import Path

from langchain_openai import OpenAIEmbeddings

from app.config import settings
from app.redis_store import RedisStore


def prewarm_faq(faq_file: Path) -> None:
    if not faq_file.exists():
        raise FileNotFoundError(f"FAQ file not found: {faq_file}")

    with faq_file.open("r", encoding="utf-8") as f:
        faqs = json.load(f)

    embeddings = OpenAIEmbeddings(model=settings.openai_embedding_model, api_key=settings.openai_api_key)
    store = RedisStore()
    probe_dim = len(embeddings.embed_query("dimension probe"))
    store.ensure_indexes(probe_dim)

    for item in faqs:
        question = item["question"].strip()
        answer = item["answer"].strip()
        vector = embeddings.embed_query(question)
        store.upsert_cache_entry(
            question=question,
            answer=answer,
            embedding=vector,
            cache_type="pre_warmed_faq",
        )

    print(f"Pre-warmed {len(faqs)} FAQ entries")


if __name__ == "__main__":
    prewarm_faq(Path("data/faqs.json"))
