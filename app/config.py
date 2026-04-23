import os
from dataclasses import dataclass

from dotenv import load_dotenv


load_dotenv()


@dataclass(frozen=True)
class Settings:
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    redis_url: str = os.getenv("REDIS_URL", "redis://localhost:6379")
    redis_index_name: str = os.getenv("REDIS_INDEX_NAME", "nitd-knowledge-base")
    redis_cache_index: str = os.getenv("REDIS_CACHE_INDEX", "nitd-semantic-cache")
    cache_similarity_threshold: float = float(os.getenv("CACHE_SIMILARITY_THRESHOLD", "0.95"))
    retrieval_similarity_threshold: float = float(os.getenv("RETRIEVAL_SIMILARITY_THRESHOLD", "0.65"))
    top_k: int = int(os.getenv("TOP_K", "3"))
    openai_chat_model: str = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
    openai_embedding_model: str = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    request_timeout_s: float = float(os.getenv("OPENAI_REQUEST_TIMEOUT_S", "5"))


settings = Settings()
