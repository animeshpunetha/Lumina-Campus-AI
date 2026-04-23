import hashlib
import json
from typing import Any

import numpy as np
from redis import Redis
from redis.commands.search.field import NumericField, TagField, TextField, VectorField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query
from redis.exceptions import ResponseError

from app.config import settings


class RedisStore:
    def __init__(self) -> None:
        self.client = Redis.from_url(settings.redis_url, decode_responses=False)

    @staticmethod
    def _to_blob(vector: list[float]) -> bytes:
        return np.array(vector, dtype=np.float32).tobytes()

    @staticmethod
    def _safe_key(prefix: str, value: str) -> str:
        digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
        return f"{prefix}:{digest}"

    def ensure_indexes(self, embedding_dim: int) -> None:
        self._ensure_kb_index(embedding_dim)
        self._ensure_cache_index(embedding_dim)

    def _ensure_kb_index(self, embedding_dim: int) -> None:
        schema = (
            TextField("text"),
            TextField("title"),
            NumericField("page"),
            TagField("category"),
            TagField("department"),
            VectorField(
                "embedding",
                "HNSW",
                {
                    "TYPE": "FLOAT32",
                    "DIM": embedding_dim,
                    "DISTANCE_METRIC": "COSINE",
                },
            ),
        )
        definition = IndexDefinition(prefix=["kb_vector_store:"], index_type=IndexType.HASH)
        try:
            self.client.ft(settings.redis_index_name).create_index(schema, definition=definition)
        except ResponseError as exc:
            if "Index already exists" not in str(exc):
                raise

    def _ensure_cache_index(self, embedding_dim: int) -> None:
        schema = (
            TextField("question"),
            TextField("answer"),
            TagField("type"),
            VectorField(
                "embedding",
                "HNSW",
                {
                    "TYPE": "FLOAT32",
                    "DIM": embedding_dim,
                    "DISTANCE_METRIC": "COSINE",
                },
            ),
        )
        definition = IndexDefinition(prefix=["semantic_cache:"], index_type=IndexType.HASH)
        try:
            self.client.ft(settings.redis_cache_index).create_index(schema, definition=definition)
        except ResponseError as exc:
            if "Index already exists" not in str(exc):
                raise

    def upsert_kb_chunk(
        self,
        chunk_text: str,
        embedding: list[float],
        title: str,
        page: int,
        category: str,
        department: str,
    ) -> None:
        key = self._safe_key("kb_vector_store", f"{title}:{page}:{chunk_text}")
        payload: dict[str, Any] = {
            "text": chunk_text,
            "title": title,
            "page": page,
            "category": category,
            "department": department,
            "embedding": self._to_blob(embedding),
        }
        self.client.hset(key, mapping=payload)

    def upsert_cache_entry(self, question: str, answer: str, embedding: list[float], cache_type: str) -> None:
        key = self._safe_key("semantic_cache", question)
        payload: dict[str, Any] = {
            "question": question,
            "answer": answer,
            "type": cache_type,
            "embedding": self._to_blob(embedding),
        }
        self.client.hset(key, mapping=payload)

    def search_semantic_cache(self, query_embedding: list[float], k: int = 1) -> list[dict[str, Any]]:
        base_query = (
            Query("*=>[KNN $K @embedding $BLOB AS score]")
            .return_fields("question", "answer", "type", "score")
            .sort_by("score")
            .dialect(2)
        )
        result = self.client.ft(settings.redis_cache_index).search(
            base_query, query_params={"K": k, "BLOB": self._to_blob(query_embedding)}
        )
        return self._format_docs(result.docs)

    def search_kb(self, query_embedding: list[float], k: int) -> list[dict[str, Any]]:
        base_query = (
            Query("*=>[KNN $K @embedding $BLOB AS score]")
            .return_fields("text", "title", "page", "category", "department", "score")
            .sort_by("score")
            .dialect(2)
        )
        result = self.client.ft(settings.redis_index_name).search(
            base_query, query_params={"K": k, "BLOB": self._to_blob(query_embedding)}
        )
        return self._format_docs(result.docs)

    @staticmethod
    def _format_docs(docs: list[Any]) -> list[dict[str, Any]]:
        output: list[dict[str, Any]] = []
        for doc in docs:
            item = dict(doc.__dict__)
            if "score" in item:
                item["score"] = float(item["score"])
            for key in ("text", "title", "question", "answer", "type", "category", "department"):
                if key in item and isinstance(item[key], bytes):
                    item[key] = item[key].decode("utf-8", errors="ignore")
            if "page" in item:
                try:
                    item["page"] = int(item["page"])
                except (TypeError, ValueError):
                    pass
            output.append(item)
        return output

    def dump_stats(self) -> str:
        info = {
            "kb_count": self.client.ft(settings.redis_index_name).info().get("num_docs", 0),
            "cache_count": self.client.ft(settings.redis_cache_index).info().get("num_docs", 0),
        }
        return json.dumps(info)
