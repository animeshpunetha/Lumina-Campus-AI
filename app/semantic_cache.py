import os
import json
from abc import ABC, abstractmethod
from typing import Any, List, Dict, Optional
import numpy as np

from langchain_core.embeddings import Embeddings
from app.config import settings
from app.redis_store import RedisStore

class SemanticCacheInterface(ABC):
    @abstractmethod
    def search(self, query_embedding: List[float], k: int = 1) -> List[Dict[str, Any]]:
        pass

    @abstractmethod
    def upsert(self, question: str, answer: str, embedding: List[float], cache_type: str) -> None:
        pass


class LocalSemanticCache(SemanticCacheInterface):
    def __init__(self, cache_file: str = "index/semantic_cache.json") -> None:
        self.cache_file = cache_file
        self.cache_data = []
        self.load()

    def load(self) -> None:
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, "r", encoding="utf-8") as f:
                    self.cache_data = json.load(f)
            except Exception as e:
                print(f"Error loading local cache file: {e}. Starting fresh...")
                self.cache_data = []
        else:
            self.cache_data = []

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.cache_file), exist_ok=True)
        try:
            with open(self.cache_file, "w", encoding="utf-8") as f:
                json.dump(self.cache_data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"Error saving local cache file: {e}")

    def search(self, query_embedding: List[float], k: int = 1) -> List[Dict[str, Any]]:
        if not self.cache_data:
            return []

        q_vec = np.array(query_embedding, dtype=np.float32)
        q_norm = np.linalg.norm(q_vec)
        if q_norm == 0:
            return []

        scored_items = []
        for item in self.cache_data:
            c_vec = np.array(item["embedding"], dtype=np.float32)
            c_norm = np.linalg.norm(c_vec)
            if c_norm == 0:
                continue
            
            # Compute cosine similarity
            similarity = float(np.dot(q_vec, c_vec) / (q_norm * c_norm))
            
            # In Redis search, it returns a score which is cosine distance (1 - similarity)
            # To make it match Redis, we set:
            # score = cosine distance. Since rag_service computes:
            # cache_score = 1.0 - score
            # We want score to be: 1.0 - similarity
            distance_score = 1.0 - similarity
            
            scored_items.append({
                "question": item["question"],
                "answer": item["answer"],
                "type": item["type"],
                "score": distance_score
            })

        # Sort by score (distance) ascending (smallest distance = closest match)
        scored_items.sort(key=lambda x: x["score"])
        return scored_items[:k]

    def upsert(self, question: str, answer: str, embedding: List[float], cache_type: str) -> None:
        # Check if entry already exists to update it
        existing_index = -1
        for idx, item in enumerate(self.cache_data):
            if item["question"].lower().strip() == question.lower().strip():
                existing_index = idx
                break

        entry = {
            "question": question,
            "answer": answer,
            "embedding": embedding,
            "type": cache_type
        }

        if existing_index != -1:
            self.cache_data[existing_index] = entry
        else:
            self.cache_data.append(entry)
        
        self.save()


class RedisSemanticCache(SemanticCacheInterface):
    def __init__(self) -> None:
        self.store = RedisStore()

    def search(self, query_embedding: List[float], k: int = 1) -> List[Dict[str, Any]]:
        return self.store.search_semantic_cache(query_embedding, k=k)

    def upsert(self, question: str, answer: str, embedding: List[float], cache_type: str) -> None:
        self.store.upsert_cache_entry(
            question=question,
            answer=answer,
            embedding=embedding,
            cache_type=cache_type
        )


def get_semantic_cache(provider: str | None = None) -> SemanticCacheInterface:
    if provider is None:
        provider = os.getenv("CACHE_PROVIDER", "local")

    provider = provider.lower().strip()

    if provider == "redis":
        return RedisSemanticCache()
    elif provider == "local":
        return LocalSemanticCache()
    else:
        # Defaults to no cache or local
        return LocalSemanticCache()
