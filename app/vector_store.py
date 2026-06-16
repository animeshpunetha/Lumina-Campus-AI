import os
from abc import ABC, abstractmethod
from typing import Any, List, Dict

from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy

from app.config import settings
from app.redis_store import RedisStore

class VectorStoreInterface(ABC):
    @abstractmethod
    def ensure_index(self, dim: int) -> None:
        pass

    @abstractmethod
    def upsert_chunk(
        self,
        text: str,
        embedding: List[float],
        title: str,
        page: int,
        category: str,
        department: str,
    ) -> None:
        pass

    @abstractmethod
    def search(self, query_embedding: List[float], k: int, search_type: str = "similarity") -> List[Dict[str, Any]]:
        pass


class FAISSVectorStore(VectorStoreInterface):
    def __init__(self, embeddings: Embeddings, index_path: str = "index/faiss_index") -> None:
        self.embeddings = embeddings
        self.index_path = index_path
        self.db = None
        self.load()

    def load(self) -> None:
        if os.path.exists(self.index_path) and os.path.exists(os.path.join(self.index_path, "index.faiss")):
            try:
                self.db = FAISS.load_local(
                    self.index_path,
                    self.embeddings,
                    allow_dangerous_deserialization=True,
                    distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT
                )
            except Exception as e:
                print(f"Error loading local FAISS index: {e}. Recreating...")
                self.db = None
        else:
            self.db = None

    def ensure_index(self, dim: int) -> None:
        # FAISS creates index dynamically
        pass

    def upsert_chunk(
        self,
        text: str,
        embedding: List[float],
        title: str,
        page: int,
        category: str,
        department: str,
    ) -> None:
        doc = Document(
            page_content=text,
            metadata={
                "title": title,
                "page": page,
                "category": category,
                "department": department,
            }
        )
        if self.db is None:
            # We use MAX_INNER_PRODUCT (cosine similarity on normalized vectors)
            self.db = FAISS.from_documents(
                [doc],
                self.embeddings,
                distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT
            )
        else:
            self.db.add_documents([doc])

        # Save to local disk
        os.makedirs(self.index_path, exist_ok=True)
        self.db.save_local(self.index_path)

    def _faiss_score_to_distance(self, faiss_score: float) -> float:
        """
        Convert a raw FAISS score to a cosine distance [0, 1] (lower = more similar).
        
        LangChain FAISS always persists the index as EUCLIDEAN_DISTANCE (L2) in the pkl,
        regardless of the DistanceStrategy used at creation time. So `similarity_search_with_score`
        always returns L2 distance.
        
        For normalized (unit-length) vectors (BGE with normalize_embeddings=True):
            cosine_similarity = 1 - (L2² / 2)
        so the cosine *distance* (what _cosine_similarity_from_distance expects) is:
            cosine_distance = L2² / 2
        """
        return float((faiss_score ** 2) / 2.0)

    def search(self, query_embedding: List[float], k: int, search_type: str = "similarity") -> List[Dict[str, Any]]:
        if self.db is None:
            return []

        if search_type.lower() == "mmr":
            docs = self.db.max_marginal_relevance_search_by_vector(
                query_embedding, k=k, fetch_k=min(k * 4, 50)
            )
            # Look up scores for MMR-selected docs
            score_hits = self.db.similarity_search_with_score_by_vector(query_embedding, k=min(k * 4, 50))
            score_map = {hit[0].page_content: hit[1] for hit in score_hits}
            results = []
            for doc in docs:
                raw_score = score_map.get(doc.page_content, 1.0)
                results.append({
                    "text": doc.page_content,
                    "title": doc.metadata.get("title", "Unknown"),
                    "page": doc.metadata.get("page", 0),
                    "category": doc.metadata.get("category", "unknown"),
                    "department": doc.metadata.get("department", "unknown"),
                    "score": self._faiss_score_to_distance(raw_score),
                })
            return results
        else:
            docs_with_scores = self.db.similarity_search_with_score_by_vector(query_embedding, k=k)
            return [
                {
                    "text": doc.page_content,
                    "title": doc.metadata.get("title", "Unknown"),
                    "page": doc.metadata.get("page", 0),
                    "category": doc.metadata.get("category", "unknown"),
                    "department": doc.metadata.get("department", "unknown"),
                    "score": self._faiss_score_to_distance(raw_score),
                }
                for doc, raw_score in docs_with_scores
            ]


class RedisVectorStore(VectorStoreInterface):

    def __init__(self) -> None:
        self.store = RedisStore()

    def ensure_index(self, dim: int) -> None:
        self.store.ensure_indexes(dim)

    def upsert_chunk(
        self,
        text: str,
        embedding: List[float],
        title: str,
        page: int,
        category: str,
        department: str,
    ) -> None:
        self.store.upsert_kb_chunk(
            chunk_text=text,
            embedding=embedding,
            title=title,
            page=page,
            category=category,
            department=department
        )

    def search(self, query_embedding: List[float], k: int, search_type: str = "similarity") -> List[Dict[str, Any]]:
        # Redis search returns distance, which will be formatted by self.store.search_kb
        # Wait, if MMR is requested, can Redis do MMR natively? No, but we can retrieve top 2*k and run a simple MMR post-processing, or just fallback to similarity.
        # Let's retrieve and return
        return self.store.search_kb(query_embedding, k=k)


def get_vector_store(provider: str | None = None, embeddings: Embeddings | None = None) -> VectorStoreInterface:
    if provider is None:
        provider = getattr(settings, "vector_store_provider", "faiss")

    provider = provider.lower().strip()

    if provider == "redis":
        return RedisVectorStore()
    elif provider == "faiss":
        if embeddings is None:
            from app.embeddings import get_embeddings_model
            embeddings = get_embeddings_model()
        return FAISSVectorStore(embeddings)
    else:
        raise ValueError(f"Unknown vector store provider: {provider}")
