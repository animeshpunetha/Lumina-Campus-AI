from openai import APIConnectionError, APITimeoutError
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from app.config import settings
from app.redis_store import RedisStore


LOW_CONFIDENCE_MESSAGE = (
    "I can only answer questions related to the official NIT Durgapur academic rulebooks, "
    "ECE syllabus, and hostel policies. Please rephrase your question."
)

OPENAI_DOWN_MESSAGE = (
    "The Campus Administration Oracle is currently experiencing high latency with its "
    "generation engine. Please consult the standard PDF rulebooks or try again in a few minutes."
)


class RAGService:
    def __init__(self) -> None:
        self.embeddings = OpenAIEmbeddings(
            model=settings.openai_embedding_model,
            api_key=settings.openai_api_key,
        )
        self.llm = ChatOpenAI(
            model=settings.openai_chat_model,
            api_key=settings.openai_api_key,
            timeout=settings.request_timeout_s,
        )
        self.store = RedisStore()
        dim = len(self.embeddings.embed_query("dimension probe"))
        self.store.ensure_indexes(dim)

    @staticmethod
    def _cosine_similarity_from_distance(distance: float) -> float:
        return max(0.0, min(1.0, 1.0 - distance))

    def answer_question(self, question: str) -> dict:
        query_embedding = self.embeddings.embed_query(question)

        cache_hits = self.store.search_semantic_cache(query_embedding, k=1)
        if cache_hits:
            cache_score = self._cosine_similarity_from_distance(cache_hits[0]["score"])
            if cache_score >= settings.cache_similarity_threshold:
                return {
                    "answer": cache_hits[0]["answer"],
                    "source": f"semantic_cache:{cache_hits[0].get('type', 'unknown')}",
                    "score": cache_score,
                    "cached": True,
                }

        kb_hits = self.store.search_kb(query_embedding, k=settings.top_k)
        if not kb_hits:
            return {"answer": LOW_CONFIDENCE_MESSAGE, "source": "fallback", "score": 0.0, "cached": False}

        top_score = self._cosine_similarity_from_distance(kb_hits[0]["score"])
        if top_score < settings.retrieval_similarity_threshold:
            return {"answer": LOW_CONFIDENCE_MESSAGE, "source": "fallback", "score": top_score, "cached": False}

        context_blocks = []
        for hit in kb_hits:
            context_blocks.append(
                f"Title: {hit.get('title', 'Unknown')} (Page: {hit.get('page', 'N/A')})\n"
                f"Category: {hit.get('category', 'unknown')}\n"
                f"Department: {hit.get('department', 'unknown')}\n"
                f"Text: {hit.get('text', '')}"
            )

        context = "\n\n---\n\n".join(context_blocks)
        prompt = (
            "You are Campus Administration Oracle v2.0 for NIT Durgapur.\n"
            "Answer ONLY from the provided context. If context is insufficient, "
            "say you cannot answer from official rulebooks.\n\n"
            f"Question:\n{question}\n\n"
            f"Context:\n{context}\n\n"
            "Provide a concise, policy-accurate answer."
        )

        try:
            generated = self.llm.invoke(prompt).content
        except (APITimeoutError, APIConnectionError):
            return {"answer": OPENAI_DOWN_MESSAGE, "source": "fallback", "score": top_score, "cached": False}

        self.store.upsert_cache_entry(
            question=question,
            answer=generated,
            embedding=query_embedding,
            cache_type="dynamic_cache",
        )
        return {"answer": generated, "source": "rag", "score": top_score, "cached": False}
