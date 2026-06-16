from openai import APIConnectionError, APITimeoutError, AuthenticationError, BadRequestError
from langchain_openai import ChatOpenAI

from app.config import settings
from app.embeddings import get_embeddings_model
from app.vector_store import get_vector_store
from app.semantic_cache import get_semantic_cache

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
        self.embeddings = get_embeddings_model()
        self.vector_store = get_vector_store(settings.vector_store_provider, self.embeddings)
        self.cache = get_semantic_cache(settings.cache_provider)
        
        # We can dynamically probe model size and ensure index
        try:
            probe = self.embeddings.embed_query("dimension probe")
            self.vector_store.ensure_index(len(probe))
        except Exception as e:
            print(f"Warning: Could not probe embedding dimension during startup: {e}")

        self.llm = ChatOpenAI(
            model=settings.openai_chat_model,
            api_key=settings.openai_api_key,
            timeout=settings.request_timeout_s,
        )

    @staticmethod
    def _cosine_similarity_from_distance(distance: float) -> float:
        return max(0.0, min(1.0, 1.0 - distance))

    def answer_question(self, question: str) -> dict:
        query_embedding = self.embeddings.embed_query(question)

        # 1. Intercept with Semantic Cache
        cache_hits = self.cache.search(query_embedding, k=1)
        if cache_hits:
            cache_score = self._cosine_similarity_from_distance(cache_hits[0]["score"])
            if cache_score >= settings.cache_similarity_threshold:
                return {
                    "answer": cache_hits[0]["answer"],
                    "source": f"semantic_cache:{cache_hits[0].get('type', 'unknown')}",
                    "score": cache_score,
                    "cached": True,
                }

        # 2. Retrieve context from Vector Store
        # For ensemble retrieval, we retrieve a larger pool of chunks, e.g. top_k * 2, and then filter/rank them
        fetch_k = settings.top_k * 2
        raw_hits = self.vector_store.search(
            query_embedding, 
            k=fetch_k, 
            search_type=settings.search_type
        )
        
        if not raw_hits:
            return {"answer": LOW_CONFIDENCE_MESSAGE, "source": "fallback", "score": 0.0, "cached": False}

        # Normalize/adjust scores
        for hit in raw_hits:
            # Our vector store ensures distance is returned in hit["score"]
            hit["similarity_score"] = self._cosine_similarity_from_distance(hit.get("score", 1.0))

        # Check retrieval confidence threshold on the best match
        top_score = raw_hits[0]["similarity_score"]
        if top_score < settings.retrieval_similarity_threshold:
            return {"answer": LOW_CONFIDENCE_MESSAGE, "source": "fallback", "score": top_score, "cached": False}

        # 3. Ensemble Context Selection (diversify by category)
        # We want to select top_k documents but ensure representations from multiple categories if available
        selected_hits = []
        categories_included = set()
        
        # Phase 1: Try to include the best hit from each unique category
        for hit in raw_hits:
            cat = hit.get("category", "unknown")
            if cat not in categories_included and hit["similarity_score"] >= settings.retrieval_similarity_threshold:
                selected_hits.append(hit)
                categories_included.add(cat)
            if len(selected_hits) >= settings.top_k:
                break
                
        # Phase 2: If we still have slots left, backfill with remaining highest scoring hits
        if len(selected_hits) < settings.top_k:
            for hit in raw_hits:
                if hit not in selected_hits:
                    selected_hits.append(hit)
                if len(selected_hits) >= settings.top_k:
                    break

        # 4. Generate Answer
        context_blocks = []
        sources = []
        for hit in selected_hits:
            source_info = f"Source: {hit.get('title', 'Unknown')}"
            if hit.get('page') and hit.get('page') > 0:
                source_info += f" (Page: {hit.get('page')})"
            
            # Keep list of unique sources
            if source_info not in sources:
                sources.append(source_info)
                
            context_blocks.append(
                f"{source_info}\n"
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
        except AuthenticationError:
            return {
                "answer": (
                    "⚠️ OpenAI API key is invalid or not set. "
                    "Please update OPENAI_API_KEY in your .env file with a valid key from "
                    "https://platform.openai.com/account/api-keys"
                ),
                "source": "error:auth",
                "score": top_score,
                "cached": False,
            }
        except (APITimeoutError, APIConnectionError, BadRequestError, Exception) as e:
            return {"answer": OPENAI_DOWN_MESSAGE + f" (Detail: {type(e).__name__})", "source": "fallback", "score": top_score, "cached": False}

        # 5. Dynamic Cache Write-Back
        self.cache.upsert(
            question=question,
            answer=generated,
            embedding=query_embedding,
            cache_type="dynamic_cache",
        )
        
        # Formulate source string from the list of sources used
        source_str = " | ".join(sources) if sources else "rag"
        return {"answer": generated, "source": source_str, "score": top_score, "cached": False}
