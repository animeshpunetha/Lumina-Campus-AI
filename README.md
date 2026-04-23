# Campus Administration Oracle v2.0

RAG backend for answering NIT Durgapur academic, hostel, and ECE syllabus queries using Redis Stack + OpenAI + LangChain.

## Implemented (Phase 1)

- FastAPI backend with `/ask` and `/health`.
- Semantic cache intercept (pre-warmed + dynamic cache) before LLM.
- Redis KB vector retrieval with top-k context.
- LLM generation with strict context-first prompting.
- Dynamic cache write-back after successful generation.
- OpenAI timeout/connection fallback message.
- Low-confidence retrieval fallback to avoid hallucination.
- PDF ingestion pipeline script.
- FAQ pre-warmer script.
- Basic evaluation harness and ground-truth template.

Rate limiter is intentionally not implemented in this phase.

## Project Structure

- `app/main.py`: FastAPI app entrypoint.
- `app/services/rag_service.py`: Cache -> retrieval -> generation flow.
- `app/redis_store.py`: Redis index management and vector operations.
- `scripts/ingest_kb.py`: PDF to chunk to embed to Redis KB.
- `scripts/prewarm_faq.py`: FAQ JSON to semantic cache.
- `scripts/evaluate.py`: Simple benchmark runner.

## Setup

1. Copy `.env.example` to `.env` and set values.
2. Start Redis Stack:
   - `docker-compose up -d`
3. Install dependencies:
   - `pip install -r requirements.txt`
4. Ingest PDFs:
   - `python scripts/ingest_kb.py --file data/Academic_Regulations.pdf --category regulations --department ECE`
   - `python scripts/ingest_kb.py --file data/Hostel_Rules.pdf --category hostel --department general`
   - `python scripts/ingest_kb.py --file data/ECE_Syllabus.pdf --category syllabus --department ECE`
5. Pre-warm FAQ cache:
   - `python scripts/prewarm_faq.py`
6. Start API:
   - `uvicorn app.main:app --reload`

## API Example

`POST /ask`

```json
{
  "query": "How do I apply for a hostel out-pass?"
}
```

Response fields:
- `answer`: final text answer.
- `source`: `semantic_cache:*`, `rag`, or `fallback`.
- `score`: cosine-similarity approximation from vector distance.
- `cached`: whether answer was served from semantic cache.
