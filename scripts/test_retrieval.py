"""Quick verification that the FAISS score fix returns correct cosine similarities."""
from app.vector_store import FAISSVectorStore
from app.embeddings import get_embeddings_model

emb = get_embeddings_model()
vs = FAISSVectorStore(emb)

queries = [
    "What is the minimum CGPA required for hostel allocation?",
    "What are the eligibility criteria for ECE department?",
    "What subjects are in the ECE syllabus?",
]

DISTANCE_THRESHOLD = 0.35  # distance < 0.35  <=>  cosine_sim > 0.65

for q in queries:
    q_vec = emb.embed_query(q)
    results = vs.search(q_vec, k=3, search_type="similarity")
    print(f"\nQuery: {q!r}")
    for r in results:
        cos_sim = 1.0 - r["score"]
        status = "PASS" if r["score"] < DISTANCE_THRESHOLD else "FAIL"
        print(f"  [{status}] title={r['title']!r:30s}  dist={r['score']:.4f}  cos_sim={cos_sim:.4f}")
