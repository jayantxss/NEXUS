"""Quick diagnostic for RAG vs LLM source."""

from core.document_store import KnowledgeStore
from config.settings import RAG_MAX_DISTANCE
from core.agent import RetrievalAgent, GenerationAgent

ks = KnowledgeStore()

test_queries = [
    "What is cognitive psychology?",
    "Tell me about cognitive psychology",  
    "How does cognitive psychology work?",
    "explain cognitive psychology in detail",
    "Give me a comprehensive overview of cognitive psychology",
]

print("=" * 60)
print("Quick RAG vs LLM Source Diagnostic")
print(f"RAG_MAX_DISTANCE threshold: {RAG_MAX_DISTANCE}")
print("=" * 60)

for query in test_queries:
    try:
        retrieval_agent = RetrievalAgent(ks)
        docs, dists, _ = retrieval_agent.retrieve('psychology', query, n_results=5)
        
        # Filter by distance
        docs_filtered = [d for d, dist in zip(docs, dists) if isinstance(dist, (int, float)) and dist <= RAG_MAX_DISTANCE]
        
        if not docs_filtered:
            print(f"❌ LLM only (no docs within threshold): '{query}'")
            continue
            
        generation_agent = GenerationAgent(retrieval_agent)
        result, source = generation_agent.generate_with_source(query, 'psychology', n_results=5)
        
        status = "✅ RAG" if "LLM + RAG" in source else "❌ LLM only"
        print(f"{status}: '{query}'")
    except Exception as e:
        print(f"⚠️ Error with query '{query}': {str(e)[:50]}")

print("\n\n--- Analysis ---")
print("If you see 'LLM only' for queries about cognitive psychology, it means the")
print("_context_is_sufficient() function determined that retrieved documents don't")
print("contain enough information to answer your specific question.")
print("\nThe most likely causes are:")
print("1. Query wording is too complex/detailed for chunked content")
print("2. Document chunks don't form coherent answers for the query")
print("3. The LLM deciding model says 'NO' because context seems incomplete")