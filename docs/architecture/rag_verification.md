# 🔍 RAG Verification Process

## Preventing Hallucinations in RAG Systems

---

## Overview

NEXUS uses a **3-step verification flow** to prevent hallucinations by ensuring retrieved documents are both relevant AND sufficient before using them for answers.

```mermaid
flowchart TD
    subgraph "Input"
        Query[📝 User Query]
        Collection[🎯 Selected Collection]
    end
    
    subgraph "Step 1: Retrieval"
        direction TB
        R1[R1. Search Vector DB<br/>for similar chunks]
        R2[R2. Return top N results + distances]
    end
    
    subgraph "Step 2: Distance Filter"
        F1[F1. Check cosine distance<br/>threshold = 0.65]
        F2[F2. Filter out noisy results<br/>(distance >= threshold)]
    end
    
    subgraph "Step 3: Context Sufficiency"
        V1[V1. Ask LLM:<br/>Is context sufficient?]
        V2[V2. Get YES/NO decision<br/>with explanation]
    end
    
    subgraph "Step 4: Mode Selection"
        M1[YES → Use RAG mode<br/>Combine docs + query]
        M2[NO → Use LLM only<br/>General knowledge fallback]
    end
    
    subgraph "Output"
        A[Answer Text]
        S[Source Label<br/>LLM+RAG or LLM only]
    end
    
    Query --> R1 --> R2
    Collection --> R1
    R2 --> F1 --> F2
    F2 --> V1 --> V2
    V2 --> M1 & M2
    M1 --> A & S
    M2 --> A & S
```

---

## Step 1: Retrieval 📚

### What Happens
- User query goes to **RetrievalAgent**
- Agent searches vector database for semantically similar text chunks
- Returns top N documents (default: 5) with cosine distance scores

### Code Example (`core/agent.py`)
```python
def retrieve(collection_name, query, n_results=5):
    # Get the collection from knowledge store
    collection = self.knowledge_store.get_collection(collection_name)
    
    # Search for similar text chunks using cosine similarity
    documents = collection.similarity_search(query, k=n_results)
    
    # Calculate distances for each document
    results = []
    for i, doc in enumerate(documents):
        results.append({
            'document': doc.page_content,
            'distance': distance_matrix[i],  # Cosine distance score
            'index': i
        })
    
    return results

# Example output:
[
    {'document': "Cognitive psychology focuses on mental processes...", 'distance': 0.29},
    {'document': "Learning theory involves both classical and operant conditioning...", 'distance': 0.31},
    {'document': "Memory enhancement strategies include mnemonic techniques...", 'distance': 0.34},
    {'document': "Emotion regulation involves understanding emotional responses...", 'distance': 0.46},
    {'document': "Motivation theories explain why we pursue goals...", 'distance': 0.51}
]
```

**Example Output**: `doc1 (0.29), doc2 (0.31), doc3 (0.34), doc4 (0.46), doc5 (0.51)`

---

## Step 2: Distance Filtering 🔍

### What Happens
- After retrieval, a **distance threshold** is applied to filter out noisy results
- Documents with distance >= threshold are removed (they're not relevant enough)
- This happens BEFORE checking context sufficiency to save LLM tokens

### Configuration (`config/settings.py`)
```python
RAG_MAX_DISTANCE = 0.65  # Maximum allowed distance for "relevant" documents
```

**Why 0.65?** 
- Cosine distance ranges from 0 (identical) to 1 (completely different)
- Values below 0.65 suggest meaningful semantic similarity
- Values above 0.65 are considered noise and filtered out

### Code Example
```python
# In GenerationAgent._context_is_sufficient():
def _context_is_sufficient(self, query, documents):
    # First: Filter by distance threshold
    relevant_docs = [doc for doc in documents if doc['distance'] < 0.65]
    
    if len(relevant_docs) == 0:
        return False, "No relevant context found"
    
    # Continue to next step...
```

**Example**: If distances are (0.29, 0.31, 0.34, 0.46, 0.51), all pass ✓

## Step 3: Context Sufficiency Check ✨

### What Happens
- **Third LLM call** asks: "Are these documents enough to answer the question?"
- Returns YES or NO with brief explanation
- This is the **verification gatekeeper** for RAG usage

### Prompt Design (`core/agent.py`)
```python
def _context_is_sufficient(self, query, documents):
    prompt = f"""You are an AI assistant evaluating whether retrieved context is sufficient.

Question: {query}

Retrieved Documents:
{'---DOCUMENTS---\n' + '\n\n'.join([d['document'] for d in documents])}

Are these documents ENOUGH to answer the question accurately?
Return only YES or NO, followed by a brief explanation (1-2 sentences).

Be strict - if any part of the question cannot be answered from the provided documents, return NO."""
```

**Prompt Key Points**:
- **Strict criteria**: If ANY part can't be answered, return NO
- **Short response**: Just YES/NO plus 1-2 sentence explanation
- **Context is clear**: Documents are listed explicitly

### Example Interaction

**LLM Input**:
```
Question: What is cognitive psychology?

Retrieved Documents:
[doc1 content about mental processes...]
[doc2 content about learning theory...]
...
```

**LLM Output**:
```
YES

These documents provide comprehensive coverage of cognitive psychology topics, including mental processes, memory, emotion, motivation, and critical thinking. The retrieved content directly addresses the question.
```

### Code Example
```python
def _context_is_sufficient(self, query, documents):
    # First filter by distance
    relevant_docs = [d for d in documents if d['distance'] < 0.65]
    
    if len(relevant_docs) == 0:
        return False, "No relevant context found"
    
    prompt = self._build_context_sufficiency_prompt(query, relevant_docs)
    
    response = self.generation_llm.invoke(prompt).content
    
    # Extract decision
    is_sufficient = "YES" in response and "NO" not in response
    
    if is_sufficient:
        return True, "Context provides sufficient information"
    else:
        return False, "Context insufficient - fallback to general knowledge"
```

**Example Output**: `True, "Context provides sufficient information"`

---

## Step 4: Mode Selection & Answer Generation 🎯

### Two Modes

| Mode | Decision | What Happens |
|------|----------|--------------|
| **LLM + RAG** | YES (context sufficient) | Uses retrieved documents + query to generate answer |
| **LLM only** | NO (insufficient context) | Queries general knowledge, doesn't use docs |

### Code Example

```python
def generate_with_source(self, query, collection_name):
    # Step 1: Retrieve
    results = self.retrieval_agent.retrieve(collection_name, query)
    
    # Step 2-3: Filter + Verify context sufficiency
    is_sufficient, reason = self._context_is_sufficient(query, results)
    
    if is_sufficient:
        # MODE: Use RAG
        prompt = self._build_rag_prompt(query, results)
        source_label = "LLM + RAG"
    else:
        # MODE: No RAG (fallback to general knowledge)
        prompt = f"As a general AI assistant, {query}"
        source_label = "LLM only"
    
    # Step 4: Generate answer
    response = self.generation_llm.invoke(prompt).content
    
    return {"answer": response, "source": source_label}
```

### Example Output

**When YES (RAG mode)**:
```python
{
    "answer": "Based on the retrieved documents, cognitive psychology focuses on mental processes including perception, thought, memory...",
    "source": "LLM + RAG"
}
```

**When NO (General knowledge mode)**:
```python
{
    "answer": "Cognitive psychology is a branch of psychology that studies how people think, remember, and solve problems...",
    "source": "LLM only"
}
```

---

## Why This Verification Flow? 🔒

### Prevents Hallucinations

Without verification, RAG systems can:
- Return documents that seem related but don't actually answer the question
- Force LLM to hallucinate by combining unrelated context
- Give confidently wrong answers

With verification:
- **Step 1** ensures we find relevant documents
- **Step 2** filters out noise (distance threshold)
- **Step 3** asks "Is this enough?" - if NO, fall back to general knowledge
- **Result**: Either well-grounded answer OR honest admission of uncertainty

### Trade-offs

| Benefit | Cost |
|---------|------|
| ✅ Prevents hallucinations | ⏱️ Extra LLM call (~1 second latency) |
| ✅ More trustworthy answers | 💰 Higher token usage |
| ✅ Honest when docs insufficient | 🎯 Potential false negatives (docs not retrieved) |

---

## Key Takeaways

1. **3-Step Verification**: Retrieve → Filter by distance → Verify sufficiency with LLM
2. **Distance Threshold = 0.65**: Filters out semantically distant (noisy) results before context check
3. **Prevents Hallucinations**: If docs aren't sufficient, falls back to general knowledge mode
4. **Source Attribution**: Every answer tagged as "LLM + RAG" or "LLM only" for transparency

---

## Related Documentation

- [[Complete Request Flow](../complete_request_flow.md)](./complete_request_flow.md) - Full sequence diagram with all steps explained