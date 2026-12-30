# 🔄 Complete Request Flow in NEXUS

## Step-by-Step Diagram

```mermaid
sequenceDiagram
    participant User as 👤 User
    participant NA as NEXUSAgent
    participant RA as RetrievalAgent
    participant LLM1 as 🔍 Doc Search LLM<br/>(for retrieval)
    participant DB as 💾 Vector DB<br/>(3 collections)
    participant KB3 as Knowledge Base<br/>(AI/ML, Psychology, Development)
    participant LLM2 as ✍️ Answer Writer (Qwen)

    User->>NA: "What is cognitive psychology?"<br/>collection=["psychology"]
    
    Note over RA,LLM1: Step 1: Retrieve Documents
    
    NA->>RA: retrieve("psychology", query, n_results=5)
    RA->>DB: Search for similar text chunks<br/>using cosine similarity
    DB-->>RA: Top 5 documents + distances<br/><br/>doc1 (0.29)<br/>doc2 (0.31)<br/>doc3 (0.34)<br/>doc4 (0.46)<br/>doc5 (0.51)
    
    Note over LLM2,KB3: Step 2: Distance Filter<br/>threshold = 0.65
    
    alt Distances < threshold (0.65)
        GA->>GA: All docs pass filter ✓<br/>Keep all 5 documents
    else Some distances >= 0.65
        Note over LLM2,KB3: Keep only docs<br/>with distance < 0.65
        GA->>GA: Remove noisy results
    end
    
    Note over LLM2,KB3: Step 3: Context Sufficiency Check ✨<br/>(RAG Verification - ANOTHER LLM CALL)
    
    NA->>LLM2: Question + All documents<br/>Prompt: "Are these enough to answer?<br/>Return YES or NO"<br/><br/>Context:<br/>doc1 content...<br/>doc2 content...
    LLM2-->>NA: Decision: YES (context is sufficient)
    
    alt Decision = YES
        Note over LLM2: Step 4a: Use RAG Mode
        
        NA->>LLM2: Context + Question<br/>Instruction: "Use provided documents only"<br/><br/"Based on the retrieved knowledge...<br/>Cognitive psychology focuses on..."
        LLM2-->>NA: Answer text from docs
        NA-->>User: 💬 Answer:<br/>"Based on the retrieved docs..."<br/><br/>📚 Source: LLM + RAG
    else Decision = NO
        Note over LLM2: Step 4b: No RAG Mode<br/>(LLM only fallback)
        
        NA->>LLM2: Question only<br/>Instruction: "General assistant mode"<br/><br/"As a general AI assistant...<br/>Cognitive psychology is the study of..."
        LLM2-->>NA: Answer text from memory
        NA-->>User: 💬 Answer:<br/>"From general knowledge..."<br/><br/>👤 Source: LLM only
    end
```

---

## Visual Data Flow Diagram

```mermaid
flowchart LR
    subgraph "Input"
        Q[Query<br/>"What is cognitive psychology?"]
        CN[Collection Name<br/>"psychology"]
    end
    
    subgraph "RetrievalAgent [Find Documents]"
        R1[R1. Query Text → DB]
        R2[R2. Get top 5 similar chunks]
        R3[R3. Calculate cosine distances]
    end
    
    subgraph "Filtering Layer"
        F1[F1. Distance check<br/>threshold = 0.65]
        F2[F2. Keep docs where<br/>distance <= 0.65 ✓]
    end
    
    subgraph "Context Sufficiency Check [Another LLM call]"
        C1[C1. Ask LLM:<br/>Is this enough?]
        C2[C2. Get YES/NO decision]
    end
    
    subgraph "GenerationAgent [Write Answer]"
        direction TB
        G1[G1. If YES → Combine context + query]
        G2[G2. Send to Qwen model]
        G3[G3. If NO → Send query only]
    end
    
    subgraph "Output"
        A[Answer Text]
        S[Source Label<br/>LLM+RAG or LLM only]
    end
    
    Q --> R1
    CN --> R1
    R1 --> R2 --> R3 --> F1 --> F2 --> C1 --> C2 --> G1 & G2 & G3
```

---

## Example Walkthrough: "What is cognitive psychology?"

### Step 1: Receive Query
- User selects **Psychology** collection
- Asks: *"What is cognitive psychology?"*

### Step 2: Retrieve Documents
- RetrievalAgent searches vector database
- Finds top 5 chunks in Psychology collection
- Returns documents with distance scores: (0.29, 0.31, 0.34, 0.46, 0.51)

### Step 3: Distance Filter
- All distances < 0.65 threshold ✓
- No filtering needed, keep all 5 documents

### Step 4: Context Sufficiency Check (RAG Verification) ✨
- GenerationAgent calls **another LLM** with prompt:
  ```
  Question: "What is cognitive psychology?"
  Documents: [doc1, doc2, doc3, doc4, doc5]
  
  Are these documents enough to answer the question?
  Return YES or NO. Explain briefly.
  ```
- LLM analyzes content and returns: **"YES - sufficient context"**

### Step 5: Generate Answer with RAG
- Since decision is YES:
  - Combine all documents + query
  - Send to Qwen with instruction: "Use provided documents only"
  - Returns answer like: *"Cognitive psychology focuses on mental processes including perception, thought, memory..."*

### Step 6: Return Result
```python
{
    "psychology": (
        "answer text...",
        "LLM + RAG"  # Source label
    )
}
```

---

## Alternative Path: When Documents Are Insufficient

If step 4 returns **NO** (context not sufficient):

### Step 5: Generate Answer WITHOUT RAG
- GenerationAgent calls LLM with **query only**:
  ```
  Question: "What is cognitive psychology?"
  
  As a general AI assistant, provide a comprehensive answer.
  ```
- Returns answer like: *"From general knowledge, cognitive psychology is..."*

### Step 6: Return Result
```python
{
    "psychology": (
        "answer text...",
        "LLM only"  # Source label indicates fallback mode
    )
}
```

---

## Key Takeaways

1. **3-Step Verification Flow**: Retrieve → Filter → Verify context sufficiency
2. **Prevents Hallucinations**: Falls back to general knowledge when docs don't have enough info
3. **Two RAG Modes**: 
   - `LLM + RAG` = answers using retrieved documents
   - `LLM only` = answers from general knowledge
4. **Source Attribution**: Each result tagged with how it was generated

---

## Related Documentation

- [[Agent Architecture](agent_architecture.md)](./agent_architecture.md) - Overview of multi-agent design