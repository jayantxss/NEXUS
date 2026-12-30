# 🤖 Agent Architecture in NEXUS

## Multi-Agent System Design

---

## High-Level Overview

NEXUS uses **3 agent types** following a custom multi-agent pattern (not standard LangChain AutoGen):

```mermaid
graph TB
    subgraph "USER INPUT"
        Q[📝 User Query]
        C[🎯 Collection Selection]
    end
    
    subgraph "NEXUSAgent"
        NA[NEXUSAgent<br/>Orchestrator]
        NA --> RA[RetrievalAgent]
        NA --> GA[GenerationAgent]
    end
    
    subgraph "Data Storage"
        KB[(💾 Knowledge Base<br/>3 collections)]
    end
    
    subgraph "LLM - Ollama Qwen3.5"
        LLM[🧠 Qwen Model]
    end
    
    Q --> NA
    C --> NA
    RA --> KB
    GA --> RA
    GA --> LLM
    LLM --> GA
```

---

## Three Agent Types

### 1️⃣ RetrievalAgent 📚 - "The Research Assistant"
- **Purpose**: Finds relevant documents from knowledge base
- **What it does**: Queries vector database for similar text chunks, returns top N results with distances
- **Analogy**: Librarian who searches catalog and gives books based on keywords

### 2️⃣ GenerationAgent ✍️ - "The Writer"
- **Purpose**: Generates answers using retrieved documents + LLM, with RAG verification built-in
- **Two modes**:
  | Mode | When | What happens |
  |------|------|--------------|
  | **LLM + RAG** | Found relevant docs AND context sufficient | Uses retrieved knowledge chunks |
  | **LLM only** | No relevant docs OR context incomplete | Answers from general knowledge (prevents hallucinations) |
- **Analogy**: Researcher who checks notes before answering

### 3️⃣ NEXUSAgent 🎓 - "The Orchestrator"
- **Purpose**: Main entry point, manages multiple collections
- **What it does**: Creates all agents, runs workflow for each collection, returns results with source labels
- **Analogy**: Team manager who assigns tasks and collects results

---

## Agent Communication (Dependency Injection)

```python
# In NEXUSAgent.__init__():
self.retrieval_agent = RetrievalAgent(self.knowledge_store)
self.generation_agent = GenerationAgent(self.retrieval_agent)

# Dependency Injection - passes retrieval_agent to GenerationAgent for efficient communication
```

---

## RAG Modes Explained

| Mode | Context Provided | Use Case |
|------|------------------|----------|
| **LLM + RAG** | Specific chunks from docs | "What is X in psychology collection?" |
| **LLM only** | No relevant docs or context insufficient | General topics not in docs |

**Why both modes?** Prevents hallucinations! Falls back to general knowledge when docs don't have info.

---

## Key Takeaways

1. **Not standard LangChain AutoGen** - using custom `RetrievalAgent` + `GenerationAgent` pattern
2. **Clear separation**: Retrieval (find docs), Generation (write answers), Orchestration (manage flow)
3. **RAG verification built-in**: Third LLM call checks if context is sufficient before generating
4. **Prevents hallucinations**: Falls back to general knowledge when docs aren't sufficient

---

## Related Documentation

- [[Detailed Request Flow](complete_request_flow.md)](./complete_request_flow.md) - Complete sequence diagram with all steps explained