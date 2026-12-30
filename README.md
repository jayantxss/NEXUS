# Jayant Knowledge Engine (NEXUS) 🚀
## A local-first AI knowledge and research engine powered by RAG, Ollama, Qwen, and self-learning capabilities — connecting Software Engineering, Artificial Intelligence, and Psychology through multi-agent intelligence.

## 🚀 Quick Start

### Prerequisites
- Python 3.9 (system or installed separately)
- Ollama installed with `qwen3.5:latest` model (`ollama pull qwen3.5:latest`)

### Install locally

Run these commands from the repository directory:

```bash
# Create the local Python environment
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
ollama pull qwen3.5:latest
```

If Ollama is not already running, start it in a separate terminal:

```bash
ollama serve
```

### Start the local application

```bash
./.venv/bin/python -m streamlit run app.py
```

Open the local URL Streamlit prints (normally `http://localhost:8501`). The app
loads seed knowledge at startup; select a collection and upload extra documents
if needed. Its vector store is in memory, so uploaded documents are lost when
the app process stops and must be indexed again.

Each answer has a small source note:

- **LLM + RAG** → See [[RAG Verification](architecture/rag_verification.md)](#why-this-verification-flow) for details on when this occurs
- **LLM only** → See [[RAG Verification](architecture/rag_verification.md)](#step-4-mode-selection--answer-generation-) for fallback behavior

Retrieval first filters by cosine distance (`RAG_MAX_DISTANCE` in
`config/settings.py`), then checks whether the remaining context answers the
specific question before choosing the source label.

## 📚 Knowledge Base Collections

The system maintains **two types** of collections:

### Automatic Seed Knowledge (Pre-loaded)
When you start the application, these curated open-access documents are loaded automatically:

- **AI & Machine Learning**: Comprehensive fundamentals covering:
  - Deep learning basics (Goodfellow, Bengio, Courville intro concepts)
  - Reinforcement learning principles (Sutton & Barto methodology)
  - Neural networks, CNNs, RNNs, LSTMs, Transformers
  - Key algorithms (SVM, Random Forest, k-NN, K-Means, DBSCAN)
  - Large Language Models and transformers architecture
  - Ethical considerations in AI

- **Psychology & Human Behavior**: Core psychological concepts:
  - Major schools of thought (Cognitive, Behavioral, Humanistic, Psychoanalytic, Evolutionary)
  - Cognitive processes and memory systems
  - Learning theories (Classical & Operant conditioning)
  - Memory enhancement strategies
  - Emotions, motivation, and the emotional brain
  - Social psychology (conformity, obedience, attribution)
  - Critical thinking and scientific method

- **Personal Development**: Self-improvement frameworks:
  - Growth mindset principles (Carol Dweck)
  - Self-Determination Theory (Autonomy, Competence, Relatedness)
  - Habit formation (James Clear's Atomic Habits methodology)
  - Productivity techniques (Pomodoro, Time Blocking, Eisenhower Matrix)
  - Goal setting frameworks (SMART goals, OKRs)
  - Problem-solving strategies (5 Whys, First Principles thinking)

### User-Uploaded Documents
Upload any additional documents you want indexed alongside the seed knowledge:
- `.txt`, `.md`, `.pdf`, `.docx`, `.html`, `.csv` files

## 🏗️ Current Architecture

```
NEXUS/
├── core/
│   ├── agent.py          # Multi-agent orchestration with RAG
│   └── document_store.py # In-memory vector collections with auto-load
├── config/
│   └── settings.py       # Model and document-processing settings
├── utils/
│   ├── embedding.py      # Sentence Transformers embeddings
│   └── document_parser.py # Document extraction and chunking
├── docs/
│   └── seed_knowledge/  # Automatic pre-loaded documents
│       ├── fundamentals_ai_ml.md (AI/ML fundamentals)
│       ├── fundamentals_personal_development.md (Personal growth)
│       └── fundamentals_psychology.md (Psychology basics)
├── tests/
└── app.py                # Streamlit entry point
```

## ⚙️ Configuration

Edit `config/settings.py` to customize:
- Ollama model name
- Embedding model and text chunk size
- Collection names

The seed knowledge is loaded automatically when the application starts. You can also add custom collections by extending the KnowledgeStore class in `core/document_store.py`.

## 🔍 How It Works (See [[Detailed Documentation](docs/architecture/agent_architecture.md)](#complete-request-flow-diagram) for step-by-step flow diagram)

1. **Startup**: When the app launches, seed knowledge files are automatically parsed and chunked
2. **Indexing**: Documents are converted to vector embeddings using all-MiniLM-L6-v2
3. **Storage**: Chunks are stored in-memory as vectors for fast similarity search
4. **Query**: Relevant seed/uploaded chunks are passed to Qwen; if none meet
   the relevance threshold, Qwen answers without RAG context.

## 🧪 Testing the System (For detailed architecture flow, see [[Agent Architecture](docs/architecture/agent_architecture.md)](#complete-request-flow-diagram))

```bash
# Quick test - verify seed knowledge is loaded
./.venv/bin/python -c "from core.agent import NEXUSAgent; agt = NEXUSAgent(); print('AI/ML:', agt.knowledge_store.collections['ai_ml'].count_documents(), 'chunks'); print('Psychology:', agt.knowledge_store.collections['psychology'].count_documents(), 'chunks'); print('Development:', agt.knowledge_store.collections['development'].count_documents(), 'chunks')"

# Interactive test
./.venv/bin/python -m streamlit run app.py
```

Then in the UI:
1. Select a collection (AI/ML, Psychology, or Development)
2. Upload additional documents (optional)
3. Ask a question like "What are neural network activation functions?" or "Explain growth mindset"
4. Get responses based on both seed knowledge and any uploaded documents

---

## 📖 Detailed Documentation (Hyperlinked)

### 🔗 Agent Architecture & Multi-Agent Design
- **[Agent Architecture Explained](docs/architecture/agent_architecture.md)** → Overview of 3 agent types (RetrievalAgent, GenerationAgent, NEXUSAgent), custom multi-agent pattern design with full diagrams showing agent interactions and communication flow.

- **[Complete Request Flow](docs/architecture/complete_request_flow.md)** → Detailed sequence diagram with all steps explained: how user queries flow through RetrievalAgent → distance filtering → LLM verification → answer generation with source attribution.

### 🔗 RAG Verification Process (Prevents Hallucinations)
- **[RAG Verification Explained](docs/architecture/rag_verification.md)** → The 3-step verification flow (retrieve → filter by distance → verify context sufficiency) with detailed LLM prompt analysis, safety mechanisms to prevent hallucinations, and trade-offs explained. Each step includes code examples and mermaid diagrams showing YES vs NO decision paths.

---

## 🌟 Features (Learn More via Hyperlinks)

- ✅ **Multi-Agent Architecture** [→ Learn more](docs/architecture/agent_architecture.md#three-agent-types) – Orchestrates retrieval, filtering, verification, and generation separately
- ✅ **Prevents Hallucinations** [→ How it works](docs/architecture/rag_verification.md#why-this-verification-flow) – Automatic RAG verification ensures answers are grounded in your knowledge base
- ✅ **Flexible Collections** [→ Architecture overview](docs/architecture/agent_architecture.md#high-level-overview) – Pre-loaded seed knowledge + custom uploads
- ✅ **Source Attribution** [→ See examples](docs/architecture/rag_verification.md#step-4-mode-selection--answer-generation-) – Each answer shows whether it came from retrieved docs or general knowledge

---

## 🔗 Related Documentation Links

| Topic | Link |
|-------|------|
| Multi-agent system design | [[Agent Architecture](docs/architecture/agent_architecture.md)](architecture/agent_architecture.md) |
| Complete request flow | [[Complete Request Flow](docs/architecture/complete_request_flow.md)](architecture/complete_request_flow.md) |
| RAG verification process | [[RAG Verification](docs/architecture/rag_verification.md)](architecture/rag_verification.md) |

---

**Compact guide above → Click hyperlinks for full Mermaid diagrams, code examples, and detailed explanations**
