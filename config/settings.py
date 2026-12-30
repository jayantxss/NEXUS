"""Jayant Knowledge Engine Configuration."""
import os

# Ollama Configuration - Using available model from your Ollama instance
OLLAMA_HOST = "http://localhost:11434"
OLLAMA_MODEL = "qwen3.5:latest"  # Updated to match installed model

# RAG Verification - Set to "true" or "1" to disable verification on cloud deployments
DISABLE_RAG_VERIFICATION = os.getenv("DISABLE_RAG_VERIFICATION", "").lower() in ("true", "1", "yes")

# ChromaDB Settings
CHROMADB_PATH = "./data/chroma"
CHROMADB_COLLECTION_TIMEOUT = 5

# Document Processing
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_BATCH_SIZE = 32
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
RAG_MAX_DISTANCE = 0.65

# Collection Names - Default seed collections
DEFAULT_COLLECTIONS = [
    "ai_ml",
    "psychology", 
    "development"
]

COLLECTIONS = {
    "ai_ml": "AI & Machine Learning",
    "psychology": "Psychology Resources", 
    "development": "Personal Development"
}

# API Settings
API_HOST = "127.0.0.1"
API_PORT = 8000

# Streamlit Settings  
UI_THEME_MODE = "dark"

# Ollama Inference Settings
OLLAMA_TIMEOUT = 120  # seconds
OLLAMA_KEEP_ALIVE = 5 * 60  # 5 minutes
OLLAMA_NUM_CTX = 4096  # Context window size (adjust based on your model)