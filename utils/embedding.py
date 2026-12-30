"""Utility functions for text embedding generation."""
import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List
import logging

logger = logging.getLogger(__name__)


_embedding_model = None


def get_embedding_model() -> SentenceTransformer:
    """Load and return the sentence transformer model."""
    global _embedding_model
    if _embedding_model is not None:
        return _embedding_model

    logger.info("Loading embedding model: all-MiniLM-L6-v2")
    try:
        _embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        logger.info("✅ Embedding model loaded successfully")
        return _embedding_model
    except Exception as e:
        logger.error(f"Failed to load embedding model: {e}")
        raise


def embed_text(text: str, batch_size: int = 32) -> np.ndarray:
    """
    Generate embeddings for text.
    
    Args:
        text: Input text string or list of strings
        batch_size: Batch size for embedding generation
        
    Returns:
        numpy array of embeddings (dim=384 for all-MiniLM-L6-v2)
    """
    if isinstance(text, str):
        text = [text]
    
    model = get_embedding_model()
    embeddings = model.encode(
        text, 
        batch_size=batch_size,
        show_progress_bar=False
    )
    
    # Ensure we return 2D array for single document
    if len(text) == 1:
        return embeddings.reshape(1, -1)[0]
    return embeddings


def get_document_embeddings(documents: List[str], batch_size: int = 32) -> np.ndarray:
    """
    Generate embeddings for multiple documents.
    
    Args:
        documents: List of text strings
        batch_size: Batch size for embedding generation
        
    Returns:
        numpy array of shape (n_docs, 384)
    """
    return embed_text(documents, batch_size=batch_size)


def create_hybrid_embeddings(semantic: np.ndarray, metadata_score: np.ndarray = None) -> np.ndarray:
    """
    Create hybrid embeddings combining semantic + metadata weighting.
    
    Args:
        semantic: Semantic vector embeddings (n, 384)
        metadata_score: Optional metadata-based relevance scores
        
    Returns:
        Weighted hybrid embeddings
    """
    if metadata_score is not None:
        # Normalize and combine
        import numpy as np
        from scipy.stats import zscore
        
        semantic_normalized = semantic / (np.linalg.norm(semantic, axis=1, keepdims=True) + 1e-8)
        
        if len(metadata_score) > 0:
            metadata_score = zscore(metadata_score[None, :]).T.flatten()
        
        # Hybrid weight: 70% semantic, 30% metadata
        hybrid = semantic_normalized * 0.7 + np.tile(metadata_score, semantic.shape[1] // len(metadata_score)) * 0.3
        return hybrid
    
    return semantic


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    """Normalize a vector to unit length."""
    norm = np.linalg.norm(vector)
    if norm == 0:
        return vector
    return vector / norm