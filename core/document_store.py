"""Vector store management using in-memory storage."""
import numpy as np
from typing import List, Dict, Optional, Tuple, Union
from datetime import datetime
import logging
import hashlib
from pathlib import Path

from utils.embedding import get_document_embeddings, normalize_vector
from utils.document_parser import parse_document, create_text_chunks

logger = logging.getLogger(__name__)


class VectorStore:
    """In-memory vector store wrapper for RAG (ChromaDB-based approach)."""
    
    def __init__(self, collection_name: str, embedding_dim: int = 384):
        """Initialize vector store with a named collection.
        
        Args:
            collection_name: Name of the collection in ChromaDB
            embedding_dim: Dimensionality of embeddings (default for all-MiniLM-L6-v2)
        """
        self.collection_name = collection_name
        self.embedding_dim = embedding_dim
        
        # In-memory storage structures
        self._embeddings = []
        self._metadatas = []
        self._ids = []
        
        logger.info(f"📝 VectorStore '{collection_name}' initialized (embedding_dim={embedding_dim})")
    
    @property
    def collection(self):
        return None  # Placeholder - actual ChromaDB implementation would use this
    
    def add_documents(
        self,
        texts: List[str],
        metadatas: Optional[List[Dict]] = None,
        ids: Optional[List[str]] = None
    ) -> List[str]:
        """Add documents to the vector store.
        
        Args:
            texts: List of text chunks (will be converted to embeddings)
            metadatas: Optional metadata for each chunk
            ids: Optional list of unique IDs (will generate if not provided)
            
        Returns:
            List of added document IDs
        
        Note: Embeddings should be pre-computed and passed as numpy arrays.
        """
        if not texts:
            logger.warning("No documents to add")
            return []

        texts = [str(text) for text in texts]
        
        if ids is None:
            ids = [
                hashlib.md5(str(text).encode()).hexdigest()[:12]
                for text in texts
            ]
        
        if metadatas is None:
            metadatas = [{}] * len(texts)

        metadatas = [
            {**metadata, "text": text}
            for text, metadata in zip(texts, metadatas)
        ]
        
        logger.info(f"Adding {len(texts)} documents to collection '{self.collection_name}'")
        
        embeddings = get_document_embeddings(texts)
        embeddings_array = np.asarray(embeddings)
        if embeddings_array.ndim == 1:
            embeddings_array = embeddings_array.reshape(1, -1)
        
        normalized_embeddings = embeddings_array / (
            np.linalg.norm(embeddings_array, axis=1, keepdims=True) + 1e-8
        )
        self._embeddings.extend(normalized_embeddings)
        self._ids.extend(ids)
        self._metadatas.extend(metadatas)
        
        return ids
    
    def query(
        self,
        query_text: str,
        n_results: int = 5,
        include: List[str] = ["embeddings", "distances"]
    ) -> Tuple[List[np.ndarray], List[float], List[Dict]]:
        """Query the vector store for relevant documents.
        
        Args:
            query_text: Text to search for (assumes pre-computed embedding)
            n_results: Number of results to return
            include: Fields to include in results
            
        Returns:
            Tuple of (documents, distances, metadatas)
        
        Cosine similarity is computed between the normalized query and stored embeddings.
        """
        if not self._embeddings:
            return [], [], []

        from utils.embedding import embed_text

        query_embedding = np.asarray(embed_text(query_text)).reshape(1, -1)
        query_embedding = normalize_vector(query_embedding)
        stored_embeddings = np.asarray(self._embeddings)

        if query_embedding.shape[1] != stored_embeddings.shape[1]:
            logger.error(
                "Embedding dimension mismatch: query=%s stored=%s",
                query_embedding.shape[1],
                stored_embeddings.shape[1]
            )
            return [], [], []

        similarities = (stored_embeddings @ query_embedding.T).flatten()
        result_count = min(n_results, len(similarities))
        indices = np.argsort(similarities)[::-1][:result_count]

        documents = [self._metadatas[index]["text"] for index in indices]
        distances = [float(1.0 - similarities[index]) for index in indices]
        metadatas = [self._metadatas[index] for index in indices]
        return documents, distances, metadatas
    
    def get_all_metadata(self) -> List[Dict]:
        """Get metadata for all indexed documents."""
        try:
            return self._metadatas
        except Exception as e:
            logger.error(f"Failed to get metadata: {e}")
            return []
    
    def count_documents(self) -> int:
        """Count total documents in collection."""
        return len(self._embeddings)


class KnowledgeStore:
    """Multi-collection knowledge store manager."""
    
    def __init__(self, base_path: str = None):
        """Initialize knowledge store with multiple collections.
        
        Args:
            base_path: Base path for storage (ignored in in-memory mode)
        """
        self.base_path = base_path
        
        # Seed knowledge file paths
        seed_directory = Path(__file__).resolve().parents[1] / "docs" / "seed_knowledge"
        seed_paths = {
            "ai_ml": seed_directory / "fundamentals_ai_ml.md",
            "psychology": seed_directory / "fundamentals_psychology.md",
            "development": seed_directory / "fundamentals_personal_development.md",
        }
        
        self.collections = {}
        
        for name, path in seed_paths.items():
            collection = VectorStore(name, embedding_dim=384)
            if path.is_file():
                try:
                    text_content, _ = parse_document(str(path))[0]
                    chunks = create_text_chunks(text_content, chunk_size=500, overlap=50)
                    logger.info(f"📚 Loaded {len(chunks)} chunks from seed knowledge '{name}'")
                    collection.add_documents(texts=chunks, metadatas=[{'source': 'seed_knowledge', 'collection': name}] * len(chunks))
                except Exception as e:
                    logger.warning(f"⚠️ Could not load seed knowledge for '{name}': {e}")
            else:
                logger.warning(f"⚠️ Seed knowledge file not found: {path}")
            self.collections[name] = collection
        
        # Create additional collections on demand
        if base_path is None:
            from config.settings import DEFAULT_COLLECTIONS
            for coll_name in DEFAULT_COLLECTIONS:
                if coll_name not in self.collections:
                    self.collections[coll_name] = VectorStore(coll_name, embedding_dim=384)
        
        logger.info(f"📚 Knowledge store initialized with {len(self.collections)} collections")

    def get_collection(self, collection_name: str) -> Optional[VectorStore]:
        """Get or create a named collection."""
        if collection_name not in self.collections:
            new_coll = VectorStore(collection_name, embedding_dim=384)
            self.collections[collection_name] = new_coll
            logger.info(f"📁 Created new collection: {collection_name}")
            return new_coll
        
        return self.collections.get(collection_name)
    
    def add_to_collection(
        self,
        collection_name: str,
        texts: List[str],
        metadatas: Optional[List[Dict]] = None
    ) -> List[str]:
        """Add documents to a specific knowledge collection."""
        collection = self.get_collection(collection_name)
        return collection.add_documents(texts=texts, metadatas=metadatas)
    
    def search(
        self,
        collection_name: str,
        query: str,
        n_results: int = 5
    ) -> Tuple[List[str], List[float], List[Dict]]:
        """Search within a specific knowledge collection."""
        collection = self.get_collection(collection_name)
        return collection.query(query_text=query, n_results=n_results)
    
    def search_across_collections(
        self,
        query: str,
        collection_names: Optional[List[str]] = None,
        n_results_per_col: int = 5
    ) -> Dict[str, Tuple[List[str], List[float], List[Dict]]]:
        """Search across multiple collections and return combined results."""
        if collection_names is None:
            collection_names = list(self.collections.keys())
        
        results = {}
        for col_name in collection_names:
            docs, dists, metas = self.search(col_name, query, n_results_per_col)
            results[col_name] = (docs, dists, metas)
        
        return results
    
    def get_collection_stats(self) -> Dict[str, int]:
        """Get document counts for all collections."""
        stats = {}
        for col_name in self.collections:
            count = self.collections[col_name].count_documents()
            stats[col_name] = count
        return stats
