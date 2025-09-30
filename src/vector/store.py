"""
Vector store using Annoy for nearest neighbor retrieval
"""
import asyncio
import os
import pickle
import hashlib
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from annoy import AnnoyIndex

from src.utils.logging import get_logger

logger = get_logger(__name__)

class VectorStore:
    """
    Vector store for entity embeddings using Annoy
    """
    
    def __init__(self, index_path: str = "vector_index", embedding_dim: int = 300):
        self.index_path = index_path
        self.embedding_dim = embedding_dim
        self.index = None
        self.entity_mappings = {}  # id -> entity_data
        self.id_counter = 0
        self.is_built = False
        self._embedder = None
    
    async def initialize(self):
        """Initialize the vector store"""
        try:
            # Initialize embedder
            await self._initialize_embedder()
            
            # Load existing index if available
            await self._load_index()
            
            logger.info(f"Initialized vector store with {len(self.entity_mappings)} entities")
            
        except Exception as e:
            logger.error(f"Failed to initialize vector store: {str(e)}")
            raise
    
    async def _initialize_embedder(self):
        """Initialize text embedder (using spaCy vectors)"""
        try:
            import spacy
            
            # Try to load spaCy model with vectors
            try:
                nlp = spacy.load("en_core_web_md")  # Medium model with vectors
                self._embedder = nlp
                self.embedding_dim = nlp.vocab.vectors_length
                logger.info(f"Using spaCy en_core_web_md embeddings (dim={self.embedding_dim})")
            except OSError:
                try:
                    nlp = spacy.load("en_core_web_sm")  # Small model
                    self._embedder = nlp
                    if nlp.vocab.vectors_length > 0:
                        self.embedding_dim = nlp.vocab.vectors_length
                        logger.info(f"Using spaCy en_core_web_sm embeddings (dim={self.embedding_dim})")
                    else:
                        # Fallback to TF-IDF if no vectors
                        logger.warning("spaCy model has no vectors, falling back to TF-IDF")
                        await self._initialize_tfidf_embedder()
                except OSError:
                    logger.warning("spaCy model not found, falling back to TF-IDF")
                    await self._initialize_tfidf_embedder()
        
        except ImportError:
            logger.warning("spaCy not available, falling back to TF-IDF")
            await self._initialize_tfidf_embedder()
    
    async def _initialize_tfidf_embedder(self):
        """Initialize TF-IDF embedder as fallback"""
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            
            self._embedder = TfidfVectorizer(
                max_features=300,  # Match embedding dimension
                stop_words='english',
                lowercase=True,
                ngram_range=(1, 2)
            )
            self.embedding_dim = 300
            self._is_tfidf = True
            self._tfidf_corpus = []
            
            logger.info("Initialized TF-IDF embedder as fallback")
            
        except ImportError:
            # Ultimate fallback: simple word-based embeddings
            logger.warning("scikit-learn not available, using simple word embeddings")
            self._embedder = None
            self.embedding_dim = 100
            self._is_simple = True
    
    def _get_embedding(self, text: str) -> np.ndarray:
        """Get embedding for text"""
        if not text or not text.strip():
            return np.zeros(self.embedding_dim)
        
        text = text.strip()
        
        try:
            if hasattr(self, '_is_simple') and self._is_simple:
                return self._get_simple_embedding(text)
            
            elif hasattr(self, '_is_tfidf') and self._is_tfidf:
                return self._get_tfidf_embedding(text)
            
            else:
                # spaCy embeddings
                doc = self._embedder(text)
                if doc.vector.any():  # Check if vector is not all zeros
                    return doc.vector
                else:
                    # Fallback if spaCy can't vectorize
                    return self._get_simple_embedding(text)
        
        except Exception as e:
            logger.debug(f"Error getting embedding for '{text}': {str(e)}")
            return np.zeros(self.embedding_dim)
    
    def _get_simple_embedding(self, text: str) -> np.ndarray:
        """Simple word-based embedding"""
        words = text.lower().split()
        if not words:
            return np.zeros(self.embedding_dim)
        
        # Simple hash-based embedding
        embedding = np.zeros(self.embedding_dim)
        
        for word in words:
            # Create a simple hash-based vector for each word
            hash_value = int(hashlib.md5(word.encode()).hexdigest(), 16)
            for i in range(self.embedding_dim):
                embedding[i] += (hash_value >> i) & 1
        
        # Normalize
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        
        return embedding
    
    def _get_tfidf_embedding(self, text: str) -> np.ndarray:
        """Get TF-IDF embedding"""
        try:
            if not hasattr(self._embedder, 'vocabulary_'):
                # Not fitted yet, return zero vector
                return np.zeros(self.embedding_dim)
            
            # Transform single text
            vector = self._embedder.transform([text])
            embedding = vector.toarray()[0]
            
            # Pad or truncate to match embedding_dim
            if len(embedding) < self.embedding_dim:
                embedding = np.pad(embedding, (0, self.embedding_dim - len(embedding)))
            elif len(embedding) > self.embedding_dim:
                embedding = embedding[:self.embedding_dim]
            
            return embedding
            
        except Exception as e:
            logger.debug(f"Error in TF-IDF embedding: {str(e)}")
            return np.zeros(self.embedding_dim)
    
    async def add_entity(self, entity_id: str, text: str, entity_type: str = "", 
                        properties: Dict[str, Any] = None) -> bool:
        """
        Add entity to vector store
        
        Args:
            entity_id: Unique entity identifier
            text: Entity text for embedding
            entity_type: Entity type
            properties: Additional entity properties
            
        Returns:
            True if added successfully
        """
        try:
            # Get embedding for entity text
            embedding = self._get_embedding(text)
            
            # Store entity data
            entity_data = {
                'entity_id': entity_id,
                'text': text,
                'type': entity_type,
                'properties': properties or {}
            }
            
            # Assign internal ID
            internal_id = self.id_counter
            self.entity_mappings[internal_id] = entity_data
            self.id_counter += 1
            
            # Rebuild index if necessary
            await self._rebuild_index_if_needed()
            
            logger.debug(f"Added entity to vector store: {entity_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error adding entity to vector store: {str(e)}")
            return False
    
    async def _rebuild_index_if_needed(self):
        """Rebuild Annoy index when new entities are added"""
        try:
            # Create new index
            new_index = AnnoyIndex(self.embedding_dim, 'angular')
            
            # Add all entities to index
            for internal_id, entity_data in self.entity_mappings.items():
                embedding = self._get_embedding(entity_data['text'])
                new_index.add_item(internal_id, embedding)
            
            # Build index
            new_index.build(10)  # 10 trees for balance of speed/accuracy
            
            self.index = new_index
            self.is_built = True
            
            logger.debug(f"Rebuilt vector index with {len(self.entity_mappings)} entities")
            
        except Exception as e:
            logger.error(f"Error rebuilding index: {str(e)}")
    
    async def search_similar(self, query_text: str, limit: int = 10) -> List[Tuple[Dict[str, Any], float]]:
        """
        Search for similar entities
        
        Args:
            query_text: Text to search for
            limit: Maximum number of results
            
        Returns:
            List of (entity_data, similarity_score) tuples
        """
        if not self.is_built or not self.index:
            logger.warning("Vector index not built, returning empty results")
            return []
        
        try:
            # Get query embedding
            query_embedding = self._get_embedding(query_text)
            
            # Search index
            similar_ids, distances = self.index.get_nns_by_vector(
                query_embedding, limit, include_distances=True
            )
            
            # Convert to results
            results = []
            for internal_id, distance in zip(similar_ids, distances):
                if internal_id in self.entity_mappings:
                    entity_data = self.entity_mappings[internal_id]
                    # Convert angular distance to similarity score (0-1)
                    similarity = 1.0 - (distance / 2.0)  # Angular distance is 0-2
                    similarity = max(0.0, min(1.0, similarity))  # Clamp to 0-1
                    
                    results.append((entity_data, similarity))
            
            return results
            
        except Exception as e:
            logger.error(f"Error searching vector store: {str(e)}")
            return []
    
    async def get_entity_by_id(self, entity_id: str) -> Optional[Dict[str, Any]]:
        """Get entity data by entity_id"""
        for entity_data in self.entity_mappings.values():
            if entity_data['entity_id'] == entity_id:
                return entity_data
        return None
    
    async def remove_entity(self, entity_id: str) -> bool:
        """Remove entity from vector store"""
        try:
            # Find and remove entity
            to_remove = None
            for internal_id, entity_data in self.entity_mappings.items():
                if entity_data['entity_id'] == entity_id:
                    to_remove = internal_id
                    break
            
            if to_remove is not None:
                del self.entity_mappings[to_remove]
                # Rebuild index
                await self._rebuild_index_if_needed()
                logger.debug(f"Removed entity from vector store: {entity_id}")
                return True
            
            return False
            
        except Exception as e:
            logger.error(f"Error removing entity from vector store: {str(e)}")
            return False
    
    async def save_index(self):
        """Save index and mappings to disk"""
        try:
            if self.index and self.is_built:
                # Save Annoy index
                index_file = f"{self.index_path}.ann"
                self.index.save(index_file)
                
                # Save entity mappings
                mappings_file = f"{self.index_path}_mappings.pkl"
                with open(mappings_file, 'wb') as f:
                    pickle.dump({
                        'entity_mappings': self.entity_mappings,
                        'id_counter': self.id_counter,
                        'embedding_dim': self.embedding_dim
                    }, f)
                
                logger.info(f"Saved vector index to {index_file}")
            
        except Exception as e:
            logger.error(f"Error saving index: {str(e)}")
    
    async def _load_index(self):
        """Load existing index and mappings from disk"""
        try:
            index_file = f"{self.index_path}.ann"
            mappings_file = f"{self.index_path}_mappings.pkl"
            
            if os.path.exists(index_file) and os.path.exists(mappings_file):
                # Load mappings
                with open(mappings_file, 'rb') as f:
                    data = pickle.load(f)
                    self.entity_mappings = data['entity_mappings']
                    self.id_counter = data['id_counter']
                    
                    # Update embedding dimension if needed
                    if 'embedding_dim' in data:
                        self.embedding_dim = data['embedding_dim']
                
                # Load Annoy index
                self.index = AnnoyIndex(self.embedding_dim, 'angular')
                self.index.load(index_file)
                self.is_built = True
                
                logger.info(f"Loaded existing vector index with {len(self.entity_mappings)} entities")
            
            else:
                # Initialize empty index
                self.index = AnnoyIndex(self.embedding_dim, 'angular')
                self.entity_mappings = {}
                self.id_counter = 0
                self.is_built = False
                
                logger.info("Initialized empty vector index")
        
        except Exception as e:
            logger.warning(f"Error loading index, starting fresh: {str(e)}")
            # Initialize empty index
            self.index = AnnoyIndex(self.embedding_dim, 'angular')
            self.entity_mappings = {}
            self.id_counter = 0
            self.is_built = False
    
    async def fit_tfidf_if_needed(self, texts: List[str]):
        """Fit TF-IDF vectorizer if using TF-IDF embeddings"""
        if hasattr(self, '_is_tfidf') and self._is_tfidf:
            try:
                if not hasattr(self._embedder, 'vocabulary_'):
                    logger.info("Fitting TF-IDF vectorizer...")
                    self._embedder.fit(texts)
                    logger.info("TF-IDF vectorizer fitted")
            except Exception as e:
                logger.error(f"Error fitting TF-IDF: {str(e)}")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get vector store statistics"""
        return {
            'total_entities': len(self.entity_mappings),
            'embedding_dimension': self.embedding_dim,
            'index_built': self.is_built,
            'embedder_type': getattr(self, '_embedder_type', 'spacy')
        }

# Global instance
_vector_store = None

async def get_vector_store() -> VectorStore:
    """Get global vector store instance"""
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore()
        await _vector_store.initialize()
    return _vector_store
