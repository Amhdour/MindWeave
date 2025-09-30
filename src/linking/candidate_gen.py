"""
Candidate generation for entity linking using string matching and embeddings
"""
from typing import List, Dict, Any, Optional, Tuple
import asyncio
from difflib import SequenceMatcher
import re

from src.vector.store import VectorStore
from src.graph.upsert import GraphDB
from src.utils.logging import get_logger

logger = get_logger(__name__)

class CandidateGenerator:
    """
    Generate entity linking candidates using multiple strategies
    """
    
    def __init__(self, graph_db: GraphDB, vector_store: VectorStore):
        self.graph_db = graph_db
        self.vector_store = vector_store
        self.string_similarity_threshold = 0.6
        self.max_candidates = 10
        self.edit_distance_threshold = 3
    
    async def generate_candidates(self, mention_text: str, 
                                mention_context: str = "",
                                entity_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Generate candidate entities for linking a mention
        
        Args:
            mention_text: The entity mention text
            mention_context: Surrounding context text
            entity_type: Expected entity type (optional)
            
        Returns:
            List of candidate dictionaries with keys:
            entity_id, text, type, confidence, similarity_score, method
        """
        mention_text = mention_text.strip()
        if not mention_text:
            return []
        
        logger.debug(f"Generating candidates for mention: '{mention_text}'")
        
        candidates = []
        
        # Strategy 1: Exact string matching
        exact_candidates = await self._find_exact_matches(mention_text, entity_type)
        candidates.extend(exact_candidates)
        
        # Strategy 2: Fuzzy string matching
        fuzzy_candidates = await self._find_fuzzy_matches(mention_text, entity_type)
        candidates.extend(fuzzy_candidates)
        
        # Strategy 3: Alias and variant matching
        alias_candidates = await self._find_alias_matches(mention_text, entity_type)
        candidates.extend(alias_candidates)
        
        # Strategy 4: Vector similarity (semantic matching)
        if mention_context:
            vector_candidates = await self._find_vector_matches(
                mention_text, mention_context, entity_type
            )
            candidates.extend(vector_candidates)
        
        # Strategy 5: Abbreviation and acronym matching
        abbrev_candidates = await self._find_abbreviation_matches(mention_text, entity_type)
        candidates.extend(abbrev_candidates)
        
        # Deduplicate and rank candidates
        final_candidates = self._rank_and_deduplicate_candidates(candidates, mention_text)
        
        logger.debug(f"Generated {len(final_candidates)} candidates for '{mention_text}'")
        
        return final_candidates[:self.max_candidates]
    
    async def _find_exact_matches(self, mention_text: str, 
                                 entity_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """Find exact string matches in the knowledge graph"""
        candidates = []
        
        try:
            # Query database for exact matches
            query = """
                SELECT entity_id, text, type, properties 
                FROM nodes 
                WHERE LOWER(text) = LOWER(?)
            """
            params = [mention_text]
            
            if entity_type:
                query += " AND type = ?"
                params.append(entity_type)
            
            results = await self.graph_db.execute_query(query, params)
            
            for row in results:
                candidates.append({
                    'entity_id': row[0],
                    'text': row[1],
                    'type': row[2],
                    'confidence': 1.0,
                    'similarity_score': 1.0,
                    'method': 'exact_match',
                    'properties': row[3] if len(row) > 3 else {}
                })
        
        except Exception as e:
            logger.error(f"Error in exact matching: {str(e)}")
        
        return candidates
    
    async def _find_fuzzy_matches(self, mention_text: str,
                                 entity_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """Find fuzzy string matches using similarity algorithms"""
        candidates = []
        
        try:
            # Get all entities from database (with type filtering if specified)
            query = "SELECT entity_id, text, type, properties FROM nodes"
            params = []
            
            if entity_type:
                query += " WHERE type = ?"
                params.append(entity_type)
            
            results = await self.graph_db.execute_query(query, params)
            
            for row in results:
                entity_id, entity_text, entity_type_db, properties = row[0], row[1], row[2], row[3] if len(row) > 3 else {}
                
                # Calculate string similarity
                similarity = self._calculate_string_similarity(mention_text, entity_text)
                
                if similarity >= self.string_similarity_threshold:
                    confidence = min(similarity * 0.9, 0.95)  # Slightly lower confidence for fuzzy matches
                    
                    candidates.append({
                        'entity_id': entity_id,
                        'text': entity_text,
                        'type': entity_type_db,
                        'confidence': confidence,
                        'similarity_score': similarity,
                        'method': 'fuzzy_match',
                        'properties': properties
                    })
        
        except Exception as e:
            logger.error(f"Error in fuzzy matching: {str(e)}")
        
        return candidates
    
    async def _find_alias_matches(self, mention_text: str,
                                 entity_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """Find matches in entity aliases and alternative names"""
        candidates = []
        
        try:
            # Search in aliases stored in entity properties
            query = """
                SELECT entity_id, text, type, properties 
                FROM nodes 
                WHERE properties LIKE ?
            """
            params = [f'%{mention_text}%']
            
            if entity_type:
                query += " AND type = ?"
                params.append(entity_type)
            
            results = await self.graph_db.execute_query(query, params)
            
            for row in results:
                entity_id, entity_text, entity_type_db = row[0], row[1], row[2]
                properties = row[3] if len(row) > 3 else {}
                
                # Check if mention matches any alias
                if self._check_alias_match(mention_text, properties):
                    candidates.append({
                        'entity_id': entity_id,
                        'text': entity_text,
                        'type': entity_type_db,
                        'confidence': 0.85,
                        'similarity_score': 0.9,
                        'method': 'alias_match',
                        'properties': properties
                    })
        
        except Exception as e:
            logger.error(f"Error in alias matching: {str(e)}")
        
        return candidates
    
    async def _find_vector_matches(self, mention_text: str, mention_context: str,
                                  entity_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """Find semantically similar entities using vector embeddings"""
        candidates = []
        
        try:
            # Create search text (mention + context)
            search_text = f"{mention_text} {mention_context}".strip()
            
            # Query vector store for similar entities
            similar_entities = await self.vector_store.search_similar(
                search_text, 
                limit=self.max_candidates * 2  # Get more candidates for filtering
            )
            
            for entity_data, similarity_score in similar_entities:
                # Filter by entity type if specified
                if entity_type and entity_data.get('type') != entity_type:
                    continue
                
                # Calculate confidence based on similarity score
                confidence = min(similarity_score * 0.8, 0.9)  # Conservative confidence
                
                if confidence >= 0.4:  # Minimum threshold for vector matches
                    candidates.append({
                        'entity_id': entity_data.get('entity_id'),
                        'text': entity_data.get('text'),
                        'type': entity_data.get('type'),
                        'confidence': confidence,
                        'similarity_score': similarity_score,
                        'method': 'vector_match',
                        'properties': entity_data.get('properties', {})
                    })
        
        except Exception as e:
            logger.error(f"Error in vector matching: {str(e)}")
        
        return candidates
    
    async def _find_abbreviation_matches(self, mention_text: str,
                                        entity_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """Find matches for abbreviations and acronyms"""
        candidates = []
        
        try:
            # Check if mention looks like an abbreviation
            if not self._is_likely_abbreviation(mention_text):
                return candidates
            
            # Get entities that could match this abbreviation
            query = "SELECT entity_id, text, type, properties FROM nodes"
            params = []
            
            if entity_type:
                query += " WHERE type = ?"
                params.append(entity_type)
            
            results = await self.graph_db.execute_query(query, params)
            
            for row in results:
                entity_id, entity_text, entity_type_db = row[0], row[1], row[2]
                properties = row[3] if len(row) > 3 else {}
                
                # Check if entity text could be abbreviated to mention
                if self._check_abbreviation_match(mention_text, entity_text):
                    candidates.append({
                        'entity_id': entity_id,
                        'text': entity_text,
                        'type': entity_type_db,
                        'confidence': 0.75,
                        'similarity_score': 0.8,
                        'method': 'abbreviation_match',
                        'properties': properties
                    })
        
        except Exception as e:
            logger.error(f"Error in abbreviation matching: {str(e)}")
        
        return candidates
    
    def _calculate_string_similarity(self, text1: str, text2: str) -> float:
        """Calculate string similarity using multiple metrics"""
        text1_clean = self._clean_text_for_matching(text1)
        text2_clean = self._clean_text_for_matching(text2)
        
        # Sequence matcher similarity
        seq_similarity = SequenceMatcher(None, text1_clean, text2_clean).ratio()
        
        # Jaccard similarity (word-level)
        words1 = set(text1_clean.split())
        words2 = set(text2_clean.split())
        
        if not words1 and not words2:
            jaccard_similarity = 1.0
        elif not words1 or not words2:
            jaccard_similarity = 0.0
        else:
            intersection = words1.intersection(words2)
            union = words1.union(words2)
            jaccard_similarity = len(intersection) / len(union)
        
        # Combined similarity (weighted average)
        combined_similarity = (seq_similarity * 0.7) + (jaccard_similarity * 0.3)
        
        return combined_similarity
    
    def _clean_text_for_matching(self, text: str) -> str:
        """Clean text for string matching"""
        # Convert to lowercase
        text = text.lower()
        
        # Remove punctuation and extra whitespace
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        
        return text.strip()
    
    def _check_alias_match(self, mention_text: str, properties: Dict[str, Any]) -> bool:
        """Check if mention matches any alias in properties"""
        if not properties:
            return False
        
        # Look for alias fields
        alias_fields = ['aliases', 'alternative_names', 'nicknames', 'abbreviations']
        
        for field in alias_fields:
            if field in properties:
                aliases = properties[field]
                if isinstance(aliases, str):
                    aliases = [aliases]
                elif isinstance(aliases, list):
                    pass
                else:
                    continue
                
                for alias in aliases:
                    if isinstance(alias, str) and alias.lower() == mention_text.lower():
                        return True
        
        return False
    
    def _is_likely_abbreviation(self, text: str) -> bool:
        """Check if text looks like an abbreviation"""
        # All uppercase letters
        if text.isupper() and len(text) <= 10:
            return True
        
        # Contains dots (e.g., "U.S.A.")
        if '.' in text and len(text) <= 15:
            return True
        
        # Short capitalized text
        if text.istitle() and len(text) <= 5:
            return True
        
        return False
    
    def _check_abbreviation_match(self, abbreviation: str, full_text: str) -> bool:
        """Check if abbreviation could match full text"""
        abbrev_clean = abbreviation.upper().replace('.', '')
        
        # Extract initials from full text
        words = full_text.split()
        initials = ''.join([word[0].upper() for word in words if word and word[0].isalpha()])
        
        # Check exact match
        if abbrev_clean == initials:
            return True
        
        # Check partial match (abbreviation is substring of initials)
        if len(abbrev_clean) >= 2 and abbrev_clean in initials:
            return True
        
        return False
    
    def _rank_and_deduplicate_candidates(self, candidates: List[Dict[str, Any]], 
                                       mention_text: str) -> List[Dict[str, Any]]:
        """Rank and deduplicate candidates"""
        # Remove duplicates based on entity_id
        seen_entities = set()
        unique_candidates = []
        
        for candidate in candidates:
            entity_id = candidate.get('entity_id')
            if entity_id and entity_id not in seen_entities:
                seen_entities.add(entity_id)
                unique_candidates.append(candidate)
            elif not entity_id:
                # Keep candidates without entity_id (shouldn't happen in normal flow)
                unique_candidates.append(candidate)
        
        # Sort by confidence and similarity score
        unique_candidates.sort(
            key=lambda x: (x['confidence'], x['similarity_score']), 
            reverse=True
        )
        
        return unique_candidates

# Convenience function
async def generate_candidates(mention_text: str, mention_context: str = "",
                            entity_type: Optional[str] = None,
                            graph_db: Optional[GraphDB] = None,
                            vector_store: Optional[VectorStore] = None) -> List[Dict[str, Any]]:
    """
    Convenience function to generate candidates for entity linking
    """
    if not graph_db or not vector_store:
        # Initialize default instances if not provided
        from src.graph.upsert import GraphDB
        from src.vector.store import VectorStore
        
        if not graph_db:
            graph_db = GraphDB()
            await graph_db.initialize()
        
        if not vector_store:
            vector_store = VectorStore()
            await vector_store.initialize()
    
    generator = CandidateGenerator(graph_db, vector_store)
    return await generator.generate_candidates(mention_text, mention_context, entity_type)
