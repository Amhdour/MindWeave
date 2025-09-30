"""
Named Entity Recognition using spaCy with fallback mechanisms
"""
import spacy
from typing import List, Dict, Any, Optional, Tuple
import re

from src.utils.logging import get_logger

logger = get_logger(__name__)

class NERProcessor:
    """
    Named Entity Recognition processor using spaCy with rule-based fallbacks
    """
    
    def __init__(self, model_name: str = "en_core_web_sm"):
        self.model_name = model_name
        self.nlp = None
        self.rule_patterns = self._create_rule_patterns()
        self.entity_confidence_threshold = 0.5
    
    def initialize(self):
        """Initialize the spaCy model"""
        try:
            self.nlp = spacy.load(self.model_name)
            logger.info(f"Loaded spaCy model: {self.model_name}")
        except OSError:
            logger.error(f"Could not load spaCy model: {self.model_name}")
            logger.info("Please run: python -m spacy download en_core_web_sm")
            raise
    
    def predict_entities(self, text: str) -> List[Dict[str, Any]]:
        """
        Extract entities from text using spaCy with rule-based fallbacks
        
        Returns:
            List of entity dictionaries with keys: text, label, start, end, confidence
        """
        if not text or not text.strip():
            return []
        
        entities = []
        
        # Primary: spaCy NER
        if self.nlp:
            entities.extend(self._extract_spacy_entities(text))
        
        # Fallback: Rule-based extraction
        rule_entities = self._extract_rule_based_entities(text)
        
        # Merge and deduplicate entities
        merged_entities = self._merge_entities(entities, rule_entities)
        
        # Sort by position
        merged_entities.sort(key=lambda x: x['start'])
        
        logger.debug(f"Extracted {len(merged_entities)} entities from text")
        
        return merged_entities
    
    def _extract_spacy_entities(self, text: str) -> List[Dict[str, Any]]:
        """Extract entities using spaCy"""
        entities = []
        
        try:
            doc = self.nlp(text)
            
            for ent in doc.ents:
                # Calculate confidence based on various factors
                confidence = self._calculate_spacy_confidence(ent, doc)
                
                if confidence >= self.entity_confidence_threshold:
                    entities.append({
                        "text": ent.text.strip(),
                        "label": ent.label_,
                        "start": ent.start_char,
                        "end": ent.end_char,
                        "confidence": confidence,
                        "method": "spacy"
                    })
            
        except Exception as e:
            logger.error(f"Error in spaCy entity extraction: {str(e)}")
        
        return entities
    
    def _extract_rule_based_entities(self, text: str) -> List[Dict[str, Any]]:
        """Extract entities using rule-based patterns"""
        entities = []
        
        for label, patterns in self.rule_patterns.items():
            for pattern in patterns:
                try:
                    matches = re.finditer(pattern, text, re.IGNORECASE)
                    
                    for match in matches:
                        entity_text = match.group().strip()
                        
                        if len(entity_text) >= 2:  # Minimum entity length
                            entities.append({
                                "text": entity_text,
                                "label": label,
                                "start": match.start(),
                                "end": match.end(),
                                "confidence": 0.7,  # Fixed confidence for rule-based
                                "method": "rule_based"
                            })
                
                except Exception as e:
                    logger.debug(f"Error in rule-based extraction for {label}: {str(e)}")
                    continue
        
        return entities
    
    def _create_rule_patterns(self) -> Dict[str, List[str]]:
        """Create rule-based patterns for entity extraction"""
        patterns = {
            "PERSON": [
                r'\b[A-Z][a-z]+ [A-Z][a-z]+\b',  # First Last
                r'\b(?:Mr|Mrs|Dr|Prof)\.? [A-Z][a-z]+ [A-Z][a-z]+\b',  # Title First Last
            ],
            "ORG": [
                r'\b[A-Z][a-zA-Z]* (?:Inc|Corp|LLC|Ltd|Company|Corporation|Co)\b',
                r'\b[A-Z][a-zA-Z& ]+ (?:University|College|Institute|Foundation)\b',
            ],
            "GPE": [  # Geopolitical entities
                r'\b[A-Z][a-z]+ (?:City|State|Country|Province|County)\b',
                r'\b(?:United States|United Kingdom|New York|California|Texas)\b',
            ],
            "MONEY": [
                r'\$\d{1,3}(?:,\d{3})*(?:\.\d{2})?',  # $1,000.00
                r'\b\d+(?:\.\d{2})? (?:dollars?|USD|euros?|EUR|pounds?|GBP)\b',
            ],
            "DATE": [
                r'\b\d{1,2}/\d{1,2}/\d{4}\b',  # MM/DD/YYYY
                r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December) \d{1,2}, \d{4}\b',
                r'\b\d{4}-\d{2}-\d{2}\b',  # YYYY-MM-DD
            ],
            "EMAIL": [
                r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            ],
            "URL": [
                r'https?://[^\s]+',
                r'www\.[^\s]+',
            ],
            "PHONE": [
                r'\b\d{3}-\d{3}-\d{4}\b',  # 123-456-7890
                r'\(\d{3}\) \d{3}-\d{4}\b',  # (123) 456-7890
            ]
        }
        
        return patterns
    
    def _calculate_spacy_confidence(self, ent, doc) -> float:
        """Calculate confidence score for spaCy entities"""
        base_confidence = 0.8  # Base confidence for spaCy
        
        # Adjust based on entity length
        if len(ent.text) < 2:
            return 0.0
        
        # Adjust based on capitalization
        if ent.text.isupper() or ent.text.istitle():
            base_confidence += 0.1
        
        # Adjust based on entity label reliability
        reliable_labels = {"PERSON", "ORG", "GPE", "MONEY", "DATE"}
        if ent.label_ in reliable_labels:
            base_confidence += 0.05
        
        # Adjust based on context (surrounding tokens)
        start_token = ent.start
        end_token = ent.end
        
        # Check for title words before person names
        if ent.label_ == "PERSON" and start_token > 0:
            prev_token = doc[start_token - 1]
            if prev_token.text.lower() in ["mr", "mrs", "dr", "prof", "ms"]:
                base_confidence += 0.1
        
        return min(base_confidence, 1.0)
    
    def _merge_entities(self, spacy_entities: List[Dict[str, Any]], 
                       rule_entities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Merge and deduplicate entities from different methods"""
        merged = []
        
        # Start with spaCy entities (higher priority)
        for entity in spacy_entities:
            merged.append(entity)
        
        # Add rule-based entities that don't overlap
        for rule_entity in rule_entities:
            overlaps = False
            
            for existing_entity in merged:
                if self._entities_overlap(rule_entity, existing_entity):
                    overlaps = True
                    break
            
            if not overlaps:
                merged.append(rule_entity)
        
        return merged
    
    def _entities_overlap(self, entity1: Dict[str, Any], entity2: Dict[str, Any]) -> bool:
        """Check if two entities overlap in text positions"""
        return not (entity1['end'] <= entity2['start'] or entity2['end'] <= entity1['start'])
    
    def get_entity_types(self) -> List[str]:
        """Get list of supported entity types"""
        spacy_labels = []
        if self.nlp:
            spacy_labels = list(self.nlp.get_pipe("ner").labels)
        
        rule_labels = list(self.rule_patterns.keys())
        
        return sorted(list(set(spacy_labels + rule_labels)))

# Global instance
_ner_processor = None

def get_ner_processor() -> NERProcessor:
    """Get global NER processor instance"""
    global _ner_processor
    if _ner_processor is None:
        _ner_processor = NERProcessor()
        _ner_processor.initialize()
    return _ner_processor

def predict_entities(text: str) -> List[Dict[str, Any]]:
    """
    Convenience function to predict entities from text
    """
    processor = get_ner_processor()
    return processor.predict_entities(text)

# Entity type mappings for standardization
ENTITY_TYPE_MAPPINGS = {
    "PERSON": ["PERSON", "PER"],
    "ORGANIZATION": ["ORG", "ORGANIZATION"],
    "LOCATION": ["GPE", "LOC", "LOCATION"],
    "MONEY": ["MONEY", "MONETARY"],
    "DATE": ["DATE", "TIME"],
    "MISC": ["MISC", "MISCELLANEOUS"]
}

def normalize_entity_type(entity_type: str) -> str:
    """Normalize entity type to standard categories"""
    entity_type = entity_type.upper()
    
    for standard_type, variants in ENTITY_TYPE_MAPPINGS.items():
        if entity_type in variants:
            return standard_type
    
    return "MISC"
