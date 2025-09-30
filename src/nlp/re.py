"""
Relation extraction between entities using rule-based approaches with ML placeholders
"""
from typing import List, Dict, Any, Tuple, Optional
import re
from itertools import combinations

from src.utils.logging import get_logger

logger = get_logger(__name__)

class RelationExtractor:
    """
    Extract relations between entities using rule-based patterns and ML placeholders
    """
    
    def __init__(self):
        self.relation_patterns = self._create_relation_patterns()
        self.max_distance = 50  # Maximum character distance between entities
        self.min_confidence = 0.3
    
    def predict_relations(self, entities: List[Dict[str, Any]], text: str) -> List[Dict[str, Any]]:
        """
        Extract relations between entities in text
        
        Args:
            entities: List of entity dictionaries from NER
            text: Original text
            
        Returns:
            List of relation dictionaries with keys: 
            subject, object, relation, confidence, evidence, start, end
        """
        if len(entities) < 2:
            return []
        
        relations = []
        
        # Generate entity pairs within reasonable distance
        entity_pairs = self._generate_entity_pairs(entities)
        
        for entity1, entity2 in entity_pairs:
            # Extract relations using rule-based patterns
            rule_relations = self._extract_rule_based_relations(entity1, entity2, text)
            relations.extend(rule_relations)
            
            # Placeholder for ML-based relation extraction
            ml_relations = self._extract_ml_relations(entity1, entity2, text)
            relations.extend(ml_relations)
        
        # Deduplicate and sort by confidence
        relations = self._deduplicate_relations(relations)
        relations.sort(key=lambda x: x['confidence'], reverse=True)
        
        logger.debug(f"Extracted {len(relations)} relations from {len(entities)} entities")
        
        return relations
    
    def _generate_entity_pairs(self, entities: List[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
        """Generate pairs of entities within reasonable distance"""
        pairs = []
        
        for entity1, entity2 in combinations(entities, 2):
            # Calculate distance between entities
            distance = abs(entity1['start'] - entity2['start'])
            
            if distance <= self.max_distance:
                # Order entities by position in text
                if entity1['start'] < entity2['start']:
                    pairs.append((entity1, entity2))
                else:
                    pairs.append((entity2, entity1))
        
        return pairs
    
    def _extract_rule_based_relations(self, entity1: Dict[str, Any], 
                                     entity2: Dict[str, Any], text: str) -> List[Dict[str, Any]]:
        """Extract relations using predefined patterns"""
        relations = []
        
        # Get text between entities
        start_pos = min(entity1['end'], entity2['end'])
        end_pos = max(entity1['start'], entity2['start'])
        
        if start_pos < end_pos:
            between_text = text[start_pos:end_pos]
        else:
            # Entities overlap or are adjacent
            between_text = ""
        
        # Get surrounding context
        context_start = max(0, min(entity1['start'], entity2['start']) - 20)
        context_end = min(len(text), max(entity1['end'], entity2['end']) + 20)
        context = text[context_start:context_end]
        
        # Apply relation patterns
        for relation_type, patterns in self.relation_patterns.items():
            for pattern_info in patterns:
                if self._match_relation_pattern(entity1, entity2, between_text, context, pattern_info):
                    confidence = pattern_info.get('confidence', 0.7)
                    
                    if confidence >= self.min_confidence:
                        relations.append({
                            'subject': entity1,
                            'object': entity2,
                            'relation': relation_type,
                            'confidence': confidence,
                            'evidence': between_text.strip() or context.strip(),
                            'start': min(entity1['start'], entity2['start']),
                            'end': max(entity1['end'], entity2['end']),
                            'method': 'rule_based'
                        })
        
        return relations
    
    def _match_relation_pattern(self, entity1: Dict[str, Any], entity2: Dict[str, Any],
                               between_text: str, context: str, pattern_info: Dict[str, Any]) -> bool:
        """Check if entities match a relation pattern"""
        
        # Check entity type constraints
        if 'subject_types' in pattern_info:
            if entity1['label'] not in pattern_info['subject_types']:
                return False
        
        if 'object_types' in pattern_info:
            if entity2['label'] not in pattern_info['object_types']:
                return False
        
        # Check pattern matches
        if 'between_patterns' in pattern_info:
            for pattern in pattern_info['between_patterns']:
                if re.search(pattern, between_text, re.IGNORECASE):
                    return True
        
        if 'context_patterns' in pattern_info:
            for pattern in pattern_info['context_patterns']:
                if re.search(pattern, context, re.IGNORECASE):
                    return True
        
        return False
    
    def _create_relation_patterns(self) -> Dict[str, List[Dict[str, Any]]]:
        """Create rule-based patterns for relation extraction"""
        patterns = {
            "WORKS_FOR": [
                {
                    'subject_types': ['PERSON'],
                    'object_types': ['ORG'],
                    'between_patterns': [
                        r'\b(?:works?\s+(?:for|at)|employed\s+(?:by|at)|job\s+at)\b',
                        r'\b(?:CEO|CTO|manager|director|employee)\s+(?:of|at)\b'
                    ],
                    'confidence': 0.8
                }
            ],
            
            "FOUNDED": [
                {
                    'subject_types': ['PERSON'],
                    'object_types': ['ORG'],
                    'between_patterns': [
                        r'\b(?:founded|established|created|started)\b',
                        r'\bfounder\s+of\b'
                    ],
                    'confidence': 0.9
                }
            ],
            
            "LOCATED_IN": [
                {
                    'subject_types': ['PERSON', 'ORG'],
                    'object_types': ['GPE', 'LOC'],
                    'between_patterns': [
                        r'\b(?:in|at|located\s+in|based\s+in|from)\b',
                        r'\b(?:lives?\s+in|resides?\s+in)\b'
                    ],
                    'confidence': 0.7
                }
            ],
            
            "BORN_IN": [
                {
                    'subject_types': ['PERSON'],
                    'object_types': ['GPE', 'LOC', 'DATE'],
                    'between_patterns': [
                        r'\b(?:born\s+in|birth\s+(?:place|date))\b',
                        r'\bnative\s+of\b'
                    ],
                    'confidence': 0.8
                }
            ],
            
            "EDUCATED_AT": [
                {
                    'subject_types': ['PERSON'],
                    'object_types': ['ORG'],
                    'between_patterns': [
                        r'\b(?:graduated\s+from|studied\s+at|attended|degree\s+from)\b',
                        r'\b(?:student\s+at|alumni?\s+of)\b'
                    ],
                    'context_patterns': [
                        r'\b(?:university|college|school|institute)\b'
                    ],
                    'confidence': 0.8
                }
            ],
            
            "MARRIED_TO": [
                {
                    'subject_types': ['PERSON'],
                    'object_types': ['PERSON'],
                    'between_patterns': [
                        r'\b(?:married\s+to|spouse|husband|wife)\b',
                        r'\b(?:partner|wedding)\b'
                    ],
                    'confidence': 0.9
                }
            ],
            
            "ACQUIRED": [
                {
                    'subject_types': ['ORG'],
                    'object_types': ['ORG'],
                    'between_patterns': [
                        r'\b(?:acquired|bought|purchased|merged\s+with)\b',
                        r'\bacquisition\s+of\b'
                    ],
                    'confidence': 0.8
                }
            ],
            
            "INVESTED_IN": [
                {
                    'subject_types': ['PERSON', 'ORG'],
                    'object_types': ['ORG', 'MONEY'],
                    'between_patterns': [
                        r'\b(?:invested\s+in|funding|investment)\b',
                        r'\b(?:investor\s+in|backed)\b'
                    ],
                    'confidence': 0.7
                }
            ],
            
            "PARENT_OF": [
                {
                    'subject_types': ['PERSON'],
                    'object_types': ['PERSON'],
                    'between_patterns': [
                        r'\b(?:father|mother|parent)\s+of\b',
                        r'\b(?:son|daughter|child)\s+of\b'
                    ],
                    'confidence': 0.9
                }
            ],
            
            "COMPETITOR_OF": [
                {
                    'subject_types': ['ORG'],
                    'object_types': ['ORG'],
                    'between_patterns': [
                        r'\b(?:competes?\s+with|rival|competitor)\b',
                        r'\b(?:vs\.?|versus|against)\b'
                    ],
                    'confidence': 0.6
                }
            ]
        }
        
        return patterns
    
    def _extract_ml_relations(self, entity1: Dict[str, Any], 
                             entity2: Dict[str, Any], text: str) -> List[Dict[str, Any]]:
        """
        Placeholder for ML-based relation extraction
        
        In a full implementation, this would use:
        - Trained relation extraction models
        - Transformer-based approaches (BERT, RoBERTa)
        - Graph neural networks
        - Knowledge base alignment
        """
        # TODO: Implement ML-based relation extraction
        # For now, return empty list as this is a placeholder
        
        # Potential implementations:
        # 1. Use pre-trained relation extraction models from Hugging Face
        # 2. Fine-tune BERT for relation classification
        # 3. Use OpenNRE framework
        # 4. Implement neural relation extraction with attention mechanisms
        
        return []
    
    def _deduplicate_relations(self, relations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Remove duplicate relations"""
        seen = set()
        unique_relations = []
        
        for relation in relations:
            # Create a key for deduplication
            key = (
                relation['subject']['text'].lower(),
                relation['object']['text'].lower(),
                relation['relation']
            )
            
            if key not in seen:
                seen.add(key)
                unique_relations.append(relation)
            else:
                # If duplicate, keep the one with higher confidence
                for i, existing in enumerate(unique_relations):
                    existing_key = (
                        existing['subject']['text'].lower(),
                        existing['object']['text'].lower(),
                        existing['relation']
                    )
                    
                    if existing_key == key and relation['confidence'] > existing['confidence']:
                        unique_relations[i] = relation
                        break
        
        return unique_relations

# Global instance
_relation_extractor = None

def get_relation_extractor() -> RelationExtractor:
    """Get global relation extractor instance"""
    global _relation_extractor
    if _relation_extractor is None:
        _relation_extractor = RelationExtractor()
    return _relation_extractor

def predict_relations(entities: List[Dict[str, Any]], text: str) -> List[Dict[str, Any]]:
    """
    Convenience function to predict relations between entities
    """
    extractor = get_relation_extractor()
    return extractor.predict_relations(entities, text)

# Supported relation types
SUPPORTED_RELATIONS = [
    "WORKS_FOR", "FOUNDED", "LOCATED_IN", "BORN_IN", "EDUCATED_AT",
    "MARRIED_TO", "ACQUIRED", "INVESTED_IN", "PARENT_OF", "COMPETITOR_OF"
]

def get_supported_relations() -> List[str]:
    """Get list of supported relation types"""
    return SUPPORTED_RELATIONS.copy()
