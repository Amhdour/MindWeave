"""
Tests for Named Entity Recognition functionality
"""
import pytest
from unittest.mock import Mock, patch, MagicMock

from src.nlp.ner import NERProcessor, predict_entities, normalize_entity_type

class TestNERProcessor:
    """Test suite for NERProcessor"""
    
    def setup_method(self):
        """Setup for each test method"""
        self.processor = NERProcessor()
        
        # Mock spaCy model
        self.mock_nlp = Mock()
        self.processor.nlp = self.mock_nlp
    
    def test_predict_entities_empty_text(self):
        """Test handling of empty or None text"""
        assert self.processor.predict_entities("") == []
        assert self.processor.predict_entities(None) == []
        assert self.processor.predict_entities("   ") == []
    
    def test_predict_entities_spacy_extraction(self):
        """Test entity extraction using spaCy"""
        # Mock spaCy document and entities
        mock_doc = Mock()
        mock_entity = Mock()
        mock_entity.text = "John Doe"
        mock_entity.label_ = "PERSON"
        mock_entity.start_char = 0
        mock_entity.end_char = 8
        
        mock_doc.ents = [mock_entity]
        self.mock_nlp.return_value = mock_doc
        
        # Mock confidence calculation
        with patch.object(self.processor, '_calculate_spacy_confidence', return_value=0.9):
            entities = self.processor.predict_entities("John Doe is a person.")
            
            assert len(entities) == 1
            entity = entities[0]
            assert entity["text"] == "John Doe"
            assert entity["label"] == "PERSON"
            assert entity["start"] == 0
            assert entity["end"] == 8
            assert entity["confidence"] == 0.9
            assert entity["method"] == "spacy"
    
    def test_predict_entities_rule_based_fallback(self):
        """Test rule-based entity extraction"""
        # Disable spaCy
        self.processor.nlp = None
        
        text = "Contact us at john.doe@example.com for more information."
        entities = self.processor.predict_entities(text)
        
        # Should find email entity using rule-based patterns
        email_entities = [e for e in entities if e["label"] == "EMAIL"]
        assert len(email_entities) >= 1
        
        email_entity = email_entities[0]
        assert "john.doe@example.com" in email_entity["text"]
        assert email_entity["method"] == "rule_based"
        assert email_entity["confidence"] == 0.7  # Fixed confidence for rules
    
    def test_rule_based_patterns(self):
        """Test various rule-based patterns"""
        self.processor.nlp = None  # Use only rule-based
        
        test_cases = [
            ("Call us at 123-456-7890", "PHONE"),
            ("Visit https://example.com", "URL"),
            ("Price is $1,234.56", "MONEY"),
            ("Meeting on 2023-12-25", "DATE"),
            ("Apple Inc. is a company", "ORG"),
        ]
        
        for text, expected_label in test_cases:
            entities = self.processor.predict_entities(text)
            found_labels = [e["label"] for e in entities]
            assert expected_label in found_labels, f"Expected {expected_label} in {text}"
    
    def test_entity_confidence_calculation(self):
        """Test spaCy confidence calculation"""
        # Mock entity and doc
        mock_entity = Mock()
        mock_entity.text = "Apple Inc."
        mock_entity.label_ = "ORG"
        mock_entity.start = 0
        mock_entity.end = 2
        
        mock_doc = Mock()
        mock_token = Mock()
        mock_token.text = "Mr"
        mock_doc.__getitem__ = Mock(return_value=mock_token)
        
        confidence = self.processor._calculate_spacy_confidence(mock_entity, mock_doc)
        
        # Should be base confidence + adjustments
        assert 0.5 <= confidence <= 1.0
    
    def test_entity_merging(self):
        """Test merging of spaCy and rule-based entities"""
        # Mock spaCy entity
        spacy_entities = [{
            "text": "John Doe",
            "label": "PERSON",
            "start": 0,
            "end": 8,
            "confidence": 0.9,
            "method": "spacy"
        }]
        
        # Mock rule-based entity (overlapping)
        rule_entities = [{
            "text": "John",
            "label": "PERSON",
            "start": 0,
            "end": 4,
            "confidence": 0.7,
            "method": "rule_based"
        }]
        
        merged = self.processor._merge_entities(spacy_entities, rule_entities)
        
        # Should keep spaCy entity and discard overlapping rule entity
        assert len(merged) == 1
        assert merged[0]["text"] == "John Doe"
        assert merged[0]["method"] == "spacy"
    
    def test_entities_overlap_detection(self):
        """Test entity overlap detection"""
        entity1 = {"start": 0, "end": 8}  # "John Doe"
        entity2 = {"start": 5, "end": 12}  # "Doe Smith"
        entity3 = {"start": 15, "end": 20}  # "Apple"
        
        assert self.processor._entities_overlap(entity1, entity2) == True
        assert self.processor._entities_overlap(entity1, entity3) == False
        assert self.processor._entities_overlap(entity2, entity3) == False
    
    def test_get_entity_types(self):
        """Test getting supported entity types"""
        # Mock spaCy labels
        mock_pipe = Mock()
        mock_pipe.labels = ["PERSON", "ORG", "GPE"]
        self.mock_nlp.get_pipe.return_value = mock_pipe
        
        entity_types = self.processor.get_entity_types()
        
        # Should include both spaCy and rule-based types
        assert "PERSON" in entity_types
        assert "ORG" in entity_types
        assert "EMAIL" in entity_types  # From rule patterns
        assert "PHONE" in entity_types  # From rule patterns

class TestNERUtilityFunctions:
    """Test utility functions for NER"""
    
    def test_normalize_entity_type(self):
        """Test entity type normalization"""
        assert normalize_entity_type("PERSON") == "PERSON"
        assert normalize_entity_type("PER") == "PERSON"
        assert normalize_entity_type("ORG") == "ORGANIZATION"
        assert normalize_entity_type("GPE") == "LOCATION"
        assert normalize_entity_type("LOC") == "LOCATION"
        assert normalize_entity_type("UNKNOWN") == "MISC"
    
    @patch('src.nlp.ner.get_ner_processor')
    def test_predict_entities_convenience_function(self, mock_get_processor):
        """Test the convenience predict_entities function"""
        mock_processor = Mock()
        mock_processor.predict_entities.return_value = [
            {"text": "Test", "label": "PERSON", "confidence": 0.9}
        ]
        mock_get_processor.return_value = mock_processor
        
        result = predict_entities("Test text")
        
        assert len(result) == 1
        assert result[0]["text"] == "Test"
        mock_processor.predict_entities.assert_called_once_with("Test text")

class TestNERPatterns:
    """Test rule-based pattern matching"""
    
    def setup_method(self):
        """Setup for pattern testing"""
        self.processor = NERProcessor()
        self.processor.nlp = None  # Use only rule-based patterns
    
    def test_person_patterns(self):
        """Test person name patterns"""
        test_texts = [
            "John Smith",
            "Dr. Jane Doe",
            "Prof. Alice Johnson",
            "Mr. Bob Wilson"
        ]
        
        for text in test_texts:
            entities = self.processor.predict_entities(text)
            person_entities = [e for e in entities if e["label"] == "PERSON"]
            assert len(person_entities) >= 1, f"No PERSON found in: {text}"
    
    def test_organization_patterns(self):
        """Test organization patterns"""
        test_texts = [
            "Apple Inc.",
            "Microsoft Corp",
            "Stanford University",
            "Google LLC"
        ]
        
        for text in test_texts:
            entities = self.processor.predict_entities(text)
            org_entities = [e for e in entities if e["label"] == "ORG"]
            assert len(org_entities) >= 1, f"No ORG found in: {text}"
    
    def test_money_patterns(self):
        """Test money patterns"""
        test_texts = [
            "$100",
            "$1,234.56",
            "50 dollars",
            "25.99 USD"
        ]
        
        for text in test_texts:
            entities = self.processor.predict_entities(text)
            money_entities = [e for e in entities if e["label"] == "MONEY"]
            assert len(money_entities) >= 1, f"No MONEY found in: {text}"
    
    def test_date_patterns(self):
        """Test date patterns"""
        test_texts = [
            "12/25/2023",
            "January 1, 2024",
            "2023-12-25"
        ]
        
        for text in test_texts:
            entities = self.processor.predict_entities(text)
            date_entities = [e for e in entities if e["label"] == "DATE"]
            assert len(date_entities) >= 1, f"No DATE found in: {text}"
    
    def test_email_patterns(self):
        """Test email patterns"""
        test_texts = [
            "contact@example.com",
            "user.name+tag@domain.co.uk",
            "test123@test-domain.org"
        ]
        
        for text in test_texts:
            entities = self.processor.predict_entities(text)
            email_entities = [e for e in entities if e["label"] == "EMAIL"]
            assert len(email_entities) >= 1, f"No EMAIL found in: {text}"
    
    def test_phone_patterns(self):
        """Test phone number patterns"""
        test_texts = [
            "123-456-7890",
            "(555) 123-4567"
        ]
        
        for text in test_texts:
            entities = self.processor.predict_entities(text)
            phone_entities = [e for e in entities if e["label"] == "PHONE"]
            assert len(phone_entities) >= 1, f"No PHONE found in: {text}"

class TestNERIntegration:
    """Integration tests for NER functionality"""
    
    @patch('src.nlp.ner.spacy.load')
    def test_initialization_with_model(self, mock_spacy_load):
        """Test processor initialization with spaCy model"""
        mock_nlp = Mock()
        mock_spacy_load.return_value = mock_nlp
        
        processor = NERProcessor()
        processor.initialize()
        
        assert processor.nlp == mock_nlp
        mock_spacy_load.assert_called_once_with("en_core_web_sm")
    
    @patch('src.nlp.ner.spacy.load')
    def test_initialization_model_not_found(self, mock_spacy_load):
        """Test processor initialization when model is not found"""
        mock_spacy_load.side_effect = OSError("Model not found")
        
        processor = NERProcessor()
        
        with pytest.raises(OSError):
            processor.initialize()
    
    def test_complex_text_processing(self):
        """Test processing of complex text with multiple entity types"""
        processor = NERProcessor()
        processor.nlp = None  # Use rule-based only for predictable results
        
        text = """
        Contact Dr. John Smith at john.smith@university.edu or call (555) 123-4567.
        The research was funded by $2.5 million from the National Science Foundation.
        Visit our website at https://example.com for more details.
        """
        
        entities = self.processor.predict_entities(text)
        
        # Should find entities of multiple types
        entity_types = {e["label"] for e in entities}
        expected_types = {"PERSON", "EMAIL", "PHONE", "MONEY", "URL"}
        
        # At least some of these should be found
        found_types = entity_types.intersection(expected_types)
        assert len(found_types) >= 3, f"Expected multiple entity types, found: {entity_types}"

if __name__ == "__main__":
    pytest.main([__file__])
