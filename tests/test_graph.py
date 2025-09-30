"""
Tests for graph database operations
"""
import pytest
import asyncio
import os
import tempfile
import json
from datetime import datetime

from src.graph.upsert import GraphDB

class TestGraphDB:
    """Test suite for GraphDB"""
    
    @pytest.fixture
    async def graph_db(self):
        """Create a temporary graph database for testing"""
        # Use temporary database file
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as tmp_file:
            db_path = tmp_file.name
        
        db = GraphDB(db_path)
        await db.initialize()
        
        yield db
        
        # Cleanup
        try:
            os.unlink(db_path)
        except:
            pass
    
    @pytest.mark.asyncio
    async def test_database_initialization(self, graph_db):
        """Test database schema creation"""
        # Test that tables were created
        query = "SELECT name FROM sqlite_master WHERE type='table'"
        tables = await graph_db.execute_query(query)
        table_names = [table[0] for table in tables]
        
        assert 'nodes' in table_names
        assert 'edges' in table_names
        assert 'documents' in table_names
    
    @pytest.mark.asyncio
    async def test_upsert_node_new(self, graph_db):
        """Test inserting a new node"""
        node_data = {
            "text": "John Doe",
            "type": "PERSON",
            "confidence": 0.95,
            "properties": {"role": "researcher"},
            "source_document": "doc1",
            "provenance": {"method": "spacy"}
        }
        
        entity_id = await graph_db.upsert_node(node_data)
        
        assert entity_id is not None
        
        # Verify node was stored
        retrieved_node = await graph_db.get_entity(entity_id)
        assert retrieved_node["text"] == "John Doe"
        assert retrieved_node["type"] == "PERSON"
        assert retrieved_node["confidence"] == 0.95
        assert retrieved_node["properties"]["role"] == "researcher"
    
    @pytest.mark.asyncio
    async def test_upsert_node_update(self, graph_db):
        """Test updating an existing node"""
        # First insert
        node_data = {
            "entity_id": "test_entity_123",
            "text": "Jane Smith",
            "type": "PERSON",
            "confidence": 0.8
        }
        
        entity_id = await graph_db.upsert_node(node_data)
        assert entity_id == "test_entity_123"
        
        # Update with higher confidence
        updated_data = {
            "entity_id": "test_entity_123",
            "text": "Jane Smith",
            "type": "PERSON",
            "confidence": 0.95,
            "properties": {"title": "Dr."}
        }
        
        entity_id = await graph_db.upsert_node(updated_data)
        assert entity_id == "test_entity_123"
        
        # Verify update
        retrieved_node = await graph_db.get_entity(entity_id)
        assert retrieved_node["confidence"] == 0.95
        assert retrieved_node["properties"]["title"] == "Dr."
    
    @pytest.mark.asyncio
    async def test_upsert_node_validation(self, graph_db):
        """Test node validation"""
        # Test empty text
        with pytest.raises(ValueError, match="Node text cannot be empty"):
            await graph_db.upsert_node({"text": "", "type": "PERSON"})
        
        # Test missing text
        with pytest.raises(ValueError, match="Node text cannot be empty"):
            await graph_db.upsert_node({"type": "PERSON"})
    
    @pytest.mark.asyncio
    async def test_upsert_edge_new(self, graph_db):
        """Test inserting a new edge"""
        # Create two nodes first
        node1_id = await graph_db.upsert_node({
            "text": "Alice",
            "type": "PERSON"
        })
        
        node2_id = await graph_db.upsert_node({
            "text": "University",
            "type": "ORG"
        })
        
        # Create edge
        edge_data = {
            "subject_id": node1_id,
            "object_id": node2_id,
            "relation": "WORKS_FOR",
            "confidence": 0.9,
            "evidence": "Alice works for University"
        }
        
        edge_id = await graph_db.upsert_edge(edge_data)
        assert edge_id is not None
        
        # Verify edge was stored
        edges = await graph_db.get_edges(limit=10)
        assert len(edges) == 1
        assert edges[0]["relation"] == "WORKS_FOR"
        assert edges[0]["subject_text"] == "Alice"
        assert edges[0]["object_text"] == "University"
    
    @pytest.mark.asyncio
    async def test_upsert_edge_update(self, graph_db):
        """Test updating an existing edge"""
        # Create nodes
        node1_id = await graph_db.upsert_node({"text": "Bob", "type": "PERSON"})
        node2_id = await graph_db.upsert_node({"text": "Company", "type": "ORG"})
        
        # Create edge
        edge_data = {
            "subject_id": node1_id,
            "object_id": node2_id,
            "relation": "WORKS_FOR",
            "confidence": 0.7
        }
        
        edge_id = await graph_db.upsert_edge(edge_data)
        
        # Update same edge (same subject, object, relation)
        updated_edge_data = {
            "subject_id": node1_id,
            "object_id": node2_id,
            "relation": "WORKS_FOR",
            "confidence": 0.95,
            "evidence": "Updated evidence"
        }
        
        updated_edge_id = await graph_db.upsert_edge(updated_edge_data)
        assert updated_edge_id == edge_id  # Should be same edge
        
        # Verify update
        edges = await graph_db.get_edges(limit=10)
        assert len(edges) == 1
        assert edges[0]["confidence"] == 0.95
    
    @pytest.mark.asyncio
    async def test_upsert_edge_validation(self, graph_db):
        """Test edge validation"""
        # Test missing required fields
        with pytest.raises(ValueError, match="Edge must have subject_id, object_id, and relation"):
            await graph_db.upsert_edge({"subject_id": "id1", "object_id": "id2"})
        
        with pytest.raises(ValueError, match="Edge must have subject_id, object_id, and relation"):
            await graph_db.upsert_edge({"subject_id": "id1", "relation": "TEST"})
    
    @pytest.mark.asyncio
    async def test_get_entity_not_found(self, graph_db):
        """Test getting non-existent entity"""
        result = await graph_db.get_entity("nonexistent_id")
        assert result is None
    
    @pytest.mark.asyncio
    async def test_get_entity_relations(self, graph_db):
        """Test getting entity relations"""
        # Create entities
        person_id = await graph_db.upsert_node({"text": "Alice", "type": "PERSON"})
        org_id = await graph_db.upsert_node({"text": "TechCorp", "type": "ORG"})
        city_id = await graph_db.upsert_node({"text": "New York", "type": "GPE"})
        
        # Create relations
        await graph_db.upsert_edge({
            "subject_id": person_id,
            "object_id": org_id,
            "relation": "WORKS_FOR"
        })
        
        await graph_db.upsert_edge({
            "subject_id": person_id,
            "object_id": city_id,
            "relation": "LIVES_IN"
        })
        
        await graph_db.upsert_edge({
            "subject_id": org_id,
            "object_id": person_id,
            "relation": "EMPLOYS"
        })
        
        # Get relations for person
        relations = await graph_db.get_entity_relations(person_id)
        
        # Should have 3 relations (2 outgoing, 1 incoming)
        assert len(relations) == 3
        
        outgoing = [r for r in relations if r["direction"] == "outgoing"]
        incoming = [r for r in relations if r["direction"] == "incoming"]
        
        assert len(outgoing) == 2
        assert len(incoming) == 1
        
        # Check relation types
        relation_types = {r["relation"] for r in relations}
        assert "WORKS_FOR" in relation_types
        assert "LIVES_IN" in relation_types
        assert "EMPLOYS" in relation_types
    
    @pytest.mark.asyncio
    async def test_get_entity_evidence(self, graph_db):
        """Test getting entity evidence"""
        # Create entity with provenance
        entity_id = await graph_db.upsert_node({
            "text": "Test Entity",
            "type": "PERSON",
            "source_document": "doc123",
            "provenance": {"extraction_method": "spacy"}
        })
        
        evidence = await graph_db.get_entity_evidence(entity_id)
        
        assert len(evidence) >= 1
        creation_evidence = evidence[0]
        assert creation_evidence["type"] == "entity_creation"
        assert creation_evidence["source_document"] == "doc123"
    
    @pytest.mark.asyncio
    async def test_hybrid_search(self, graph_db):
        """Test hybrid search functionality"""
        # Create test entities
        entities = [
            {"text": "machine learning researcher", "type": "PERSON"},
            {"text": "artificial intelligence", "type": "CONCEPT"},
            {"text": "Stanford University", "type": "ORG"},
            {"text": "computer science", "type": "FIELD"}
        ]
        
        for entity_data in entities:
            await graph_db.upsert_node(entity_data)
        
        # Test exact match
        results = await graph_db.hybrid_search("Stanford University", limit=5)
        assert len(results) >= 1
        assert any(r["text"] == "Stanford University" for r in results)
        
        # Test partial match
        results = await graph_db.hybrid_search("machine learning", limit=5)
        assert len(results) >= 1
        assert any("machine learning" in r["text"] for r in results)
        
        # Test no results
        results = await graph_db.hybrid_search("nonexistent query", limit=5)
        # Might be empty or have low relevance results
    
    @pytest.mark.asyncio
    async def test_graph_statistics(self, graph_db):
        """Test getting graph statistics"""
        # Create test data
        person_id = await graph_db.upsert_node({"text": "John", "type": "PERSON"})
        org_id = await graph_db.upsert_node({"text": "Company", "type": "ORG"})
        
        await graph_db.upsert_edge({
            "subject_id": person_id,
            "object_id": org_id,
            "relation": "WORKS_FOR"
        })
        
        stats = await graph_db.get_stats()
        
        assert stats["node_count"] >= 2
        assert stats["edge_count"] >= 1
        assert "PERSON" in stats["entity_types"]
        assert "ORG" in stats["entity_types"]
        assert "WORKS_FOR" in stats["relation_types"]
    
    @pytest.mark.asyncio
    async def test_pagination(self, graph_db):
        """Test node and edge pagination"""
        # Create multiple entities
        for i in range(15):
            await graph_db.upsert_node({
                "text": f"Entity {i}",
                "type": "TEST"
            })
        
        # Test pagination
        page1 = await graph_db.get_nodes(limit=10, offset=0)
        page2 = await graph_db.get_nodes(limit=10, offset=10)
        
        assert len(page1) == 10
        assert len(page2) >= 5  # At least 5 remaining entities
        
        # No overlap between pages
        page1_ids = {node["entity_id"] for node in page1}
        page2_ids = {node["entity_id"] for node in page2}
        assert len(page1_ids.intersection(page2_ids)) == 0
    
    @pytest.mark.asyncio
    async def test_document_metadata_storage(self, graph_db):
        """Test storing document metadata"""
        metadata = {
            "url": "http://example.com",
            "title": "Test Document",
            "content_hash": "abc123",
            "processed_at": datetime.now().isoformat()
        }
        
        await graph_db.store_document_metadata("doc123", metadata)
        
        # Verify storage (would need a get_document_metadata method in production)
        # For now, just ensure no errors were raised
    
    @pytest.mark.asyncio
    async def test_execute_custom_query(self, graph_db):
        """Test executing custom SQL queries"""
        # Create test data
        await graph_db.upsert_node({"text": "Test", "type": "PERSON"})
        
        # Execute custom query
        results = await graph_db.execute_query(
            "SELECT COUNT(*) FROM nodes WHERE type = ?",
            ["PERSON"]
        )
        
        assert len(results) == 1
        assert results[0][0] >= 1  # At least one PERSON entity

class TestGraphDBIntegration:
    """Integration tests for GraphDB with real scenarios"""
    
    @pytest.fixture
    async def populated_graph_db(self):
        """Create a graph database with sample data"""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as tmp_file:
            db_path = tmp_file.name
        
        db = GraphDB(db_path)
        await db.initialize()
        
        # Add sample data
        alice_id = await db.upsert_node({
            "text": "Alice Johnson",
            "type": "PERSON",
            "confidence": 0.95
        })
        
        stanford_id = await db.upsert_node({
            "text": "Stanford University",
            "type": "ORG",
            "confidence": 0.9
        })
        
        ai_id = await db.upsert_node({
            "text": "Artificial Intelligence",
            "type": "FIELD",
            "confidence": 0.85
        })
        
        # Add relations
        await db.upsert_edge({
            "subject_id": alice_id,
            "object_id": stanford_id,
            "relation": "WORKS_FOR",
            "confidence": 0.9
        })
        
        await db.upsert_edge({
            "subject_id": alice_id,
            "object_id": ai_id,
            "relation": "RESEARCHES",
            "confidence": 0.85
        })
        
        yield db
        
        # Cleanup
        try:
            os.unlink(db_path)
        except:
            pass
    
    @pytest.mark.asyncio
    async def test_knowledge_graph_traversal(self, populated_graph_db):
        """Test traversing the knowledge graph"""
        # Find Alice
        nodes = await populated_graph_db.get_nodes(limit=50)
        alice_node = next((n for n in nodes if "Alice" in n["text"]), None)
        assert alice_node is not None
        
        # Get Alice's relations
        relations = await populated_graph_db.get_entity_relations(alice_node["entity_id"])
        
        # Should have relations to Stanford and AI
        assert len(relations) >= 2
        relation_types = {r["relation"] for r in relations}
        assert "WORKS_FOR" in relation_types
        assert "RESEARCHES" in relation_types
    
    @pytest.mark.asyncio
    async def test_entity_linking_scenario(self, populated_graph_db):
        """Test entity linking by searching for similar entities"""
        # Search for entities similar to "Stanford"
        results = await populated_graph_db.hybrid_search("Stanford", limit=5)
        
        stanford_results = [r for r in results if "Stanford" in r["text"]]
        assert len(stanford_results) >= 1
        
        # Should have high relevance score
        best_result = stanford_results[0]
        assert best_result["relevance_score"] >= 0.8

if __name__ == "__main__":
    pytest.main([__file__])
