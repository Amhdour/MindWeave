"""
Graph database operations using SQLite with nodes and edges schema
"""
import sqlite3
import aiosqlite
import json
import asyncio
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime
import uuid

from src.utils.logging import get_logger

logger = get_logger(__name__)

class GraphDB:
    """
    SQLite-based graph database for storing entities and relations
    """
    
    def __init__(self, db_path: str = "knowledge_graph.db"):
        self.db_path = db_path
        self.connection = None
        self._initialized = False
    
    async def initialize(self):
        """Initialize the database schema"""
        if self._initialized:
            return
        
        try:
            # Create database and tables
            async with aiosqlite.connect(self.db_path) as db:
                await self._create_schema(db)
                await db.commit()
            
            self._initialized = True
            logger.info(f"Initialized graph database at {self.db_path}")
            
        except Exception as e:
            logger.error(f"Failed to initialize database: {str(e)}")
            raise
    
    async def _create_schema(self, db: aiosqlite.Connection):
        """Create database schema for nodes and edges"""
        
        # Nodes table for entities
        await db.execute("""
            CREATE TABLE IF NOT EXISTS nodes (
                entity_id TEXT PRIMARY KEY,
                text TEXT NOT NULL,
                type TEXT NOT NULL,
                properties TEXT,  -- JSON string
                confidence REAL DEFAULT 1.0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                source_document TEXT,
                provenance TEXT  -- JSON string
            )
        """)
        
        # Edges table for relations
        await db.execute("""
            CREATE TABLE IF NOT EXISTS edges (
                edge_id TEXT PRIMARY KEY,
                subject_id TEXT NOT NULL,
                object_id TEXT NOT NULL,
                relation TEXT NOT NULL,
                confidence REAL DEFAULT 1.0,
                properties TEXT,  -- JSON string
                evidence TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                source_document TEXT,
                provenance TEXT,  -- JSON string
                FOREIGN KEY (subject_id) REFERENCES nodes (entity_id),
                FOREIGN KEY (object_id) REFERENCES nodes (entity_id)
            )
        """)
        
        # Document metadata table
        await db.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                document_id TEXT PRIMARY KEY,
                url TEXT,
                title TEXT,
                content_hash TEXT,
                processed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                metadata TEXT,  -- JSON string
                status TEXT DEFAULT 'processed'
            )
        """)
        
        # Create indexes for better query performance
        await db.execute("CREATE INDEX IF NOT EXISTS idx_nodes_type ON nodes (type)")
        await db.execute("CREATE INDEX IF NOT EXISTS idx_nodes_text ON nodes (text)")
        await db.execute("CREATE INDEX IF NOT EXISTS idx_edges_subject ON edges (subject_id)")
        await db.execute("CREATE INDEX IF NOT EXISTS idx_edges_object ON edges (object_id)")
        await db.execute("CREATE INDEX IF NOT EXISTS idx_edges_relation ON edges (relation)")
    
    async def upsert_node(self, node_dict: Dict[str, Any]) -> str:
        """
        Insert or update a node in the graph
        
        Args:
            node_dict: Dictionary with keys: text, type, properties, confidence, 
                      source_document, provenance
                      
        Returns:
            entity_id of the upserted node
        """
        if not self._initialized:
            await self.initialize()
        
        # Generate entity_id if not provided
        entity_id = node_dict.get('entity_id', str(uuid.uuid4()))
        
        # Prepare data
        text = node_dict.get('text', '').strip()
        entity_type = node_dict.get('type', 'UNKNOWN')
        properties = json.dumps(node_dict.get('properties', {}))
        confidence = float(node_dict.get('confidence', 1.0))
        source_document = node_dict.get('source_document', '')
        provenance = json.dumps(node_dict.get('provenance', {}))
        
        if not text:
            raise ValueError("Node text cannot be empty")
        
        try:
            async with aiosqlite.connect(self.db_path) as db:
                # Check if node exists
                cursor = await db.execute(
                    "SELECT entity_id, confidence FROM nodes WHERE entity_id = ?",
                    (entity_id,)
                )
                existing_node = await cursor.fetchone()
                
                if existing_node:
                    # Update existing node
                    await db.execute("""
                        UPDATE nodes 
                        SET text = ?, type = ?, properties = ?, confidence = ?, 
                            updated_at = CURRENT_TIMESTAMP, source_document = ?, provenance = ?
                        WHERE entity_id = ?
                    """, (text, entity_type, properties, confidence, source_document, provenance, entity_id))
                    
                    logger.debug(f"Updated node: {entity_id}")
                else:
                    # Insert new node
                    await db.execute("""
                        INSERT INTO nodes 
                        (entity_id, text, type, properties, confidence, source_document, provenance)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                    """, (entity_id, text, entity_type, properties, confidence, source_document, provenance))
                    
                    logger.debug(f"Inserted new node: {entity_id}")
                
                await db.commit()
                return entity_id
                
        except Exception as e:
            logger.error(f"Error upserting node: {str(e)}")
            raise
    
    async def upsert_edge(self, edge_dict: Dict[str, Any]) -> str:
        """
        Insert or update an edge in the graph
        
        Args:
            edge_dict: Dictionary with keys: subject_id, object_id, relation, 
                      properties, confidence, evidence, source_document, provenance
                      
        Returns:
            edge_id of the upserted edge
        """
        if not self._initialized:
            await self.initialize()
        
        # Generate edge_id if not provided
        edge_id = edge_dict.get('edge_id', str(uuid.uuid4()))
        
        # Prepare data
        subject_id = edge_dict.get('subject_id')
        object_id = edge_dict.get('object_id')
        relation = edge_dict.get('relation', '').strip()
        properties = json.dumps(edge_dict.get('properties', {}))
        confidence = float(edge_dict.get('confidence', 1.0))
        evidence = edge_dict.get('evidence', '')
        source_document = edge_dict.get('source_document', '')
        provenance = json.dumps(edge_dict.get('provenance', {}))
        
        if not all([subject_id, object_id, relation]):
            raise ValueError("Edge must have subject_id, object_id, and relation")
        
        try:
            async with aiosqlite.connect(self.db_path) as db:
                # Check if edge exists (same subject, object, relation)
                cursor = await db.execute("""
                    SELECT edge_id FROM edges 
                    WHERE subject_id = ? AND object_id = ? AND relation = ?
                """, (subject_id, object_id, relation))
                existing_edge = await cursor.fetchone()
                
                if existing_edge:
                    existing_edge_id = existing_edge[0]
                    # Update existing edge
                    await db.execute("""
                        UPDATE edges 
                        SET properties = ?, confidence = ?, evidence = ?, 
                            updated_at = CURRENT_TIMESTAMP, source_document = ?, provenance = ?
                        WHERE edge_id = ?
                    """, (properties, confidence, evidence, source_document, provenance, existing_edge_id))
                    
                    logger.debug(f"Updated edge: {existing_edge_id}")
                    return existing_edge_id
                else:
                    # Insert new edge
                    await db.execute("""
                        INSERT INTO edges 
                        (edge_id, subject_id, object_id, relation, properties, confidence, 
                         evidence, source_document, provenance)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (edge_id, subject_id, object_id, relation, properties, confidence, 
                          evidence, source_document, provenance))
                    
                    logger.debug(f"Inserted new edge: {edge_id}")
                    await db.commit()
                    return edge_id
                
        except Exception as e:
            logger.error(f"Error upserting edge: {str(e)}")
            raise
    
    async def get_entity(self, entity_id: str) -> Optional[Dict[str, Any]]:
        """Get entity by ID"""
        if not self._initialized:
            await self.initialize()
        
        try:
            async with aiosqlite.connect(self.db_path) as db:
                cursor = await db.execute("""
                    SELECT entity_id, text, type, properties, confidence, 
                           created_at, updated_at, source_document, provenance
                    FROM nodes WHERE entity_id = ?
                """, (entity_id,))
                
                row = await cursor.fetchone()
                if row:
                    return {
                        'entity_id': row[0],
                        'text': row[1],
                        'type': row[2],
                        'properties': json.loads(row[3] or '{}'),
                        'confidence': row[4],
                        'created_at': row[5],
                        'updated_at': row[6],
                        'source_document': row[7],
                        'provenance': json.loads(row[8] or '{}')
                    }
                return None
                
        except Exception as e:
            logger.error(f"Error getting entity {entity_id}: {str(e)}")
            return None
    
    async def get_entity_relations(self, entity_id: str) -> List[Dict[str, Any]]:
        """Get all relations for an entity"""
        if not self._initialized:
            await self.initialize()
        
        try:
            async with aiosqlite.connect(self.db_path) as db:
                # Get relations where entity is subject
                cursor = await db.execute("""
                    SELECT e.edge_id, e.subject_id, e.object_id, e.relation, e.confidence,
                           e.evidence, n.text as object_text, n.type as object_type
                    FROM edges e
                    JOIN nodes n ON e.object_id = n.entity_id
                    WHERE e.subject_id = ?
                """, (entity_id,))
                
                outgoing = await cursor.fetchall()
                
                # Get relations where entity is object
                cursor = await db.execute("""
                    SELECT e.edge_id, e.subject_id, e.object_id, e.relation, e.confidence,
                           e.evidence, n.text as subject_text, n.type as subject_type
                    FROM edges e
                    JOIN nodes n ON e.subject_id = n.entity_id
                    WHERE e.object_id = ?
                """, (entity_id,))
                
                incoming = await cursor.fetchall()
                
                relations = []
                
                # Process outgoing relations
                for row in outgoing:
                    relations.append({
                        'edge_id': row[0],
                        'direction': 'outgoing',
                        'relation': row[3],
                        'related_entity_id': row[2],
                        'related_entity_text': row[6],
                        'related_entity_type': row[7],
                        'confidence': row[4],
                        'evidence': row[5]
                    })
                
                # Process incoming relations
                for row in incoming:
                    relations.append({
                        'edge_id': row[0],
                        'direction': 'incoming',
                        'relation': row[3],
                        'related_entity_id': row[1],
                        'related_entity_text': row[6],
                        'related_entity_type': row[7],
                        'confidence': row[4],
                        'evidence': row[5]
                    })
                
                return relations
                
        except Exception as e:
            logger.error(f"Error getting relations for entity {entity_id}: {str(e)}")
            return []
    
    async def get_entity_evidence(self, entity_id: str) -> List[Dict[str, Any]]:
        """Get evidence/provenance for an entity"""
        if not self._initialized:
            await self.initialize()
        
        try:
            evidence = []
            
            # Get entity creation evidence
            entity = await self.get_entity(entity_id)
            if entity:
                evidence.append({
                    'type': 'entity_creation',
                    'source_document': entity.get('source_document'),
                    'provenance': entity.get('provenance', {}),
                    'confidence': entity.get('confidence'),
                    'created_at': entity.get('created_at')
                })
            
            # Get relation evidence
            async with aiosqlite.connect(self.db_path) as db:
                cursor = await db.execute("""
                    SELECT relation, evidence, source_document, provenance, confidence, created_at
                    FROM edges 
                    WHERE subject_id = ? OR object_id = ?
                """, (entity_id, entity_id))
                
                rows = await cursor.fetchall()
                for row in rows:
                    evidence.append({
                        'type': 'relation_evidence',
                        'relation': row[0],
                        'evidence': row[1],
                        'source_document': row[2],
                        'provenance': json.loads(row[3] or '{}'),
                        'confidence': row[4],
                        'created_at': row[5]
                    })
            
            return evidence
            
        except Exception as e:
            logger.error(f"Error getting evidence for entity {entity_id}: {str(e)}")
            return []
    
    async def hybrid_search(self, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Hybrid search combining lexical and vector similarity
        """
        if not self._initialized:
            await self.initialize()
        
        results = []
        
        try:
            # Lexical search (SQL LIKE)
            async with aiosqlite.connect(self.db_path) as db:
                cursor = await db.execute("""
                    SELECT entity_id, text, type, confidence, 
                           (CASE 
                            WHEN LOWER(text) = LOWER(?) THEN 1.0
                            WHEN LOWER(text) LIKE LOWER(?) THEN 0.8
                            ELSE 0.6
                           END) as relevance_score
                    FROM nodes 
                    WHERE LOWER(text) LIKE LOWER(?)
                    ORDER BY relevance_score DESC, confidence DESC
                    LIMIT ?
                """, (query, f"{query}%", f"%{query}%", limit))
                
                rows = await cursor.fetchall()
                
                for row in rows:
                    results.append({
                        'entity_id': row[0],
                        'text': row[1],
                        'type': row[2],
                        'confidence': row[3],
                        'relevance_score': row[4],
                        'search_type': 'lexical'
                    })
            
            # TODO: Add vector similarity search here when vector store is available
            # This would involve:
            # 1. Get query embedding
            # 2. Search vector store for similar entities
            # 3. Merge with lexical results
            # 4. Re-rank combined results
            
        except Exception as e:
            logger.error(f"Error in hybrid search: {str(e)}")
        
        return results[:limit]
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get graph statistics"""
        if not self._initialized:
            await self.initialize()
        
        try:
            async with aiosqlite.connect(self.db_path) as db:
                # Count nodes
                cursor = await db.execute("SELECT COUNT(*) FROM nodes")
                node_count = (await cursor.fetchone())[0]
                
                # Count edges
                cursor = await db.execute("SELECT COUNT(*) FROM edges")
                edge_count = (await cursor.fetchone())[0]
                
                # Count by entity type
                cursor = await db.execute("""
                    SELECT type, COUNT(*) FROM nodes GROUP BY type ORDER BY COUNT(*) DESC
                """)
                entity_types = dict(await cursor.fetchall())
                
                # Count by relation type
                cursor = await db.execute("""
                    SELECT relation, COUNT(*) FROM edges GROUP BY relation ORDER BY COUNT(*) DESC
                """)
                relation_types = dict(await cursor.fetchall())
                
                return {
                    'node_count': node_count,
                    'edge_count': edge_count,
                    'entity_types': entity_types,
                    'relation_types': relation_types
                }
                
        except Exception as e:
            logger.error(f"Error getting graph stats: {str(e)}")
            return {}
    
    async def get_nodes(self, limit: int = 50, offset: int = 0) -> List[Dict[str, Any]]:
        """Get paginated list of nodes"""
        if not self._initialized:
            await self.initialize()
        
        try:
            async with aiosqlite.connect(self.db_path) as db:
                cursor = await db.execute("""
                    SELECT entity_id, text, type, confidence, created_at
                    FROM nodes
                    ORDER BY created_at DESC
                    LIMIT ? OFFSET ?
                """, (limit, offset))
                
                rows = await cursor.fetchall()
                
                return [
                    {
                        'entity_id': row[0],
                        'text': row[1],
                        'type': row[2],
                        'confidence': row[3],
                        'created_at': row[4]
                    }
                    for row in rows
                ]
                
        except Exception as e:
            logger.error(f"Error getting nodes: {str(e)}")
            return []
    
    async def get_edges(self, limit: int = 50, offset: int = 0) -> List[Dict[str, Any]]:
        """Get paginated list of edges"""
        if not self._initialized:
            await self.initialize()
        
        try:
            async with aiosqlite.connect(self.db_path) as db:
                cursor = await db.execute("""
                    SELECT e.edge_id, e.subject_id, e.object_id, e.relation, 
                           e.confidence, e.created_at,
                           s.text as subject_text, o.text as object_text
                    FROM edges e
                    JOIN nodes s ON e.subject_id = s.entity_id
                    JOIN nodes o ON e.object_id = o.entity_id
                    ORDER BY e.created_at DESC
                    LIMIT ? OFFSET ?
                """, (limit, offset))
                
                rows = await cursor.fetchall()
                
                return [
                    {
                        'edge_id': row[0],
                        'subject_id': row[1],
                        'object_id': row[2],
                        'relation': row[3],
                        'confidence': row[4],
                        'created_at': row[5],
                        'subject_text': row[6],
                        'object_text': row[7]
                    }
                    for row in rows
                ]
                
        except Exception as e:
            logger.error(f"Error getting edges: {str(e)}")
            return []
    
    async def count_nodes(self) -> int:
        """Count total nodes"""
        if not self._initialized:
            await self.initialize()
        
        try:
            async with aiosqlite.connect(self.db_path) as db:
                cursor = await db.execute("SELECT COUNT(*) FROM nodes")
                return (await cursor.fetchone())[0]
        except Exception as e:
            logger.error(f"Error counting nodes: {str(e)}")
            return 0
    
    async def count_edges(self) -> int:
        """Count total edges"""
        if not self._initialized:
            await self.initialize()
        
        try:
            async with aiosqlite.connect(self.db_path) as db:
                cursor = await db.execute("SELECT COUNT(*) FROM edges")
                return (await cursor.fetchone())[0]
        except Exception as e:
            logger.error(f"Error counting edges: {str(e)}")
            return 0
    
    async def execute_query(self, query: str, params: List[Any] = None) -> List[Tuple]:
        """Execute custom SQL query"""
        if not self._initialized:
            await self.initialize()
        
        try:
            async with aiosqlite.connect(self.db_path) as db:
                cursor = await db.execute(query, params or [])
                return await cursor.fetchall()
        except Exception as e:
            logger.error(f"Error executing query: {str(e)}")
            raise
    
    async def store_document_metadata(self, document_id: str, metadata: Dict[str, Any]):
        """Store document processing metadata"""
        if not self._initialized:
            await self.initialize()
        
        try:
            async with aiosqlite.connect(self.db_path) as db:
                await db.execute("""
                    INSERT OR REPLACE INTO documents 
                    (document_id, url, title, content_hash, metadata)
                    VALUES (?, ?, ?, ?, ?)
                """, (
                    document_id,
                    metadata.get('url'),
                    metadata.get('title'),
                    metadata.get('content_hash'),
                    json.dumps(metadata)
                ))
                await db.commit()
        except Exception as e:
            logger.error(f"Error storing document metadata: {str(e)}")
            raise

# Convenience functions
async def get_graph_db() -> GraphDB:
    """Get initialized graph database instance"""
    db = GraphDB()
    await db.initialize()
    return db
