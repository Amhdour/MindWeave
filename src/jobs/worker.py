"""
Async pipeline worker for document ingestion and processing
"""
import asyncio
import hashlib
import time
from typing import Dict, Any, Optional, List
from datetime import datetime
import uuid

from src.ingest.crawler import PoliteCrawler
from src.extract.html_extractor import HTMLExtractor
from src.extract.pdf_extractor import PDFExtractor
from src.nlp.ner import get_ner_processor
from src.nlp.re import get_relation_extractor
from src.linking.candidate_gen import CandidateGenerator
from src.graph.upsert import GraphDB
from src.vector.store import VectorStore
from src.utils.logging import get_logger, log_pipeline_step, log_ingestion_summary, PerformanceLogger

logger = get_logger(__name__)

class IngestWorker:
    """
    Async worker for the complete document ingestion pipeline
    """
    
    def __init__(self, graph_db: GraphDB):
        self.graph_db = graph_db
        self.vector_store = None
        self.html_extractor = HTMLExtractor()
        self.pdf_extractor = PDFExtractor()
        self.ner_processor = None
        self.relation_extractor = None
        self.candidate_generator = None
        self._initialized = False
    
    async def initialize(self):
        """Initialize all pipeline components"""
        if self._initialized:
            return
        
        try:
            logger.info("Initializing ingestion worker...")
            
            # Initialize vector store
            self.vector_store = VectorStore()
            await self.vector_store.initialize()
            
            # Initialize NLP processors
            self.ner_processor = get_ner_processor()
            self.relation_extractor = get_relation_extractor()
            
            # Initialize candidate generator
            self.candidate_generator = CandidateGenerator(self.graph_db, self.vector_store)
            
            self._initialized = True
            logger.info("Ingestion worker initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize ingestion worker: {str(e)}")
            raise
    
    async def process_document(self, url: Optional[str] = None, 
                             text: Optional[str] = None) -> Dict[str, Any]:
        """
        Process a document through the complete pipeline
        
        Args:
            url: Document URL to fetch and process
            text: Raw text to process
            
        Returns:
            Processing results summary
        """
        if not self._initialized:
            await self.initialize()
        
        start_time = time.time()
        document_id = str(uuid.uuid4())
        source = url or "raw_text"
        
        try:
            log_pipeline_step(logger, "document_processing", "started", {
                "document_id": document_id,
                "source": source
            })
            
            # Step 1: Fetch/Extract Content
            if url:
                content_data = await self._fetch_and_extract_url(url)
            else:
                content_data = {
                    "title": None,
                    "body": text,
                    "metadata": {"source": "raw_text"}
                }
            
            if not content_data or not content_data.get("body"):
                raise ValueError("No content extracted from document")
            
            # Step 2: NLP Processing
            entities = await self._extract_entities(content_data["body"])
            relations = await self._extract_relations(entities, content_data["body"])
            
            # Step 3: Entity Linking
            linked_entities = await self._link_entities(entities, content_data["body"])
            
            # Step 4: Graph Storage
            stored_entities = await self._store_entities(linked_entities, document_id, source)
            stored_relations = await self._store_relations(relations, document_id, source)
            
            # Step 5: Vector Indexing
            await self._index_entities_in_vector_store(stored_entities)
            
            # Step 6: Store Document Metadata
            await self._store_document_metadata(document_id, content_data, url)
            
            total_time = time.time() - start_time
            
            result = {
                "document_id": document_id,
                "source": source,
                "title": content_data.get("title"),
                "entities_extracted": len(entities),
                "entities_stored": len(stored_entities),
                "relations_extracted": len(relations),
                "relations_stored": len(stored_relations),
                "processing_time": total_time,
                "status": "completed"
            }
            
            log_ingestion_summary(
                logger, document_id, source, 
                len(stored_entities), len(stored_relations), 
                total_time, True
            )
            
            log_pipeline_step(logger, "document_processing", "completed", result)
            
            return result
            
        except Exception as e:
            total_time = time.time() - start_time
            error_msg = str(e)
            
            logger.error(f"Document processing failed for {source}: {error_msg}")
            
            log_ingestion_summary(
                logger, document_id, source, 0, 0, total_time, False
            )
            
            log_pipeline_step(logger, "document_processing", "failed", {
                "document_id": document_id,
                "source": source,
                "error": error_msg
            })
            
            return {
                "document_id": document_id,
                "source": source,
                "entities_extracted": 0,
                "entities_stored": 0,
                "relations_extracted": 0,
                "relations_stored": 0,
                "processing_time": total_time,
                "status": "failed",
                "error": error_msg
            }
    
    async def process_file(self, file_path: str, filename: str) -> Dict[str, Any]:
        """
        Process an uploaded file through the pipeline
        
        Args:
            file_path: Path to the uploaded file
            filename: Original filename
            
        Returns:
            Processing results summary
        """
        if not self._initialized:
            await self.initialize()
        
        start_time = time.time()
        document_id = str(uuid.uuid4())
        source = f"file:{filename}"
        
        try:
            log_pipeline_step(logger, "file_processing", "started", {
                "document_id": document_id,
                "filename": filename
            })
            
            # Extract content based on file type
            if filename.lower().endswith('.pdf'):
                result = self.pdf_extractor.extract_text_from_pdf(file_path)
                content_data = {
                    "title": result.get("metadata", {}).get("title"),
                    "body": result.get("text"),
                    "metadata": result.get("metadata", {})
                }
            elif filename.lower().endswith('.html'):
                with open(file_path, 'r', encoding='utf-8') as f:
                    html_content = f.read()
                content_data = self.html_extractor.extract_main_text(html_content)
            else:  # .txt or other text files
                with open(file_path, 'r', encoding='utf-8') as f:
                    text_content = f.read()
                content_data = {
                    "title": filename,
                    "body": text_content,
                    "metadata": {"source": "text_file"}
                }
            
            if not content_data or not content_data.get("body"):
                raise ValueError(f"No content extracted from file: {filename}")
            
            # Continue with standard pipeline
            entities = await self._extract_entities(content_data["body"])
            relations = await self._extract_relations(entities, content_data["body"])
            linked_entities = await self._link_entities(entities, content_data["body"])
            stored_entities = await self._store_entities(linked_entities, document_id, source)
            stored_relations = await self._store_relations(relations, document_id, source)
            await self._index_entities_in_vector_store(stored_entities)
            await self._store_document_metadata(document_id, content_data, None, filename)
            
            total_time = time.time() - start_time
            
            result = {
                "document_id": document_id,
                "source": source,
                "filename": filename,
                "title": content_data.get("title"),
                "entities_extracted": len(entities),
                "entities_stored": len(stored_entities),
                "relations_extracted": len(relations),
                "relations_stored": len(stored_relations),
                "processing_time": total_time,
                "status": "completed"
            }
            
            log_ingestion_summary(
                logger, document_id, source, 
                len(stored_entities), len(stored_relations), 
                total_time, True
            )
            
            return result
            
        except Exception as e:
            total_time = time.time() - start_time
            error_msg = str(e)
            
            logger.error(f"File processing failed for {filename}: {error_msg}")
            
            return {
                "document_id": document_id,
                "source": source,
                "filename": filename,
                "entities_extracted": 0,
                "entities_stored": 0,
                "relations_extracted": 0,
                "relations_stored": 0,
                "processing_time": total_time,
                "status": "failed",
                "error": error_msg
            }
    
    async def _fetch_and_extract_url(self, url: str) -> Dict[str, Any]:
        """Fetch URL and extract content"""
        with PerformanceLogger(logger, f"fetch_and_extract:{url}"):
            async with PoliteCrawler() as crawler:
                result = await crawler.fetch(url)
                
                if result.get("error") or not result.get("content"):
                    raise ValueError(f"Failed to fetch URL: {result.get('error', 'No content')}")
                
                # Extract content from HTML
                html_content = result["content"]
                content_data = self.html_extractor.extract_main_text(html_content)
                
                # Add URL metadata
                content_data["metadata"]["url"] = url
                content_data["metadata"]["status_code"] = result.get("status_code")
                content_data["metadata"]["headers"] = result.get("headers", {})
                
                return content_data
    
    async def _extract_entities(self, text: str) -> List[Dict[str, Any]]:
        """Extract entities from text"""
        with PerformanceLogger(logger, "entity_extraction"):
            entities = self.ner_processor.predict_entities(text)
            logger.info(f"Extracted {len(entities)} entities from text")
            return entities
    
    async def _extract_relations(self, entities: List[Dict[str, Any]], text: str) -> List[Dict[str, Any]]:
        """Extract relations between entities"""
        with PerformanceLogger(logger, "relation_extraction"):
            relations = self.relation_extractor.predict_relations(entities, text)
            logger.info(f"Extracted {len(relations)} relations from {len(entities)} entities")
            return relations
    
    async def _link_entities(self, entities: List[Dict[str, Any]], context: str) -> List[Dict[str, Any]]:
        """Link entities to existing knowledge graph entities"""
        with PerformanceLogger(logger, "entity_linking"):
            linked_entities = []
            
            for entity in entities:
                try:
                    # Generate candidates for entity linking
                    candidates = await self.candidate_generator.generate_candidates(
                        entity["text"], context, entity["label"]
                    )
                    
                    # For now, use simple linking strategy
                    if candidates and candidates[0]["confidence"] > 0.8:
                        # High confidence match - link to existing entity
                        best_candidate = candidates[0]
                        entity["linked_entity_id"] = best_candidate["entity_id"]
                        entity["linking_confidence"] = best_candidate["confidence"]
                        entity["linking_method"] = best_candidate["method"]
                    else:
                        # Create new entity
                        entity["linked_entity_id"] = None
                        entity["linking_confidence"] = 0.0
                        entity["linking_method"] = "new_entity"
                    
                    linked_entities.append(entity)
                    
                except Exception as e:
                    logger.warning(f"Entity linking failed for '{entity['text']}': {str(e)}")
                    entity["linked_entity_id"] = None
                    entity["linking_confidence"] = 0.0
                    entity["linking_method"] = "linking_failed"
                    linked_entities.append(entity)
            
            logger.info(f"Linked {len(linked_entities)} entities")
            return linked_entities
    
    async def _store_entities(self, entities: List[Dict[str, Any]], 
                            document_id: str, source: str) -> List[str]:
        """Store entities in graph database"""
        with PerformanceLogger(logger, "store_entities"):
            stored_entity_ids = []
            
            for entity in entities:
                try:
                    # Use existing entity ID if linked, otherwise create new
                    entity_id = entity.get("linked_entity_id") or str(uuid.uuid4())
                    
                    node_data = {
                        "entity_id": entity_id,
                        "text": entity["text"],
                        "type": entity["label"],
                        "confidence": entity["confidence"],
                        "properties": {
                            "start_char": entity["start"],
                            "end_char": entity["end"],
                            "extraction_method": entity["method"],
                            "linking_confidence": entity.get("linking_confidence", 0.0),
                            "linking_method": entity.get("linking_method", "new_entity")
                        },
                        "source_document": document_id,
                        "provenance": {
                            "source": source,
                            "extraction_time": datetime.now().isoformat(),
                            "confidence": entity["confidence"]
                        }
                    }
                    
                    stored_id = await self.graph_db.upsert_node(node_data)
                    stored_entity_ids.append(stored_id)
                    
                    # Update entity with stored ID for relation processing
                    entity["stored_entity_id"] = stored_id
                    
                except Exception as e:
                    logger.error(f"Failed to store entity '{entity['text']}': {str(e)}")
                    continue
            
            logger.info(f"Stored {len(stored_entity_ids)} entities in graph")
            return stored_entity_ids
    
    async def _store_relations(self, relations: List[Dict[str, Any]], 
                             document_id: str, source: str) -> List[str]:
        """Store relations in graph database"""
        with PerformanceLogger(logger, "store_relations"):
            stored_relation_ids = []
            
            for relation in relations:
                try:
                    subject = relation["subject"]
                    obj = relation["object"]
                    
                    # Get stored entity IDs
                    subject_id = subject.get("stored_entity_id")
                    object_id = obj.get("stored_entity_id")
                    
                    if not subject_id or not object_id:
                        logger.warning(f"Skipping relation - missing entity IDs: {relation['relation']}")
                        continue
                    
                    edge_data = {
                        "subject_id": subject_id,
                        "object_id": object_id,
                        "relation": relation["relation"],
                        "confidence": relation["confidence"],
                        "evidence": relation.get("evidence", ""),
                        "properties": {
                            "extraction_method": relation["method"],
                            "start_char": relation["start"],
                            "end_char": relation["end"]
                        },
                        "source_document": document_id,
                        "provenance": {
                            "source": source,
                            "extraction_time": datetime.now().isoformat(),
                            "confidence": relation["confidence"]
                        }
                    }
                    
                    stored_id = await self.graph_db.upsert_edge(edge_data)
                    stored_relation_ids.append(stored_id)
                    
                except Exception as e:
                    logger.error(f"Failed to store relation '{relation['relation']}': {str(e)}")
                    continue
            
            logger.info(f"Stored {len(stored_relation_ids)} relations in graph")
            return stored_relation_ids
    
    async def _index_entities_in_vector_store(self, entity_ids: List[str]):
        """Add entities to vector store for similarity search"""
        with PerformanceLogger(logger, "vector_indexing"):
            indexed_count = 0
            
            for entity_id in entity_ids:
                try:
                    # Get entity from graph
                    entity = await self.graph_db.get_entity(entity_id)
                    if entity:
                        success = await self.vector_store.add_entity(
                            entity_id,
                            entity["text"],
                            entity["type"],
                            entity.get("properties", {})
                        )
                        if success:
                            indexed_count += 1
                
                except Exception as e:
                    logger.warning(f"Failed to index entity {entity_id}: {str(e)}")
                    continue
            
            # Save vector index
            try:
                await self.vector_store.save_index()
            except Exception as e:
                logger.warning(f"Failed to save vector index: {str(e)}")
            
            logger.info(f"Indexed {indexed_count} entities in vector store")
    
    async def _store_document_metadata(self, document_id: str, content_data: Dict[str, Any], 
                                     url: Optional[str] = None, filename: Optional[str] = None):
        """Store document metadata"""
        try:
            # Calculate content hash
            body = content_data.get("body", "")
            content_hash = hashlib.md5(body.encode()).hexdigest()
            
            metadata = {
                "url": url,
                "filename": filename,
                "title": content_data.get("title"),
                "content_hash": content_hash,
                "content_length": len(body),
                "metadata": content_data.get("metadata", {})
            }
            
            await self.graph_db.store_document_metadata(document_id, metadata)
            
        except Exception as e:
            logger.warning(f"Failed to store document metadata: {str(e)}")
