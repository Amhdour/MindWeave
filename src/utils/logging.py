"""
Structured logging utilities for the Personal Knowledge Graph Construction Agent
"""
import logging
import sys
from typing import Optional
from datetime import datetime

# Configure root logger
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)

def get_logger(name: str, level: Optional[str] = None) -> logging.Logger:
    """
    Get a structured logger instance
    
    Args:
        name: Logger name (usually __name__ from calling module)
        level: Optional log level override
        
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    
    if level:
        numeric_level = getattr(logging, level.upper(), None)
        if isinstance(numeric_level, int):
            logger.setLevel(numeric_level)
    
    return logger

def log_pipeline_step(logger: logging.Logger, step: str, status: str, 
                     metadata: Optional[dict] = None):
    """
    Log a pipeline step with structured metadata
    
    Args:
        logger: Logger instance
        step: Pipeline step name
        status: Step status (started, completed, failed)
        metadata: Optional metadata dictionary
    """
    log_data = {
        'step': step,
        'status': status,
        'timestamp': datetime.now().isoformat()
    }
    
    if metadata:
        log_data.update(metadata)
    
    message = f"Pipeline step '{step}' {status}"
    
    if status == 'failed':
        logger.error(message, extra=log_data)
    elif status == 'started':
        logger.info(message, extra=log_data)
    elif status == 'completed':
        logger.info(message, extra=log_data)
    else:
        logger.debug(message, extra=log_data)

def log_entity_extraction(logger: logging.Logger, text_length: int, 
                         entity_count: int, processing_time: float):
    """
    Log entity extraction metrics
    
    Args:
        logger: Logger instance
        text_length: Length of processed text
        entity_count: Number of entities extracted
        processing_time: Processing time in seconds
    """
    logger.info(
        f"Entity extraction completed: {entity_count} entities from {text_length} chars in {processing_time:.2f}s",
        extra={
            'text_length': text_length,
            'entity_count': entity_count,
            'processing_time': processing_time,
            'entities_per_second': entity_count / processing_time if processing_time > 0 else 0
        }
    )

def log_relation_extraction(logger: logging.Logger, entity_count: int, 
                           relation_count: int, processing_time: float):
    """
    Log relation extraction metrics
    
    Args:
        logger: Logger instance
        entity_count: Number of input entities
        relation_count: Number of relations extracted
        processing_time: Processing time in seconds
    """
    logger.info(
        f"Relation extraction completed: {relation_count} relations from {entity_count} entities in {processing_time:.2f}s",
        extra={
            'entity_count': entity_count,
            'relation_count': relation_count,
            'processing_time': processing_time,
            'relations_per_entity': relation_count / entity_count if entity_count > 0 else 0
        }
    )

def log_graph_operation(logger: logging.Logger, operation: str, 
                       success: bool, item_count: int = 1, 
                       processing_time: float = 0.0):
    """
    Log graph database operations
    
    Args:
        logger: Logger instance
        operation: Operation type (upsert_node, upsert_edge, query)
        success: Whether operation succeeded
        item_count: Number of items processed
        processing_time: Processing time in seconds
    """
    status = "completed" if success else "failed"
    level = logging.INFO if success else logging.ERROR
    
    logger.log(
        level,
        f"Graph {operation} {status}: {item_count} items in {processing_time:.3f}s",
        extra={
            'operation': operation,
            'success': success,
            'item_count': item_count,
            'processing_time': processing_time
        }
    )

def log_ingestion_summary(logger: logging.Logger, document_id: str, 
                         source: str, entities: int, relations: int, 
                         total_time: float, success: bool = True):
    """
    Log document ingestion summary
    
    Args:
        logger: Logger instance
        document_id: Document identifier
        source: Document source (URL or file)
        entities: Number of entities extracted
        relations: Number of relations extracted
        total_time: Total processing time
        success: Whether ingestion succeeded
    """
    level = logging.INFO if success else logging.ERROR
    status = "completed" if success else "failed"
    
    logger.log(
        level,
        f"Document ingestion {status}: {document_id} - {entities} entities, {relations} relations in {total_time:.2f}s",
        extra={
            'document_id': document_id,
            'source': source,
            'entities_extracted': entities,
            'relations_extracted': relations,
            'total_processing_time': total_time,
            'success': success
        }
    )

class PerformanceLogger:
    """Context manager for performance logging"""
    
    def __init__(self, logger: logging.Logger, operation: str):
        self.logger = logger
        self.operation = operation
        self.start_time = None
    
    def __enter__(self):
        self.start_time = datetime.now()
        self.logger.debug(f"Starting {self.operation}")
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        end_time = datetime.now()
        duration = (end_time - self.start_time).total_seconds()
        
        if exc_type is None:
            self.logger.info(f"Completed {self.operation} in {duration:.3f}s")
        else:
            self.logger.error(f"Failed {self.operation} after {duration:.3f}s: {exc_val}")
