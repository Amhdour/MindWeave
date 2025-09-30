"""
Personal Knowledge Graph Construction Agent - Main FastAPI Application
"""
from fastapi import FastAPI, HTTPException, BackgroundTasks, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
from contextlib import asynccontextmanager
import uuid
import asyncio
from datetime import datetime

from src.jobs.worker import IngestWorker
from src.graph.upsert import GraphDB
from src.utils.logging import get_logger

logger = get_logger(__name__)

# Global instances
graph_db = GraphDB()
ingest_worker = IngestWorker(graph_db)

# Job status tracking
job_status = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for app startup and shutdown"""
    logger.info("Starting Personal Knowledge Graph Construction Agent")
    await graph_db.initialize()
    await ingest_worker.initialize()
    logger.info("Application initialized successfully")
    yield
    logger.info("Shutting down Personal Knowledge Graph Construction Agent")

app = FastAPI(
    title="Personal Knowledge Graph Construction Agent",
    description="API for building and querying personal knowledge graphs",
    version="0.1.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class IngestRequest(BaseModel):
    """Request model for document ingestion"""
    url: Optional[str] = None
    text: Optional[str] = None

class JobStatusResponse(BaseModel):
    """Response model for job status"""
    job_id: str
    status: str
    message: Optional[str] = None
    created_at: datetime
    completed_at: Optional[datetime] = None
    result: Optional[Dict[str, Any]] = None

class SearchRequest(BaseModel):
    """Request model for search"""
    q: str
    limit: Optional[int] = 10

@app.post("/ingest")
async def ingest_document(
    request: IngestRequest,
    background_tasks: BackgroundTasks
) -> Dict[str, Any]:
    """
    Ingest a document from URL or raw text
    Returns job ID and summary
    """
    if not request.url and not request.text:
        raise HTTPException(status_code=400, detail="Either 'url' or 'text' must be provided")
    
    if request.url and request.text:
        raise HTTPException(status_code=400, detail="Provide either 'url' or 'text', not both")
    
    job_id = str(uuid.uuid4())
    
    # Initialize job status
    job_status[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "message": "Document ingestion queued",
        "created_at": datetime.now(),
        "completed_at": None,
        "result": None
    }
    
    # Start background ingestion task
    background_tasks.add_task(
        run_ingestion_pipeline,
        job_id,
        request.url,
        request.text
    )
    
    logger.info(f"Created ingestion job {job_id}")
    
    return {
        "job_id": job_id,
        "status": "queued",
        "message": "Document ingestion started",
        "estimated_time": "30-60 seconds"
    }

@app.post("/ingest/file")
async def ingest_file(
    file: UploadFile = File(...),
    background_tasks: BackgroundTasks = None
) -> Dict[str, Any]:
    """
    Ingest a document from uploaded file
    """
    if not file.filename.lower().endswith(('.txt', '.pdf', '.html')):
        raise HTTPException(
            status_code=400, 
            detail="Unsupported file type. Supported types: .txt, .pdf, .html"
        )
    
    job_id = str(uuid.uuid4())
    
    # Save uploaded file temporarily
    import tempfile
    import os
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=f"_{file.filename}") as temp_file:
        content = await file.read()
        temp_file.write(content)
        temp_file_path = temp_file.name
    
    # Initialize job status
    job_status[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "message": f"File {file.filename} ingestion queued",
        "created_at": datetime.now(),
        "completed_at": None,
        "result": None
    }
    
    # Start background ingestion task
    background_tasks.add_task(
        run_file_ingestion_pipeline,
        job_id,
        temp_file_path,
        file.filename
    )
    
    logger.info(f"Created file ingestion job {job_id} for {file.filename}")
    
    return {
        "job_id": job_id,
        "status": "queued",
        "message": f"File {file.filename} ingestion started",
        "estimated_time": "30-60 seconds"
    }

@app.get("/status/{job_id}")
async def get_job_status(job_id: str) -> JobStatusResponse:
    """
    Get status of an ingestion job
    """
    if job_id not in job_status:
        raise HTTPException(status_code=404, detail="Job not found")
    
    status_data = job_status[job_id]
    return JobStatusResponse(**status_data)

@app.get("/entity/{entity_id}")
async def get_entity(entity_id: str) -> Dict[str, Any]:
    """
    Get entity metadata, evidence, and provenance
    """
    try:
        entity = await graph_db.get_entity(entity_id)
        if not entity:
            raise HTTPException(status_code=404, detail="Entity not found")
        
        # Get related entities and evidence
        relations = await graph_db.get_entity_relations(entity_id)
        evidence = await graph_db.get_entity_evidence(entity_id)
        
        return {
            "entity": entity,
            "relations": relations,
            "evidence": evidence,
            "provenance": entity.get("provenance", {})
        }
    except Exception as e:
        logger.error(f"Error retrieving entity {entity_id}: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.get("/search")
async def search_entities(q: str, limit: int = 10) -> Dict[str, Any]:
    """
    Hybrid search (lexical + vector similarity)
    """
    if not q.strip():
        raise HTTPException(status_code=400, detail="Query parameter 'q' is required")
    
    try:
        # Perform hybrid search
        results = await graph_db.hybrid_search(q.strip(), limit=limit)
        
        return {
            "query": q,
            "results": results,
            "total": len(results),
            "search_type": "hybrid"
        }
    except Exception as e:
        logger.error(f"Error during search for query '{q}': {str(e)}")
        raise HTTPException(status_code=500, detail="Search failed")

@app.get("/graph/stats")
async def get_graph_stats() -> Dict[str, Any]:
    """
    Get graph statistics
    """
    try:
        stats = await graph_db.get_stats()
        return stats
    except Exception as e:
        logger.error(f"Error getting graph stats: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to get graph statistics")

@app.get("/graph/nodes")
async def get_nodes(limit: int = 50, offset: int = 0) -> Dict[str, Any]:
    """
    Get paginated list of nodes
    """
    try:
        nodes = await graph_db.get_nodes(limit=limit, offset=offset)
        total = await graph_db.count_nodes()
        
        return {
            "nodes": nodes,
            "total": total,
            "limit": limit,
            "offset": offset
        }
    except Exception as e:
        logger.error(f"Error getting nodes: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to get nodes")

@app.get("/graph/edges")
async def get_edges(limit: int = 50, offset: int = 0) -> Dict[str, Any]:
    """
    Get paginated list of edges
    """
    try:
        edges = await graph_db.get_edges(limit=limit, offset=offset)
        total = await graph_db.count_edges()
        
        return {
            "edges": edges,
            "total": total,
            "limit": limit,
            "offset": offset
        }
    except Exception as e:
        logger.error(f"Error getting edges: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to get edges")

async def run_ingestion_pipeline(job_id: str, url: Optional[str], text: Optional[str]):
    """
    Background task to run the ingestion pipeline
    """
    try:
        # Update job status
        job_status[job_id]["status"] = "running"
        job_status[job_id]["message"] = "Processing document..."
        
        # Run the ingestion pipeline
        result = await ingest_worker.process_document(url=url, text=text)
        
        # Update job status with results
        job_status[job_id]["status"] = "completed"
        job_status[job_id]["message"] = "Document processed successfully"
        job_status[job_id]["completed_at"] = datetime.now()
        job_status[job_id]["result"] = result
        
        logger.info(f"Completed ingestion job {job_id}")
        
    except Exception as e:
        logger.error(f"Ingestion job {job_id} failed: {str(e)}")
        job_status[job_id]["status"] = "failed"
        job_status[job_id]["message"] = f"Processing failed: {str(e)}"
        job_status[job_id]["completed_at"] = datetime.now()

async def run_file_ingestion_pipeline(job_id: str, file_path: str, filename: str):
    """
    Background task to run the file ingestion pipeline
    """
    import os
    
    try:
        # Update job status
        job_status[job_id]["status"] = "running"
        job_status[job_id]["message"] = f"Processing file {filename}..."
        
        # Run the ingestion pipeline
        result = await ingest_worker.process_file(file_path, filename)
        
        # Update job status with results
        job_status[job_id]["status"] = "completed"
        job_status[job_id]["message"] = f"File {filename} processed successfully"
        job_status[job_id]["completed_at"] = datetime.now()
        job_status[job_id]["result"] = result
        
        logger.info(f"Completed file ingestion job {job_id}")
        
    except Exception as e:
        logger.error(f"File ingestion job {job_id} failed: {str(e)}")
        job_status[job_id]["status"] = "failed"
        job_status[job_id]["message"] = f"Processing failed: {str(e)}"
        job_status[job_id]["completed_at"] = datetime.now()
    finally:
        # Clean up temporary file
        try:
            os.unlink(file_path)
        except:
            pass

@app.get("/")
async def root():
    """
    Root endpoint with API information
    """
    return {
        "name": "Personal Knowledge Graph Construction Agent",
        "version": "0.1.0",
        "description": "API for building and querying personal knowledge graphs",
        "endpoints": {
            "ingest": "POST /ingest - Ingest document from URL or text",
            "status": "GET /status/{job_id} - Get job status",
            "entity": "GET /entity/{id} - Get entity details",
            "search": "GET /search?q={query} - Search entities",
            "docs": "GET /docs - OpenAPI documentation"
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
