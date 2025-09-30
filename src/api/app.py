"""
FastAPI application entry point
"""
from src.main import app

# Export the app for uvicorn
__all__ = ["app"]
