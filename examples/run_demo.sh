#!/bin/bash

# Personal Knowledge Graph Construction Agent - Demo Runner
# This script sets up and runs the complete demo environment

set -e  # Exit on any error

echo "🧠 Personal Knowledge Graph Construction Agent - Demo Setup"
echo "=========================================================="

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if Python is available
if ! command -v python3 &> /dev/null; then
    print_error "Python 3 is not installed or not in PATH"
    exit 1
fi

print_status "Found Python: $(python3 --version)"

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    print_status "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
print_status "Activating virtual environment..."
source venv/bin/activate

# Install requirements
print_status "Installing requirements..."
if [ -f "requirements.txt" ]; then
    pip install -r requirements.txt
else
    print_warning "requirements.txt not found, installing core dependencies..."
    pip install fastapi uvicorn streamlit spacy beautifulsoup4 requests aiohttp aiosqlite annoy scikit-learn pytest pdfminer.six
fi

# Download spaCy model
print_status "Downloading spaCy English model..."
python -m spacy download en_core_web_sm

# Check if en_core_web_md is available (better for embeddings)
if python -c "import spacy; spacy.load('en_core_web_md')" 2>/dev/null; then
    print_success "en_core_web_md model found"
else
    print_warning "en_core_web_md model not found, downloading..."
    python -m spacy download en_core_web_md || print_warning "Could not download en_core_web_md, using en_core_web_sm"
fi

# Create necessary directories
print_status "Creating directories..."
mkdir -p data/sample
mkdir -p logs
mkdir -p tests
mkdir -p docs

# Initialize the database
print_status "Initializing graph database..."
python -c "
import asyncio
from src.graph.upsert import GraphDB

async def init_db():
    db = GraphDB()
    await db.initialize()
    print('Database initialized successfully')

asyncio.run(init_db())
"

# Run sample ingestion
print_status "Running sample data ingestion..."
python -c "
import asyncio
import sys
import os
sys.path.append('.')

from src.jobs.worker import IngestWorker
from src.graph.upsert import GraphDB

async def ingest_samples():
    try:
        # Initialize components
        graph_db = GraphDB()
        await graph_db.initialize()
        
        worker = IngestWorker(graph_db)
        await worker.initialize()
        
        # Process sample files
        sample_files = ['data/sample/sample1.txt', 'data/sample/sample2.txt']
        
        for file_path in sample_files:
            if os.path.exists(file_path):
                print(f'Processing {file_path}...')
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                result = await worker.process_document(text=content)
                print(f'✅ {file_path}: {result[\"entities_stored\"]} entities, {result[\"relations_stored\"]} relations')
            else:
                print(f'⚠️  Sample file not found: {file_path}')
        
        # Get final stats
        stats = await graph_db.get_stats()
        print(f'\\n📊 Final Graph Stats:')
        print(f'  - Total entities: {stats.get(\"node_count\", 0)}')
        print(f'  - Total relations: {stats.get(\"edge_count\", 0)}')
        
    except Exception as e:
        print(f'❌ Error during sample ingestion: {e}')
        return False
    
    return True

success = asyncio.run(ingest_samples())
exit(0 if success else 1)
"

if [ $? -eq 0 ]; then
    print_success "Sample data ingested successfully"
else
    print_error "Sample data ingestion failed"
    exit 1
fi

# Function to check if port is available
check_port() {
    local port=$1
    if lsof -Pi :$port -sTCP:LISTEN -t >/dev/null 2>&1; then
        return 1  # Port is in use
    else
        return 0  # Port is available
    fi
}

# Function to wait for service to be ready
wait_for_service() {
    local url=$1
    local timeout=30
    local count=0
    
    print_status "Waiting for service at $url to be ready..."
    
    while [ $count -lt $timeout ]; do
        if curl -s -f "$url" >/dev/null 2>&1; then
            return 0
        fi
        sleep 1
        count=$((count + 1))
    done
    
    return 1
}

# Start FastAPI backend
print_status "Starting FastAPI backend on port 8000..."

if ! check_port 8000; then
    print_warning "Port 8000 is already in use. Trying to kill existing process..."
    pkill -f "uvicorn.*src.api.app:app" || true
    sleep 2
fi

# Start FastAPI in background
nohup uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload > logs/api.log 2>&1 &
API_PID=$!

# Wait for API to be ready
if wait_for_service "http://localhost:8000/"; then
    print_success "FastAPI backend is running (PID: $API_PID)"
else
    print_error "FastAPI backend failed to start"
    kill $API_PID 2>/dev/null || true
    exit 1
fi

# Start Streamlit frontend
print_status "Starting Streamlit demo on port 5000..."

if ! check_port 5000; then
    print_warning "Port 5000 is already in use. Trying to kill existing process..."
    pkill -f "streamlit.*src/ui/demo.py" || true
    sleep 2
fi

# Start Streamlit in background
nohup streamlit run src/ui/demo.py --server.port 5000 --server.address 0.0.0.0 > logs/streamlit.log 2>&1 &
STREAMLIT_PID=$!

# Wait for Streamlit to be ready
if wait_for_service "http://localhost:5000/"; then
    print_success "Streamlit demo is running (PID: $STREAMLIT_PID)"
else
    print_warning "Streamlit demo may be starting up..."
fi

# Save PIDs for cleanup
echo $API_PID > .api_pid
echo $STREAMLIT_PID > .streamlit_pid

# Display access information
echo ""
echo "🎉 Demo is now running!"
echo "======================================"
echo "📊 Streamlit Demo UI: http://localhost:5000"
echo "🔗 FastAPI Backend:   http://localhost:8000"
echo "📚 API Documentation: http://localhost:8000/docs"
echo ""
echo "📁 Log files:"
echo "  - API logs:       logs/api.log"
echo "  - Streamlit logs: logs/streamlit.log"
echo ""
echo "🛑 To stop the demo:"
echo "  pkill -f 'uvicorn.*src.api.app'"
echo "  pkill -f 'streamlit.*src/ui/demo.py'"
echo "  or run: ./examples/stop_demo.sh"
echo ""

# Run a quick test to verify everything is working
print_status "Running integration test..."
python -c "
import requests
import time

try:
    # Test API health
    response = requests.get('http://localhost:8000/', timeout=10)
    if response.status_code == 200:
        print('✅ API is responding')
    else:
        print(f'⚠️  API returned status {response.status_code}')
    
    # Test graph stats
    response = requests.get('http://localhost:8000/graph/stats', timeout=10)
    if response.status_code == 200:
        stats = response.json()
        print(f'✅ Graph contains {stats.get(\"node_count\", 0)} entities and {stats.get(\"edge_count\", 0)} relations')
    else:
        print('⚠️  Could not retrieve graph stats')

except Exception as e:
    print(f'❌ Integration test failed: {e}')
"

print_success "Demo setup completed successfully!"
print_status "Visit http://localhost:5000 to start exploring your knowledge graph!"

# Exit with success code
exit 0
