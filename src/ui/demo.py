"""
Streamlit demo interface for Personal Knowledge Graph Construction Agent
"""
import streamlit as st
import asyncio
import aiohttp
import json
import time
from typing import Dict, Any, List
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="Personal Knowledge Graph Construction Agent",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API Configuration
API_BASE_URL = "http://localhost:8000"

async def call_api(endpoint: str, method: str = "GET", data: Dict[str, Any] = None, 
                  files: Dict[str, Any] = None) -> Dict[str, Any]:
    """Make async API call"""
    try:
        async with aiohttp.ClientSession() as session:
            url = f"{API_BASE_URL}{endpoint}"
            
            if method == "GET":
                async with session.get(url, params=data) as response:
                    return {"status": response.status, "data": await response.json()}
            elif method == "POST":
                if files:
                    # Handle file uploads
                    data_form = aiohttp.FormData()
                    for key, value in (data or {}).items():
                        data_form.add_field(key, value)
                    for key, file_info in files.items():
                        data_form.add_field(key, file_info['content'], filename=file_info['filename'])
                    
                    async with session.post(url, data=data_form) as response:
                        return {"status": response.status, "data": await response.json()}
                else:
                    async with session.post(url, json=data) as response:
                        return {"status": response.status, "data": await response.json()}
                        
    except Exception as e:
        return {"status": 0, "error": str(e)}

def call_api_sync(endpoint: str, method: str = "GET", data: Dict[str, Any] = None, 
                 files: Dict[str, Any] = None) -> Dict[str, Any]:
    """Synchronous wrapper for API calls"""
    return asyncio.run(call_api(endpoint, method, data, files))

def main():
    """Main Streamlit application"""
    
    # Title and description
    st.title("🧠 Personal Knowledge Graph Construction Agent")
    st.markdown("""
    This demo showcases the Personal Knowledge Graph Construction Agent that can:
    - Extract entities and relations from documents
    - Build a knowledge graph from unstructured text
    - Provide semantic search capabilities
    - Visualize entity relationships
    """)
    
    # Sidebar for navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a section:",
        ["Document Ingestion", "Graph Explorer", "Search & Query", "System Status"]
    )
    
    if page == "Document Ingestion":
        show_ingestion_page()
    elif page == "Graph Explorer":
        show_graph_explorer()
    elif page == "Search & Query":
        show_search_page()
    elif page == "System Status":
        show_status_page()

def show_ingestion_page():
    """Document ingestion interface"""
    st.header("📄 Document Ingestion")
    
    # Ingestion method selection
    ingestion_method = st.radio(
        "Choose ingestion method:",
        ["URL", "Raw Text", "File Upload"]
    )
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        if ingestion_method == "URL":
            url = st.text_input(
                "Enter URL to process:",
                placeholder="https://example.com/article",
                help="Enter a URL to fetch and process the content"
            )
            
            if st.button("Process URL", type="primary"):
                if url:
                    process_url(url)
                else:
                    st.error("Please enter a valid URL")
        
        elif ingestion_method == "Raw Text":
            text = st.text_area(
                "Enter text to process:",
                height=200,
                placeholder="Paste your text here...",
                help="Enter raw text to extract entities and relations"
            )
            
            if st.button("Process Text", type="primary"):
                if text and text.strip():
                    process_text(text.strip())
                else:
                    st.error("Please enter some text to process")
        
        elif ingestion_method == "File Upload":
            uploaded_file = st.file_uploader(
                "Choose a file to process:",
                type=['txt', 'pdf', 'html'],
                help="Upload a text, PDF, or HTML file"
            )
            
            if uploaded_file is not None:
                if st.button("Process File", type="primary"):
                    process_file(uploaded_file)
    
    with col2:
        st.subheader("📊 Processing Tips")
        st.info("""
        **Best Results:**
        - News articles
        - Wikipedia pages
        - Academic papers
        - Biographical content
        
        **Supported Formats:**
        - Plain text (.txt)
        - PDF documents
        - HTML pages
        - Web URLs
        """)

def process_url(url: str):
    """Process URL ingestion"""
    with st.spinner("Processing URL..."):
        # Start ingestion
        response = call_api_sync("/ingest", "POST", {"url": url})
        
        if response.get("status") == 200:
            job_id = response["data"]["job_id"]
            st.success(f"Ingestion started! Job ID: {job_id}")
            
            # Monitor job progress
            monitor_job_progress(job_id)
        else:
            st.error(f"Failed to start ingestion: {response.get('error', 'Unknown error')}")

def process_text(text: str):
    """Process text ingestion"""
    with st.spinner("Processing text..."):
        response = call_api_sync("/ingest", "POST", {"text": text})
        
        if response.get("status") == 200:
            job_id = response["data"]["job_id"]
            st.success(f"Text processing started! Job ID: {job_id}")
            monitor_job_progress(job_id)
        else:
            st.error(f"Failed to process text: {response.get('error', 'Unknown error')}")

def process_file(uploaded_file):
    """Process file upload"""
    with st.spinner(f"Processing {uploaded_file.name}..."):
        files = {
            "file": {
                "content": uploaded_file.read(),
                "filename": uploaded_file.name
            }
        }
        
        response = call_api_sync("/ingest/file", "POST", files=files)
        
        if response.get("status") == 200:
            job_id = response["data"]["job_id"]
            st.success(f"File processing started! Job ID: {job_id}")
            monitor_job_progress(job_id)
        else:
            st.error(f"Failed to process file: {response.get('error', 'Unknown error')}")

def monitor_job_progress(job_id: str):
    """Monitor job progress with real-time updates"""
    progress_placeholder = st.empty()
    result_placeholder = st.empty()
    
    with progress_placeholder:
        progress_bar = st.progress(0)
        status_text = st.text("Initializing...")
    
    # Poll for job status
    max_attempts = 60  # 2 minutes max
    attempt = 0
    
    while attempt < max_attempts:
        response = call_api_sync(f"/status/{job_id}")
        
        if response.get("status") == 200:
            job_data = response["data"]
            status = job_data["status"]
            message = job_data.get("message", "")
            
            if status == "queued":
                progress_bar.progress(10)
                status_text.text("⏳ Job queued...")
            elif status == "running":
                progress_bar.progress(50)
                status_text.text(f"🔄 {message}")
            elif status == "completed":
                progress_bar.progress(100)
                status_text.text("✅ Processing completed!")
                
                # Display results
                result = job_data.get("result", {})
                display_ingestion_results(result)
                break
            elif status == "failed":
                progress_bar.progress(100)
                status_text.text("❌ Processing failed")
                st.error(f"Error: {message}")
                break
        
        time.sleep(2)
        attempt += 1
    
    if attempt >= max_attempts:
        st.warning("Job monitoring timed out. Check the System Status page for updates.")

def display_ingestion_results(result: Dict[str, Any]):
    """Display ingestion results"""
    st.subheader("📊 Processing Results")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Entities Extracted", result.get("entities_extracted", 0))
    with col2:
        st.metric("Relations Extracted", result.get("relations_extracted", 0))
    with col3:
        st.metric("Entities Stored", result.get("entities_stored", 0))
    with col4:
        st.metric("Processing Time", f"{result.get('processing_time', 0):.2f}s")
    
    if result.get("title"):
        st.info(f"**Document Title:** {result['title']}")
    
    # Show document ID for reference
    st.code(f"Document ID: {result.get('document_id', 'N/A')}")

def show_graph_explorer():
    """Graph exploration interface"""
    st.header("🕸️ Graph Explorer")
    
    # Get graph statistics
    stats_response = call_api_sync("/graph/stats")
    
    if stats_response.get("status") == 200:
        stats = stats_response["data"]
        
        # Display statistics
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Total Entities", stats.get("node_count", 0))
            st.metric("Total Relations", stats.get("edge_count", 0))
        
        with col2:
            # Entity types chart
            entity_types = stats.get("entity_types", {})
            if entity_types:
                st.subheader("Entity Types")
                entity_df = pd.DataFrame(
                    list(entity_types.items()), 
                    columns=["Type", "Count"]
                )
                st.bar_chart(entity_df.set_index("Type"))
    
    # Recent entities and relations
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Recent Entities")
        entities_response = call_api_sync("/graph/nodes", "GET", {"limit": 10})
        
        if entities_response.get("status") == 200:
            entities = entities_response["data"]["nodes"]
            
            if entities:
                for entity in entities:
                    with st.expander(f"{entity['text']} ({entity['type']})"):
                        st.write(f"**ID:** {entity['entity_id']}")
                        st.write(f"**Type:** {entity['type']}")
                        st.write(f"**Confidence:** {entity['confidence']:.2f}")
                        st.write(f"**Created:** {entity['created_at']}")
                        
                        # View entity details button
                        if st.button(f"View Details", key=f"entity_{entity['entity_id']}"):
                            show_entity_details(entity['entity_id'])
            else:
                st.info("No entities found. Process some documents first!")
    
    with col2:
        st.subheader("Recent Relations")
        relations_response = call_api_sync("/graph/edges", "GET", {"limit": 10})
        
        if relations_response.get("status") == 200:
            relations = relations_response["data"]["edges"]
            
            if relations:
                for relation in relations:
                    st.write(f"**{relation['subject_text']}** → *{relation['relation']}* → **{relation['object_text']}**")
                    st.caption(f"Confidence: {relation['confidence']:.2f}")
            else:
                st.info("No relations found. Process some documents first!")

def show_entity_details(entity_id: str):
    """Show detailed entity information"""
    response = call_api_sync(f"/entity/{entity_id}")
    
    if response.get("status") == 200:
        data = response["data"]
        entity = data["entity"]
        relations = data["relations"]
        evidence = data["evidence"]
        
        st.subheader(f"Entity Details: {entity['text']}")
        
        # Entity information
        col1, col2 = st.columns(2)
        
        with col1:
            st.write(f"**Type:** {entity['type']}")
            st.write(f"**Confidence:** {entity['confidence']:.2f}")
            st.write(f"**Created:** {entity['created_at']}")
        
        with col2:
            st.write(f"**Updated:** {entity['updated_at']}")
            st.write(f"**Source:** {entity.get('source_document', 'N/A')}")
        
        # Relations
        if relations:
            st.subheader("Relations")
            for relation in relations:
                direction_symbol = "→" if relation['direction'] == 'outgoing' else "←"
                st.write(f"{direction_symbol} **{relation['relation']}** → {relation['related_entity_text']}")
        
        # Evidence
        if evidence:
            st.subheader("Evidence")
            for ev in evidence:
                st.write(f"- {ev['type']}: {ev.get('evidence', 'N/A')}")

def show_search_page():
    """Search and query interface"""
    st.header("🔍 Search & Query")
    
    # Search interface
    query = st.text_input(
        "Search entities:",
        placeholder="Enter search terms...",
        help="Search for entities using keywords"
    )
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        search_limit = st.slider("Max results:", 1, 50, 10)
    
    with col2:
        search_button = st.button("Search", type="primary")
    
    if search_button and query:
        search_results = call_api_sync("/search", "GET", {"q": query, "limit": search_limit})
        
        if search_results.get("status") == 200:
            results = search_results["data"]["results"]
            
            st.subheader(f"Search Results ({len(results)} found)")
            
            if results:
                for i, result in enumerate(results):
                    with st.expander(f"{result['text']} ({result['type']}) - Score: {result['relevance_score']:.2f}"):
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.write(f"**Entity ID:** {result['entity_id']}")
                            st.write(f"**Type:** {result['type']}")
                            st.write(f"**Confidence:** {result['confidence']:.2f}")
                        
                        with col2:
                            st.write(f"**Relevance Score:** {result['relevance_score']:.2f}")
                            st.write(f"**Search Type:** {result['search_type']}")
                        
                        if st.button(f"View Details", key=f"search_result_{i}"):
                            show_entity_details(result['entity_id'])
            else:
                st.info("No results found. Try different search terms.")
        else:
            st.error("Search failed. Please try again.")

def show_status_page():
    """System status and monitoring"""
    st.header("📊 System Status")
    
    # API Health Check
    st.subheader("API Status")
    
    try:
        health_response = call_api_sync("/")
        
        if health_response.get("status") == 200:
            st.success("✅ API is running")
            api_info = health_response["data"]
            
            col1, col2 = st.columns(2)
            with col1:
                st.write(f"**Name:** {api_info.get('name', 'N/A')}")
                st.write(f"**Version:** {api_info.get('version', 'N/A')}")
            with col2:
                st.write(f"**Description:** {api_info.get('description', 'N/A')}")
        else:
            st.error("❌ API is not responding")
    except Exception as e:
        st.error(f"❌ Failed to connect to API: {str(e)}")
    
    # Graph Statistics
    st.subheader("Graph Database Stats")
    
    stats_response = call_api_sync("/graph/stats")
    
    if stats_response.get("status") == 200:
        stats = stats_response["data"]
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Entities", stats.get("node_count", 0))
        with col2:
            st.metric("Total Relations", stats.get("edge_count", 0))
        with col3:
            entity_types = stats.get("entity_types", {})
            st.metric("Entity Types", len(entity_types))
        with col4:
            relation_types = stats.get("relation_types", {})
            st.metric("Relation Types", len(relation_types))
        
        # Detailed breakdowns
        col1, col2 = st.columns(2)
        
        with col1:
            if entity_types:
                st.subheader("Entity Types Breakdown")
                entity_df = pd.DataFrame(
                    list(entity_types.items()), 
                    columns=["Type", "Count"]
                ).sort_values("Count", ascending=False)
                st.dataframe(entity_df)
        
        with col2:
            if relation_types:
                st.subheader("Relation Types Breakdown")
                relation_df = pd.DataFrame(
                    list(relation_types.items()), 
                    columns=["Relation", "Count"]
                ).sort_values("Count", ascending=False)
                st.dataframe(relation_df)
    else:
        st.error("Failed to get graph statistics")

if __name__ == "__main__":
    main()
