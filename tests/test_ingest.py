"""
Tests for ingestion and crawling functionality
"""
import pytest
import asyncio
from unittest.mock import Mock, patch, AsyncMock
import aiohttp

from src.ingest.crawler import PoliteCrawler, fetch_url
from src.extract.html_extractor import HTMLExtractor
from src.extract.pdf_extractor import PDFExtractor

class TestPoliteCrawler:
    """Test suite for PoliteCrawler"""
    
    @pytest.mark.asyncio
    async def test_fetch_success(self):
        """Test successful URL fetching"""
        async with PoliteCrawler() as crawler:
            # Mock successful response
            with patch.object(crawler.session, 'get') as mock_get:
                mock_response = AsyncMock()
                mock_response.status = 200
                mock_response.text = AsyncMock(return_value="<html><body>Test content</body></html>")
                mock_response.headers = {"content-type": "text/html"}
                mock_response.url = "http://example.com"
                
                mock_get.return_value.__aenter__ = AsyncMock(return_value=mock_response)
                mock_get.return_value.__aexit__ = AsyncMock(return_value=None)
                
                result = await crawler.fetch("http://example.com")
                
                assert result["status_code"] == 200
                assert result["content"] == "<html><body>Test content</body></html>"
                assert result["error"] is None
                assert "content-type" in result["headers"]
    
    @pytest.mark.asyncio
    async def test_fetch_http_error(self):
        """Test handling of HTTP errors"""
        async with PoliteCrawler() as crawler:
            with patch.object(crawler.session, 'get') as mock_get:
                mock_response = AsyncMock()
                mock_response.status = 404
                mock_response.text = AsyncMock(return_value="Not Found")
                mock_response.headers = {}
                mock_response.url = "http://example.com/notfound"
                
                mock_get.return_value.__aenter__ = AsyncMock(return_value=mock_response)
                mock_get.return_value.__aexit__ = AsyncMock(return_value=None)
                
                result = await crawler.fetch("http://example.com/notfound")
                
                assert result["status_code"] == 404
                assert result["error"] == "HTTP 404"
    
    @pytest.mark.asyncio
    async def test_fetch_timeout(self):
        """Test handling of timeout errors"""
        async with PoliteCrawler() as crawler:
            with patch.object(crawler.session, 'get') as mock_get:
                mock_get.side_effect = asyncio.TimeoutError()
                
                result = await crawler.fetch("http://slow-example.com")
                
                assert result["status_code"] == 408
                assert "Timeout" in result["error"]
                assert result["content"] is None
    
    @pytest.mark.asyncio
    async def test_fetch_client_error(self):
        """Test handling of client errors"""
        async with PoliteCrawler() as crawler:
            with patch.object(crawler.session, 'get') as mock_get:
                mock_get.side_effect = aiohttp.ClientError("Connection failed")
                
                result = await crawler.fetch("http://invalid-example.com")
                
                assert result["status_code"] == 0
                assert "Client error" in result["error"]
                assert result["content"] is None
    
    @pytest.mark.asyncio
    async def test_politeness_delay(self):
        """Test that politeness delays are enforced"""
        async with PoliteCrawler() as crawler:
            crawler.delay_between_requests = 0.1  # Short delay for testing
            
            with patch.object(crawler.session, 'get') as mock_get:
                mock_response = AsyncMock()
                mock_response.status = 200
                mock_response.text = AsyncMock(return_value="Test")
                mock_response.headers = {}
                mock_response.url = "http://example.com"
                
                mock_get.return_value.__aenter__ = AsyncMock(return_value=mock_response)
                mock_get.return_value.__aexit__ = AsyncMock(return_value=None)
                
                # First request
                start_time = asyncio.get_event_loop().time()
                await crawler.fetch("http://example.com/page1")
                
                # Second request to same domain
                await crawler.fetch("http://example.com/page2")
                end_time = asyncio.get_event_loop().time()
                
                # Should have taken at least the delay time
                assert end_time - start_time >= crawler.delay_between_requests
    
    def test_domain_extraction(self):
        """Test domain extraction from URLs"""
        crawler = PoliteCrawler()
        
        assert crawler._get_domain("http://example.com/path") == "http://example.com"
        assert crawler._get_domain("https://sub.example.com/path") == "https://sub.example.com"
        assert crawler._get_domain("http://example.com:8080/path") == "http://example.com:8080"

class TestHTMLExtractor:
    """Test suite for HTMLExtractor"""
    
    def test_extract_basic_html(self):
        """Test basic HTML extraction"""
        extractor = HTMLExtractor()
        
        html = """
        <html>
            <head><title>Test Page</title></head>
            <body>
                <h1>Main Heading</h1>
                <p>This is a paragraph.</p>
                <p>Another paragraph with <strong>bold text</strong>.</p>
            </body>
        </html>
        """
        
        result = extractor.extract_main_text(html)
        
        assert result["title"] == "Test Page"
        assert "Main Heading" in result["body"]
        assert "This is a paragraph" in result["body"]
        assert "bold text" in result["body"]
    
    def test_extract_with_noise(self):
        """Test extraction with noise elements"""
        extractor = HTMLExtractor()
        
        html = """
        <html>
            <head><title>News Article</title></head>
            <body>
                <nav>Navigation menu</nav>
                <header>Site header</header>
                <article>
                    <h1>Article Title</h1>
                    <p>Article content here.</p>
                </article>
                <aside>Sidebar content</aside>
                <footer>Site footer</footer>
                <script>alert('hello');</script>
            </body>
        </html>
        """
        
        result = extractor.extract_main_text(html)
        
        assert result["title"] == "News Article"
        assert "Article Title" in result["body"]
        assert "Article content here" in result["body"]
        # Noise elements should be removed
        assert "Navigation menu" not in result["body"]
        assert "Sidebar content" not in result["body"]
        assert "alert('hello')" not in result["body"]
    
    def test_extract_empty_html(self):
        """Test handling of empty or invalid HTML"""
        extractor = HTMLExtractor()
        
        result = extractor.extract_main_text("")
        assert result["title"] is None
        assert result["body"] is None
        
        result = extractor.extract_main_text("<html></html>")
        assert result["title"] is None
        assert result["body"] == ""
    
    def test_extract_metadata(self):
        """Test metadata extraction"""
        extractor = HTMLExtractor()
        
        html = """
        <html lang="en">
            <head>
                <title>Test Page</title>
                <meta name="description" content="Test description">
                <meta name="author" content="Test Author">
                <meta property="og:title" content="OG Title">
                <link rel="canonical" href="http://example.com/canonical">
            </head>
            <body>Content</body>
        </html>
        """
        
        result = extractor.extract_main_text(html)
        metadata = result["metadata"]
        
        assert metadata.get("description") == "Test description"
        assert metadata.get("author") == "Test Author"
        assert metadata.get("canonical_url") == "http://example.com/canonical"
        assert metadata.get("language") == "en"

class TestPDFExtractor:
    """Test suite for PDFExtractor"""
    
    def test_extract_nonexistent_file(self):
        """Test handling of non-existent PDF files"""
        extractor = PDFExtractor()
        
        result = extractor.extract_text_from_pdf("nonexistent.pdf")
        
        assert result["text"] is None
        assert "File not found" in result["error"]
    
    @patch('src.extract.pdf_extractor.extract_text')
    def test_extract_with_pdfminer(self, mock_extract_text):
        """Test successful extraction with pdfminer"""
        mock_extract_text.return_value = "Extracted PDF text content"
        
        extractor = PDFExtractor()
        
        # Create a temporary file for testing
        import tempfile
        with tempfile.NamedTemporaryFile(suffix='.pdf') as temp_file:
            result = extractor.extract_text_from_pdf(temp_file.name)
            
            assert result["text"] == "Extracted PDF text content"
            assert result["error"] is None
    
    def test_clean_extracted_text(self):
        """Test text cleaning functionality"""
        extractor = PDFExtractor()
        
        dirty_text = "Text   with\r\n\nexcessive\f\vwhitespace\n\n\nand\tcontrol\tchars"
        clean_text = extractor._clean_extracted_text(dirty_text)
        
        # Should normalize whitespace and remove control characters
        assert "excessive whitespace" in clean_text
        assert "\f" not in clean_text
        assert "\v" not in clean_text
        assert "  " not in clean_text  # No double spaces

class TestAsyncFunctions:
    """Test async convenience functions"""
    
    @pytest.mark.asyncio
    async def test_fetch_url_function(self):
        """Test the async fetch_url convenience function"""
        with patch('src.ingest.crawler.PoliteCrawler') as mock_crawler_class:
            mock_crawler = AsyncMock()
            mock_crawler.fetch.return_value = {
                "content": "Test content",
                "status_code": 200,
                "error": None
            }
            
            mock_crawler_class.return_value.__aenter__ = AsyncMock(return_value=mock_crawler)
            mock_crawler_class.return_value.__aexit__ = AsyncMock(return_value=None)
            
            result = await fetch_url("http://example.com")
            
            assert result["status_code"] == 200
            assert result["content"] == "Test content"
            mock_crawler.fetch.assert_called_once_with("http://example.com")

if __name__ == "__main__":
    pytest.main([__file__])
