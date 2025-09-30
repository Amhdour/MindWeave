"""
HTML text extraction with fallback mechanisms
"""
from bs4 import BeautifulSoup, NavigableString
from typing import Dict, Optional
import re

from src.utils.logging import get_logger

logger = get_logger(__name__)

class HTMLExtractor:
    """
    Extract main text content from HTML with multiple strategies
    """
    
    def __init__(self):
        # Tags that typically contain main content
        self.content_tags = [
            'article', 'main', 'section', 'div[role="main"]',
            '.content', '.main-content', '.article-content',
            '#content', '#main-content', '#article-content'
        ]
        
        # Tags to remove completely
        self.noise_tags = [
            'script', 'style', 'nav', 'header', 'footer',
            'aside', 'menu', 'form', 'button', 'input',
            '.sidebar', '.navigation', '.menu', '.ads',
            '.advertisement', '.comments', '.social-share'
        ]
    
    def extract_main_text(self, html: str) -> Dict[str, Optional[str]]:
        """
        Extract title and main body text from HTML
        
        Returns:
            Dict with keys: title, body, metadata
        """
        if not html or not html.strip():
            return {"title": None, "body": None, "metadata": {}}
        
        try:
            soup = BeautifulSoup(html, 'html.parser')
            
            # Extract title
            title = self._extract_title(soup)
            
            # Extract main content
            body = self._extract_body(soup)
            
            # Extract metadata
            metadata = self._extract_metadata(soup)
            
            result = {
                "title": title,
                "body": body,
                "metadata": metadata
            }
            
            logger.debug(f"Extracted HTML content: title={len(title or '') > 0}, body={len(body or '')} chars")
            
            return result
            
        except Exception as e:
            logger.error(f"Error extracting HTML content: {str(e)}")
            return {"title": None, "body": None, "metadata": {}}
    
    def _extract_title(self, soup: BeautifulSoup) -> Optional[str]:
        """Extract page title from various sources"""
        # Try different title sources in order of preference
        title_sources = [
            ('meta[property="og:title"]', 'content'),
            ('meta[name="twitter:title"]', 'content'),
            ('h1', 'text'),
            ('title', 'text'),
            ('.page-title', 'text'),
            ('.article-title', 'text'),
            ('.post-title', 'text')
        ]
        
        for selector, attr in title_sources:
            try:
                element = soup.select_one(selector)
                if element:
                    if attr == 'content':
                        title = element.get('content', '').strip()
                    else:
                        title = element.get_text().strip()
                    
                    if title:
                        return self._clean_text(title)
            except Exception:
                continue
        
        return None
    
    def _extract_body(self, soup: BeautifulSoup) -> Optional[str]:
        """Extract main body content using multiple strategies"""
        
        # Remove noise elements
        self._remove_noise_elements(soup)
        
        # Strategy 1: Look for content-specific containers
        content_text = self._extract_from_content_containers(soup)
        if content_text and len(content_text.strip()) > 100:
            return content_text
        
        # Strategy 2: Extract from main content area
        content_text = self._extract_from_main_area(soup)
        if content_text and len(content_text.strip()) > 100:
            return content_text
        
        # Strategy 3: Fallback to body text with filtering
        content_text = self._extract_from_body_filtered(soup)
        if content_text:
            return content_text
        
        # Strategy 4: Last resort - all text
        return self._extract_all_text(soup)
    
    def _remove_noise_elements(self, soup: BeautifulSoup):
        """Remove noise elements from soup"""
        for selector in self.noise_tags:
            try:
                elements = soup.select(selector) if selector.startswith(('.', '#')) else soup.find_all(selector)
                for element in elements:
                    element.decompose()
            except Exception:
                continue
    
    def _extract_from_content_containers(self, soup: BeautifulSoup) -> Optional[str]:
        """Extract text from likely content containers"""
        for selector in self.content_tags:
            try:
                if selector.startswith(('.', '#')):
                    container = soup.select_one(selector)
                else:
                    container = soup.find(selector)
                
                if container:
                    text = self._extract_text_from_element(container)
                    if text and len(text.strip()) > 50:
                        return text
            except Exception:
                continue
        
        return None
    
    def _extract_from_main_area(self, soup: BeautifulSoup) -> Optional[str]:
        """Extract from main content area"""
        main_selectors = ['main', 'article', '[role="main"]', '.main', '#main']
        
        for selector in main_selectors:
            try:
                if selector.startswith(('.', '#')):
                    container = soup.select_one(selector)
                else:
                    container = soup.find(selector)
                
                if container:
                    text = self._extract_text_from_element(container)
                    if text and len(text.strip()) > 50:
                        return text
            except Exception:
                continue
        
        return None
    
    def _extract_from_body_filtered(self, soup: BeautifulSoup) -> Optional[str]:
        """Extract from body with additional filtering"""
        body = soup.find('body')
        if not body:
            return None
        
        # Remove additional noise elements specific to body extraction
        noise_selectors = [
            '.header', '.footer', '.sidebar', '.navigation',
            '.menu', '.ads', '.advertisement', '.social',
            '.comments', '.related', '.recommended'
        ]
        
        for selector in noise_selectors:
            try:
                for element in body.select(selector):
                    element.decompose()
            except Exception:
                continue
        
        return self._extract_text_from_element(body)
    
    def _extract_all_text(self, soup: BeautifulSoup) -> Optional[str]:
        """Last resort: extract all text"""
        try:
            return self._extract_text_from_element(soup)
        except Exception:
            return None
    
    def _extract_text_from_element(self, element) -> str:
        """Extract and clean text from a BeautifulSoup element"""
        if not element:
            return ""
        
        # Get all text with some structure preservation
        texts = []
        
        for item in element.descendants:
            if isinstance(item, NavigableString):
                text = str(item).strip()
                if text and not text.isspace():
                    texts.append(text)
            elif item.name in ['br', 'p', 'div', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6']:
                if texts and not texts[-1].endswith('\n'):
                    texts.append('\n')
        
        # Join and clean text
        full_text = ' '.join(texts)
        return self._clean_text(full_text)
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        if not text:
            return ""
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove multiple newlines
        text = re.sub(r'\n\s*\n', '\n\n', text)
        
        # Remove leading/trailing whitespace
        text = text.strip()
        
        return text
    
    def _extract_metadata(self, soup: BeautifulSoup) -> Dict[str, str]:
        """Extract metadata from HTML"""
        metadata = {}
        
        # Meta tags
        meta_mappings = {
            'description': ['meta[name="description"]', 'meta[property="og:description"]'],
            'keywords': ['meta[name="keywords"]'],
            'author': ['meta[name="author"]', 'meta[property="article:author"]'],
            'published_time': ['meta[property="article:published_time"]'],
            'modified_time': ['meta[property="article:modified_time"]'],
            'canonical_url': ['link[rel="canonical"]'],
            'language': ['html[lang]', 'meta[http-equiv="content-language"]']
        }
        
        for key, selectors in meta_mappings.items():
            for selector in selectors:
                try:
                    element = soup.select_one(selector)
                    if element:
                        if key == 'canonical_url':
                            value = element.get('href', '').strip()
                        elif key == 'language' and element.name == 'html':
                            value = element.get('lang', '').strip()
                        else:
                            value = element.get('content', '').strip()
                        
                        if value:
                            metadata[key] = value
                            break
                except Exception:
                    continue
        
        return metadata

# Convenience function
def extract_main_text(html: str) -> Dict[str, Optional[str]]:
    """
    Extract main text content from HTML
    """
    extractor = HTMLExtractor()
    return extractor.extract_main_text(html)
