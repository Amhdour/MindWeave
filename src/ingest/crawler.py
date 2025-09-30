"""
Web crawler with polite headers and retry logic
"""
import asyncio
import aiohttp
import time
from typing import Optional, Dict, Any
from urllib.robotparser import RobotFileParser
from urllib.parse import urljoin, urlparse
import random

from src.utils.logging import get_logger

logger = get_logger(__name__)

class PoliteCrawler:
    """
    Web crawler that respects robots.txt and implements polite crawling practices
    """
    
    def __init__(self):
        self.session: Optional[aiohttp.ClientSession] = None
        self.user_agent = "PersonalKnowledgeGraph/0.1.0 (+https://github.com/user/pkg-agent)"
        self.delay_between_requests = 1.0  # Minimum delay in seconds
        self.max_retries = 3
        self.timeout = 30
        self.last_request_time = {}  # Domain -> timestamp
    
    async def __aenter__(self):
        """Async context manager entry"""
        connector = aiohttp.TCPConnector(limit=10, limit_per_host=2)
        timeout = aiohttp.ClientTimeout(total=self.timeout)
        
        self.session = aiohttp.ClientSession(
            connector=connector,
            timeout=timeout,
            headers={"User-Agent": self.user_agent}
        )
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit"""
        if self.session:
            await self.session.close()
    
    def _get_domain(self, url: str) -> str:
        """Extract domain from URL"""
        parsed = urlparse(url)
        return f"{parsed.scheme}://{parsed.netloc}"
    
    async def _check_robots_txt(self, url: str) -> bool:
        """
        Check if URL is allowed by robots.txt
        """
        try:
            domain = self._get_domain(url)
            robots_url = urljoin(domain, "/robots.txt")
            
            # Simple robots.txt check (synchronous for simplicity)
            # In production, you might want to cache this
            rp = RobotFileParser()
            rp.set_url(robots_url)
            
            try:
                rp.read()
                return rp.can_fetch(self.user_agent, url)
            except Exception as e:
                logger.warning(f"Could not read robots.txt for {domain}: {e}")
                # If we can't read robots.txt, assume it's OK to crawl
                return True
                
        except Exception as e:
            logger.warning(f"Error checking robots.txt for {url}: {e}")
            return True
    
    async def _wait_for_politeness(self, url: str):
        """
        Implement polite delays between requests to the same domain
        """
        domain = self._get_domain(url)
        current_time = time.time()
        
        if domain in self.last_request_time:
            elapsed = current_time - self.last_request_time[domain]
            if elapsed < self.delay_between_requests:
                wait_time = self.delay_between_requests - elapsed
                logger.debug(f"Waiting {wait_time:.2f}s for politeness to {domain}")
                await asyncio.sleep(wait_time)
        
        self.last_request_time[domain] = time.time()
    
    async def fetch(self, url: str) -> Dict[str, Any]:
        """
        Fetch content from URL with polite headers, robots check, and retry logic
        
        Returns:
            Dict with keys: content, status_code, headers, url, error
        """
        if not self.session:
            raise RuntimeError("Crawler not initialized. Use async context manager.")
        
        logger.info(f"Fetching URL: {url}")
        
        # Check robots.txt
        if not await self._check_robots_txt(url):
            logger.warning(f"URL blocked by robots.txt: {url}")
            return {
                "content": None,
                "status_code": 403,
                "headers": {},
                "url": url,
                "error": "Blocked by robots.txt"
            }
        
        # Implement retry logic with exponential backoff
        for attempt in range(self.max_retries):
            try:
                # Be polite - wait between requests to same domain
                await self._wait_for_politeness(url)
                
                logger.debug(f"Fetching {url} (attempt {attempt + 1}/{self.max_retries})")
                
                async with self.session.get(url) as response:
                    content = await response.text()
                    
                    result = {
                        "content": content,
                        "status_code": response.status,
                        "headers": dict(response.headers),
                        "url": str(response.url),  # Final URL after redirects
                        "error": None
                    }
                    
                    if response.status == 200:
                        logger.info(f"Successfully fetched {url}")
                        return result
                    else:
                        logger.warning(f"HTTP {response.status} for {url}")
                        result["error"] = f"HTTP {response.status}"
                        return result
                        
            except asyncio.TimeoutError:
                error_msg = f"Timeout fetching {url}"
                logger.warning(f"{error_msg} (attempt {attempt + 1})")
                if attempt == self.max_retries - 1:
                    return {
                        "content": None,
                        "status_code": 408,
                        "headers": {},
                        "url": url,
                        "error": error_msg
                    }
                
            except aiohttp.ClientError as e:
                error_msg = f"Client error fetching {url}: {str(e)}"
                logger.warning(f"{error_msg} (attempt {attempt + 1})")
                if attempt == self.max_retries - 1:
                    return {
                        "content": None,
                        "status_code": 0,
                        "headers": {},
                        "url": url,
                        "error": error_msg
                    }
            
            except Exception as e:
                error_msg = f"Unexpected error fetching {url}: {str(e)}"
                logger.error(f"{error_msg} (attempt {attempt + 1})")
                if attempt == self.max_retries - 1:
                    return {
                        "content": None,
                        "status_code": 0,
                        "headers": {},
                        "url": url,
                        "error": error_msg
                    }
            
            # Exponential backoff with jitter
            if attempt < self.max_retries - 1:
                backoff_time = (2 ** attempt) + random.uniform(0, 1)
                logger.debug(f"Backing off for {backoff_time:.2f}s before retry")
                await asyncio.sleep(backoff_time)
        
        # Should not reach here
        return {
            "content": None,
            "status_code": 0,
            "headers": {},
            "url": url,
            "error": "Max retries exceeded"
        }

# Convenience function for simple usage
async def fetch_url(url: str) -> Dict[str, Any]:
    """
    Simple function to fetch a URL using the polite crawler
    """
    async with PoliteCrawler() as crawler:
        return await crawler.fetch(url)

# Synchronous wrapper for backwards compatibility
def fetch_url_sync(url: str) -> Dict[str, Any]:
    """
    Synchronous wrapper for fetch_url
    """
    return asyncio.run(fetch_url(url))
