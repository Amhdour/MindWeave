"""
PDF text extraction with fallback mechanisms
"""
from typing import Optional, Dict
import io
import os

from src.utils.logging import get_logger

logger = get_logger(__name__)

class PDFExtractor:
    """
    Extract text from PDF files with multiple extraction strategies
    """
    
    def __init__(self):
        self.extraction_methods = [
            self._extract_with_pdfminer,
            self._extract_with_pypdf2_fallback,
            self._extract_with_basic_parser
        ]
    
    def extract_text_from_pdf(self, pdf_path: str) -> Dict[str, Optional[str]]:
        """
        Extract text from PDF file with fallback mechanisms
        
        Returns:
            Dict with keys: text, metadata, error
        """
        if not os.path.exists(pdf_path):
            return {
                "text": None,
                "metadata": {},
                "error": f"File not found: {pdf_path}"
            }
        
        logger.info(f"Extracting text from PDF: {pdf_path}")
        
        # Try each extraction method in order
        for i, method in enumerate(self.extraction_methods):
            try:
                result = method(pdf_path)
                if result.get("text") and result["text"].strip():
                    logger.info(f"Successfully extracted PDF text using method {i+1}")
                    return result
                else:
                    logger.debug(f"Method {i+1} returned empty text, trying next method")
            except Exception as e:
                logger.debug(f"Method {i+1} failed: {str(e)}")
                continue
        
        # If all methods fail
        logger.error(f"All PDF extraction methods failed for {pdf_path}")
        return {
            "text": None,
            "metadata": {},
            "error": "All extraction methods failed"
        }
    
    def _extract_with_pdfminer(self, pdf_path: str) -> Dict[str, Optional[str]]:
        """Primary extraction method using pdfminer.six"""
        try:
            from pdfminer.high_level import extract_text
            from pdfminer.pdfinterp import PDFResourceManager, PDFPageInterpreter
            from pdfminer.pdfpage import PDFPage
            from pdfminer.converter import TextConverter
            from pdfminer.layout import LAParams
            
            # Extract text with layout analysis
            laparams = LAParams(
                char_margin=1.0,
                line_margin=3.5,
                word_margin=0.2
            )
            
            text = extract_text(pdf_path, laparams=laparams)
            
            if text and text.strip():
                # Extract metadata
                metadata = self._extract_pdf_metadata(pdf_path)
                
                return {
                    "text": self._clean_extracted_text(text),
                    "metadata": metadata,
                    "error": None
                }
            else:
                return {
                    "text": None,
                    "metadata": {},
                    "error": "No text extracted with pdfminer"
                }
                
        except ImportError:
            raise Exception("pdfminer.six not available")
        except Exception as e:
            raise Exception(f"pdfminer extraction failed: {str(e)}")
    
    def _extract_with_pypdf2_fallback(self, pdf_path: str) -> Dict[str, Optional[str]]:
        """Fallback extraction method using PyPDF2"""
        try:
            import PyPDF2
            
            text_parts = []
            
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                
                for page_num, page in enumerate(pdf_reader.pages):
                    try:
                        page_text = page.extract_text()
                        if page_text:
                            text_parts.append(page_text)
                    except Exception as e:
                        logger.debug(f"Failed to extract page {page_num}: {str(e)}")
                        continue
            
            if text_parts:
                full_text = '\n'.join(text_parts)
                return {
                    "text": self._clean_extracted_text(full_text),
                    "metadata": {"extraction_method": "PyPDF2"},
                    "error": None
                }
            else:
                return {
                    "text": None,
                    "metadata": {},
                    "error": "No text extracted with PyPDF2"
                }
                
        except ImportError:
            raise Exception("PyPDF2 not available")
        except Exception as e:
            raise Exception(f"PyPDF2 extraction failed: {str(e)}")
    
    def _extract_with_basic_parser(self, pdf_path: str) -> Dict[str, Optional[str]]:
        """Basic fallback parser for simple PDFs"""
        try:
            # This is a very basic approach - read as binary and look for text patterns
            # Not recommended for production, but serves as last resort
            
            with open(pdf_path, 'rb') as file:
                content = file.read()
            
            # Very basic text extraction from PDF binary
            # Look for stream objects and extract readable text
            text_parts = []
            
            # Split by stream boundaries and look for readable text
            content_str = content.decode('latin1', errors='ignore')
            
            # Simple regex to find text between stream markers
            import re
            stream_pattern = r'stream\s*(.*?)\s*endstream'
            streams = re.findall(stream_pattern, content_str, re.DOTALL)
            
            for stream in streams:
                # Extract readable ASCII text
                readable_text = re.sub(r'[^\x20-\x7E\n\r\t]', '', stream)
                readable_text = re.sub(r'\s+', ' ', readable_text).strip()
                
                if len(readable_text) > 10:  # Only add if substantial text
                    text_parts.append(readable_text)
            
            if text_parts:
                full_text = '\n'.join(text_parts)
                return {
                    "text": self._clean_extracted_text(full_text),
                    "metadata": {"extraction_method": "basic_parser"},
                    "error": None
                }
            else:
                return {
                    "text": None,
                    "metadata": {},
                    "error": "No text extracted with basic parser"
                }
                
        except Exception as e:
            raise Exception(f"Basic parser extraction failed: {str(e)}")
    
    def _extract_pdf_metadata(self, pdf_path: str) -> Dict[str, str]:
        """Extract metadata from PDF"""
        metadata = {}
        
        try:
            from pdfminer.pdfparser import PDFParser
            from pdfminer.pdfdocument import PDFDocument
            
            with open(pdf_path, 'rb') as file:
                parser = PDFParser(file)
                document = PDFDocument(parser)
                
                if document.info:
                    for info in document.info:
                        for key, value in info.items():
                            if value:
                                try:
                                    # Decode PDF strings
                                    if hasattr(value, 'resolve'):
                                        value = value.resolve()
                                    
                                    if isinstance(value, bytes):
                                        value = value.decode('utf-8', errors='ignore')
                                    
                                    metadata[key.lower()] = str(value)
                                except Exception:
                                    continue
        except Exception as e:
            logger.debug(f"Could not extract PDF metadata: {str(e)}")
        
        return metadata
    
    def _clean_extracted_text(self, text: str) -> str:
        """Clean and normalize extracted text"""
        if not text:
            return ""
        
        import re
        
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove form feed and other control characters
        text = re.sub(r'[\f\v]', '\n', text)
        
        # Normalize line breaks
        text = re.sub(r'\r\n?', '\n', text)
        
        # Remove multiple consecutive newlines
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
        
        # Clean up common PDF artifacts
        text = re.sub(r'[^\x20-\x7E\n\r\t]', '', text)  # Remove non-printable chars
        
        return text.strip()

# Convenience function
def extract_text_from_pdf(pdf_path: str) -> Dict[str, Optional[str]]:
    """
    Extract text from PDF file
    """
    extractor = PDFExtractor()
    return extractor.extract_text_from_pdf(pdf_path)
