"""Document parsing and processing utilities."""
import os
import re
import csv
from html.parser import HTMLParser
from typing import Dict, List, Tuple
import fitz  # PyMuPDF
from docx import Document as DocxDocument
import logging

logger = logging.getLogger(__name__)


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


class DocumentProcessor:
    """Handles document parsing and text extraction."""
    
    SUPPORTED_EXTENSIONS = {
        '.txt': 'text',
        '.md': 'markdown',
        '.pdf': 'pdf',
        '.docx': 'docx',
        '.html': 'html',
        '.csv': 'csv'
    }
    
    @staticmethod
    def clean_text(text: str) -> str:
        """Clean and normalize extracted text."""
        if not text or not isinstance(text, str):
            return ""
        
        # Replace HTML entities
        text = text.replace('&nbsp;', ' ').replace('&lt;', '<').replace('&gt;', '>')
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Remove special characters but keep readable ones
        text = re.sub(r'[^\w\s.,!?;:()\-\'",&]', '', text)
        
        return text
    
    def parse_txt(self, filepath: str) -> Tuple[str, str]:
        """Parse plain text file."""
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        cleaned = self.clean_text(content)
        return cleaned, 'Text'
    
    def parse_markdown(self, filepath: str) -> Tuple[str, str]:
        """Parse markdown file."""
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        
        return self.clean_text(content), 'Markdown'
    
    def parse_pdf(self, filepath: str) -> Tuple[str, str]:
        """Parse PDF file."""
        full_text = ""
        with fitz.open(filepath) as doc:
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                full_text += f"\n--- Page {page_num + 1} ---\n{page.get_text()}"

        cleaned = self.clean_text(full_text)
        return cleaned, 'PDF'

    def parse_docx(self, filepath: str) -> Tuple[str, str]:
        """Parse DOCX file."""
        doc = DocxDocument(filepath)
        full_text = ""
        
        for para in doc.paragraphs:
            full_text += para.text + "\n"
            
        for table in doc.tables:
            full_text += "\n[Table]_\n"
            for row in table.rows:
                for cell in row.cells:
                    full_text += cell.text.strip() + " | "
        
        cleaned = self.clean_text(full_text)
        return cleaned, 'Word Document'
    
    def parse_html(self, filepath: str) -> Tuple[str, str]:
        """Parse HTML file."""
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        
        parser = _TextExtractor()
        parser.feed(content)
        return self.clean_text(' '.join(parser.parts)), 'HTML'
    
    def parse_csv(self, filepath: str) -> Tuple[str, str]:
        """Parse CSV file."""
        with open(filepath, 'r', encoding='utf-8', newline='') as f:
            text_lines = [
                ' | '.join(value.strip() for value in row)
                for row in csv.reader(f)
                if row
            ]

        cleaned = self.clean_text('\n'.join(text_lines))
        return cleaned, 'CSV'

    def get_file_type(self, filepath: str) -> str:
        """Return the parser key for a supported file extension."""
        extension = os.path.splitext(filepath)[1].lower()
        file_type = self.SUPPORTED_EXTENSIONS.get(extension)
        if file_type is None:
            raise ValueError(f"Unsupported file type: {extension or filepath}")
        return file_type
    
    def parse(self, filepath: str) -> Tuple[str, str]:
        """Parse any supported document type."""
        file_type = self.get_file_type(filepath)

        parsers = {
            'text': self.parse_txt,
            'markdown': self.parse_markdown,
            'pdf': self.parse_pdf,
            'docx': self.parse_docx,
            'html': self.parse_html,
            'csv': self.parse_csv
        }
        
        return parsers[file_type](filepath)


def create_text_chunks(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """Split text into overlapping chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between zero and chunk_size - 1")
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]
    
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        
        end = min(end, len(text))

        # Prefer a nearby sentence boundary without making a zero-length chunk.
        if len(chunk) >= 100:
            last_period = chunk.rfind('.')
            last_question = chunk.rfind('?')
            last_colon = chunk.rfind(':')
            best_break = max(
                (last_period, last_question, last_colon),
                default=-1
            )
            if best_break > 50:
                end = start + best_break + 1

        chunk = text[start:end]
        chunks.append(chunk.strip())

        start = max(end - overlap, start + 1)
    
    return [c for c in chunks if len(c.strip()) > 20]


def extract_metadata(filepath: str, text: str) -> Dict:
    """Extract metadata from document."""
    import hashlib
    
    metadata = {
        'source_file': os.path.basename(filepath),
        'file_path': filepath,
        'file_size': os.path.getsize(filepath) if os.path.exists(filepath) else 0,
        'chunk_count': len(text.split()),
        'text_length': len(text),
        'hash': hashlib.md5(text.encode('utf-8')).hexdigest()[:8]
    }
    
    # Extract author/title from markdown headings
    md_headings = re.findall(r'^#+\s*(.+)$', text, re.MULTILINE)
    for heading in md_headings[:3]:
        if len(heading) < 50:
            metadata['title'] = heading.strip()
            break

# Convenience function to parse any document type

def parse_document(filepath: str):
    """Parse a document and return text content and metadata."""
    processor = DocumentProcessor()
    text, doc_type = processor.parse(filepath)
    metadata = extract_metadata(filepath, text)
    return (text, doc_type), metadata
    return metadata
