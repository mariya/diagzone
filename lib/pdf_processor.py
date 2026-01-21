"""
PDF Processor - Extract and structure text from medical journal PDFs

Supports multiple extraction methods for different PDF types.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path
from datetime import datetime


@dataclass
class ExtractedJournal:
    """Structured representation of an extracted journal entry"""
    filename: str
    raw_text: str
    pages: list[str]
    extraction_date: datetime = field(default_factory=datetime.now)
    metadata: dict = field(default_factory=dict)

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def word_count(self) -> int:
        return len(self.raw_text.split())

    def get_summary_text(self, max_chars: int = 5000) -> str:
        """Get truncated text suitable for LLM context"""
        if len(self.raw_text) <= max_chars:
            return self.raw_text
        return self.raw_text[:max_chars] + "\n\n[... truncated ...]"


class PDFProcessor:
    """
    Extract text from PDF files using multiple strategies.

    Uses pypdf for standard PDFs, pdfplumber for complex layouts,
    and OCR for scanned/image-based PDFs.
    """

    def __init__(self, use_pdfplumber: bool = False, use_ocr: bool = False):
        """
        Initialize the processor.

        Args:
            use_pdfplumber: Use pdfplumber instead of pypdf (better for tables/complex layouts)
            use_ocr: Use OCR for scanned PDFs (requires pdf2image and pytesseract)
        """
        self.use_pdfplumber = use_pdfplumber
        self.use_ocr = use_ocr

    def extract_from_file(self, pdf_path: str | Path) -> ExtractedJournal:
        """
        Extract text from a single PDF file.

        Args:
            pdf_path: Path to the PDF file

        Returns:
            ExtractedJournal with extracted content
        """
        pdf_path = Path(pdf_path)

        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        if not pdf_path.suffix.lower() == ".pdf":
            raise ValueError(f"Not a PDF file: {pdf_path}")

        if self.use_ocr:
            pages, metadata = self._extract_with_ocr(pdf_path)
        elif self.use_pdfplumber:
            pages, metadata = self._extract_with_pdfplumber(pdf_path)
        else:
            pages, metadata = self._extract_with_pypdf(pdf_path)

        # Clean and join text
        cleaned_pages = [self._clean_text(page) for page in pages]
        raw_text = "\n\n--- Page Break ---\n\n".join(cleaned_pages)

        return ExtractedJournal(
            filename=pdf_path.name,
            raw_text=raw_text,
            pages=cleaned_pages,
            metadata=metadata
        )

    def extract_from_directory(self, directory: str | Path) -> list[ExtractedJournal]:
        """
        Extract text from all PDFs in a directory.

        Args:
            directory: Path to directory containing PDFs

        Returns:
            List of ExtractedJournal objects
        """
        directory = Path(directory)

        if not directory.is_dir():
            raise NotADirectoryError(f"Not a directory: {directory}")

        journals = []
        for pdf_file in sorted(directory.glob("*.pdf")):
            try:
                journal = self.extract_from_file(pdf_file)
                journals.append(journal)
                print(f"✓ Extracted: {pdf_file.name} ({journal.page_count} pages)")
            except Exception as e:
                print(f"✗ Failed: {pdf_file.name} - {e}")

        return journals

    def _extract_with_pypdf(self, pdf_path: Path) -> tuple[list[str], dict]:
        """Extract using pypdf (faster, good for simple PDFs)"""
        from pypdf import PdfReader

        reader = PdfReader(pdf_path)

        # Extract metadata
        metadata = {}
        if reader.metadata:
            metadata = {
                "title": reader.metadata.get("/Title", ""),
                "author": reader.metadata.get("/Author", ""),
                "creation_date": str(reader.metadata.get("/CreationDate", "")),
            }

        # Extract text from each page
        pages = []
        for page in reader.pages:
            text = page.extract_text() or ""
            pages.append(text)

        return pages, metadata

    def _extract_with_pdfplumber(self, pdf_path: Path) -> tuple[list[str], dict]:
        """Extract using pdfplumber (better for complex layouts, tables)"""
        import pdfplumber

        pages = []
        metadata = {}

        with pdfplumber.open(pdf_path) as pdf:
            metadata = pdf.metadata or {}

            for page in pdf.pages:
                # Extract text
                text = page.extract_text() or ""

                # Also extract tables if present
                tables = page.extract_tables()
                if tables:
                    for table in tables:
                        table_text = self._format_table(table)
                        text += f"\n\n[TABLE]\n{table_text}\n[/TABLE]\n"

                pages.append(text)

        return pages, metadata

    def _extract_with_ocr(self, pdf_path: Path, lang: str = "swe+eng") -> tuple[list[str], dict]:
        """Extract using OCR (for scanned PDFs with images instead of text)"""
        try:
            from pdf2image import convert_from_path
            import pytesseract
        except ImportError:
            raise ImportError(
                "OCR requires pdf2image and pytesseract. Install with:\n"
                "  pip install pdf2image pytesseract\n"
                "Also install system dependencies:\n"
                "  sudo apt install tesseract-ocr tesseract-ocr-swe poppler-utils"
            )

        # Convert PDF pages to images
        print(f"  Converting PDF to images...")
        images = convert_from_path(pdf_path, dpi=300)

        pages = []
        for i, image in enumerate(images, 1):
            print(f"  OCR page {i}/{len(images)}...")
            # Run OCR on each page image (Swedish + English for medical terms)
            text = pytesseract.image_to_string(image, lang=lang)
            pages.append(text)

        # Basic metadata from filename
        metadata = {
            "extraction_method": "ocr",
            "ocr_engine": "tesseract",
            "page_count": len(pages)
        }

        return pages, metadata

    def _format_table(self, table: list[list]) -> str:
        """Format extracted table as text"""
        if not table:
            return ""

        rows = []
        for row in table:
            cells = [str(cell) if cell else "" for cell in row]
            rows.append(" | ".join(cells))

        return "\n".join(rows)

    def _clean_text(self, text: str) -> str:
        """Clean extracted text"""
        # Remove excessive whitespace
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r' {2,}', ' ', text)

        # Remove common PDF artifacts
        text = re.sub(r'\x00', '', text)  # Null bytes
        text = re.sub(r'[\x80-\x9f]', '', text)  # Control characters

        return text.strip()


# Convenience function
def extract_pdf(pdf_path: str, use_pdfplumber: bool = False, use_ocr: bool = False) -> ExtractedJournal:
    """
    Quick extraction from a single PDF.

    Args:
        pdf_path: Path to PDF file
        use_pdfplumber: Use pdfplumber for complex layouts
        use_ocr: Use OCR for scanned PDFs

    Returns:
        ExtractedJournal object
    """
    processor = PDFProcessor(use_pdfplumber=use_pdfplumber, use_ocr=use_ocr)
    return processor.extract_from_file(pdf_path)


def extract_directory_to_text_file(
    pdf_directory: str | Path,
    output_path: str | Path,
    delimiter: str = "\n\n" + "="*80 + "\n",
    use_pdfplumber: bool = False,
    use_ocr: bool = False
) -> Path:
    """
    Extract all PDFs from a directory and combine into a single text file.

    Args:
        pdf_directory: Directory containing PDF files
        output_path: Path for the output text file
        delimiter: Separator between journal entries
        use_pdfplumber: Use pdfplumber for complex layouts
        use_ocr: Use OCR for scanned PDFs (slower but works with image-based PDFs)

    Returns:
        Path to the created text file
    """
    pdf_directory = Path(pdf_directory)
    output_path = Path(output_path)

    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    processor = PDFProcessor(use_pdfplumber=use_pdfplumber, use_ocr=use_ocr)
    pdf_files = sorted(pdf_directory.glob("*.pdf"))

    if not pdf_files:
        raise ValueError(f"No PDF files found in {pdf_directory}")

    print(f"Found {len(pdf_files)} PDF files in {pdf_directory}")

    sections = []
    for pdf_file in pdf_files:
        try:
            journal = processor.extract_from_file(pdf_file)
            # Create a header with the filename
            section = f"JOURNAL ENTRY: {journal.filename}\n"
            section += f"Pages: {journal.page_count} | Words: {journal.word_count}\n"
            section += "-" * 40 + "\n\n"
            section += journal.raw_text
            sections.append(section)
            print(f"  ✓ {pdf_file.name} ({journal.page_count} pages, {journal.word_count} words)")
        except Exception as e:
            print(f"  ✗ {pdf_file.name}: {e}")

    # Combine all sections
    combined_text = delimiter.join(sections)

    # Add header with metadata
    header = f"""COMBINED MEDICAL JOURNAL ENTRIES
Generated: {datetime.now().isoformat()}
Source Directory: {pdf_directory}
Total Entries: {len(sections)}
{"="*80}

"""
    full_text = header + combined_text

    # Write to file
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(full_text)

    print(f"\nCombined text saved to: {output_path}")
    print(f"  Total entries: {len(sections)}")
    print(f"  Total characters: {len(full_text):,}")

    return output_path
