"""
Extract PDFs from a directory into individual text files.

Usage:
    python extract_journals.py <input_dir> <output_dir>
    python extract_journals.py <input_dir> <output_dir> --ocr

Each PDF is extracted to a separate file named YYYYMMDD_HH_MM.txt
based on the date/time found in the journal content.
"""

import sys
import re
from pathlib import Path
from lib.pdf_processor import PDFProcessor

# =============================================================================
# Configuration - Default paths (can be overridden by command line)
# =============================================================================
DEFAULT_JOURNALS_DIR = "/home/mariya/Data/diagzone/Journals"
DEFAULT_OUTPUT_DIR = "/home/mariya/Data/diagzone/extracted"


def extract_datetime_from_text(text: str, filename: str) -> str:
    """
    Extract date/time from journal text and return as YYYYMMDD_HH_MM format.
    Falls back to filename-based naming if no date found.
    """
    # Common Swedish/international date patterns
    patterns = [
        # 2023-06-15 14:30 or 2023-06-15 14.30
        r'(\d{4})-(\d{2})-(\d{2})\s+(\d{2})[:\.](\d{2})',
        # 15/06/2023 14:30
        r'(\d{2})/(\d{2})/(\d{4})\s+(\d{2})[:\.](\d{2})',
        # 15 juni 2023 14:30 (Swedish month names)
        r'(\d{1,2})\s+(januari|februari|mars|april|maj|juni|juli|augusti|september|oktober|november|december)\s+(\d{4})\s+(\d{2})[:\.](\d{2})',
        # Just date: 2023-06-15
        r'(\d{4})-(\d{2})-(\d{2})',
        # Just date: 15/06/2023
        r'(\d{2})/(\d{2})/(\d{4})',
    ]

    swedish_months = {
        'januari': '01', 'februari': '02', 'mars': '03', 'april': '04',
        'maj': '05', 'juni': '06', 'juli': '07', 'augusti': '08',
        'september': '09', 'oktober': '10', 'november': '11', 'december': '12'
    }

    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            groups = match.groups()

            # Handle different pattern formats
            if len(groups) == 5 and groups[1] in swedish_months:
                # Swedish month name format
                day = groups[0].zfill(2)
                month = swedish_months[groups[1].lower()]
                year = groups[2]
                hour = groups[3]
                minute = groups[4]
                return f"{year}{month}{day}_{hour}_{minute}"

            elif len(groups) == 5 and len(groups[0]) == 4:
                # YYYY-MM-DD HH:MM
                return f"{groups[0]}{groups[1]}{groups[2]}_{groups[3]}_{groups[4]}"

            elif len(groups) == 5 and len(groups[2]) == 4:
                # DD/MM/YYYY HH:MM
                return f"{groups[2]}{groups[1]}{groups[0]}_{groups[3]}_{groups[4]}"

            elif len(groups) == 3 and len(groups[0]) == 4:
                # YYYY-MM-DD (no time)
                return f"{groups[0]}{groups[1]}{groups[2]}_00_00"

            elif len(groups) == 3 and len(groups[2]) == 4:
                # DD/MM/YYYY (no time)
                return f"{groups[2]}{groups[1]}{groups[0]}_00_00"

    # Fallback: use sanitized filename
    safe_name = re.sub(r'[^\w\-]', '_', Path(filename).stem)
    return safe_name


def main():
    # Parse command line arguments
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    flags = [a for a in sys.argv[1:] if a.startswith('--')]

    use_ocr = "--ocr" in flags
    use_pdfplumber = "--pdfplumber" in flags

    # Get directories from args or use defaults
    input_dir = Path(args[0]) if len(args) > 0 else Path(DEFAULT_JOURNALS_DIR)
    output_dir = Path(args[1]) if len(args) > 1 else Path(DEFAULT_OUTPUT_DIR)

    if not input_dir.is_dir():
        print(f"Error: Input directory not found: {input_dir}")
        print("\nUsage: python extract_journals.py <input_dir> <output_dir> [--ocr]")
        sys.exit(1)

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("PDF to Individual Text Files")
    print("=" * 60)
    print(f"\nInput:  {input_dir}")
    print(f"Output: {output_dir}")
    print(f"Method: {'OCR (Swedish+English)' if use_ocr else 'pdfplumber' if use_pdfplumber else 'pypdf'}\n")

    # Initialize processor
    processor = PDFProcessor(use_pdfplumber=use_pdfplumber, use_ocr=use_ocr)

    # Find all PDFs
    pdf_files = sorted(input_dir.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDF files found in {input_dir}")
        sys.exit(1)

    print(f"Found {len(pdf_files)} PDF files\n")

    extracted_files = []
    for i, pdf_file in enumerate(pdf_files, 1):
        print(f"[{i}/{len(pdf_files)}] {pdf_file.name}")

        try:
            # Extract text
            journal = processor.extract_from_file(pdf_file)

            # Determine output filename from content
            output_name = extract_datetime_from_text(journal.raw_text, pdf_file.name)
            output_path = output_dir / f"{output_name}.txt"

            # Handle duplicates
            counter = 1
            while output_path.exists():
                output_path = output_dir / f"{output_name}_{counter}.txt"
                counter += 1

            # Write just the text content
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(journal.raw_text)

            extracted_files.append(output_path)
            print(f"  → {output_path.name}")

        except Exception as e:
            print(f"  ✗ Error: {e}")

    print("\n" + "=" * 60)
    print(f"Extraction complete! {len(extracted_files)}/{len(pdf_files)} files")
    print("=" * 60)
    print(f"\nOutput directory: {output_dir}")


if __name__ == "__main__":
    main()
