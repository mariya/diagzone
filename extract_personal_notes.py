"""
Extract personal notes PDFs into individual text files.

Usage:
    python extract_personal_notes.py <input_dir> <output_dir>
    python extract_personal_notes.py /path/to/pdfs /path/to/output

Each PDF is extracted using OCR (Swedish+English) to a separate text file.
The output filename matches the year and date from the input PDF filename.
"""

import sys
import re
from pathlib import Path
from lib.pdf_processor import PDFProcessor

# =============================================================================
# Configuration - Default paths (can be overridden by command line)
# =============================================================================
DEFAULT_INPUT_DIR = "/home/mariya/Data/diagzone/raw/personal_notes"
DEFAULT_OUTPUT_DIR = "/home/mariya/Data/diagzone/extracted_notes"


def extract_date_from_filename(filename: str) -> str:
    """
    Extract year and date from filename and return as YYYYMMDD format.
    Falls back to sanitized filename if no date found.

    Supports patterns like:
    - 2023-06-15_notes.pdf
    - notes_20230615.pdf
    - 2023_06_15.pdf
    - 15-06-2023.pdf
    """
    stem = Path(filename).stem

    patterns = [
        # YYYY-MM-DD or YYYY_MM_DD or YYYYMMDD
        (r'(\d{4})[-_]?(\d{2})[-_]?(\d{2})', lambda m: f"{m.group(1)}{m.group(2)}{m.group(3)}"),
        # DD-MM-YYYY or DD_MM_YYYY
        (r'(\d{2})[-_](\d{2})[-_](\d{4})', lambda m: f"{m.group(3)}{m.group(2)}{m.group(1)}"),
    ]

    for pattern, formatter in patterns:
        match = re.search(pattern, stem)
        if match:
            return formatter(match)

    # Fallback: use sanitized filename
    safe_name = re.sub(r'[^\w\-]', '_', stem)
    return safe_name


def main():
    # Parse command line arguments
    args = [a for a in sys.argv[1:] if not a.startswith('--')]

    # Get directories from args or use defaults
    input_dir = Path(args[0]) if len(args) > 0 else Path(DEFAULT_INPUT_DIR)
    output_dir = Path(args[1]) if len(args) > 1 else Path(DEFAULT_OUTPUT_DIR)

    if not input_dir.is_dir():
        print(f"Error: Input directory not found: {input_dir}")
        print("\nUsage: python extract_personal_notes.py <input_dir> <output_dir>")
        sys.exit(1)

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Extract Personal Notes (OCR)")
    print("=" * 60)
    print(f"\nInput:  {input_dir}")
    print(f"Output: {output_dir}")
    print(f"Method: OCR (Swedish+English)\n")

    # Initialize processor with OCR enabled
    processor = PDFProcessor(use_ocr=True)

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
            # Extract text using OCR
            journal = processor.extract_from_file(pdf_file)

            # Determine output filename from PDF filename
            output_name = extract_date_from_filename(pdf_file.name)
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
