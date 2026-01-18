from pathlib import Path
from journal_analyzer import JournalAnalyzer

# Configuration
JOURNALS_DIR = "/home/mariya/Data/diagzone/Journals 202306/Key (to print)"
SESSION_FILE = "/home/mariya/Data/diagzone/sessions/journals.session.json"

# Initialize analyzer with GitHub Models (free with Copilot!)
analyzer = JournalAnalyzer(llm_provider="github")

# Load all PDFs from the directory
journals_path = Path(JOURNALS_DIR)
pdf_files = sorted(journals_path.glob("*.pdf"))

print(f"Found {len(pdf_files)} journal PDFs in {JOURNALS_DIR}\n")

# Process each journal
for pdf_file in pdf_files:
    print(f"\n{'='*60}")
    print(f"Processing: {pdf_file.name}")
    print('='*60)

    try:
        # Load the journal
        journal = analyzer.load_journal(pdf_file)

        # Run analyses
        print("\n--- Extracting Symptoms ---")
        symptoms = analyzer.extract_symptoms()
        print(symptoms.content[:500] + "..." if len(symptoms.content) > 500 else symptoms.content)

        print("\n--- Analyzing Pain Patterns ---")
        pain = analyzer.analyze_pain_patterns()
        print(pain.content[:500] + "..." if len(pain.content) > 500 else pain.content)

        print("\n--- Generating Clinical Summary ---")
        summary = analyzer.generate_clinical_summary()
        print(summary.content[:500] + "..." if len(summary.content) > 500 else summary.content)

    except Exception as e:
        print(f"Error processing {pdf_file.name}: {e}")

# Save the session with all journals and analyses
print(f"\n{'='*60}")
print("Saving session...")
analyzer.save_session(SESSION_FILE)

# Summary
print(f"\nSession complete!")
print(f"  Journals processed: {len(analyzer.journals)}")
print(f"  Total analyses: {len(analyzer.analysis_history)}")
print(f"  Session saved to: {SESSION_FILE}")
