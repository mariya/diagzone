"""
Journal Analyzer - Process medical journals and query LLM for insights

This is the main orchestrator that combines PDF extraction with LLM analysis.
"""

from dataclasses import dataclass, field
from pathlib import Path
from datetime import datetime

from pdf_processor import PDFProcessor, ExtractedJournal
from llm_client import create_llm_client, BaseLLMClient, LLMResponse


@dataclass
class AnalysisResult:
    """Result of journal analysis"""
    journal_filename: str
    analysis_type: str
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    tokens_used: dict | None = None


class JournalAnalyzer:
    """
    Analyzes medical journal entries using LLM.

    Combines PDF text extraction with structured prompts for medical analysis.
    """

    # System prompt for medical journal analysis
    MEDICAL_SYSTEM_PROMPT = """You are a medical analysis assistant helping to process patient journal entries.
Your role is to:
1. Extract relevant medical information from journal text
2. Identify symptoms, pain patterns, and health concerns
3. Organize information in a structured, clinical format
4. Flag any concerning symptoms that may need immediate attention

Important notes:
- This is for informational purposes and decision support only
- Always recommend professional medical consultation for diagnosis
- Be thorough but concise in your analysis
- Use medical terminology appropriately while remaining understandable"""

    def __init__(
        self,
        llm_provider: str = "anthropic",
        llm_model: str | None = None,
        use_pdfplumber: bool = False
    ):
        """
        Initialize the analyzer.

        Args:
            llm_provider: "anthropic" or "openai"
            llm_model: Specific model to use (defaults to provider's best)
            use_pdfplumber: Use pdfplumber for PDF extraction
        """
        # Set up LLM client
        kwargs = {}
        if llm_model:
            kwargs["model"] = llm_model
        self.llm = create_llm_client(llm_provider, **kwargs)

        # Set up PDF processor
        self.pdf_processor = PDFProcessor(use_pdfplumber=use_pdfplumber)

        # Store conversation history for follow-up questions
        self.conversation_history: list[dict] = []
        self.current_journal: ExtractedJournal | None = None

    def load_journal(self, pdf_path: str | Path) -> ExtractedJournal:
        """
        Load and extract text from a journal PDF.

        Args:
            pdf_path: Path to the PDF file

        Returns:
            ExtractedJournal object
        """
        self.current_journal = self.pdf_processor.extract_from_file(pdf_path)
        self.conversation_history = []  # Reset conversation for new journal
        print(f"Loaded: {self.current_journal.filename}")
        print(f"  Pages: {self.current_journal.page_count}")
        print(f"  Words: {self.current_journal.word_count}")
        return self.current_journal

    def extract_symptoms(self, journal: ExtractedJournal | None = None) -> AnalysisResult:
        """
        Extract symptoms and health concerns from journal.

        Args:
            journal: Journal to analyze (uses current if not provided)
        """
        journal = journal or self.current_journal
        if not journal:
            raise ValueError("No journal loaded. Call load_journal() first.")

        prompt = f"""Analyze this patient journal entry and extract all symptoms and health concerns.

JOURNAL ENTRY:
{journal.raw_text}

Please provide:
1. **Reported Symptoms**: List each symptom with:
   - Description
   - Severity (if mentioned)
   - Duration
   - Frequency

2. **Pain Assessment** (if applicable):
   - Location(s)
   - Character (sharp, dull, burning, etc.)
   - Intensity (scale 1-10 if mentioned)
   - Aggravating factors
   - Relieving factors

3. **Associated Symptoms**: Related symptoms that may be connected

4. **Timeline**: Chronological progression of symptoms

5. **Flags**: Any symptoms requiring urgent attention"""

        response = self.llm.complete(prompt, self.MEDICAL_SYSTEM_PROMPT)

        return AnalysisResult(
            journal_filename=journal.filename,
            analysis_type="symptom_extraction",
            content=response.content,
            tokens_used=response.usage
        )

    def analyze_pain_patterns(self, journal: ExtractedJournal | None = None) -> AnalysisResult:
        """
        Analyze pain patterns specifically.
        """
        journal = journal or self.current_journal
        if not journal:
            raise ValueError("No journal loaded. Call load_journal() first.")

        prompt = f"""Analyze this journal for pain patterns and characteristics.

JOURNAL ENTRY:
{journal.raw_text}

Provide a detailed pain analysis:

1. **Pain Locations**: Map all mentioned pain sites

2. **Pain Characteristics**:
   - Type/Quality (nociceptive, neuropathic, or mixed features)
   - Temporal pattern (constant, intermittent, episodic)
   - Diurnal variation (morning, evening, night patterns)

3. **Functional Impact**:
   - Activities affected
   - Sleep impact
   - Mobility limitations

4. **Pattern Recognition**:
   - Triggers identified
   - Relief measures and effectiveness
   - Progression over time

5. **Clinical Correlations**:
   - Patterns suggestive of specific conditions
   - Recommended areas for further investigation"""

        response = self.llm.complete(prompt, self.MEDICAL_SYSTEM_PROMPT)

        return AnalysisResult(
            journal_filename=journal.filename,
            analysis_type="pain_pattern_analysis",
            content=response.content,
            tokens_used=response.usage
        )

    def generate_clinical_summary(self, journal: ExtractedJournal | None = None) -> AnalysisResult:
        """
        Generate a clinical summary suitable for healthcare provider review.
        """
        journal = journal or self.current_journal
        if not journal:
            raise ValueError("No journal loaded. Call load_journal() first.")

        prompt = f"""Create a clinical summary from this patient journal entry.

JOURNAL ENTRY:
{journal.raw_text}

Generate a professional clinical summary including:

**CHIEF COMPLAINT**:
[Primary concern in patient's words]

**HISTORY OF PRESENT ILLNESS**:
[Chronological narrative of symptoms]

**REVIEW OF SYSTEMS**:
[Organized by body system]

**FUNCTIONAL STATUS**:
[Impact on daily activities]

**PATIENT CONCERNS**:
[Specific worries or questions mentioned]

**SUMMARY FOR PROVIDER**:
[Key points for clinical decision-making]"""

        response = self.llm.complete(prompt, self.MEDICAL_SYSTEM_PROMPT)

        return AnalysisResult(
            journal_filename=journal.filename,
            analysis_type="clinical_summary",
            content=response.content,
            tokens_used=response.usage
        )

    def ask_question(self, question: str, journal: ExtractedJournal | None = None) -> AnalysisResult:
        """
        Ask a custom question about the journal.

        Maintains conversation history for follow-up questions.
        """
        journal = journal or self.current_journal
        if not journal:
            raise ValueError("No journal loaded. Call load_journal() first.")

        # Build context message if this is first question
        if not self.conversation_history:
            context_msg = f"""I'm going to share a patient journal entry for analysis.
Please help me understand the medical information in it.

JOURNAL ENTRY:
{journal.raw_text}

---
I'll now ask questions about this journal."""
            self.conversation_history.append({"role": "user", "content": context_msg})
            self.conversation_history.append({
                "role": "assistant",
                "content": "I've reviewed the journal entry. Please ask your questions."
            })

        # Add the new question
        self.conversation_history.append({"role": "user", "content": question})

        # Get response
        response = self.llm.chat(self.conversation_history, self.MEDICAL_SYSTEM_PROMPT)

        # Add response to history
        self.conversation_history.append({"role": "assistant", "content": response.content})

        return AnalysisResult(
            journal_filename=journal.filename,
            analysis_type="custom_question",
            content=response.content,
            tokens_used=response.usage
        )

    def batch_analyze(self, pdf_directory: str | Path) -> list[AnalysisResult]:
        """
        Analyze all PDFs in a directory.

        Args:
            pdf_directory: Path to directory containing journal PDFs

        Returns:
            List of clinical summaries for each journal
        """
        journals = self.pdf_processor.extract_from_directory(pdf_directory)
        results = []

        for journal in journals:
            print(f"\nAnalyzing: {journal.filename}...")
            try:
                result = self.generate_clinical_summary(journal)
                results.append(result)
                print(f"  ✓ Complete")
            except Exception as e:
                print(f"  ✗ Error: {e}")

        return results


# =============================================================================
# Example Usage
# =============================================================================

def main():
    """Example usage of the JournalAnalyzer"""

    # Initialize the analyzer
    # Option 1: Use Anthropic Claude (recommended)
    analyzer = JournalAnalyzer(llm_provider="anthropic")

    # Option 2: Use OpenAI GPT-4
    # analyzer = JournalAnalyzer(llm_provider="openai", llm_model="gpt-4-turbo-preview")

    # Load a journal PDF
    # journal = analyzer.load_journal("path/to/journal.pdf")

    # Run different analyses
    # symptoms = analyzer.extract_symptoms()
    # print(symptoms.content)

    # pain_analysis = analyzer.analyze_pain_patterns()
    # print(pain_analysis.content)

    # summary = analyzer.generate_clinical_summary()
    # print(summary.content)

    # Ask custom questions
    # answer = analyzer.ask_question("What medications are mentioned?")
    # print(answer.content)

    # Follow-up question (maintains context)
    # answer2 = analyzer.ask_question("Are there any drug interactions I should be aware of?")
    # print(answer2.content)

    print("JournalAnalyzer ready. See main() for usage examples.")


if __name__ == "__main__":
    main()
