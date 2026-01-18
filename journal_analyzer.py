"""
Journal Analyzer - Process medical journals and query LLM for insights

This is the main orchestrator that combines PDF extraction with LLM analysis.
"""

from dataclasses import dataclass, field, asdict
from pathlib import Path
from datetime import datetime
import json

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

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization"""
        return {
            "journal_filename": self.journal_filename,
            "analysis_type": self.analysis_type,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
            "tokens_used": self.tokens_used
        }

    @classmethod
    def from_dict(cls, data: dict) -> "AnalysisResult":
        """Create from dictionary"""
        return cls(
            journal_filename=data["journal_filename"],
            analysis_type=data["analysis_type"],
            content=data["content"],
            timestamp=datetime.fromisoformat(data["timestamp"]),
            tokens_used=data.get("tokens_used")
        )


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
        # Support multiple journals per session
        self.journals: dict[str, ExtractedJournal] = {}  # filename -> journal
        self.current_journal: ExtractedJournal | None = None
        self.analysis_history: list[AnalysisResult] = []
        # Token tracking for cost estimation
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0

    def get_cost_estimate(self, provider: str = "anthropic") -> dict:
        """
        Get estimated cost based on tokens used.
        
        Returns dict with input_tokens, output_tokens, and estimated_cost.
        """
        # Pricing per million tokens (as of 2024)
        pricing = {
            "anthropic": {"input": 3.0, "output": 15.0},  # Claude Sonnet
            "openai": {"input": 10.0, "output": 30.0},    # GPT-4 Turbo
            "github": {"input": 0.0, "output": 0.0},      # Free with Copilot
        }
        
        rates = pricing.get(provider, pricing["anthropic"])
        
        input_cost = (self.total_input_tokens / 1_000_000) * rates["input"]
        output_cost = (self.total_output_tokens / 1_000_000) * rates["output"]
        
        return {
            "input_tokens": self.total_input_tokens,
            "output_tokens": self.total_output_tokens,
            "total_tokens": self.total_input_tokens + self.total_output_tokens,
            "estimated_cost_usd": round(input_cost + output_cost, 4),
            "provider": provider,
        }

    def print_usage(self):
        """Print token usage and cost estimate."""
        stats = self.get_cost_estimate()
        print(f"\n--- Token Usage ---")
        print(f"  Input tokens:  {stats['input_tokens']:,}")
        print(f"  Output tokens: {stats['output_tokens']:,}")
        print(f"  Total tokens:  {stats['total_tokens']:,}")
        print(f"  Est. cost (Anthropic): ${stats['estimated_cost_usd']:.4f}")

    def _track_tokens(self, usage: dict | None):
        """Track token usage from an LLM response."""
        if usage:
            self.total_input_tokens += usage.get("input_tokens", 0)
            self.total_output_tokens += usage.get("output_tokens", 0)

    def save_session(self, filepath: str | Path) -> None:
        """
        Save the current session to a JSON file.

        Saves:
        - All loaded journals
        - Current journal selection
        - Conversation history
        - All analysis results from this session

        Args:
            filepath: Path to save the session file
        """
        filepath = Path(filepath)

        if not self.journals:
            raise ValueError("No journals loaded. Nothing to save.")

        # Serialize all journals
        journals_data = {}
        for filename, journal in self.journals.items():
            journals_data[filename] = {
                "filename": journal.filename,
                "raw_text": journal.raw_text,
                "pages": journal.pages,
                "metadata": journal.metadata,
            }

        session_data = {
            "saved_at": datetime.now().isoformat(),
            "journals": journals_data,
            "current_journal_filename": self.current_journal.filename if self.current_journal else None,
            "conversation_history": self.conversation_history,
            "analysis_history": [a.to_dict() for a in self.analysis_history],
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
        }

        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(session_data, f, indent=2, ensure_ascii=False)

        print(f"Session saved to: {filepath}")
        print(f"  Journals: {len(self.journals)}")
        print(f"  Analyses: {len(self.analysis_history)}")

    def load_session(self, filepath: str | Path) -> dict[str, ExtractedJournal]:
        """
        Load a previously saved session.

        Restores:
        - All journals
        - Current journal selection
        - Conversation history (for follow-up questions)
        - Analysis history

        Args:
            filepath: Path to the session file

        Returns:
            Dictionary of all restored journals
        """
        filepath = Path(filepath)

        if not filepath.exists():
            raise FileNotFoundError(f"Session file not found: {filepath}")

        with open(filepath, "r", encoding="utf-8") as f:
            session_data = json.load(f)

        # Handle both old (single journal) and new (multiple journals) format
        if "journals" in session_data:
            # New format: multiple journals
            self.journals = {}
            for filename, journal_data in session_data["journals"].items():
                self.journals[filename] = ExtractedJournal(
                    filename=journal_data["filename"],
                    raw_text=journal_data["raw_text"],
                    pages=journal_data["pages"],
                    metadata=journal_data.get("metadata", {}),
                )
            # Restore current journal selection
            current_filename = session_data.get("current_journal_filename")
            if current_filename and current_filename in self.journals:
                self.current_journal = self.journals[current_filename]
            elif self.journals:
                self.current_journal = list(self.journals.values())[-1]
        else:
            # Old format: single journal (backward compatibility)
            journal_data = session_data["journal"]
            journal = ExtractedJournal(
                filename=journal_data["filename"],
                raw_text=journal_data["raw_text"],
                pages=journal_data["pages"],
                metadata=journal_data.get("metadata", {}),
            )
            self.journals = {journal.filename: journal}
            self.current_journal = journal

        # Restore conversation history
        self.conversation_history = session_data.get("conversation_history", [])

        # Restore analysis history
        self.analysis_history = [
            AnalysisResult.from_dict(a)
            for a in session_data.get("analysis_history", [])
        ]

        # Restore token counts
        self.total_input_tokens = session_data.get("total_input_tokens", 0)
        self.total_output_tokens = session_data.get("total_output_tokens", 0)

        print(f"Session loaded from: {filepath}")
        print(f"  Journals: {len(self.journals)}")
        for name in self.journals:
            marker = " (current)" if self.current_journal and name == self.current_journal.filename else ""
            print(f"    - {name}{marker}")
        print(f"  Conversation turns: {len(self.conversation_history)}")
        print(f"  Past analyses: {len(self.analysis_history)}")
        if self.total_input_tokens > 0:
            print(f"  Tokens used: {self.total_input_tokens + self.total_output_tokens:,}")

        return self.journals

    def list_sessions(self, directory: str | Path = ".") -> list[Path]:
        """List all session files in a directory."""
        directory = Path(directory)
        sessions = sorted(directory.glob("*.session.json"))
        for s in sessions:
            print(f"  {s.name}")
        return sessions

    def load_journal(self, pdf_path: str | Path) -> ExtractedJournal:
        """
        Load and extract text from a journal PDF.

        Adds the journal to the session (doesn't replace existing journals).
        Sets it as the current journal for analysis.

        Args:
            pdf_path: Path to the PDF file

        Returns:
            ExtractedJournal object
        """
        journal = self.pdf_processor.extract_from_file(pdf_path)
        self.journals[journal.filename] = journal
        self.current_journal = journal
        print(f"Loaded: {journal.filename}")
        print(f"  Pages: {journal.page_count}")
        print(f"  Total journals in session: {len(self.journals)}")
        return journal

    def select_journal(self, filename: str) -> ExtractedJournal:
        """
        Select a journal by filename to set as current.

        Args:
            filename: The filename of the journal to select

        Returns:
            The selected journal
        """
        # Try exact match first
        if filename in self.journals:
            self.current_journal = self.journals[filename]
            print(f"Selected: {filename}")
            return self.current_journal

        # Try partial match
        matches = [f for f in self.journals if filename in f]
        if len(matches) == 1:
            self.current_journal = self.journals[matches[0]]
            print(f"Selected: {matches[0]}")
            return self.current_journal
        elif len(matches) > 1:
            raise ValueError(f"Ambiguous filename '{filename}'. Matches: {matches}")
        else:
            raise ValueError(f"Journal not found: {filename}. Available: {list(self.journals.keys())}")

    def list_journals(self) -> list[str]:
        """List all journals in the current session."""
        print(f"Journals in session ({len(self.journals)}):")
        for name, journal in self.journals.items():
            marker = " (current)" if self.current_journal and name == self.current_journal.filename else ""
            print(f"  - {name}{marker} ({journal.page_count} pages, {journal.word_count} words)")
        return list(self.journals.keys())

    def get_analyses_for_journal(self, filename: str | None = None) -> list[AnalysisResult]:
        """Get all analyses for a specific journal."""
        filename = filename or (self.current_journal.filename if self.current_journal else None)
        if not filename:
            raise ValueError("No journal specified and no current journal set.")
        return [a for a in self.analysis_history if a.journal_filename == filename]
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
        self._track_tokens(response.usage)

        result = AnalysisResult(
            journal_filename=journal.filename,
            analysis_type="symptom_extraction",
            content=response.content,
            tokens_used=response.usage
        )
        self.analysis_history.append(result)
        return result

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
        self._track_tokens(response.usage)

        result = AnalysisResult(
            journal_filename=journal.filename,
            analysis_type="pain_pattern_analysis",
            content=response.content,
            tokens_used=response.usage
        )
        self.analysis_history.append(result)
        return result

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
        self._track_tokens(response.usage)

        result = AnalysisResult(
            journal_filename=journal.filename,
            analysis_type="clinical_summary",
            content=response.content,
            tokens_used=response.usage
        )
        self.analysis_history.append(result)
        return result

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
        self._track_tokens(response.usage)

        # Add response to history
        self.conversation_history.append({"role": "assistant", "content": response.content})

        result = AnalysisResult(
            journal_filename=journal.filename,
            analysis_type="custom_question",
            content=response.content,
            tokens_used=response.usage
        )
        self.analysis_history.append(result)
        return result

    def get_combined_journal_text(self) -> str:
        """Combine all journal entries into a single text for meta-analysis."""
        if not self.journals:
            raise ValueError("No journals loaded.")

        sections = []
        for filename in sorted(self.journals.keys()):
            journal = self.journals[filename]
            sections.append(f"=== JOURNAL: {filename} ===\n{journal.raw_text}")

        return "\n\n".join(sections)

    def meta_analyze(self, question: str) -> AnalysisResult:
        """
        Ask a question across ALL journal entries.

        Use this for longitudinal analysis, pattern recognition across time,
        and integrating information from multiple entries.

        Args:
            question: Question to ask about all journals combined

        Returns:
            AnalysisResult with meta-analysis
        """
        if not self.journals:
            raise ValueError("No journals loaded.")

        combined_text = self.get_combined_journal_text()

        # Build context message if this is first meta-analysis question
        if not self.conversation_history:
            context_msg = f"""I'm going to share multiple patient journal entries spanning different dates.
Please analyze them as a complete medical history, looking for patterns, progression,
and connections across entries.

{combined_text}

---
I'll now ask questions about this complete journal history."""
            self.conversation_history.append({"role": "user", "content": context_msg})
            self.conversation_history.append({
                "role": "assistant",
                "content": f"I've reviewed all {len(self.journals)} journal entries. I can see the progression over time. Please ask your questions about the complete medical history."
            })

        # Add the new question
        self.conversation_history.append({"role": "user", "content": question})

        # Get response
        response = self.llm.chat(self.conversation_history, self.MEDICAL_SYSTEM_PROMPT)
        self._track_tokens(response.usage)

        # Add response to history
        self.conversation_history.append({"role": "assistant", "content": response.content})

        result = AnalysisResult(
            journal_filename="[ALL JOURNALS]",
            analysis_type="meta_analysis",
            content=response.content,
            tokens_used=response.usage
        )
        self.analysis_history.append(result)
        return result

    def generate_longitudinal_summary(self) -> AnalysisResult:
        """
        Generate a comprehensive summary across all journal entries.

        Analyzes patterns, progression, and key findings across the entire history.
        """
        if not self.journals:
            raise ValueError("No journals loaded.")

        combined_text = self.get_combined_journal_text()

        prompt = f"""Analyze these patient journal entries as a complete medical history.

{combined_text}

Generate a comprehensive longitudinal analysis:

**OVERVIEW**:
- Date range covered
- Number of entries analyzed
- Primary health concerns identified

**SYMPTOM PROGRESSION**:
- How symptoms have evolved over time
- New symptoms that emerged
- Symptoms that resolved or improved

**PAIN PATTERN ANALYSIS**:
- Locations and how they've changed
- Intensity trends over time
- Identified triggers and relieving factors

**KEY PATTERNS IDENTIFIED**:
- Correlations between symptoms
- Temporal patterns (time of day, week, activities)
- Potential cause-effect relationships

**TREATMENT RESPONSE**:
- Medications/treatments mentioned
- Their apparent effectiveness
- Side effects noted

**DIFFERENTIAL DIAGNOSIS CONSIDERATIONS**:
- Conditions consistent with the pattern
- Conditions that should be ruled out
- Rationale for each

**RECOMMENDATIONS**:
- Suggested diagnostic workup
- Areas needing clarification
- Questions for healthcare provider

**SUMMARY FOR PROVIDER**:
- Key points for clinical decision-making
- Urgent concerns if any"""

        response = self.llm.complete(prompt, self.MEDICAL_SYSTEM_PROMPT)
        self._track_tokens(response.usage)

        result = AnalysisResult(
            journal_filename="[ALL JOURNALS]",
            analysis_type="longitudinal_summary",
            content=response.content,
            tokens_used=response.usage
        )
        self.analysis_history.append(result)
        return result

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
