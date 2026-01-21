"""
Text Analyzer - Analyze combined journal text files with LLM

A simplified analyzer that works with pre-extracted text files.
"""

from dataclasses import dataclass, field
from pathlib import Path
from datetime import datetime
import json

from .llm_client import create_llm_client, BaseLLMClient, LLMResponse


@dataclass
class AnalysisResult:
    """Result of text analysis"""
    source_file: str
    analysis_type: str
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    tokens_used: dict | None = None

    def to_dict(self) -> dict:
        return {
            "source_file": self.source_file,
            "analysis_type": self.analysis_type,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
            "tokens_used": self.tokens_used
        }

    @classmethod
    def from_dict(cls, data: dict) -> "AnalysisResult":
        return cls(
            source_file=data["source_file"],
            analysis_type=data["analysis_type"],
            content=data["content"],
            timestamp=datetime.fromisoformat(data["timestamp"]),
            tokens_used=data.get("tokens_used")
        )


class TextAnalyzer:
    """
    Analyzes combined journal text files using LLM.

    Workflow:
    1. Load a combined text file (created by extract_directory_to_text_file)
    2. Run longitudinal analysis
    3. Ask follow-up questions
    """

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
        llm_provider: str = "github",
        llm_model: str | None = None,
    ):
        """
        Initialize the analyzer.

        Args:
            llm_provider: "anthropic", "openai", or "github"
            llm_model: Specific model to use
        """
        kwargs = {}
        if llm_model:
            kwargs["model"] = llm_model
        self.llm = create_llm_client(llm_provider, **kwargs)
        self.llm_provider = llm_provider

        # State
        self.text_file_path: Path | None = None
        self.text_content: str = ""
        self.conversation_history: list[dict] = []
        self.analysis_history: list[AnalysisResult] = []

        # Token tracking
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0

    def load_text_file(self, filepath: str | Path) -> str:
        """
        Load a combined journal text file.

        Args:
            filepath: Path to the text file

        Returns:
            The text content
        """
        filepath = Path(filepath)

        if not filepath.exists():
            raise FileNotFoundError(f"Text file not found: {filepath}")

        with open(filepath, "r", encoding="utf-8") as f:
            self.text_content = f.read()

        self.text_file_path = filepath
        self.conversation_history = []  # Reset for new file

        # Count entries (rough estimate based on delimiter)
        entry_count = self.text_content.count("JOURNAL ENTRY:")

        print(f"Loaded: {filepath.name}")
        print(f"  Characters: {len(self.text_content):,}")
        print(f"  Estimated entries: {entry_count}")

        return self.text_content

    def _track_tokens(self, usage: dict | None):
        """Track token usage from an LLM response."""
        if usage:
            self.total_input_tokens += usage.get("input_tokens", 0)
            self.total_output_tokens += usage.get("output_tokens", 0)

    def get_cost_estimate(self) -> dict:
        """Get estimated cost based on tokens used."""
        pricing = {
            "anthropic": {"input": 3.0, "output": 15.0},
            "openai": {"input": 10.0, "output": 30.0},
            "github": {"input": 0.0, "output": 0.0},
        }

        rates = pricing.get(self.llm_provider, pricing["anthropic"])

        input_cost = (self.total_input_tokens / 1_000_000) * rates["input"]
        output_cost = (self.total_output_tokens / 1_000_000) * rates["output"]

        return {
            "input_tokens": self.total_input_tokens,
            "output_tokens": self.total_output_tokens,
            "total_tokens": self.total_input_tokens + self.total_output_tokens,
            "estimated_cost_usd": round(input_cost + output_cost, 4),
            "provider": self.llm_provider,
        }

    def print_usage(self):
        """Print token usage and cost estimate."""
        stats = self.get_cost_estimate()
        print(f"\n--- Token Usage ---")
        print(f"  Input tokens:  {stats['input_tokens']:,}")
        print(f"  Output tokens: {stats['output_tokens']:,}")
        print(f"  Total tokens:  {stats['total_tokens']:,}")
        print(f"  Est. cost ({stats['provider']}): ${stats['estimated_cost_usd']:.4f}")

    def analyze_longitudinal(self) -> AnalysisResult:
        """
        Generate comprehensive longitudinal analysis of all journal entries.

        Returns:
            AnalysisResult with the analysis
        """
        if not self.text_content:
            raise ValueError("No text file loaded. Call load_text_file() first.")

        prompt = f"""Analyze these patient journal entries as a complete medical history.

{self.text_content}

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
            source_file=str(self.text_file_path),
            analysis_type="longitudinal_analysis",
            content=response.content,
            tokens_used=response.usage
        )
        self.analysis_history.append(result)

        # Initialize conversation with context for follow-ups
        self.conversation_history = [
            {
                "role": "user",
                "content": f"I've shared patient journal entries for analysis. Here's what you found:\n\n{response.content}\n\nI'll ask follow-up questions."
            },
            {
                "role": "assistant",
                "content": "I've completed the longitudinal analysis. Feel free to ask any follow-up questions about the patient's medical history, symptoms, patterns, or any specific concerns."
            }
        ]

        return result

    def ask(self, question: str) -> AnalysisResult:
        """
        Ask a follow-up question about the journal entries.

        Args:
            question: Your question about the medical history

        Returns:
            AnalysisResult with the response
        """
        if not self.text_content:
            raise ValueError("No text file loaded. Call load_text_file() first.")

        # If no conversation yet, initialize with the text content
        if not self.conversation_history:
            self.conversation_history = [
                {
                    "role": "user",
                    "content": f"""I'm sharing patient journal entries for analysis.

{self.text_content}

I'll ask questions about this medical history."""
                },
                {
                    "role": "assistant",
                    "content": "I've reviewed all the journal entries. I can see the patient's medical history over time. Please ask your questions."
                }
            ]

        # Add the question
        self.conversation_history.append({"role": "user", "content": question})

        # Get response
        response = self.llm.chat(self.conversation_history, self.MEDICAL_SYSTEM_PROMPT)
        self._track_tokens(response.usage)

        # Add to history
        self.conversation_history.append({"role": "assistant", "content": response.content})

        result = AnalysisResult(
            source_file=str(self.text_file_path),
            analysis_type="follow_up_question",
            content=response.content,
            tokens_used=response.usage
        )
        self.analysis_history.append(result)

        return result

    def save_session(self, filepath: str | Path) -> None:
        """Save session state to JSON file."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        session_data = {
            "saved_at": datetime.now().isoformat(),
            "text_file_path": str(self.text_file_path) if self.text_file_path else None,
            "text_content": self.text_content,
            "conversation_history": self.conversation_history,
            "analysis_history": [a.to_dict() for a in self.analysis_history],
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
        }

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(session_data, f, indent=2, ensure_ascii=False)

        print(f"Session saved to: {filepath}")

    def load_session(self, filepath: str | Path) -> None:
        """Load session state from JSON file."""
        filepath = Path(filepath)

        if not filepath.exists():
            raise FileNotFoundError(f"Session file not found: {filepath}")

        with open(filepath, "r", encoding="utf-8") as f:
            session_data = json.load(f)

        self.text_file_path = Path(session_data["text_file_path"]) if session_data.get("text_file_path") else None
        self.text_content = session_data.get("text_content", "")
        self.conversation_history = session_data.get("conversation_history", [])
        self.analysis_history = [
            AnalysisResult.from_dict(a) for a in session_data.get("analysis_history", [])
        ]
        self.total_input_tokens = session_data.get("total_input_tokens", 0)
        self.total_output_tokens = session_data.get("total_output_tokens", 0)

        print(f"Session loaded from: {filepath}")
        print(f"  Source file: {self.text_file_path}")
        print(f"  Conversation turns: {len(self.conversation_history)}")
        print(f"  Past analyses: {len(self.analysis_history)}")
