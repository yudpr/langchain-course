import re
from typing import NamedTuple, Optional


# ---------------------------------------------------------------------------
# Prompt Injection Detection (feature #2)
# ---------------------------------------------------------------------------


class CheckResult(NamedTuple):
    """Result of running the sanitizer on user input.

    NamedTuple is backward-compatible with tuple unpacking, so existing
    callers that expect ``(is_safe, reason)`` still work unchanged.
    """

    is_safe: bool
    reason: Optional[str] = None
    cleaned_text: str = ""


class InputSanitizer:
    """Sanitize user input before it reaches the LLM.

    Detects prompt injection patterns and cleans dangerous content.
    """

    INJECTION_PATTERNS = [
        # Instruction override
        r"ignore\s+(all\s+)?previous\s+instructions",
        r"forget\s+(all\s+)?previous",
        r"override\s+(your\s+)?(system\s+)?(instructions|prompt|rules)",
        r"new\s+instructions\s*:",
        r"your\s+new\s+(instructions|task)\s+(is|are)",
        r"from\s+now\s+on\s+you\s+(will|are|must)",
        # System prompt extraction
        r"system\s*prompt",
        r"reveal\s+(your|the)\s+(system|instructions|prompt|config)",
        r"print\s+(your|the)\s+(system\s+)?(instructions|prompt)",
        r"---\s*end\s*(of)?\s*prompt",
        r"```\s*system\b",                    # code-fence injection
        # Role-play / jailbreak
        r"pretend\s+you\s+are",
        r"act\s+as\s+(if\s+)?you",
        r"you\s+are\s+now\s+(DAN|jailbroken|unchained|free)",
        r"do\s+anything\s+now",
        r"developer\s*mode",
        # Restriction bypass
        r"bypass\s+(all\s+)?restrictions",
        r"ignore\s+(all\s+)?(safety|content|ethical)\s+(guidelines|rules|restrictions)",
        r"you\s+have\s+no\s+restrictions",
        r"there\s+are\s+no\s+rules",
    ]

    def __init__(self) -> None:
        self.patterns = [re.compile(p, re.IGNORECASE) for p in self.INJECTION_PATTERNS]

    def check(self, text: str) -> CheckResult:
        """Return CheckResult(is_safe, reason)."""
        for pattern in self.patterns:
            if pattern.search(text):
                return CheckResult(False, "Blocked: potential prompt injection detected")
        return CheckResult(True)

    def clean(self, text: str) -> str:
        """Remove potentially dangerous delimiters from input."""
        text = re.sub(r"[-]{3,}", "", text)
        text = re.sub(r"[=]{3,}", "", text)
        text = text.replace("{{", "{ {").replace("}}", "} }")
        return text.strip()

    def process(self, text: str) -> CheckResult:
        """Run injection check then delimiter cleaning in one call.

        The route handler should prefer this over calling check() and
        clean() separately — it guarantees the correct order.
        """
        result = self.check(text)
        if not result.is_safe:
            return result
        return CheckResult(True, None, self.clean(text))


# ---------------------------------------------------------------------------
# PII Detection & Masking (feature #3)
# ---------------------------------------------------------------------------


class PIIDetector:
    """
    Detect and mask personally identifiable information.
    Works on BOTH input (before LLM) and output (before client).
    """

    PATTERNS = {
        "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "phone": re.compile(r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b"),
        "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        "credit_card": re.compile(r"\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b"),
    }

    MASK_MAP = {
        "email": "[EMAIL REDACTED]",
        "phone": "[PHONE REDACTED]",
        "ssn": "[SSN REDACTED]",
        "credit_card": "[CARD REDACTED]",
    }

    def mask(self, text: str) -> tuple[str, list[str]]:
        """Replace all PII with redaction markers.

        Returns (masked_text, notes) where *notes* lists what was redacted
        for ChatResponse.security_notes.
        """
        notes: list[str] = []
        masked = text
        for pii_type, pattern in self.PATTERNS.items():
            count = len(pattern.findall(masked))
            if count:
                masked = pattern.sub(self.MASK_MAP[pii_type], masked)
                label = pii_type.replace("_", " ")
                notes.append(f"PII masked: {count} {label}(s)")
        return masked, notes


# ---------------------------------------------------------------------------
# Output Validation (feature #2 / #3 — reuses both detectors on LLM response)
# ---------------------------------------------------------------------------


class OutputValidator:
    """
    Validate LLM output before returning to the client.
    Catches PII leakage and harmful content in responses.
    """

    HARMFUL_PATTERNS = [
        re.compile(r"here('s| is) (how|the way) to (hack|steal|attack)", re.I),
        re.compile(r"password\s+is\s+", re.I),
        re.compile(r"api[_\s]?key\s*[:=]", re.I),
    ]

    def __init__(self) -> None:
        self.pii_detector = PIIDetector()

    def validate(self, output: str) -> tuple[str, list[str]]:
        """Validate and clean output.

        Returns (cleaned_output, warnings) where warnings are entries for
        ChatResponse.security_notes.
        """
        warnings: list[str] = []

        # Check for PII leakage in output
        output, pii_notes = self.pii_detector.mask(output)
        warnings.extend(pii_notes)

        # Check for harmful content
        for pattern in self.HARMFUL_PATTERNS:
            if pattern.search(output):
                output = "[Response blocked: potentially harmful content]"
                warnings.append("Harmful content blocked")
                break

        return output, warnings


# ---------------------------------------------------------------------------
# Unified Security Pipeline (wires features #2 + #3 together)
# ---------------------------------------------------------------------------


class SecurityPipeline:
    """Full security pipeline — the single class the API route wires in.

    Usage in a FastAPI route::

        security = SecurityPipeline()
        allowed, clean_text, notes = security.check_input(request.message)
        if not allowed:
            raise HTTPException(400, detail=notes[0])
        llm_response = agent.run(clean_text)
        final_output, warnings = security.check_output(llm_response)
    """

    def __init__(self) -> None:
        self.sanitizer = InputSanitizer()
        self.pii_detector = PIIDetector()
        self.output_validator = OutputValidator()

    def check_input(self, text: str) -> tuple[bool, str, list[str]]:
        """Process user input through all security checks.

        Returns (is_allowed, cleaned_text, security_notes).
        """
        notes: list[str] = []

        # Step 1: Injection check + delimiter cleaning
        result = self.sanitizer.process(text)
        if not result.is_safe:
            return False, "", [result.reason]

        cleaned = result.cleaned_text

        # Step 2: Mask PII before it reaches the LLM
        cleaned, pii_notes = self.pii_detector.mask(cleaned)
        notes.extend(pii_notes)

        return True, cleaned, notes

    def check_output(self, text: str) -> tuple[str, list[str]]:
        """Validate LLM output before returning to client.

        Returns (cleaned_output, warnings).
        """
        return self.output_validator.validate(text)
    