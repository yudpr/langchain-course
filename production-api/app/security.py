import re
from typing import NamedTuple, Optional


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