import re
import string
from collections.abc import Iterable

DEFAULT_VALID_LETTERS = list(string.ascii_uppercase[:10])

_REFUSAL_RE = re.compile(
    r"\b(?:"
    r"i\s+(?:do\s+not|don't)\s+know"
    r"|i\s+(?:do\s+not|don't)\s+(?:understand|know\s+how)"
    r"|i\s+(?:cannot|can\s+not|can't)\s+(?:solve|answer|determine|say|tell|verify|confirm|provide)"
    r"|i\s+(?:am|'m)\s+(?:unable|not\s+able)\s+to\s+(?:solve|answer|determine|say|tell)"
    r"|i\s+(?:am|'m)\s+(?:not\s+sure|unsure|uncertain)"
    r"|(?:have|has)\s+no\s+(?:idea|clue)"
    r"|(?:cannot|can't|unable\s+to)\s+be\s+determined"
    r"|insufficient\s+information"
    r")\b",
    re.IGNORECASE,
)

_EXPLICIT_OVERRIDE_AFTER_REFUSAL_RE = re.compile(
    r"(?i:\b(?:but|however|still|nevertheless)\b[^.!?]*"
    r"\b(?:final\s+)?(?:answer|option|choice)\s*(?:is|:)\s*)([A-Z])\b"
)

_DOMAIN_LETTER_PREFIXES = frozenset(
    {
        "vitamin",
        "vitamins",
        "grade",
        "type",
        "class",
        "group",
        "phase",
        "factor",
        "hepatitis",
        "blood",
        "level",
        "tier",
        "category",
        "series",
        "part",
        "section",
        "appendix",
        "table",
        "figure",
        "step",
        "model",
        "version",
        "band",
        "zone",
        "region",
        "stage",
        "mode",
        "plan",
        "form",
        "strain",
        "subtype",
        "variant",
        "channel",
        "port",
        "axis",
        "node",
        "point",
        "line",
        "angle",
        "side",
        "vertex",
        "cell",
        "cells",
        "protein",
        "receptor",
        "gene",
        "chromosome",
        "orbital",
        "shell",
        "spectrum",
        "wave",
        "ray",
        "rays",
    }
)

_ALLOWED_FOLLOWING_WORDS = frozenset(
    {
        "is",
        "was",
        "are",
        "were",
        "would",
        "could",
        "should",
        "must",
        "can",
        "may",
        "might",
        "looks",
        "seems",
        "appears",
        "matches",
        "corresponds",
        "gives",
        "has",
        "and",
        "or",
        "but",
        "as",
        "because",
        "since",
        "for",
        "if",
        "then",
        "here",
        "only",
        "too",
        "also",
        "instead",
        "by",
        "in",
        "on",
        "to",
        "with",
        "over",
    }
)

_OPTION_ENUMERATION_RE = re.compile(
    r"\b[A-Z](?:\s*,\s*[A-Z]){1,}(?:\s*,?\s*(?:and|or)\s+[A-Z])?\b" r"|\b[A-Z]\s*,\s*[A-Z]\s*,?\s*(?:and|or)\s+[A-Z]\b"
)


def _is_refusal(text: str) -> bool:
    """Return True when the reply declines to answer without stating a final choice."""
    if not text or not _REFUSAL_RE.search(text):
        return False
    return _EXPLICIT_OVERRIDE_AFTER_REFUSAL_RE.search(text) is None


def _extract_standalone_letter(text: str, valid_letters: set[str]) -> str | None:
    """Return the last standalone valid capital letter that is not a domain label or list item."""
    enum_spans = [
        m.span() for m in _OPTION_ENUMERATION_RE.finditer(text) if len(re.findall(r"\b[A-Z]\b", m.group(0))) >= 3
    ]

    matches = list(re.finditer(r"\b([A-Z])\b", text))
    for match in reversed(matches):
        letter = match.group(1).upper()
        if letter not in valid_letters:
            continue

        if any(start <= match.start() and match.end() <= end for start, end in enum_spans):
            continue

        prefix = text[: match.start()]
        suffix = text[match.end() :]

        prev_word = re.search(r"([A-Za-z]+)\s+$", prefix)
        if prev_word and prev_word.group(1).lower() in _DOMAIN_LETTER_PREFIXES:
            continue

        next_word = re.match(r"\s+([a-z]{2,})\b", suffix)
        if next_word and next_word.group(1) not in _ALLOWED_FOLLOWING_WORDS:
            continue

        return letter

    return None


def _strip_chain_of_thought(text: str) -> str:
    if not text:
        return ""

    if "</think>" in text:
        return text.rsplit("</think>", 1)[-1]

    return text


def _normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _extract_letter_from_response(response: str, valid_letters: Iterable[str]) -> str | None:
    """
    Best-effort extraction of the selected option letter from the model response.
    """
    if not response:
        return None

    text = _strip_chain_of_thought(response)
    patterns = [
        r"(?:answer|option|choice)\s*(?:is|:)?\s*([A-Z])",
        r"([A-Z])\s*(?:is\s*(?:the)?\s*correct)",
        r"final\s*(?:answer|option)\s*(?:is|:)?\s*([A-Z])",
    ]

    valid_letters = {letter.upper() for letter in valid_letters}
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            letter = match.group(1).upper()
            if letter in valid_letters:
                return letter

    # Fallback: last standalone capital letter that is valid and not a domain modifier.
    return _extract_standalone_letter(text, valid_letters)


def compute_gpqa_reward(response: str, label, metadata: dict | None = None) -> float:
    """Rule-based scorer for GPQA-style multiple-choice evaluation."""
    if response is None:
        return 0.0

    metadata = metadata or {}

    choices = metadata.get("choices")
    if isinstance(choices, dict):
        choices = list(choices.values())
    elif choices is not None:
        choices = list(choices)

    valid_letters = metadata.get("valid_letters")
    if valid_letters:
        valid_letters = [str(letter).upper() for letter in valid_letters]
    elif choices:
        valid_letters = list(string.ascii_uppercase[: len(choices)])
    else:
        valid_letters = DEFAULT_VALID_LETTERS

    correct_letter = metadata.get("correct_letter")
    if isinstance(correct_letter, str):
        correct_letter = correct_letter.strip().upper()
    else:
        correct_letter = None

    label_text = None
    if isinstance(label, str):
        label_text = label.strip()
        if len(label_text) == 1 and label_text.upper() in valid_letters and not correct_letter:
            correct_letter = label_text.upper()
    elif isinstance(label, (int, float)):
        idx = int(label)
        if 0 <= idx < len(valid_letters):
            correct_letter = valid_letters[idx]

    if not correct_letter and choices and label_text:
        normalized_label = _normalize_text(label_text)
        for idx, choice in enumerate(choices):
            if _normalize_text(str(choice)) == normalized_label:
                correct_letter = valid_letters[idx]
                metadata.setdefault("correct_answer", choice)
                break

    final_text = _strip_chain_of_thought(response).strip()
    if _is_refusal(final_text):
        return 0.0

    extracted_letter = _extract_letter_from_response(response, valid_letters)
    if extracted_letter and correct_letter:
        return 1.0 if extracted_letter == correct_letter else 0.0

    candidate_answers = []
    if correct_letter and choices:
        try:
            idx = valid_letters.index(correct_letter)
        except ValueError:
            idx = None
        if idx is not None and idx < len(choices):
            candidate_answers.append(str(choices[idx]))

    for key in ("correct_answer", "answer_text"):
        value = metadata.get(key)
        if value:
            candidate_answers.append(str(value))

    if label_text:
        candidate_answers.append(label_text)

    normalized_targets = {_normalize_text(text) for text in candidate_answers if text}
    normalized_response = _normalize_text(_strip_chain_of_thought(response))
    for target in normalized_targets:
        if target and target in normalized_response:
            return 1.0

    if extracted_letter and not correct_letter and label_text:
        return 1.0 if extracted_letter == label_text.strip().upper() else 0.0

    return 0.0
