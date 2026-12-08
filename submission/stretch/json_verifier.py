"""Bonus S3: Strict JSON verifier for `net_quantity` output."""

import json
import re

_CANONICAL_INT_RE = re.compile(r"(?:0|-?[1-9][0-9]*)")


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key}")
        obj[key] = value
    return obj


def parse_json_net_quantity(text: str) -> int | None:
    """Parse strict JSON object containing integer `net_quantity`, rejecting duplicate keys and bools."""
    if not isinstance(text, str):
        return None
    try:
        parsed = json.loads(text, object_pairs_hook=_no_duplicate_keys)
    except (ValueError, RecursionError):
        return None
    if not isinstance(parsed, dict) or "net_quantity" not in parsed:
        return None
    value = parsed["net_quantity"]
    if type(value) is not int:
        return None
    return value


def verify_json_net_quantity(text: str, answer: str, truncated: bool = False) -> float:
    """Return 1.0 if `text` is valid JSON with exact integer `net_quantity == answer` and not truncated."""
    if type(truncated) is not bool or truncated:
        return 0.0
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    if not _CANONICAL_INT_RE.fullmatch(answer):
        return 0.0
    value = parse_json_net_quantity(text)
    if value is None:
        return 0.0
    try:
        return 1.0 if str(value) == answer else 0.0
    except ValueError:
        return 0.0
