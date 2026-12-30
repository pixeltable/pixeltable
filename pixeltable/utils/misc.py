from typing import Any, Iterable


def non_none_dict_factory(d: list[tuple[str, Any]]) -> dict:
    return {k: v for (k, v) in d if v is not None}


def closest_name(name: str, candidates: Iterable[str]) -> str | None:
    """
    Return the candidate with the smallest case-insensitive edit distance to name, or None if no candidate is close
    enough to be a likely misspelling. The first candidate wins a tie.

    The cutoff is that of Python's own 'Did you mean' hints: about one edit per three characters.
    """
    result: str | None = None
    min_distance: int | None = None
    for candidate in candidates:
        max_distance = (len(name) + len(candidate) + 3) // 6
        if abs(len(name) - len(candidate)) > max_distance:
            continue
        distance = _edit_distance(name.lower(), candidate.lower())
        if distance <= max_distance and (min_distance is None or distance < min_distance):
            result = candidate
            min_distance = distance
    return result


def _edit_distance(a: str, b: str) -> int:
    """Return the edit distance between a and b, counting a swap of two adjacent characters as one edit."""
    prev_prev_row: list[int] = []
    prev_row = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        row = [i]
        for j, char_b in enumerate(b, start=1):
            replace_cost = 0 if char_a == char_b else 1
            distance = min(prev_row[j] + 1, row[j - 1] + 1, prev_row[j - 1] + replace_cost)
            if i > 1 and j > 1 and char_a == b[j - 2] and a[i - 2] == char_b:
                distance = min(distance, prev_prev_row[j - 2] + 1)
            row.append(distance)
        prev_prev_row, prev_row = prev_row, row
    return prev_row[-1]
