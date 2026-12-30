from pathlib import Path
from typing import Any


def non_none_dict_factory(d: list[tuple[str, Any]]) -> dict:
    return {k: v for (k, v) in d if v is not None}


def replace_paths(text: str, replacements: dict[str, str]) -> str:
    """Replace each path in text, also in its file:// form, according to replacements (path -> new text)."""
    for path, replacement in replacements.items():
        if Path(path).is_absolute():
            text = text.replace(Path(path).as_uri(), replacement)
        text = text.replace(path, replacement)
    return text
