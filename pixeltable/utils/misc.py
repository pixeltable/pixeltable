from pathlib import Path
from typing import Any


def non_none_dict_factory(d: list[tuple[str, Any]]) -> dict:
    return {k: v for (k, v) in d if v is not None}


def replace_paths(text: str, replacements: dict[str, str]) -> str:
    """Replace each path in text, also in its file:// form, according to replacements (absolute path -> new text)."""
    for path, replacement in replacements.items():
        text = text.replace(Path(path).as_uri(), replacement).replace(path, replacement)
    return text
