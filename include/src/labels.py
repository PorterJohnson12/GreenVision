"""Class-name helpers shared by the serving layer and the dashboard.

The raw class strings come straight from ``ImageFolder`` (saved in
``class_names.json``) and contain `___` crop/disease separators plus commas,
parentheses, and embedded spaces (e.g. ``Pepper,_bell___Bacterial_spot``,
``Grape___Esca_(Black_Measles)``, ``Corn___Cercospora_leaf_spot Gray_leaf_spot``).
These helpers format them for display and answer the healthy / no-leaf questions
the API and UI need - in one place, so serve and dashboard never disagree.
"""

from __future__ import annotations

BACKGROUND_CLASS = "Background_without_leaves"


def is_background(raw: str) -> bool:
    """True if ``raw`` is the no-leaf reject class."""
    return raw == BACKGROUND_CLASS


def is_healthy(raw: str) -> bool:
    """True if ``raw`` is a `*___healthy` class (the background class is not healthy)."""
    return raw.endswith("healthy") and not is_background(raw)


def pretty_name(raw: str) -> str:
    """Format a raw class string for a non-technical reader.

    ``Tomato___Late_blight`` -> ``"Tomato - Late blight"``;
    ``Pepper,_bell___Bacterial_spot`` -> ``"Pepper, bell - Bacterial spot"``;
    ``Background_without_leaves`` -> ``"No leaf detected"``.

    Args:
        raw: The exact class name from ``class_names.json``.

    Returns:
        A human-readable label.
    """
    if is_background(raw):
        return "No leaf detected"
    crop, _, disease = raw.partition("___")
    crop = crop.replace("_", " ").strip()
    disease = disease.replace("_", " ").strip()
    if not disease:
        return crop
    disease = disease[:1].upper() + disease[1:]  # readable first letter
    return f"{crop} — {disease}"


def invert_class_to_idx(class_to_idx: dict[str, int]) -> list[str]:
    """Turn a ``{class_name: index}`` mapping into an index-ordered name list.

    Args:
        class_to_idx: The mapping persisted in ``class_names.json``.

    Returns:
        ``names`` such that ``names[i]`` is the class for model output neuron ``i``.

    Raises:
        ValueError: If the indices are not a contiguous ``0..N-1`` range.
    """
    names: list[str | None] = [None] * len(class_to_idx)
    for name, idx in class_to_idx.items():
        if not 0 <= idx < len(names) or names[idx] is not None:
            raise ValueError(f"class_to_idx is not a clean 0..N-1 mapping near index {idx}")
        names[idx] = name
    if any(n is None for n in names):
        raise ValueError("class_to_idx has gaps in its index range")
    return [n for n in names if n is not None]
