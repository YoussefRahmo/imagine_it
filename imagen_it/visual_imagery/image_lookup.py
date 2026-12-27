"""Map a closed-set predicted class to a stored image."""
from __future__ import annotations

from pathlib import Path
from typing import Mapping


def lookup_image(predicted_class: str, manifest: Mapping[str, Path]) -> Path:
    """Return the stored image path for a predicted closed-set class."""
    if predicted_class not in manifest:
        raise KeyError(f"Unknown predicted class: {predicted_class}")
    path = Path(manifest[predicted_class])
    if not path.is_file():
        raise FileNotFoundError(f"Image not found for {predicted_class}: {path}")
    return path
