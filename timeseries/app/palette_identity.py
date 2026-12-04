"""Content-address the colormaps installed in the TiTiler image."""

import hashlib
import json


def colormap_name(kind: str, colors: list[str]) -> str:
    definition = json.dumps([kind, colors], separators=(",", ":")).encode()
    return "skope-" + hashlib.sha256(definition).hexdigest()
