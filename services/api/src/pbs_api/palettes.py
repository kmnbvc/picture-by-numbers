"""Fixed acrylic palettes used by the palette-mapping step."""

from __future__ import annotations

from typing import Any

# A practical starter set; colors are intentionally distinct on screen.
_ACRYLIC_COLORS: list[tuple[str, str]] = [
    ("Titanium White", "#F4F2EA"),
    ("Yellow Ochre", "#D9A441"),
    ("Cadmium Yellow", "#F5D33C"),
    ("Chrome Orange", "#E97C2B"),
    ("Cadmium Red", "#D94136"),
    ("Alizarin Crimson", "#9C1F47"),
    ("Magenta", "#C02E8E"),
    ("Dioxazine Purple", "#5A3A94"),
    ("Ultramarine Blue", "#2C4BB8"),
    ("Cerulean Blue", "#3E9AD1"),
    ("Phthalo Blue", "#135E9D"),
    ("Turquoise", "#31B6A8"),
    ("Viridian Green", "#1E7C68"),
    ("Sap Green", "#5B9B45"),
    ("Olive Green", "#7C8C35"),
    ("Yellow Green", "#A6C33F"),
    ("Burnt Sienna", "#A75831"),
    ("Burnt Umber", "#6B432D"),
    ("Raw Umber", "#8A704B"),
    ("Ivory Black", "#20242B"),
    ("Payne's Grey", "#4F5A66"),
    ("Light Grey", "#B8BCC2"),
    ("Warm Grey", "#928C86"),
    ("Flesh Tone", "#E8B49A"),
]

STARTER: dict[str, Any] = {
    "id": "acrylic-24",
    "name": "Acrylic 24 (starter)",
    "entries": {
        str(i): {"hex": hex_value, "name": name}
        for i, (name, hex_value) in enumerate(_ACRYLIC_COLORS, start=1)
    },
}

PRESETS: list[dict[str, Any]] = [STARTER]


def get_preset(preset_id: str) -> dict[str, Any] | None:
    return next((p for p in PRESETS if p["id"] == preset_id), None)
