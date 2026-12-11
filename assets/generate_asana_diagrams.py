"""Generate clean biomechanical posture SVG cards for the 8 YOGAALIGN asanas."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

ASSETS_IMAGES = Path(__file__).resolve().parent / "images"

# Normalized SVG stick-figure keyframe coordinates in a 320x220 canvas
ASANA_POSES: Dict[str, Dict[str, object]] = {
    "tadasana": {
        "view": "Front View • Upright Stack",
        "pts": {
            "head": (160, 34), "neck": (160, 52), "ls": (138, 58), "rs": (182, 58),
            "le": (130, 92), "re": (190, 92), "lw": (126, 126), "rw": (194, 126),
            "lh": (146, 118), "rh": (174, 118), "lk": (146, 158), "rk": (174, 158),
            "la": (146, 196), "ra": (174, 196),
        },
        "guides": [((160, 24), (160, 202)), ((125, 58), (195, 58)), ((135, 118), (185, 118))],
    },
    "vrikshasana": {
        "view": "Front View • Single-Leg Balance",
        "pts": {
            "head": (156, 38), "neck": (156, 56), "ls": (136, 62), "rs": (176, 62),
            "le": (126, 40), "re": (186, 40), "lw": (154, 18), "rw": (158, 18),
            "lh": (144, 118), "rh": (170, 118), "lk": (144, 158), "rk": (205, 140),
            "la": (144, 196), "ra": (154, 148),
        },
        "guides": [((144, 30), (144, 202)), ((130, 118), (186, 118))],
    },
    "trikonasana": {
        "view": "Front View • Lateral Extension",
        "pts": {
            "head": (106, 98), "neck": (122, 102), "ls": (122, 114), "rs": (124, 88),
            "le": (118, 144), "re": (125, 58), "lw": (115, 174), "rw": (126, 26),
            "lh": (158, 118), "rh": (176, 116), "lk": (126, 158), "rk": (206, 158),
            "la": (102, 196), "ra": (230, 196),
        },
        "guides": [((126, 22), (115, 182)), ((102, 196), (230, 196))],
    },
    "virabhadrasana_ii": {
        "view": "Front View • Wide Warrior Stance",
        "pts": {
            "head": (158, 42), "neck": (158, 60), "ls": (134, 68), "rs": (182, 68),
            "le": (96, 68), "re": (220, 68), "lw": (60, 68), "rw": (256, 68),
            "lh": (144, 122), "rh": (172, 122), "lk": (96, 148), "rk": (208, 160),
            "la": (96, 196), "ra": (238, 196),
        },
        "guides": [((158, 34), (158, 196)), ((96, 134), (96, 198)), ((54, 68), (262, 68))],
    },
    "adho_mukha_svanasana": {
        "view": "Side Profile • Inverted V",
        "pts": {
            "head": (124, 136), "neck": (134, 126), "ls": (134, 126), "rs": (134, 126),
            "le": (106, 160), "re": (106, 160), "lw": (80, 194), "rw": (80, 194),
            "lh": (182, 66), "rh": (182, 66), "lk": (212, 130), "rk": (212, 130),
            "la": (240, 194), "ra": (240, 194),
        },
        "guides": [((80, 194), (182, 66)), ((182, 66), (240, 194))],
    },
    "bhujangasana": {
        "view": "Side Profile • Thoracic Lift",
        "pts": {
            "head": (92, 102), "neck": (104, 118), "ls": (110, 126), "rs": (110, 126),
            "le": (124, 162), "re": (124, 162), "lw": (108, 190), "rw": (108, 190),
            "lh": (166, 184), "rh": (166, 184), "lk": (220, 190), "rk": (220, 190),
            "la": (272, 192), "ra": (272, 192),
        },
        "guides": [((110, 126), (166, 184)), ((166, 192), (272, 192))],
    },
    "setu_bandhasana": {
        "view": "Side Profile • Pelvic Bridge",
        "pts": {
            "head": (72, 186), "neck": (92, 182), "ls": (106, 182), "rs": (106, 182),
            "le": (138, 188), "re": (138, 188), "lw": (172, 190), "rw": (172, 190),
            "lh": (164, 138), "rh": (164, 138), "lk": (224, 126), "rk": (224, 126),
            "la": (226, 192), "ra": (226, 192),
        },
        "guides": [((106, 182), (224, 126)), ((226, 120), (226, 196))],
    },
    "balasana": {
        "view": "Side Profile • Restorative Fold",
        "pts": {
            "head": (124, 174), "neck": (140, 162), "ls": (146, 158), "rs": (146, 158),
            "le": (104, 176), "re": (104, 176), "lw": (66, 190), "rw": (66, 190),
            "lh": (212, 148), "rh": (212, 148), "lk": (172, 190), "rk": (172, 190),
            "la": (236, 192), "ra": (236, 192),
        },
        "guides": [((66, 190), (212, 148)), ((172, 190), (236, 192))],
    },
}

BONES: List[Tuple[str, str]] = [
    ("head", "neck"),
    ("ls", "rs"),
    ("ls", "le"), ("le", "lw"),
    ("rs", "re"), ("re", "rw"),
    ("ls", "lh"), ("rs", "rh"),
    ("lh", "rh"),
    ("lh", "lk"), ("lk", "la"),
    ("rh", "rk"), ("rk", "ra"),
]


def generate_all() -> None:
    ASSETS_IMAGES.mkdir(parents=True, exist_ok=True)
    for asana_id, spec in ASANA_POSES.items():
        pts: Dict[str, Tuple[int, int]] = spec["pts"]  # type: ignore[assignment]
        guides: List[Tuple[Tuple[int, int], Tuple[int, int]]] = spec["guides"]  # type: ignore[assignment]
        view_label = str(spec["view"])

        lines = [
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 220" width="320" height="220">',
            '  <rect width="320" height="220" rx="14" fill="#FAF6EE"/>',
            '  <line x1="24" y1="196" x2="296" y2="196" stroke="#DDD4C3" stroke-width="2" stroke-linecap="round"/>',
        ]
        for g1, g2 in guides:
            lines.append(
                f'  <line x1="{g1[0]}" y1="{g1[1]}" x2="{g2[0]}" y2="{g2[1]}" '
                'stroke="#3B82C4" stroke-width="1.6" stroke-dasharray="5 4" opacity="0.75"/>'
            )
        for a, b in BONES:
            pa, pb = pts[a], pts[b]
            lines.append(
                f'  <line x1="{pa[0]}" y1="{pa[1]}" x2="{pb[0]}" y2="{pb[1]}" '
                'stroke="#263D35" stroke-width="3.2" stroke-linecap="round"/>'
            )
        hx, hy = pts["head"]
        lines.append(f'  <circle cx="{hx}" cy="{hy}" r="11" fill="#8FAF96" stroke="#263D35" stroke-width="2.5"/>')
        for k, (px, py) in pts.items():
            if k == "head":
                continue
            lines.append(f'  <circle cx="{px}" cy="{py}" r="3.6" fill="#D9A66C" stroke="#263D35" stroke-width="1.5"/>')
        lines.append(
            f'  <text x="16" y="20" fill="#56665D" font-family="DM Sans, Inter, sans-serif" font-size="11" font-weight="600">{view_label}</text>'
        )
        lines.append("</svg>")
        out = ASSETS_IMAGES / f"{asana_id}.svg"
        out.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    generate_all()
