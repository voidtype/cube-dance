"""Built-in API 1 programs and legacy element presets."""

from __future__ import annotations

import importlib

# Ordered list the deck mixer + browse encoder cycle through. The first four are
# the original mixer-friendly presets (deck defaults); the next four are wilder,
# stylistically distinct "imaginings" of what a preset can be.
PRESET_ORDER = (
    # the four mixer deck-default presets — keep these first: the DeckMixer seeds
    # its four decks from PRESET_ORDER[:4].
    "deep", "punchy", "minimal", "strobe",
    # the reference plugin + browser default — maps the sound onto the cube's
    # pixels and demonstrates every facility a plugin author has (presets/atlas.py).
    "atlas",
    # more originals
    "inferno", "matrix", "plasma", "siren", "spiral", "vortex",
    # 20 new 3-D effects (see docs/effect-ideas.md)
    "life", "reaction", "flock", "crystal", "clouds", "menger", "bulb", "slice", "sphere", "knot",
    "icosa", "snake", "lacing", "arc", "current", "sun", "ripple", "aurora", "accretion", "dipole",
    # 3-D Mandelbrot cousin + 4-D projection (spectrum-navigated)
    "mandelbox", "hypercube",
    # round 2 — famous-visualisation-inspired (docs/effect-ideas-2.md, part A)
    "scope", "waterfall", "feedback", "radial", "magneto", "cymatics", "tunnel", "larson", "blinder", "panels",
    # round 2 — truss-structure-aware (part B)
    "beambars", "lacingwave", "impulse", "facespin", "barberpole", "build", "rings", "drip", "diagonal", "modal",
    # DUSTLIGHT — the rave show signature presets (docs/the-rave.md)
    "ember", "dust", "monolith", "sunrise",
    # New Year — a 10 -> 1 countdown the cube performs (the START pad), then the bells
    "countdown",
)
BUILTINS = PRESET_ORDER


def load(name: str, engine):
    """Install a named program and its controls on a fresh engine."""
    try:
        mod = importlib.import_module(f"cube_dance.presets.{name}")
    except ModuleNotFoundError as exc:
        raise ValueError(f"Unknown preset {name!r} (built-ins: {', '.join(BUILTINS)})") from exc
    from ..program import install
    return install(engine, vars(mod))
