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
    # one for each genre, picked by the song on air with --genre-looks
    "neuro", "mirrorball", "cabinet", "mandala", "piston",
    "sandstorm",
    # and for everything else in a big library
    "boombox", "streamers", "amps", "lantern", "circuit",
)

# Which look a genre gets with --genre-looks. Tags match by whole words, so "Liquid Drum &
# Bass" gets the drum & bass look. A tag that isn't here gets the order for anything else.
GENRE_LOOKS = {
    "Drum & Bass": "neuro", "Jungle": "neuro", "Neurofunk": "neuro", "Breakbeat": "neuro",
    "House": "mirrorball", "Nu Disco": "mirrorball", "Disco": "mirrorball", "UK Garage": "mirrorball",
    "Dubstep": "cabinet", "Glitch Hop": "cabinet", "Trap": "cabinet", "Electro House": "cabinet",
    "Complextro": "cabinet", "Bass House": "cabinet",
    "Psy Trance": "mandala", "Psychedelic": "mandala", "Goa": "mandala", "Trance": "mandala",
    "Techno": "piston", "Minimal": "piston", "Tech House": "piston",
    "Hip-Hop": "boombox", "Rap": "boombox", "R&B": "boombox", "Trip-Hop": "boombox", "Funk": "boombox", "Reggae": "boombox",
    "Pop": "streamers", "Dance": "streamers", "Eurodance": "streamers", "Hardstyle": "streamers", "Latin": "streamers",
    "Rock": "amps", "Indie": "amps", "Alternative": "amps", "Blues": "amps", "Punk": "amps", "Metal": "amps",
    "A Cappella": "lantern", "A Capella": "lantern", "Acapella": "lantern", "Classics": "lantern", "Classical": "lantern",
    "Soundtrack": "lantern", "Ambient": "lantern", "Chillout": "lantern", "Downtempo": "lantern", "Jazz": "lantern", "Folk": "lantern",
}
# Songs with a tag that says nothing, or none at all, go by their speed: (from, below, genre). The gaps are left alone.
VAGUE = ("", "Other", "Unknown", "Unknown genre", "No genre", "Misc", "Bass", "Electronic", "Electronica")
SPEEDS = ((80, 116, "Hip-Hop"), (118, 131, "House"), (165, 181, "Drum & Bass"))
# What plays in turn, so each new song looks different from the last. The first is the look made for
# that genre. Each of these is bright enough for a dark paddock and none is a full strobe.
ELSE = "Anything else"
LOOK_ORDERS = {
    "neuro": ("neuro", "punchy", "monolith", "vortex", "inferno", "tunnel", "cymatics"),
    "mirrorball": ("mirrorball", "atlas", "deep", "spiral", "barberpole", "dipole", "plasma"),
    "cabinet": ("cabinet", "monolith", "menger", "impulse", "atlas", "tunnel"),
    "mandala": ("mandala", "vortex", "cymatics", "sphere", "spiral", "plasma", "atlas"),
    "piston": ("piston", "tunnel", "barberpole", "deep", "arc", "monolith"),
    "boombox": ("boombox", "cabinet", "impulse", "circuit", "punchy", "monolith"),
    "streamers": ("streamers", "mirrorball", "circuit", "barberpole", "atlas", "spiral"),
    "amps": ("amps", "inferno", "streamers", "arc", "impulse", "vortex"),
    "lantern": ("lantern", "deep", "sphere", "dipole", "plasma", "mirrorball"),
    ELSE: ("circuit", "streamers", "atlas", "boombox", "vortex", "amps", "mirrorball", "cymatics", "piston", "spiral", "mandala", "tunnel"),
}
# Songs with a look of their own: (title, artist)
SONG_LOOKS = {("Sandstorm", "Darude"): "sandstorm"}
BUILTINS = PRESET_ORDER


def load(name: str, engine):
    """Install a named program and its controls on a fresh engine."""
    try:
        mod = importlib.import_module(f"cube_dance.presets.{name}")
    except ModuleNotFoundError as exc:
        raise ValueError(f"Unknown preset {name!r} (built-ins: {', '.join(BUILTINS)})") from exc
    from ..program import install
    return install(engine, vars(mod))
