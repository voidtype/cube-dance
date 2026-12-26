"""A paperweight in a draughty room. Thin sheets of ivory lie across the frame, and every syllable
lifts and tips them, so their bright contact patches skate along the rails towards an open window.

Then one heavy ball of sea green glass with a rose twist in it comes down on them. At the drop the gale
arrives: sheets tumble through the whole cube, but they break off hard at the glass, and the papers
under it lie dead still. The voice turns and lights the rose twist, the kick rings the rim, the snare
slaps a sheet flat against the glass. The ball is set down somewhere else every eight bars, and after
the second drop the wind has turned round and the glass is mostly rose.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Let Me Hold You", "artist": "Netsky, Hybrid Minds", "bpm": 173, "seconds": 202}
SWATCHES = {"ivory": "#ffe2b0", "sea": "#00a878", "deep": "#00483c", "rose": "#ff2f6e", "rim": "#b8ffe0"}

REST = np.array([1.27, -1.27, 0.35, -0.45], np.float32)  # where the papers lie
SPOTS = np.array([(0, -0.40, 1.0, 1.62), (-0.95, -0.45, 1.1, 1.5), (0.95, 0.45, 1.1, 1.5), (0, 0.45, 1.0, 1.62)])
GALE = 5


def setup(cube):
    r = cube.rng
    return {"hero": Hero("voice", 280, 1100), "score": Score(), "at": Place(cube),
            "xyz": np.array(cube.xyz, np.float32), "phase": r.random(4) * 6.28,
            "fly": np.arange(GALE) / GALE, "pace": 0.8 + 0.5 * r.random(GALE), "tum": r.random((GALE, 2)) * 6.28,
            "ball": np.array([0, 3.4, 1.0, 1.62]), "air": 0.0, "lift": 0.0, "turn": 0.0, "wind": 0.0,
            "slap": 0.0, "side": 0}


def render(f, rgb):
    st, h, c = f.state, f.state["hero"], f.colour
    s = st["score"].follow(f, h)
    ear, xyz = s.ear, st["xyz"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["ball"][:] = (0, 3.4, 1.0, 1.62)
    if ear.snap:
        st["side"] += 1
        st["slap"] = 1.0
    st["slap"] *= np.exp(-beats / 0.55)
    full = max(s.drive, s.storm)
    st["wind"] += (full - st["wind"]) * (1 - np.exp(-beats / (0.3 if s.since < 2 else 2)))
    wind = st["wind"]
    st["lift"] += (h.level - st["lift"]) * (1 - np.exp(-beats / 0.5))
    st["air"] += beats * (0.10 + 0.25 * st["lift"] + 0.15 * wind)
    way = -1.0 if s.drops >= 2 else 1.0  # the wind turns round after the second drop

    # The glass: high out of sight until it's needed, then it's put down and stays.
    down = s.drops > 0 or s.storm > 0.5 or s.togo < 14
    spot = SPOTS[s.scene % 4] if s.drops else SPOTS[0]
    goal = spot if down else np.array([0, 3.4, 1.0, 1.62])
    st["ball"] += (goal - st["ball"]) * (1 - np.exp(-beats / (0.12 if s.since < 1 else 1.6 if s.drops else 3.5)))
    rel = xyz - st["ball"][:3].astype(np.float32)
    gap = np.sqrt((rel * rel).sum(1)) - (st["ball"][3] + 0.05 * ear.thump * wind)
    under = gap < 0
    free = ~under

    # Papers: near-level planes. A small tip slides the lit patch a long way along a rail.
    stir = 0.05 + 0.16 * st["lift"] + 0.10 * wind
    tip = stir * np.sin(st["air"] * 2.1 + st["phase"]) * way
    nod = 0.6 * stir * np.sin(st["air"] * 1.3 + 2 * st["phase"])
    level = REST + 0.22 * st["lift"] * np.sin(st["air"] * 3 + st["phase"])
    loose = np.abs(xyz[:, 1:2] - level - xyz[:, :1] * tip - xyz[:, 2:3] * nod) < 0.05
    papers = 2 if s.opened < 32 and not s.drops else 3
    loose = loose[:, :papers].any(1) & free
    pinned = (np.abs(xyz[:, 1:2] - REST) < 0.05).any(1) & under
    paper = loose * (0.35 + 0.45 * st["lift"] + 0.15 * ear.thump * wind)

    # The gale: tumbling sheets, driven by the drums.
    st["fly"] = st["fly"] + beats * st["pace"] * (0.05 + 0.30 * wind)
    st["tum"] += beats * np.array([0.35, 0.22]) * (0.3 + wind)
    where = ((st["fly"] % 1) * 4.4 - 2.2) * way
    a, b = 0.75 * np.sin(st["tum"][:, 0]), 0.75 * np.sin(st["tum"][:, 1])
    n = np.stack((np.cos(a) * np.cos(b), np.sin(a), np.cos(a) * np.sin(b))).astype(np.float32)
    sheet = np.abs(xyz @ n - (where * n[0]).astype(np.float32))
    count = int(round(1 + (GALE - 1) * wind * (1 if s.storm > 0.5 else 0.5))) if wind > 0.15 else 0
    blown = (sheet[:, :count] < 0.055 + 0.045 * ear.thump).any(1) & free if count else np.zeros(len(xyz), bool)
    ivory = np.maximum(paper, blown * wind * (0.62 + 0.38 * ear.thump))

    # On the snare one sheet is slapped flat on the glass, on alternate sides.
    half = rel[:, 0] * (1 if st["side"] % 2 else -1) > 0
    slap = (gap > 0) & (gap < 0.30) & half
    ivory = np.maximum(ivory, slap * st["slap"] * wind)
    rgb += ivory[:, None] * c["ivory"]
    rgb *= s.light

    # The hero: rose twisted through the green, turning only while someone sings.
    st["turn"] += beats * (0.015 + 0.16 * st["lift"])
    curl = (np.arctan2(rel[:, 1], rel[:, 0]) / 6.2832 * 2 + 0.75 * np.sqrt(rel[:, 0] ** 2 + rel[:, 1] ** 2) - st["turn"]) % 1
    rose = curl < (0.55 if s.drops >= 2 else 0.33)
    clear = (curl > 0.62) & (curl < 0.86)  # the glass has hollow bands, so the twist can be read
    bass = 0.25 * ear.rumble
    glass = np.where(rose[:, None], c["rose"] * (0.30 + 0.70 * h.level), c["sea"] * (0.42 + bass) + c["deep"] * 0.3)
    glass[clear & ~rose] *= 0.05
    glass = np.where((pinned & ~rose)[:, None], c["ivory"] * 0.75, glass)
    rim = np.clip(1 + gap / 0.13, 0, 1) * under
    glass = glass + (rim * (0.35 + 0.65 * ear.thump))[:, None] * c["rim"]
    rgb[under] = glass[under] * s.hero_light
    np.clip(rgb, 0, 1, out=rgb)
