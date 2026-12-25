"""A moth keeps crossing the moon, and every time it's bigger.

The moon is one pale, hard-sided ball resting against a side of the cube. The moth is never lit: it's
a hole cut in the moonlight, a winged shadow thrown right through the frame, with a thin ultraviolet
fringe where the light catches its scales. The growling bass beats its wings. Each growl snaps them
wide and burns the fringe. Snares open the two amber eyespots at its wingtips.

Intro: only a crescent, and a tiny moth. Build: the moon fills, each crossing larger than the last.
Breakdown: a slow moon with wing dust falling off it. First drop: the moth is as big as the cube and
bites the full moon in half, and the moon leaps to another side when it has passed. Then two moths
meet across it. Second drop: eclipse. The moon goes black inside a red corona and the moth itself
burns. The third has both, moon and eclipse trading places at every crossing.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, ball, inside, skin

API = 1
SONG = {"title": "Shadowmoon", "artist": "Posij/Former", "bpm": 171.92, "seconds": 149}
SWATCHES = {"moon": "#e6e4c4", "scales": "#6a1cff", "eyes": "#ff8a0a", "eclipse": "#e0200c", "dusk": "#2a2f8c"}


def setup(cube):
    # The four corners a moon can hide behind: it sits between two, looking along a diagonal
    return {"hero": Hero("bass"), "score": Score(), "at": Place(cube), "xyz": cube.xyz.astype(np.float32),
            "yaw": 0.6, "yaw_to": 0.6, "cross": 0.0, "passes": 0, "wings": 0.4, "growl": 0.0, "eyes": 0.0,
            "scene": 0, "fall": 0.0, "full": 0.0, "glow": 0.0, "act": 0, "age": 99.0}


def moth(u, v, size, open_):
    """Metres from every light to the moth's outline, negative in its shadow. Wings fold with open_."""
    a, b = np.abs(u) / (size * (0.22 + 0.78 * open_)), v / size - 0.22 * (1 - open_)
    def wing(x, y, long, wide, tilt):
        c, s = np.cos(tilt), np.sin(tilt)
        p, q = (a - x) * c + (b - y) * s, (b - y) * c - (a - x) * s
        return (np.sqrt(np.square(p / long) + np.square(q / wide)) - 1) * wide
    fore = wing(0.58, 0.30, 0.66, 0.31, 0.50)
    hind = wing(0.40, -0.34, 0.46, 0.30, -0.80)
    body = np.maximum(a - 0.09, np.abs(b) - 0.5)
    return np.minimum(np.minimum(fore, hind), body) * size


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(cross=0.0, passes=0, growl=0.0, eyes=0.0, full=0.0, act=0, age=99.0)

    def ease(name, to, slow):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / slow))

    storm = s.storm > 0.5
    st["age"] += beats
    if s.drop and st["age"] > 90:  # a new chorus, not a fill inside one
        st["act"] += 1
        st["age"] = 0.0
    if s.drop:
        # It's in the middle of the moon, wings wide, on the first beat
        st.update(cross=0.38, passes=2, wings=1.0, growl=1.0, yaw_to=st["yaw_to"] + np.pi / 2)
        st["yaw"] = st["yaw_to"]
    if s.scene != st["scene"]:
        st["scene"] = s.scene
        if not s.drop:
            st["passes"] = 0

    # --- the crossing ---
    st["cross"] += beats / (8 if storm else 16)
    if st["cross"] >= 1:
        st["cross"] -= 1
        st["passes"] += 1
        st["yaw_to"] += np.pi / 2 if storm else np.pi / 4
    step = st["passes"] % 4
    size = (1.15, 1.45, 1.8, 2.2)[step] if storm else (0.5, 0.75, 1.1, 1.6)[step]
    ease("yaw", st["yaw_to"], 0.35 if storm else 5.0)
    if h.note or ear.beat and s.drive > 0.5:
        st["growl"] = 1.0
    st["growl"] *= np.exp(-beats / 0.55)
    # Snap open on a growl, then fold. In the quiet they drift like something asleep.
    asleep = 0.6 + 0.35 * np.sin(0.8 * f.t)
    ease("wings", asleep if s.drive < 0.4 else 0.25 + 0.75 * st["growl"], 0.10 if st["growl"] > 0.6 else 0.3)
    st["eyes"] = 1.0 if ear.snap else st["eyes"] * np.exp(-beats / 0.45)
    ease("glow", h.level, 0.12)

    # Seen from the moon: u across, v up, w towards it
    a, xyz = st["yaw"], st["xyz"]
    w = xyz[:, 0] * np.sin(a) + xyz[:, 2] * np.cos(a)
    u = xyz[:, 0] * np.cos(a) - xyz[:, 2] * np.sin(a)
    v = xyz[:, 1]
    seen = np.stack((u, v, w), 1)

    # --- the moon ---
    ease("full", 1.0 if storm or s.calm > 6 else min(1.0, 0.12 + s.opened / 48), 0.4 if storm else 6.0)
    full = st["full"]
    r = 1.72 if storm else 1.4
    globe = ball(seen - np.array([0, 0.12, 1.05], np.float32), r)
    lit = inside(globe)
    if full < 0.97:  # a second ball bites it down to a crescent
        lit = lit * (1 - inside(ball(seen - np.array([0.35 + 2.7 * full, 0.3 + 0.4 * full, 1.05], np.float32), r * 1.02)))
    way = 1 if st["passes"] % 2 else -1
    reach = 1.9 + 0.8 * size
    where = way * reach * (2 * st["cross"] - 1)
    # It hovers in the middle of the moon and hurries at the sides
    where = where * (0.45 + 0.55 * abs(where) / reach)
    lift = 0.12 + 0.22 * np.sin(2 * np.pi * st["cross"]) - 0.1 * st["wings"]
    shade = moth(u - where, v - lift, size, st["wings"])
    if storm and s.scene % 2 == 1:  # its twin comes the other way
        shade = np.minimum(shade, moth(u + where, v + lift, size * 0.8, 1.1 - st["wings"]))
    dark = inside(shade)
    eclipse = storm and (st["act"] == 2 or st["act"] > 2 and st["passes"] % 2 == 1)
    if eclipse:
        corona = skin(globe, 0.16 + 0.12 * st["glow"])
        rgb += c["eclipse"] * (corona * (1 - dark) * 1.3)[:, None]
        # The moth burns: hot at the edge of its wings, dying to coals towards the body
        hot = np.exp(np.minimum(shade, 0) / 0.16)
        fire = dark * lit * (0.45 + 0.85 * st["growl"])
        rgb += (c["eclipse"] * 0.5 + (c["eyes"] - c["eclipse"] * 0.5) * hot[:, None]) * fire[:, None]
    else:
        # Moonlight, with the grey seas that never move, brightest at the limb
        seas = 0.72 + 0.28 * np.sin(3.1 * u + 1.3) * np.sin(2.7 * v - 0.4)
        shine = (0.95 if storm else 0.7) * (0.75 + 0.25 * ear.thump * s.drive)
        rgb += c["moon"] * (lit * (1 - dark) * seas * shine)[:, None]
        rgb += c["moon"] * (skin(globe, 0.05) * (1 - dark) * (0.35 * full))[:, None]

    # --- dust off the wings while it floats ---
    st["fall"] += beats * 0.05
    quiet = 1 - s.drive
    if quiet > 0.05:
        dust = (g.grain > 0.94) * np.clip(1 - 7 * ((g.up + st["fall"] * (0.6 + g.lane) + g.lane) % 1.0), 0, 1)
        rgb += c["scales"] * (dust * quiet * 1.2)[:, None]
    rgb *= alive * s.light

    # --- the growl: the fringe of the wings, clear across the cube ---
    # Only on the moon's side: behind the cube there's no light for the scales to catch
    fringe = skin(shade, 0.05 + 0.07 * st["glow"]) * np.clip(6 * (0.25 - globe), 0, 1)
    hero = (0.18 + 0.95 * max(st["glow"], 0.7 * st["growl"] * s.drive)) * alive * s.hero_light
    rgb *= (1 - 0.8 * fringe * min(1.0, hero))[:, None]
    rgb += c["scales"] * (fringe * hero * 1.25)[:, None]
    # Eyespots, where the wingtips touch the frame
    if st["eyes"] > 0.03:
        tip = np.square(np.abs(u - where) - size * (0.3 + 0.75 * st["wings"])) + np.square(v - lift - 0.55 * size)
        spot = (tip < 0.1) & (w > 0)
        rgb += c["eyes"] * (spot * st["eyes"] * alive * s.hero_light * 1.2)[:, None]
