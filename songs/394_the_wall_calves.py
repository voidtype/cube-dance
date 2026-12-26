"""A glacier comes for a string of small amber lamps. A wall of blue-white ice with a jagged white face
grinds across the front, jerking forward on every kick, and each lamp it reaches goes out. Snares split
white cracks through it and the bass drags its layers. The drop calves it: a slab as tall as the cube
shears off, tips and falls into black, hits the ground in white spray, and the wall is already coming
again. Later drops bring it from the other side, from both sides at once, and down from above.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Sleepnet, Lumen, Noisia - Finality", "artist": "Sleepnet/LUMEN/Noisia", "bpm": 176.0, "seconds": 368}
SWATCHES = {"face": "#eaf8ff", "ice": "#2fa4ff", "deep": "#0a2cff", "lamp": "#ff8a14"}
CUT = -0.62  # where it shears, -1 is the side it comes from and 1 the far side


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    saw = lambda v: 2 * np.abs(v % 1.0 - 0.5)
    jag = 0.16 * (saw(1.3 * y + 0.4 * z + 0.2) - 0.5) + 0.09 * (saw(3.7 * y - 1.9 * z + 1.1 * x) - 0.5)
    ways = [x + jag, -x + jag, 1 - 2 * np.abs(x) + jag, -y + 0.12 * (saw(2.6 * x + z) - 0.5)]
    # Lamps hang at even gaps on every edge, away from the corners
    spot = np.sort(np.abs(cube.xyz), axis=1)[:, 0] * np.sign(np.take_along_axis(cube.xyz, np.abs(cube.xyz).argmin(1)[:, None], 1)[:, 0])
    lamp = np.clip(1.6 - np.abs((spot / 0.52 + 0.5) % 1.0 - 0.5) * 0.52 / 0.055, 0, 1) * (np.abs(spot) < 1.1) * ~at.corner
    number = (np.floor(spot / 0.52 + 0.5) + 9 + at.edge * 5).astype(int)
    return {"hero": Hero("bass"), "score": Score(), "at": at, "ways": [w.astype(np.float32) for w in ways],
            "bed": (1.9 * y + 0.75 * x + 0.5 * z).astype(np.float32), "split": (0.9 * y - 1.0 * x + 0.6 * z).astype(np.float32),
            "lamp": lamp.astype(np.float32), "number": number, "near": np.where(z > -0.6, 1.0, 0.3).astype(np.float32), "w": -0.85, "drag": 0.0, "crack": 9.0, "lean": 1, "jolt": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["w"], st["crack"] = -0.85, 9.0
    alive = min(1.0, 3 * f.energy)
    on = max(s.drive, s.storm)
    hold = float(np.clip(1 - s.togo / 8, 0, 1)) if s.togo < 8 else 0.0
    st["jolt"] = 1.0 if ear.beat else st["jolt"] * np.exp(-beats / 0.3)
    st["drag"] += beats * (0.04 + on * (0.10 + 0.55 * h.level * (0.4 + h.pitch)))
    st["crack"] += beats
    if ear.snap and on > 0.4 and st["crack"] > 0.8:
        st["crack"], st["lean"] = 0.0, -st["lean"]

    loose = s.drops > 0 and on > 0.45 and s.since < 990  # calving, over and over
    slab = np.zeros(g.n, np.float32)
    splash = 0.0
    if loose:
        way = st["ways"][(s.drops - 1 + int(s.since // 32)) % 4]
        c8 = s.since % 8
        step = np.floor(c8) + min(1.0, 3.5 * (c8 % 1.0))  # a lunge on each beat, then it leans there
        w = CUT + (1.45 * np.clip((step - 1.5) / 5.5, 0, 1))
        st["w"] = w
        if c8 < 2.6:
            gone = (c8 / 2.2) ** 2
            roof = 1.15 - 2.5 * gone + 0.55 * gone * way
            slab = np.clip((roof - g.y) * 12, 0, 1) * (way > CUT + 0.10 + 0.25 * gone)
        if c8 > 1.7:
            hit = c8 - 1.7
            splash = np.exp(-hit / 0.9) * min(1.0, 6 * hit)
            spray = np.clip((0.15 + 1.1 * min(1.0, hit) * g.lane - g.up) * 8, 0, 1) * (g.grain > 0.35)
    else:
        way = st["ways"][0 if s.drops % 2 == 0 else 1]
        # A hand's width a phrase, taken in jerks. It never goes back by itself
        push = beats * (0.0075 + 0.012 * on) * (0.3 + 2.0 * st["jolt"] * on)
        w = st["w"] = min(0.35, st["w"] + push * alive) if st["w"] < 0.36 else st["w"] - beats * 0.12
        w = w + 0.06 * st["jolt"] * on - 0.45 * hold * (w + 1)

    # --- the ice: slanting layers dragged along by the bass, brighter near the face
    depth = w - way
    solid = np.clip(depth * 22, 0, 1)
    ice = np.maximum(solid, slab)
    layer = (st["bed"] + st["drag"]) % 1.0
    band = np.clip((np.abs(layer - 0.5) - 0.29) * 14, 0, 1)
    old = np.maximum(np.exp(-np.maximum(depth, 0) / 0.8), slab) * st["near"]  # far behind the face it goes black
    layers = ice * band * old
    young = np.exp(-np.maximum(depth, 0) / 0.40)
    glow = alive * (0.30 + 0.30 * on + 0.35 * on * h.level) * (1 - 0.6 * hold)
    rgb += c["deep"] * (layers * glow)[:, None]
    rgb += c["ice"] * (layers * glow * np.maximum(1.1 * young, 0.9 * slab))[:, None]
    # the falling slab has a clean white break on top
    if slab.any():
        torn = np.clip(1 - np.abs(roof - g.y) / 0.16, 0, 1) * (slab + 0.3) * (way > CUT + 0.1)
        rgb += c["face"] * ((slab * band * 0.45 + torn) * st["near"])[:, None]
    # --- the face
    thick = 0.07 + 0.05 * on + 0.10 * st["jolt"] * on
    face = np.clip(1.4 - np.abs(depth - thick * 0.5) / thick, 0, 1)
    rgb += c["face"] * (face * alive * (0.40 + 0.25 * on + 0.45 * st["jolt"] * on) * (1 - 0.5 * hold) * st["near"])[:, None]
    # --- a snare splits it: a white line races through the ice from the face
    if st["crack"] < 2.2:
        t = st["crack"]
        line = st["split"] if st["lean"] > 0 else st["bed"] * 0.6
        cut = np.abs((line * 1.15 + 0.2 * st["lean"]) % 1.0 - 0.5)
        run = np.clip((3.5 * t + 0.25 - depth) * 6, 0, 1) * (depth > 0)
        crack = np.clip(1.5 - cut / 0.055, 0, 1) * run * np.exp(-t / 0.7) + np.clip(1.5 - cut / 0.055, 0, 1) * slab * np.exp(-t / 0.7)
        rgb += c["face"] * (crack * on * alive)[:, None]

    # --- the lamps still ahead of it
    turn = (st["number"] + ear.beats) % 3 == 0
    dark = np.clip((way - w - 0.05) * 14, 0, 1) * (1 - np.minimum(1, slab * 2))
    rgb += c["lamp"] * (st["lamp"] * st["near"] * dark * alive * (0.55 + 0.75 * turn * st["jolt"] * on + 0.3 * ear.crack))[:, None]
    if splash:
        rgb += c["face"] * (spray * splash * (0.9 - 0.4 * g.up) * on)[:, None]
        rgb += c["ice"] * (spray * splash * 0.4 * on)[:, None]

    # --- when the beat goes it melts: drops run down the posts, and the meltwater shines
    if on < 0.6:
        st["thaw"] = st.get("thaw", 0.0) + beats * 0.22
        fall = (g.up + st["thaw"] * (0.7 + 0.6 * g.lane) + g.lane * 7) % 1.0
        drip = np.exp(-fall / 0.10) * g.post * (g.lane < 0.6)
        pool = (g.up < 0.06) * (0.4 + 0.3 * np.sin(5 * g.x + 3 * g.z + 2.2 * st["thaw"]))
        calm = alive * (1 - on / 0.6)
        rgb += c["ice"] * ((0.75 * drip + 0.35 * pool) * calm)[:, None]
    rgb *= max(s.light, 0.0)
