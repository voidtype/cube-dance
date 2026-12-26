"""A pagoda in an earthquake. Wide vermilion roofs are stacked up the cube round one timber mast, which shows as a
brown mark in the middle of the top and the bottom and never moves. At first there's only the lowest roof, then two, and
each growl of the bass jolts them a little to one side, gold bells flicking at the eaves.

When the drums come in at full weight all five storeys stand there and snake: on every beat the bottom roof is thrown one way,
the next the other, the next back again, the jolt running up the tower, so the bands stand left, right, left, right, left
with black between them. At the end of every four bars they all lean the same way at once. In the second drop the snare throws the
whole stack in the air as well.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Rock It", "artist": "Sub Focus", "bpm": 174.0, "seconds": 301}
SWATCHES = {"roof": "#ff3608", "eave": "#a01400", "gold": "#ffd040", "timber": "#a85a1c"}
STOREYS = (-0.88, -0.45, 0.0, 0.45, 0.88)


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    front, back, plain = z > 0.74, z < -0.74, ~at.corner
    ends = np.abs(y) > 0.70    # the rails and corners, where the top and the bottom roof go
    face = np.where(front, 1.0, np.where(back, 0.42, 0.5))
    show = []
    for k, level in enumerate(STOREYS):
        if k in (0, 4):
            show.append((face * ends * (y * level > 0)).astype(np.float32))
        else:
            show.append((face * at.post * plain).astype(np.float32))
    return {
        "hero": Hero("bass", 50, 420), "score": Score(fade=False), "at": at, "show": show,
        "mast": (front | back) & (np.abs(y) > 0.70) & plain & (np.abs(x) < 0.09), "round": (front | back) & (np.abs(y) > 0.70) & (np.abs(x) < 0.17),
        "near": np.where(front, 1.0, 0.5).astype(np.float32),
        "x": np.zeros(5), "want": np.zeros(5), "due": np.full(5, 9.0), "up": np.zeros(5), "way": 1.0, "clock": 0.0, "count": 0, "bell": 0.0, "hop": 0.0,
        "most": 1e-4, "heavy": False, "floor": 0.0, "light": 0.0, "shake": False, "age": 999.0, "turns": 0, "full": 0.0, "glow": 0.0, "wait": 9.0,
    }


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(clock=0.0, most=1e-4, heavy=False, floor=0.0, shake=False, age=999.0, turns=0, light=0.0, full=0.0)
        st["up"][:] = 0
    alive = min(1.0, 3 * f.energy)
    for name in ("clock", "age", "wait"):
        st[name] += beats

    # No deck knows this song, so hear when the drums come in for good: full weight on two beats running, or no gaps for ages
    loud = ear._loud
    st["most"] = max(loud, st["most"] * np.exp(-f.dt / 300), 1e-4)
    power = loud / st["most"]
    high = loud > 0.355 or st["turns"] and power > 0.78
    st["floor"] = st["floor"] + beats if power > 0.76 else 0.0
    start = False
    if ear.beat:
        start = st["heavy"] and high or st["floor"] > 9 and st["clock"] > 32
        st["heavy"] = False
        st["count"] += 1
    elif high:
        st["heavy"] = True
    st["light"] = 0.0 if power > 0.45 else st["light"] + beats
    if start and not st["shake"]:
        st.update(shake=True, age=0.0, turns=st["turns"] + 1, count=0)
    elif st["shake"] and st["light"] > 3 and st["age"] > 16:
        st.update(shake=False, clock=0.0)
        st["up"][1:] = 0
    shake = st["shake"]
    st["full"] += (shake - st["full"]) * (1 - np.exp(-beats / (0.05 if shake else 1.0)))
    full = st["full"]

    # --- the jolts. They start in the ground and run up the tower --------------------------------------------------------------
    jolt = ear.beat if shake else h.note and st["wait"] > 0.9
    if jolt:
        st["wait"], st["way"] = 0.0, -st["way"]
        far = 0.82 if shake else 0.34
        together = shake and st["count"] % 16 >= 13
        for k in range(5):
            st["want"][k] = st["way"] * far * (1 if together or k % 2 == 0 else -1)
        st["due"] = np.arange(5) * (0.07 if shake else 0.15)
    st["due"] -= beats
    quick = 1 - np.exp(-beats / (0.09 if shake else 0.35))
    st["x"] += np.where(st["due"] <= 0, st["want"] - st["x"], 0) * quick
    if not shake:    # between the jolts it settles back round the mast
        st["want"] *= np.exp(-beats / 3)
    if ear.snap:
        st["bell"], st["hop"] = 1.0, 1.0
    st["bell"] *= np.exp(-beats / 0.6)
    st["hop"] *= np.exp(-beats / 0.25)
    st["glow"] += (h.level - st["glow"]) * (1 - np.exp(-beats / (0.06 if h.level > st["glow"] else 0.5)))

    # --- the roofs ------------------------------------------------------------------------------------------------------------------
    storeys = 5 if shake else 1 + (st["clock"] > 62 or st["clock"] > 24 and s.drive > 0.9 and st["turns"] > 0)
    toss = 0.10 * st["hop"] if st["turns"] > 1 else 0.0
    heat = (0.30 + 0.28 * st["glow"] + 0.34 * ear.voice) * (1 - full) + full * (0.72 + 0.28 * st["glow"])
    for k in range(5):
        st["up"][k] += (float(k < storeys) - st["up"][k]) * (1 - np.exp(-beats / (0.05 if shake else 0.8)))
        if st["up"][k] < 0.02:
            continue
        d, y, show = st["x"][k], STOREYS[k], st["show"][k] * st["up"][k] * alive
        inside = np.clip((0.90 - np.abs(g.x - d)) * 9 + 0.5, 0, 1)
        if k in (0, 4):
            band = 1.0
            tips = np.clip(1.5 - np.abs(np.abs(g.x - d) - 0.86) * 14, 0, 1) * (np.abs(g.x) < 0.98)
        else:
            rise = g.y - y - toss * (1 + 0.3 * k)
            band = np.clip((0.145 - np.abs(rise)) * 40, 0, 1)
            tips = np.clip(1.5 - np.abs(rise + 0.175) * 45, 0, 1) * inside
            band = band * (0.45 + 0.55 * (rise > -0.05))
        rgb += c["roof"] * (band * inside * show * heat)[:, None]
        rgb += c["gold"] * (tips * show * (0.12 + 0.95 * st["bell"]))[:, None]
    # --- and the mast ------------------------------------------------------------------------------------------------------------------
    rgb *= (1 - st["round"] * alive)[:, None]
    rgb += c["timber"] * (st["mast"] * st["near"] * (0.45 + 0.25 * st["bell"]) * alive)[:, None]
