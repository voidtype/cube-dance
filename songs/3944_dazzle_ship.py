"""A warship in dazzle paint. Fat slanting stripes of bone on tar cover the frame, cut at a different angle on
every side, so nobody can say which way she's heading. The bass fattens the stripes, every kick shoves her along,
and on each snare the paint jumps to a new slant and she goes the other way.

Drop: the broadside. For one beat all the stripes stand bolt upright, dead still, and there's the hull, huge and
side on. Then she fires, a dirty orange muzzle flash out of one stripe after another. Every eight bars she's
painted again: plain slants, arrowheads that point both ways, or a fold that slides along her side.
In the quiet the paint is only outlines in the fog, and a sea-green torpedo crosses the floor at the front.
"""
import numpy as np

from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Stripe Rhythm", "artist": "Two Fingers", "bpm": 86.5, "seconds": 235}
SWATCHES = {"bone": "#ffe2b0", "steel": "#5f7fa8", "muzzle": "#ff5a0a", "powder": "#ffc060", "sea": "#00d68f"}

# Slants in degrees from upright, for front, sides and back. Neighbours in the list lean opposite ways.
SLANTS = np.radians([[38, -58, 20], [-52, 25, 64], [62, 48, -35], [-28, -66, 50], [50, -20, -60], [-66, 40, 28]])


def setup(cube):
    x, y, z = cube.xyz.T / 1.35
    face = np.where(z > 0.68, 0, np.where(np.abs(x) > 0.68, 1, 2))  # all of the front frame is one side of her
    u = np.where(face == 1, -z * np.sign(x), x)
    guns = [int(np.argmin(np.hypot(x - at, y - 0.85) + 9 * (z < 0.68))) for at in (-0.8, -0.4, 0.0, 0.4, 0.8)]
    return {"face": face, "u": u.astype(np.float32), "y": y.astype(np.float32), "x": x.astype(np.float32),
            "front": face == 0, "floor": (y < -0.68) & (face == 0), "guns": guns,
            "hero": Hero("bass", 45, 260), "score": Score(),
            "ship": 0.0, "way": 1.0, "slant": 0, "held": 9.0, "shove": 0.0, "fat": 0.0, "clock": 0.0,
            "shot": -1, "gun": 0, "age": 9.0, "torpedo": 0.0, "paint": 1.0}


def render(f, rgb):
    st, c, u, y = f.state, f.colour, f.state["u"], f.state["y"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(age=9.0, held=9.0, shove=0.0, shot=-1)
    alive = min(1.0, 6 * f.energy)
    calm = s.drive < 0.4 and s.since > 4
    storm, since = s.storm > 0.7 and not calm, s.since
    broadside = since < 1.0
    st["clock"] += beats
    st["held"] += beats
    st["age"] += beats
    st["fat"] += (h.level - st["fat"]) * (1 - float(np.exp(-beats / (0.05 if h.level > st["fat"] else 0.25))))

    # --- which way is she going? --------------------------------------------------------------------
    if ear.kick:
        st["shove"] = 1.0
    if s.drop:
        st["held"], st["shot"] = 0.0, -1
    elif ear.snap and not calm and not broadside and st["held"] > 1.4:
        st["slant"] += 1
        st["way"] = -st["way"]
        st["held"] = 0.0
    st["shove"] *= float(np.exp(-beats / 0.16))
    if not broadside:
        st["ship"] += st["way"] * beats * ((0.08 if calm else 0.22) + (0 if calm else 1.5) * st["shove"])

    # --- the paint -------------------------------------------------------------------------------------
    act = s.scene % 3 if storm else 0
    lean = SLANTS[st["slant"] % len(SLANTS)][st["face"]]
    across = u
    if broadside:
        lean = np.zeros_like(u)
    elif act == 1:  # arrowheads
        across, lean = u, None
    elif act == 2:  # folded along an upright crease that slides from end to end
        across = np.abs(u - 0.8 * np.sin(np.pi * st["clock"] / 8))
    if lean is None:
        phase = (0.75 * u + 0.62 * np.abs(y) * (1 if st["slant"] % 2 else -1)) / 0.58
    else:
        phase = (np.cos(lean) * across + np.sin(lean) * y) / 0.62
    phase = u / 0.43 + 0.30 if broadside else phase - st["ship"]  # upright and even, one stripe on each front post
    stripe = np.floor(phase)
    part = phase - stripe
    near = float(np.clip(s.togo / 12, 0, 1)) if s.togo < 12 else 1.0  # the paint thins out as the drop comes
    if broadside:
        width = 0.60
    elif storm:
        width = 0.24 + 0.15 * st["fat"]
    else:
        width = (0.17 + 0.13 * st["fat"]) * (0.5 + 0.5 * near)
    bone = part < width
    st["paint"] += ((0.0 if calm else 1.0) - st["paint"]) * (1 - float(np.exp(-beats / (0.05 if storm else 1.5))))
    paint = st["paint"]
    line = np.minimum(part, 1 - part) < 0.085  # only its outline, in the fog
    glow = alive * (1.0 if storm else 0.55 + 0.15 * near)
    glow *= 1.0 if broadside else 0.72 + 0.2 * st["fat"] + 0.08 * ear.thump
    rgb += c["bone"] * (bone * paint * glow)[:, None]
    rgb += c["steel"] * (line * (1 - paint) * alive * 0.42)[:, None]

    # --- the guns, one stripe at a time -----------------------------------------------------------------
    if not broadside and not calm:
        if storm and since < 900:
            now = int(since - 1)
            if now != st["shot"] and now % 8 < 6:  # six shots, one a beat, then a breath
                st["gun"], st["age"] = (now % 8 * 2 + now // 8) % 5, 0.0
            st["shot"] = now
        elif ear.snap and st["held"] < 0.01:
            st["gun"], st["age"] = st["slant"] * 2 % 5, 0.0
    if st["age"] < 1.2:
        aim = stripe[st["guns"][st["gun"]]] + width / 2
        off = np.abs(phase - aim)
        burst = 0.22 + 0.62 * float(np.exp(-st["age"] / 0.30))
        lit = (off < burst) * float(np.exp(-max(0.0, st["age"] - 0.15) / 0.35))
        core = (off < 0.42 * burst) * float(np.exp(-st["age"] / 0.16))
        rgb *= (1 - np.minimum(1, lit * 1.2))[:, None]
        rgb += c["muzzle"] * (lit * alive * 1.1)[:, None]
        rgb += c["powder"] * (core * alive * 0.8)[:, None]
    rgb *= s.light

    # --- the torpedo ---------------------------------------------------------------------------------------
    if not storm:
        st["torpedo"] += beats / (7 if calm else 5)
        trip = int(st["torpedo"])
        head = -1.25 + 2.7 * (st["torpedo"] - trip)
        run = st["x"] if trip % 2 else -st["x"]
        behind = head - run
        track = st["floor"] * (((behind > 0) & (behind < 0.24)) * 1.0
                               + (behind >= 0.24) * (behind < 1.5) * (np.floor(run * 14) % 2 == 0) * 0.42)
        fade = max(s.light, s.hero_light) * alive
        if calm:  # and the swell it leaves, lapping up the front posts
            level = -0.62 + 0.30 * np.sin(np.pi * st["clock"] / 4 + 1.6 * st["x"]) + 0.25 * h.level
            swell = st["front"] * (y < level) * (y > level - 0.5)
            rgb += c["sea"] * (swell * 0.26 * fade)[:, None]
        rgb *= (1 - 0.95 * np.minimum(track, 1))[:, None]
        rgb += c["sea"] * (track * fade * 1.1)[:, None]
