"""Giving up heaven to be touched once. Nobody sees the angel, only the shadow: two vast wings open from the middle
of the top edge and black out a pale silver sky, feather by feather, down the posts, while one candle-gold flame on
the front floor flickers with the voice and sends sparks up that find nothing. At the drop the angel steps off. The
wings are torn out of the top in white, a plain dark figure lands with one red spark at its side, and gold floods
up the frame from the hand that takes it. Later choruses wind gold and silver round each other, or let the last
feathers fall into the rising gold. The sky is warmer every time he comes back to it."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, inside, skin

API = 1
SONG = {"title": "Iris", "artist": "Ronan Keating", "bpm": 154.96, "seconds": 248}
SWATCHES = {"sky": "#8fb8ff", "dawn": "#ff9a7a", "gold": "#ffa81e", "flame": "#ffd98a", "feather": "#e8f2ff",
            "blood": "#ff1020"}


def setup(cube):
    g = Place(cube)
    f32 = lambda m: np.asarray(m, np.float32)
    x, y, z = f32(g.x), f32(g.y), f32(g.z)
    top, floor, front = y > 0.82, y < -0.82, z > 0.82
    # How far out along a wing: 0 in the middle of the top edge, 1 at the corner, 3 at the foot of the post
    wing = np.where(top, np.abs(x), 1 + (1 - y))
    # How far from the hand on the front floor: out along the edge, back, then up the posts and over
    climb = np.where(floor, 0.35 * np.abs(x) + 0.15 * (1 - z), 0.5 + (y + 1) / 2 + 0.12 * (1 - z))
    climb = np.where(top, 1.5 + 0.35 * (1 - np.abs(x)) + 0.12 * (1 - z), climb)
    return {"hero": Hero("voice", 250, 1100), "score": Score(fade=False), "x": x, "y": y, "z": z, "around": f32(g.around),
            "wing": f32(wing), "climb": f32(climb), "front": f32(front), "ffloor": f32(front & floor),
            "fpost": f32(front & ~floor & ~top), "post": f32(~floor & ~top), "rail": f32(floor | top),
            "near": f32(0.45 + 0.55 * (z + 1) / 2), "side": (x > 0).astype(int) + 2 * (z > 0),
            "slit": f32(((wing * 5.5) % 1.0) < 0.16), "high": f32(np.clip((y + 0.45) / 1.1, 0, 1) * (0.3 + 0.7 * (z + 1) / 2) / (0.45 + 0.55 * (z + 1) / 2)),
            "sparks": [], "clock": 0.0, "rise": 0.0, "turn": 0.0, "beat": 9.0, "back": 9.0, "st": 0.0, "voice": 0.0,
            "reach": 0.6, "hold": 1.0, "warm": 0.0}


def render(f, rgb):
    q, c, h = f.state, f.colour, f.state["hero"]
    s = q["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        q["sparks"].clear()
    alive = min(1.0, 4 * f.energy)

    def ease(name, to, over):
        q[name] += float((to - q[name]) * (1 - np.exp(-beats / over)))

    q["clock"] += beats
    q["beat"] += beats
    q["back"] += beats
    if ear.beat:
        if ear.beats % 4 == 0:
            q["beat"] = 0.0
        elif ear.beats % 4 == 2:
            q["back"] = 0.0
    if s.drop:
        q["beat"], q["back"] = 0.0, 9.0
        q["sparks"].clear()
    ease("voice", h.level if h.on else 0.0, 0.5)
    ease("st", 1.0 if s.since < 24 else float(np.clip((s.storm - 0.6) / 0.25, 0, 1)), 0.7)
    ease("warm", min(1.0, s.drops / 2), 8)
    st = 1.0 if s.since < 4 else q["st"]
    voice, x, y = q["voice"], q["x"], q["y"]
    kick = float(np.exp(-q["beat"] / 1.4))
    snare = float(np.exp(-q["back"] / 1.2))

    # --- the shadow against the sky
    if st < 0.99:
        calm = (1 - st) * alive
        flap = 0.5 - 0.5 * np.cos(q["clock"] * 2 * np.pi / 16)
        lower = 0.35 * min(2, s.opened // 48)
        ease("reach", (0.35 + lower + (1.25 - 0.3 * q["warm"]) * flap) if s.togo > 8 else 2.6, 1.2)
        gap = q["wing"] - q["reach"]
        shade = inside(gap, 0.04)
        sky = c["sky"] * (1 - q["warm"]) + c["dawn"] * q["warm"]
        # Light still gets between the feathers, and catches the leading edge
        lit = q["high"] * ((1 - shade) * (0.30 + 0.10 * voice + 0.12 * snare * s.drive) + shade * q["slit"] * 0.34)
        rgb += sky * (lit * q["near"] * calm)[:, None]
        rgb += c["feather"] * (skin(gap, 0.10) * (0.45 + 0.4 * snare * s.drive) * q["near"] * calm)[:, None]
        # The drums light the floor out from the flame, and up the feet of the front posts
        spread = 0.5 + 0.55 * min(1.2, q["beat"])
        rgb += c["gold"] * (inside(q["climb"] - spread * 0.8) * q["front"] * kick * 0.6 * s.drive * q["near"] * calm)[:, None]

    # --- the fall, and the hand that takes it
    if st > 0.01:
        part = (int(s.scene) + max(0, s.drops - 1)) % 3
        if s.since < 6:
            part = 0
        if part == 0:  # gold floods up, a wave on every kick
            level = 0.15 + 1.9 * min(1.0, s.since / 1.5) if s.since < 2.5 else 1.25 + 0.55 * voice
            q["rise"] += beats * (0.05 + 0.13 * kick)
            gap = q["climb"] - level
            body = inside(gap, 0.02) * inside(np.abs((q["climb"] - q["rise"]) % 0.5 - 0.25) - 0.13, 0.01)
            wave = np.clip(1 - np.abs(q["climb"] - 1.1 * q["beat"]) / 0.22, 0, 1) * min(1.0, 2.2 * kick)
            rgb += c["gold"] * (body * (0.62 + 0.2 * kick) * q["near"] * st)[:, None]
            rgb += c["flame"] * (body * wave * 0.5 * q["near"] * st)[:, None]
            rgb += c["flame"] * (skin(gap, 0.07) * q["near"] * st)[:, None]
            # what's left of the wings beats across the top
            plume = np.clip(1 - np.abs(q["wing"] - 1.2 * q["back"]) / 0.3, 0, 1) * (y > 0.3) * snare
            rgb += c["feather"] * (plume * q["near"] * st)[:, None]
        elif part == 1:  # gold and silver wound round each other
            q["turn"] += beats / 16 * (0.6 + 1.2 * kick)
            coil = (q["around"] - q["turn"] + 0.30 * y) % 1.0
            half = (coil * 2) % 1.0
            gold = inside(np.abs(half - 0.25) - (0.10 + 0.06 * voice), 0.008)
            pale = inside(np.abs(half - 0.75) - (0.06 + 0.035 * snare), 0.008)
            rgb += c["gold"] * (gold * (0.75 + 0.25 * kick) * q["near"] * st)[:, None]
            rgb += c["feather"] * (pale * 0.8 * q["near"] * st)[:, None]
        else:  # the last feathers come down into the gold
            rise = -0.75 + 0.75 * voice + 0.3 * kick
            sea = inside(y - rise, 0.02)
            rgb += c["gold"] * (sea * (0.5 + 0.3 * kick) * q["near"] * st)[:, None]
            for i in range(3):
                drift = 0.10 * np.sin(q["clock"] * 0.8 + 2 * i) * x
                lane = np.array([0.0, 0.55, 0.3, 0.8], np.float32)[q["side"]]
                place = 1.25 - 2.6 * ((q["clock"] / 12 + i / 3 + lane) % 1.0)
                quill = inside(np.abs(y - place + drift) - 0.15, 0.02)
                rgb += c["feather"] * (quill * (1 - 0.6 * sea) * q["near"] * st)[:, None]
            rgb += c["flame"] * (skin(y - rise, 0.09) * q["near"] * st)[:, None]

        # The one who fell: nothing but a dark shape at the front, with a spark where it bleeds
        man = q["front"] * q["rail"] * inside(np.abs(x) - 0.17, 0.01)
        rgb *= (1 - man * st)[:, None]
        wound = q["ffloor"] * inside(np.abs(x - 0.24) - 0.07, 0.01)
        rgb *= (1 - wound * st)[:, None]
        rgb += c["blood"] * (wound * (0.65 + 0.35 * kick) * st)[:, None]
        if s.since < 3:  # the wings go, up and out
            tear = -0.6 + 1.5 * s.since
            for lag in (0.0, 0.5):
                rip = q["post"] * inside(np.abs(y + 0.12 * np.sin(17 * x + 9 * lag) - tear + lag) - 0.16)
                rgb += c["feather"] * (rip * q["near"])[:, None]

    # --- the flame: his voice, always on the front floor
    here = (1 - 0.85 * st) * alive
    if h.note and here > 0.3:
        q["sparks"] = q["sparks"][-4:] + [[0.0, len(q["sparks"]) % 2]]
    if here > 0.01:
        flick = 0.85 + 0.15 * np.sin(q["clock"] * 5.1) * np.sin(q["clock"] * 3.3)
        size = (0.16 + 0.42 * voice) * (0.4 if s.togo < 8 else 1.0)
        flame = q["ffloor"] * inside(np.abs(x) - size, 0.03)
        rgb *= (1 - flame * here)[:, None]
        rgb += (c["gold"] * 0.4 + c["flame"] * 0.6) * (flame * flick * here)[:, None]
        for one in q["sparks"]:
            one[0] += beats
            if one[0] < 4:
                go = -1 + 1.25 * (1 - np.exp(-one[0] / 1.2))
                mote = q["fpost"] * inside(np.abs(y - go) - 0.13, 0.02) * ((x > 0) == bool(one[1]))
                rgb += c["gold"] * (mote * (1 - one[0] / 4) * here)[:, None]

    # Before a chorus the wings close over everything
    want = 0.3 + 0.7 * np.clip((s.togo - 1) / 7, 0, 1) if s.togo < 90 and s.since > 4 else 1.0
    if s.drop:
        q["hold"] = 1.0
    else:
        ease("hold", float(want), 0.4)
    rgb *= q["hold"]
