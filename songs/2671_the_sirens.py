"""Odysseus had his crew plug their ears with wax and rope him to the mast. The right front post is the mast: bone, with
a dark figure on it under five turns of rope that bite on the snare. Blunt blue oars row along the bottom on the beat,
deaf and steady the whole song. Threads of silver-green song climb the other posts, run along the top and curl down
round him. The drop is the song at full strength: green pours along every line toward the mast, which bows, and the
ropes glow. Later it coils up all the posts, ties them all, and swells from side to side. The oars just go on dipping.
"""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "The Sirens", "artist": "Mefjus;Mefjus;Mefjus", "bpm": 172, "seconds": 347}
SWATCHES = {"song": "#12ff8c", "silver": "#c8ffe4", "bone": "#e8c896", "rope": "#ff6a10", "sea": "#1a48ff"}
KNOBS = {"song": Knob(1.0, 0, 1.4), "ropes": Knob(1.0, 0, 1.5)}
PADS = {"sing": Pad("hold", "song")}
THREADS = 10


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    post = cube.posts | cube.corners
    cx, cz = np.where(x > 0, 1.2, -1.2), np.where(z > 0, 1.2, -1.2)
    turn = np.arctan2(z - cz, x - cx) / (2 * np.pi)  # round its own post, -0.5 to 0.5
    mast = post & (x > 0) & (z > 0)
    top = cube.rails & (y > 0)
    flat = np.minimum((1.3 - x) + np.where(np.abs(z) < 1.0, 1.3 - z, np.where(z < 0, 2.6, 0)), 5.2)
    # Metres still to go to the top of the mast. Negative is on the way down it.
    togo = np.where(mast, y - 1.3, np.where(post, flat + 1.3 - y, flat))
    togo = np.where(cube.rails & (y < 0), 99, togo)
    side = np.where(cube.rails, y - np.where(y > 0, 1.2, -1.2), 0.17 * np.sin(2 * np.pi * turn))
    deck = cube.rails & (y < 0)
    row = np.where(np.abs(z) > 1.0, x, z)
    return {"hero": Hero("lead", 280, 1000), "score": Score(), "x": x, "y": y, "turn": turn.astype(np.float32),
            "post": post, "mast": mast, "top": top, "togo": togo.astype(np.float32), "side": side.astype(np.float32),
            "deck": deck, "row": row.astype(np.float32), "dip": y < -1.2, "lean": (x - 1.2).astype(np.float32),
            "at": np.full(THREADS, -9.0), "next": 0, "gap": 0.0, "flow": 0.0, "count": 0, "bite": 0.0, "bow": 0.0,
            "pour": 0.0, "stroke": 0.0, "all": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, y = s.ear, st["y"]
    if f.discontinuity:
        st["at"][:] = -9
        st.update(pour=0.0, bite=0.0)
    step = 0.0 if f.freeze else f.dt / s.span

    def ease(name, goal, beats):
        st[name] += (goal - st[name]) * (1 - np.exp(-step / beats))
        return st[name]

    beat = s.drive > 0.45
    full = (s.drops > 0 and (beat or s.since < 16) and not (s.togo < 16 and s.since > 24)) or f.pad["sing"].held
    if s.drop:
        st["pour"] = 1.0
        st["bite"] = 1.0
    pour = ease("pour", float(full), 0.2 if full else 1.5)
    st["flow"] += step
    if ear.beat:
        st["count"] += 1
    st["bite"] = 1.0 if ear.snap else st["bite"] * np.exp(-step / 0.5)
    scene = s.scene % 4 if full else 0

    # --- the oars: a pull on one beat, back through the air on the next -----------------------
    phase = float(getattr(f.audio, "beat", 0.0) or 0.0) % 1.0
    pull = st["count"] % 2 == 0
    glide = phase * phase * (3 - 2 * phase)
    ease("stroke", (glide if pull else 1 - glide) * 0.30, 0.08)
    blade = ((st["row"] + st["stroke"]) / 0.52) % 1.0 < 0.46
    wet = 0.62 + 0.38 * ear.thump if pull else 0.0
    oars = st["deck"] & blade
    rgb += c["sea"] * (oars * np.where(st["dip"], wet, 0.20 + 0.7 * wet))[:, None]
    rgb += c["silver"] * (oars * st["dip"] * (0.55 * ear.thump if pull else 0.0))[:, None]

    # --- the threads: each note of the song sends one ----------------------------------------
    at = st["at"]
    at -= 1.15 * step
    st["gap"] += step
    if st["gap"] > 0.9 and (h.note or beat and ear.beat and st["count"] % 2 == 0):
        at[st["next"]] = 5.3
        st["next"], st["gap"] = (st["next"] + 1) % THREADS, 0.0
    d = st["togo"]
    weave = np.sin(3.2 * d + 1.6 * st["flow"])
    on = (st["side"] * weave > -0.02).astype(np.float32)
    if pour < 0.98:
        back = d[:, None] - at[None, :].astype(np.float32)  # metres behind each head
        tail = np.where((back > 0) & (back < 1.0), 1 - 0.75 * back, 0).max(axis=1)
        head = ((back > -0.02) & (back < 0.12)).any(axis=1)
        glow = (1 - pour) * (0.75 + 0.25 * h.level) * f.knob["song"]
        rgb += c["song"] * (tail * on * glow)[:, None]
        rgb += c["silver"] * (head * glow * (d < 50))[:, None]

    # --- the song at full strength ------------------------------------------------------------
    air = d < 50
    if pour > 0.02:
        surge = 0.62 + 0.38 * ear.thump
        if scene == 1:  # it coils up every post at once
            coil = (1.1 * y - st["turn"] - 0.5 * st["flow"]) % 1.0
            ribbon = np.where(st["post"], coil < 0.5, ((d + 0.7 * st["flow"]) / 0.9) % 1.0 < 0.38)
            crest = np.where(st["post"], coil < 0.09, False)
        elif scene == 3:  # it swells from one side to the other and back
            swell = 1.3 * np.sin(np.pi * st["flow"] / 4)
            gap = np.abs(st["x"] - swell - 0.35 * np.sin(2.4 * y + 0.8 * st["flow"]))
            ribbon, crest = gap < 0.65, np.abs(gap - 0.6) < 0.06
        else:  # it runs along every line to the mast, and down it
            wave = ((d + 1.0 * st["flow"] + 0.16 * weave) / 1.3) % 1.0
            ribbon, crest = wave < 0.56, wave < 0.08
        rgb += c["song"] * ((ribbon & air) * surge * np.where(on > 0, 1.0, 0.35) * pour * f.knob["song"])[:, None]
        rgb += c["silver"] * ((crest & air) * pour * 0.9)[:, None]

    # --- the mast, the man and the ropes --------------------------------------------------------
    mast = st["mast"]
    bow = ease("bow", pour * (0.10 + 0.10 * np.sin(np.pi * st["flow"] / 4)), 0.4)
    bend = bow * (1 - np.square(y / 1.3))
    wood = mast & (np.abs(st["lean"] + bend) < 0.16)
    man = np.abs(y - 0.12) < 0.62
    rgb[mast & man] *= 0.12
    rgb += c["bone"] * (wood * ~man * (0.42 - 0.2 * pour))[:, None]
    tied = st["post"] if scene == 2 and full else mast
    tight = 0.24 - 0.05 * st["bite"]
    lace = (y - 0.12 + 0.10 * st["turn"]) / tight
    rope = tied & (np.abs(lace) < 2.5) & (np.abs(lace - np.round(lace)) < 0.20 + 0.10 * st["bite"])
    if tied is not mast:
        rgb[tied & (np.abs(lace) < 2.5)] *= 0.25
    rgb *= (1 - rope)[:, None]
    rgb += c["rope"] * (rope * (0.45 + 0.55 * max(st["bite"], 0.4 * pour)) * f.knob["ropes"])[:, None]
    rgb *= max(s.light, 0.3 * s.hero_light) * min(1.0, 5 * f.energy)
    f.light("sing", c["song"], 0.3 + 0.7 * h.level)
