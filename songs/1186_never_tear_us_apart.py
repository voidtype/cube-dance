"""Two brass bowls with nothing between them. In the verse a half-globe stands on the left posts and another on the
right, beaten in hoops, with a wide black gap between. A hand pump draws the air out in pale blue puffs, a stroke to
every beat, and the bowls ring when the strings are struck. In the last two beats before the chorus it all goes dark.

The chorus slams the halves together. One hard gold seam stands in the middle and the teams set off from it: great
red-brown blocks galloping outwards along the rails, the globe going dark where they pass, the seam wrenched one way
and the other and never giving. At the second slam the horses are gone. The globe hangs there alone, black,
with one gold seam turning slowly round it and a thin rim of cold air.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Never Tear Us Apart", "artist": "INXS", "bpm": 128.84, "seconds": 186}
SWATCHES = {"brass": "#d9700f", "gold": "#ffcf45", "umber": "#c02c08", "air": "#5fa8ff"}


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    ax, plain = np.abs(x), ~at.corner
    front, back, rail = z > 0.74, z < -0.74, np.abs(y) > 0.74
    # The road the horses take: out from the middle of the front, round the corner and off down the side
    road = np.where(front, ax, np.where(ax > 0.74, 1 + (1 - z) / 2, 2 + (1 - ax)))
    post = at.post & plain
    square = np.maximum(ax, np.abs(y))
    return {
        "hero": Hero("stab", 280, 1800), "score": Score(fade=False), "at": at, "front": front, "post": post,
        "ax": ax.astype(np.float32), "road": road.astype(np.float32), "file": np.where(np.abs(y) > 0.88, 0.10, 0.0).astype(np.float32),
        "rail": rail & plain & ~post, "near": np.where(front, 1.0, 0.45).astype(np.float32),
        # the bowls: hoops across the posts, closer together towards the lips
        "hoops": (np.cos(y * (7.5 + 3 * np.abs(y))) > -0.45) & post & (np.abs(y) < 0.80),
        "angle": np.arctan2(x, y).astype(np.float32), "rim": front & (z > 0.97) & (square > 0.9) & plain,
        "halo": back & (square < 0.74) & plain,
        "trot": 0.0, "tilt": 0.0, "clock": 0.0, "stroke": 9.0, "puffs": [], "taut": 0.0, "beat": 0.0, "snare": 0.0,
        "slams": 0, "age": 999.0, "was": False, "turn": 0.0,
    }


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["puffs"].clear()
        st.update(slams=0, age=999.0, was=False, tilt=0.0, turn=0.0)
    alive = min(1.0, 3 * f.energy)
    st["clock"] += beats
    st["age"] += beats
    st["beat"] = 1.0 if ear.beat else st["beat"] * np.exp(-beats / 0.5)
    st["snare"] = 1.0 if ear.snap else st["snare"] * np.exp(-beats / 0.4)
    st["taut"] = 1.0 if h.note else st["taut"] * np.exp(-beats / 0.7)
    # The halves only shut for a chorus the deck knows of. Whatever comes back before it is just the last pull
    song = f.track if f.track and f.track.phrase else None
    chorus = song.phrase.kind == "chorus" if song else False
    if (chorus and not st["was"] and f.energy > 0.1) if song else s.drop:
        st.update(slams=st["slams"] + 1, age=0.0, turn=0.0)
        st["puffs"].clear()
    st["was"] = chorus and (st["was"] or f.energy > 0.1)
    age, shut, alone = st["age"], st["slams"] == 1, st["slams"] >= 2
    near = song and not chorus and song.next_phrase and song.next_phrase.kind == "chorus" and song.next_phrase_in is not None
    breath = float(np.clip((song.next_phrase_in / s.span - 0.3) / 2.0, 0.03, 1)) if near else 1.0

    if st["slams"] == 0:
        # --- two bowls, and the pump ----------------------------------------------------------------------------------------
        ring = 0.75 + 0.25 * np.cos(14 * g.y - 9 * st["clock"]) * st["taut"]
        glow = 0.34 + 0.16 * ear.voice + 0.34 * st["taut"]
        rgb += c["brass"] * (st["hoops"] * st["near"] * ring * glow * alive)[:, None]
        if ear.beat:
            st["puffs"] = st["puffs"][-2:] + [0.0]
        st["puffs"] = [q + beats for q in st["puffs"] if q < 2.2]
        for q in st["puffs"]:
            puff = st["post"] * np.clip(1.6 - np.abs(g.y + 0.95 - 1.0 * q) * 6, 0, 1) * np.exp(-q / 1.1) * alive
            rgb *= (1 - puff)[:, None]
            rgb += c["air"] * (puff * np.where(st["front"], 0.95, 0.4))[:, None]
    elif shut:
        # --- the slam ------------------------------------------------------------------------------------------------------------
        dash = float(np.clip(1.6 - 0.55 * age, 0, 1))
        if dash > 0.01:
            shutting = np.clip((st["ax"] - 1.05 + 3.2 * age) * 12, 0, 1) * np.where(st["front"], 1.0, 0.6)
            rgb += c["gold"] * (shutting * dash * np.clip(1.3 - 0.5 * age + 0.5 * st["ax"] - 0.5, 0, 1))[:, None]
        # --- the horses -------------------------------------------------------------------------------------------------------------
        teams = 1 - dash
        st["trot"] += beats * (0.30 + 0.34 * st["beat"]) * (0.3 + 0.7 * s.drive)
        step = (st["road"] + st["file"] - st["trot"]) % 0.9
        horse = step < 0.52
        glow = 0.16 + 0.12 * ear.rumble + 0.20 * st["taut"]
        rgb += c["brass"] * (st["hoops"] * ~horse * st["near"] * glow * teams * alive)[:, None]
        body = st["rail"] * horse * np.where(st["front"], 1.0, 0.6)
        rgb += c["umber"] * (body * teams * alive * (0.85 + 0.35 * st["beat"]))[:, None]
        # --- and the seam, wrenched but never giving ------------------------------------------------------------------------------------
        st["tilt"] += (0.30 * np.sin(np.pi * st["clock"] / 8) + 0.05 * st["taut"] * np.sin(st["clock"] * 26) - st["tilt"]) * (1 - np.exp(-beats / 0.4))
        off = np.abs(g.x * np.cos(st["tilt"]) - g.y * np.sin(st["tilt"]))
        seam = st["rail"] * np.clip((0.115 - off) * 30 + 0.5, 0, 1) * np.where(st["road"] >= 1, 0.5, 1.0) * (age > 0.25)
        rgb *= (1 - seam)[:, None]
        rgb += c["gold"] * (seam * (0.85 + 0.35 * st["taut"]))[:, None]
    else:
        # --- alone: one seam turning, and a rim of air ---------------------------------------------------------------------------
        st["turn"] += beats * np.pi / 16
        flare = np.exp(-age / 1.5)
        behind = (st["turn"] - st["angle"]) % np.pi    # the seam goes right through, so it shows at both ends
        wide = 0.13 + 0.05 * st["beat"] + 0.9 * flare
        line = np.clip((wide - np.minimum(behind, np.pi - behind)) * 22, 0, 1)
        glow = np.clip(1 - behind / (0.9 + 0.5 * st["taut"]), 0, 1) ** 2 * (0.35 + 0.35 * st["taut"])
        rgb += c["gold"] * (np.maximum(line, glow) * st["near"] * (st["post"] | st["rail"] | (line > 0.5)) * alive)[:, None]
        rim = st["rim"] * (0.34 + 0.25 * ear.voice + 0.35 * st["snare"]) + st["halo"] * 0.22
        rgb += c["air"] * (rim * (1 - line) * alive)[:, None]
    # held right down in the last two beats before the halves meet
    rgb *= breath
