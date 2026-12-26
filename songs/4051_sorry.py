"""A dog with a chewed slipper. A low biscuit-brown shape creeps along the floor edge towards a ragged
turquoise slipper in the corner, a shuffle for every sung note, gets there too soon and slinks back. At the drop
the tail gets the better of it: a fat golden blur thumping post to post, exactly on the beat, while the
slipper is tossed round the crowd's side one note at a time. Then it runs laps to fetch the slipper, paws
the floor for forgiveness, and at last brings the other slipper too, running into itself coming back.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Sorry", "artist": "Justin Bieber", "bpm": 100.0, "seconds": 200}
SWATCHES = {"biscuit": "#a8501c", "gold": "#ff9d14", "nose": "#ffe2a8", "slipper": "#00d8c8", "lining": "#b8fff0",
            "rug": "#4a1230"}
SWING = 1.12  # how far the tail goes each way, in radians from straight up


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32) / 1.3
    at = Place(cube)
    # Once round the front like a clock with four sides: 0 bottom left, 1 top left, 2 top right, 3 bottom right.
    # A light behind the front counts with the front light it is behind.
    side = np.stack((-x, y, x, -y)).argmax(axis=0)
    along = np.select([side == 0, side == 1, side == 2], [y, x, -y], -x)
    chewed = np.sin(17 * x + 3 * y) + np.sin(13 * y - 5 * z) + 1.6 * (at.grain - 0.5)  # the ragged edge
    return {"hero": Hero("voice", 300, 1400), "score": Score(), "x": x, "y": y, "z": z,
            "lap": ((side + np.clip(along * 0.5 + 0.5, 0, 0.9999)) % 4).astype(np.float32),
            "lean": np.arctan2(x, y + 1.02).astype(np.float32), "chewed": chewed.astype(np.float32),
            "front": np.where(z > 0.75, 1.0, np.where(z > -0.75, 0.75, 0.35)).astype(np.float32),
            "face": (z > 0.75).astype(np.float32),
            "dog": -0.7, "shy": 0.0, "blur": np.zeros(cube.n, np.float32), "phase": 0.0, "thud": 0.0, "end": 1,
            "stop": 3.0, "toss": 3.0, "land": 0.0, "scraps": 0.0, "patch": 0, "run": 0.0, "paw": 0.0, "hand": 1}


def behind(lap, head):
    """How far a light is behind something running round the front, in sides."""
    return (head - lap) % 4


def render(f, rgb):
    st, c = f.state, f.colour
    h, x, y, front, lap = st["hero"], st["x"], st["y"], st["front"], st["lap"]
    s = st["score"].follow(f, h)
    ear = s.ear
    if f.discontinuity:
        st["blur"][:] = 0
    beats = float(f.dt / s.span)
    alive = min(1.0, 3 * f.energy)
    glad = float(np.clip((s.storm - 0.5) / 0.25, 0, 1))  # 0 is sorry, 1 is forgiven
    scene = (s.scene + (s.drops > 1)) % 4 if s.drops else 0
    wag, fetch, beg = scene in (0, 2), scene in (1, 3), scene == 2

    # --- creeping up to say sorry -------------------------------------------------------
    if h.note:
        st["dog"] += 0.13 if st["shy"] <= 0 else 0.0
        if st["dog"] > 0.35:  # too soon
            st["shy"] = 4.0
    if st["shy"] > 0:
        st["shy"] -= beats
        st["dog"] += (-0.75 - st["dog"]) * (1 - np.exp(-beats / 1.2))
    st["paw"] = 1.0 if ear.kick else st["paw"] * float(np.exp(-beats / 0.6))
    if ear.kick:
        st["hand"] = -st["hand"]
    low = (1 - glad) * alive
    if low > 0.01:
        dog = float(st["dog"])
        body = (np.abs(x - dog + 0.1) < 0.42) & (y < -0.78)
        ears = (np.abs(x - dog - 0.2) < 0.06) & (y < -0.6)
        rgb += c["biscuit"] * ((body | ears) * front * low)[:, None]
        nose = np.abs(x - dog - 0.36 - 0.10 * st["paw"]) < 0.07
        rgb += c["nose"] * (nose * (y < -0.8) * st["face"] * low)[:, None]
        # the ends of the floor it might be sent back to, and the tail trying not to wag
        rgb += c["rug"] * ((y < -0.8) * ~body * front * low * 0.55)[:, None]
        twitch = np.abs(st["lean"] - 0.35 * float(np.sin(np.pi * st["phase"]))) < 0.10
        rgb += c["biscuit"] * (twitch * (y > 0.7) * front * low * (0.3 + 0.7 * s.drive))[:, None]

    # --- the tail -------------------------------------------------------------------------
    st["phase"] += beats
    if ear.beat:  # it lands on a post on every beat
        st["phase"] += (round(st["phase"]) - st["phase"]) * 0.5
    swing = float(np.cos(np.pi * st["phase"]))
    swing = float(np.sign(swing)) * abs(swing) ** 0.7
    st["blur"] *= float(np.exp(-beats / (0.15 if wag else 0.1)))
    if wag and glad > 0.05:
        fat = 0.17 if beg else 0.24
        for way in ((1, -1) if beg else (1,)):  # begging, it wags so hard there seem to be two
            np.maximum(st["blur"], np.clip((fat - np.abs(st["lean"] - way * SWING * swing)) * 14, 0, 1), out=st["blur"])
    rgb += c["gold"] * (st["blur"] * (y > -0.8) * front * glad * alive * 0.95)[:, None]
    rgb += c["nose"] * (np.clip(st["blur"] * 5 - 4, 0, 1) * (y > -0.8) * front * glad * alive * 0.35)[:, None]
    if ear.kick:
        st["thud"], st["end"] = 1.0, 1 if swing > 0 else -1
    st["thud"] *= float(np.exp(-beats / 0.45))
    if glad > 0.05:
        # the thump runs along the floor from that post, under everything
        reach = 2.1 * (1 - st["thud"] ** 1.5)
        gone = np.abs(x - st["end"]) if not beg else np.abs(np.abs(x) - 1)
        hit = (y < -0.8) * np.clip((0.35 - np.abs(gone - reach * (0.5 if beg else 1))) * 10, 0, 1)
        rgb += c["gold"] * (hit * front * st["thud"] ** 0.5 * glad * s.drive)[:, None]

    # --- a good shake: scraps of slipper fly off on the snare ---------------------------------
    if ear.snap:
        st["scraps"], st["patch"] = 1.0, st["patch"] + 1
    st["scraps"] *= float(np.exp(-beats / 0.5))
    if s.drive > 0.3 and glad > 0.05:
        far = np.abs(x + (0.8 if st["patch"] % 2 else -0.8)) + 0.5 * np.abs(y - 0.8)
        bits = (st["chewed"] > 0.35) & (far < 1.05 - 0.5 * st["scraps"])
        rgb += c["slipper"] * (bits * (y > -0.3) * front * st["scraps"] * glad * s.drive * 0.85)[:, None]

    # --- fetch! -----------------------------------------------------------------------------
    st["run"] += beats * (0.75 + 0.35 * ear.thump)
    if fetch and glad > 0.05:
        for way in ((1, -1) if scene == 3 else (1,)):
            head = st["run"] * way
            gap = behind(lap, head) if way > 0 else (lap - head) % 4
            long = 0.95 if scene == 3 else 1.35
            legs = 0.45 + 0.55 * (np.sin(16 * gap + 9 * st["run"]) > -0.2)
            rgb += c["gold"] * ((gap < long) * legs * front * glad * alive * 0.85)[:, None]
            rgb += c["biscuit"] * ((gap > long) * (gap < long + 0.3) * front * glad * alive)[:, None]
            jaws = np.minimum(gap, 4 - gap) < 0.20 + 0.03 * st["chewed"]
            rgb *= (1 - 0.9 * jaws * glad)[:, None]
            rgb += c["slipper"] * (jaws * front * glad * alive)[:, None]
    rgb *= float(s.light * (1 - 0.3 * h.shine))

    # --- the slipper: every note throws it to the next place round the front -----------------------
    if h.note:
        st["stop"] += (0.5 if h.pitch < 0.55 else 1.0) if glad > 0.5 else 0.0
        st["land"] = 1.0
    st["land"] *= float(np.exp(-beats / 0.5))
    if glad < 0.5:
        st["stop"] = 3.0 + 4 * round((st["toss"] - 3.0) / 4)  # back in its corner
    was = st["toss"]
    st["toss"] += (st["stop"] - was) * (1 - float(np.exp(-beats / 0.13)))
    off = np.abs((lap - st["toss"] + 2) % 4 - 2)
    size = 0.19 + 0.07 * st["land"] + min(0.5, abs(st["toss"] - was) * 1.5)  # stretched while it flies
    rag = np.clip((size + 0.045 * st["chewed"] - off) * 22, 0, 1) * front
    show = float(alive * s.hero_light * (0.55 + 0.45 * max(h.shine, st["land"])))
    rgb *= (1 - 0.9 * rag * show)[:, None]
    rgb += c["slipper"] * (rag * show)[:, None]
    core = np.clip((0.6 * size - off) * 20, 0, 1) * st["face"]
    rgb += c["lining"] * (core * st["land"] * show * 0.8)[:, None]
