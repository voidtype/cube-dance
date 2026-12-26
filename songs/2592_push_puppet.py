"""A push-button puppet: a wooden zebra of black and white beads on elastic, standing on a red drum.

The four posts are its legs, the top rail its striped back, the red floor the drum. A kick is the thumb
pressing: knees go, the beads squash down the posts and pile up on the floor. A snare lets go, and it snaps
up past straight and quivers. The bass plays the legs one at a time. In a breakdown it's a heap that keeps
trying to get up. At the drop it twangs upright so hard every bead flies off its string and clacks back.
Then it marches, leans like a drunk with its stripes running, tap-dances, and leaps on every snare.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Stand Up", "artist": "Friction vs Camo & Krooked ft. Dynamte MC, Friction, Camo, Krooked, Dynamte MC",
        "bpm": 174.0, "seconds": 261}
SWATCHES = {"white": "#fff2dc", "drum": "#ff1420", "brass": "#ffc21a", "thumb": "#ff5a9a"}
BEADS = 9
FEET = np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]], np.float32)  # front left, front right, then the back


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T.astype(np.float32)
    front = z > 0.95
    upright = (np.abs(x) > 0.95) & (np.abs(z) > 0.95)
    leg = np.where(front, np.where(x < 0, 0, 1), np.where(x > 0, 2, 3))
    share = np.stack([np.clip(0.5 + 0.5 * a * x / 1.3, 0, 1) * np.clip(0.5 + 0.5 * b * z / 1.3, 0, 1) for a, b in FEET], 1)
    along = np.where(np.abs(x) < np.abs(z), x, z)  # distance along a rail
    return {
        "hero": Hero("bass", 45, 260), "talk": Hero("voice"), "score": Score(), "at": at,
        "x": x, "z": z, "y01": cube.xyz01[:, 1].astype(np.float32), "front": front, "leg": leg,
        "legs": np.flatnonzero(upright), "share": share.astype(np.float32),
        "back": np.flatnonzero((y > 0.95) & ~(upright & at.post)), "floor": np.flatnonzero(y < -0.95), "along": along,
        "rope": np.floor((along + 1.4) / 0.35).astype(int) % 2 == 0,
        "fling": cube.rng.uniform(-1, 1, (4, 64)).astype(np.float32),
        "high": np.full(4, 0.15), "speed": np.zeros(4), "want": np.full(4, 0.15),
        "leap": 0.0, "clack": 0.0, "run": 0.0, "clock": 0.0, "next": 0, "press": 0.0, "pose": 0.0, "try": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    bass, talk = st["hero"], st["talk"]
    s = st["score"].follow(f, bass)
    ear, beats = s.ear, min(0.25, f.dt / s.span)
    talk.hear(f.audio, ear, f.dt, s.span)
    if f.discontinuity:
        st.update(leap=0.0, clack=0.0, press=0.0)
        st["high"][:], st["speed"][:], st["want"][:] = 0.15, 0, 0.15
    storm, drive = s.storm, s.drive
    alive = min(1.0, 3 * f.energy)
    hold = float(np.clip(s.togo / 8, 0, 1)) if s.togo < 90 else 1.0
    playing = drive > 0.5
    wild = storm > 0.6 and s.drops > 0
    scene = (s.scene + s.drops - 1) % 4 if wild else -1
    st["clock"] += beats
    want, high, speed = st["want"], st["high"], st["speed"]

    # --- the thumb and the elastic ------------------------------------------------------
    st["press"] *= np.exp(-beats / 0.5)
    if hold < 1:  # the thumb goes in, and stays in, until the drop
        want[:] = 0.10 + 0.5 * hold
        st["press"] = 1.0
    elif playing:
        if ear.kick:
            st["press"] = 1.0
            st["next"] += 1
            n = st["next"]
            if scene == 0:  # marching: opposite legs
                want[:] = np.where((np.arange(4) + n) % 2 == 0, 0.5, 1.0)
            elif scene == 1:  # drunk: one whole side goes
                want[:] = np.where(FEET[:, 0] * (1 if n % 2 else -1) > 0, 0.48, 1.0)
            elif scene == 2:  # tapping: the front legs only
                want[:] = 1.0
                want[n % 2] = 0.45
            elif scene == 3:  # all down
                want[:] = 0.3
            else:
                want[:] = 1.0
                want[[n % 2, 2 + n % 2]] = 0.30
        elif bass.note and scene in (-1, 2):  # the bass picks out a leg
            st["next"] += 1
            want[st["next"] % 2] = 0.55
        if ear.snap:
            want[:] = 1.0
            speed += 2.5
            st["press"] = 0.0
            if scene == 3:
                st["leap"] = 1.0
    else:  # a heap that keeps trying: up over seven beats, then flop
        st["try"] = (st["try"] + beats / 8) % 1.0
        up = st["try"] / 0.85
        climb = 0.15 + 0.62 * up**1.5 if up < 1 else 0.10
        want[:] = climb + 0.10 * talk.level * np.array([1, -1, -1, 1])
    if s.drop:
        want[:], high[:], speed[:] = 1.0, 0.1, 9.0
        st["leap"], st["press"] = 1.6, 0.0
    # A spring that settles in about two beats
    for _ in range(3):
        step = beats / 3
        speed += ((want - high) * 60 - speed * 4.5) * step
        high += speed * step
    low, top = high < 0.07, high > 1.22
    high[low], speed[low] = 0.07, np.abs(speed[low]) * 0.3
    high[top], speed[top] = 1.22, -np.abs(speed[top]) * 0.5
    was = st["leap"]
    st["leap"] = max(0.0, was - beats)
    if was > 0 and st["leap"] == 0:
        st["clack"] = 1.0  # every bead back on its string at once
    st["clack"] *= np.exp(-beats / 0.35)
    leap, clack = min(1.0, st["leap"]), st["clack"]
    st["run"] += beats * (1.0 if scene == 1 else 0.25 if scene == 2 else 0.0)

    # --- the legs: stripes squashed or stretched to wherever the knees are ---------------
    who, y01 = st["legs"], st["y01"]
    leg = st["leg"][who]
    tall = high[leg]
    u = y01[who] / np.minimum(tall, 1.0) * BEADS
    bead = np.floor(u - st["run"]).astype(int)
    if leap > 0:
        u = u + leap * 1.3 * st["fling"][leg, bead % 64] * np.sin(np.pi * min(1.0, 0.25 + leap))
        bead = np.floor(u - st["run"]).astype(int)
    part = np.abs((u - st["run"]) % 1.0 - 0.5)
    fat = 0.5 - 0.24 * leap
    on = (bead % 2 == 0) & (part < fat) & (u < BEADS + 0.01)
    face = np.where(st["front"][who], 1.0, 0.50)
    push = 0.55 + 0.20 * storm + 0.30 * min(1.0, float(np.abs(speed).max()) / 3) + 0.35 * clack
    rgb[who] += c["white"] * (on * face * push * alive)[:, None]
    # The knees: a brass joint riding on top of each leg while it's down
    knee = (np.abs(y01[who] - np.minimum(tall, 0.97)) < 0.045) & (tall < 0.95)
    rgb[who] += c["brass"] * (knee * face * alive)[:, None]

    # --- the back: only there where the legs hold it up -------------------------------------
    over = st["back"]
    held = np.clip((st["share"][over] @ np.minimum(high, 1.1).astype(np.float32) - 0.80) * 9, 0, 1)
    place = (st["along"][over] + 1.4) / 0.29 + st["run"] + 0.8 * leap * np.sin(9 * st["along"][over])
    stripe = (np.floor(place).astype(int) % 2 == 0) & (np.abs(place % 1.0 - 0.5) < fat)
    rgb[over] += c["white"] * (held * stripe * np.where(st["front"][over], 1.0, 0.4) * push * alive)[:, None]

    # --- the heap, and the drum it stands on ---------------------------------------------------
    under = st["floor"]
    down = float(np.clip(1 - high.mean() * 1.25, 0, 1))
    face = np.where(st["front"][under], 1.0, 0.11)
    hit = max(ear.thump * max(drive, 0.3), 0.6 * bass.level * drive)
    skin = np.where(st["rope"][under], 0.42 + 0.58 * hit, 0.05 + 0.75 * ear.thump * drive * (hold == 1))
    rgb[under] += c["drum"] * (skin * face * alive * (0.35 + 0.65 * hold))[:, None]
    pile = (np.floor(st["along"][under] / 0.12 + 40).astype(int) % 3 == 0) & (down > 0.2)
    rgb[under] = np.where(pile[:, None], c["white"] * (0.75 * down * alive * face)[:, None], rgb[under])
    # The thumb: a pink bar in the middle of the drum that shoves in from both sides
    if st["press"] > 0.05:
        wide = 0.20 + 0.65 * st["press"]
        thumb = st["front"][under] & (np.abs(st["x"][under]) < wide)
        rgb[under] = np.where(thumb[:, None], c["thumb"] * (st["press"] * alive * (0.4 + 0.6 * hold)), rgb[under])

    # --- brass sparks off the top corners as it comes up past straight ----------------------------
    past = np.clip((high - 1.03) * 8, 0, 1)
    if past.max() > 0:
        tip = who[y01[who] > 0.90]
        rgb[tip] += c["brass"] * (past[st["leg"][tip]] * np.where(st["front"][tip], 0.9, 0.4) * alive)[:, None]
    rgb *= max(s.light, 0.0)
