"""A practice room with a metronome. One slim ivory arm is hinged at the bottom of the front face and swings
across it, reaching a post on every beat, while a brass weight slides down the two front posts and makes it tick
twice as fast at the end of each eight bars. Blue notes practise a climb up the posts a key at a time. They
stumble before the top, tumble down and try again.

The drop gets the passage right. From the middle of the floor the run goes out to the corners, up all four posts
and over the top to meet itself, sixteen clean keys without a slip. Then the left hand joins in brass going the
other way, then both play it as a canon with each post a beat behind the last, then in big held chords.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Etude (Original Mix)", "artist": "Nero", "bpm": 123, "seconds": 257}
SWATCHES = {"ivory": "#fff0cc", "blue": "#1238ff", "sky": "#6f9dff", "brass": "#e07a10"}
SLIPS = (5, 6, 4, 7, 5, 7)  # how far each try gets


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    post = (np.abs(x) > 0.84) & (np.abs(z) > 0.84)
    middle = 4 * (1 - np.minimum(np.minimum(np.abs(x), np.abs(z)) / 0.84, 1))
    # The run as one road: 0 to 4 along the floor, 4 to 12 up a post, 12 to 16 over the top
    road = np.where(post, 4 + 4 * (y + 1), np.where(y > 0, 12 + middle, 4 - middle)).astype(np.float32)
    road = np.clip(road, 0, 15.99)
    front = np.clip((z - 0.75) * 20, 0, 1).astype(np.float32)
    order = np.array([1, 3, 2, 0])  # quarters going round, starting at the front
    return {"hero": Hero("lead", 330, 1000), "score": Score(), "x": x, "y": y, "z": z, "post": post,
            "key": road.astype(int), "gap": (road % 1.0) < 0.84, "front": front, "stage": 0.45 + 0.55 * front,
            "lag": order[at.quarter] * 4, "lean": np.arctan2(x, y + 1.25).astype(np.float32),
            "held": np.zeros(16), "hands": np.zeros((2, 16)), "last": -1, "try": 0, "climb": 0, "height": 0.0, "slip": 0.0,
            "tick": np.zeros(2), "side": 0, "swing": 0.0, "was": 0.0, "chord": np.zeros(16), "n": 0, "thump": 0.0, "clap": 0.0, "slam": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["held"][:], st["hands"][:], st["chord"][:] = 0, 0, 0
        st["climb"], st["height"], st["slip"] = 0, 0.0, 0.0
    storm = s.storm > 0.5
    busy = storm or s.drive > 0.55
    nearly = s.togo < 4 and not storm  # the last bar before a drop: only the arm
    phase = float(np.clip(f.audio.beat, 0, 0.999))
    count = ear.beats + phase
    key, gap, stage, front = st["key"], st["gap"], st["stage"], st["front"]
    if ear.kick or ear.beat:
        st["thump"] = 1.0
    if ear.snap:
        st["clap"] = 1.0
    if s.drop:
        st["slam"] = 1.0
        st["hands"][0, ::2] = 1.0  # both hands come down at once, then the run sets off
        st["hands"][1, 1::2] = 1.0
        st["chord"][::2] = 1.0
    st["thump"] *= np.exp(-beats / 0.5)
    st["clap"] *= np.exp(-beats / 0.5)
    st["slam"] *= np.exp(-beats / 2)
    show = np.zeros((len(rgb), 3), np.float32)

    # --- keys already played keep ringing ---------------------------------------------
    st["held"] *= np.exp(-beats / (1.2 if busy else 3.5))
    st["hands"] *= np.exp(-beats / 0.8)
    st["chord"] *= np.exp(-beats / 1.1)

    if storm:
        # --- the passage, played right ---------------------------------------------------
        scene = s.scene % 4
        now = int(4 * count) % 16
        if now != st["last"]:
            for step in range((now - st["last"]) % 16 if st["last"] >= 0 and (now - st["last"]) % 16 < 5 else 1):
                k = (now - step) % 16
                st["hands"][0, k] = max(st["hands"][0, k], np.exp(-step / 3.4))
                st["hands"][1, 15 - k] = max(st["hands"][1, 15 - k], np.exp(-step / 3.4))
            st["last"] = now
        right, left = st["hands"]
        if scene == 3:  # each post a beat behind the last
            here = key
            glow = np.exp(-((4 * count - st["lag"] - here) % 16) / 4.0)
            other = np.exp(-((4 * count - st["lag"] + 8 - here) % 16) / 2.0)
        elif scene == 2:  # held chords, a new one on every kick
            glow, other = 0.75 * st["chord"][key], 0.0 * left[key]
        else:
            glow, other = right[key], left[key] * (scene == 1)
        if ear.beat:
            st["n"] += 1
            root = (0, 2, 1, 3)[st["n"] // 4 % 4]
            st["chord"][[(root + j + 4 * (st["n"] % 2)) % 16 for j in (0, 4, 7, 11)]] = 1.0
            st["chord"][[(root + j + 1) % 16 for j in (2, 9)]] = 0.8
        if s.since < 1.5:
            glow = np.maximum(glow, right[key])
        glow, other = glow * (glow > 0.22), other * (other > 0.22)  # hard ends, dark between
        head = np.clip((glow - 0.72) * 4, 0, 1)
        push = 0.70 + 0.35 * st["thump"] + 0.4 * st["slam"]
        show += c["blue"] * (glow * gap * push * 1.15)[:, None] + c["sky"] * (glow**2 * gap * 0.35)[:, None]
        show += c["ivory"] * (head * gap * (0.45 + 0.65 * h.level))[:, None]
        if scene in (1, 3):
            show += c["brass"] * (other * gap * push)[:, None]
        if scene == 2:  # and the clap answers on the other keys
            show += c["brass"] * (gap * (key % 4 == (st["n"] + 2) % 4) * st["clap"] * 0.9)[:, None]
        st["climb"], st["height"] = 0, 0.0
    else:
        # --- practising ---------------------------------------------------------------------
        if h.note or busy and ear.beat and h.since > 0.6:
            st["climb"] += 1
            st["held"][min(15, 3 + st["climb"])] = 1.0
            if st["climb"] > SLIPS[st["try"] % len(SLIPS)]:
                st["try"] += 1
                st["climb"], st["slip"] = 0, 1.0
        st["slip"] *= np.exp(-beats / 0.8)
        st["height"] += (st["climb"] - st["height"]) * (1 - np.exp(-beats / (0.08 if st["climb"] > st["height"] else 0.6)))
        up = 3.5 + st["height"]
        filled = st["post"] & (key <= up)
        tip = st["post"] & (key == int(up))
        wide = stage if busy else 0.12 + 0.88 * front
        calm = 1.0 if not nearly else 0.15
        show += c["blue"] * (filled * gap * wide * (0.45 + 0.45 * st["thump"] * busy) * calm)[:, None]
        show += c["sky"] * (st["held"][key] * gap * wide * 0.8 * calm)[:, None]
        show += c["ivory"] * (tip * gap * wide * (0.3 + 0.7 * h.level) * calm)[:, None]
        # a slip scatters wrong keys along the floor
        wrong = gap & (key < 4) & ((key * 7 + st["try"]) % 3 > 0)
        show += c["sky"] * (wrong * wide * st["slip"] * calm)[:, None]
        # the keyboard itself: every other key, breathing with the bass
        board = gap & ~st["post"] & (key % 2 == st["try"] % 2)
        show += c["blue"] * (board * wide * (0.20 + (0.55 if busy else 0.15) * ear.rumble) * calm)[:, None]
    rgb += show * alive
    rgb *= s.light

    # --- the metronome ------------------------------------------------------------------------
    old = ear.beats % 32
    weight = 0.75 - 1.4 * ((old + phase) / 32)
    pace = 2 if old >= 24 and busy else 1 if busy else 0.5
    angle = 0.40 * np.cos(np.pi * (count * pace))
    fast = angle - st["was"]
    st["was"] = angle
    side = int(angle > 0)
    if side != st["side"] and abs(angle) > 0.02:
        st["side"] = side
    st["tick"][side] = max(st["tick"][side], np.clip((abs(angle) - 0.33) / 0.06, 0, 1))
    st["tick"] *= np.exp(-beats / 0.22)
    way = 1 if fast >= 0 else -1
    behind = (angle - st["lean"]) * way  # radians since the arm went by
    arm = (np.abs(behind) < 0.055) * 1.0 + ((behind > 0) & (behind < 0.30)) * np.clip(1 - behind / 0.30, 0, 1) * 0.35
    y = st["y"]
    seen = arm * ((y > 0.8) | st["post"] & (y > 0.3)) * (front + 0.25 * (1 - front))
    hinge = (y < -0.8) & (np.abs(st["x"]) < 0.16) & (front > 0.5)
    lamp = alive * max(s.hero_light, 0.35 * alive)
    clear = 1 - 0.75 * np.minimum(seen, 1)
    rgb *= clear[:, None]
    rgb += c["ivory"] * ((seen * 1.15 + hinge * 0.8) * lamp)[:, None]
    bead = st["post"] & (np.abs(y - weight) < 0.11) & (front > 0.5)
    glow = st["tick"][(st["x"] > 0).astype(int)]
    rgb[bead] = (c["brass"] * 0.7 + c["ivory"] * glow[bead][:, None]) * lamp
