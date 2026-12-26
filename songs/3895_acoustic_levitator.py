"""Water held up by sound. Small silver horns face each other, roof and floor, and between them clear beads
hang in neat stacks in mid-air down the four posts, trembling, each with a speck of aqua light inside. The
bass squashes them flat as coins. High notes make them spin and sprout three, four, five lobes, so their
skin climbs one strip of the post while it sinks on the next. The drop turns the sound up past bearing:
every bead bursts into lilac mist, the mist freezes in level shelves, and new beads knit out of it. After
that the beads ride the roof and floor in opposite rings, and one enormous bead turns inside the cube, seen
only where its lobes cut the frame.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Liquid Levity", "artist": "KOAN Sound", "bpm": 148.56, "seconds": 175}
SWATCHES = {"silver": "#dcebf5", "aqua": "#0fe6cf", "lilac": "#a070ff", "deep": "#123a8c"}
GAP = 0.36  # between two places where the sound holds still, half a post is 1
ORDER = np.array([2, 7, 12, 17, 11, 8, 1, 18, 3, 6, 13, 16, 0, 9, 10, 19, 4, 5, 14, 15])  # who's filled in when


def setup(cube):
    at = Place(cube)
    col = np.flatnonzero((np.abs(at.x) > 0.70) & (np.abs(at.z) > 0.70))
    rail = np.flatnonzero(np.abs(at.y) > 0.70)
    spin = np.arctan2(at.z[col] - 0.865 * np.sign(at.z[col]), at.x[col] - 0.865 * np.sign(at.x[col]))
    size = np.linalg.norm(cube.xyz, axis=1)
    return {"hero": Hero("bass", 55, 280), "score": Score(), "at": at, "col": col, "rail": rail,
            "y": at.y[col].astype(np.float32), "turn": spin.astype(np.float32), "post": at.quarter[col],
            "grain": at.grain[col], "round": at.around[rail].astype(np.float32),
            "way": np.where(at.y[rail] > 0, 1.0, -1.0).astype(np.float32),
            "horn": np.flatnonzero((np.abs(at.y) > 0.90) & (at.arm < 0.20)),
            "size": size.astype(np.float32), "swirl": (TAU * at.around).astype(np.float32),
            "flat": 0.0, "lobes": 3, "wild": 0.0, "angle": 0.0, "climb": 0.0, "goal": 0.0, "ride": 0.0,
            "ride_to": 0.0, "ring": 9.0, "born": np.full(20, 9.0)}


def paint(rgb, idx, tone, much):
    rgb[idx] += tone * much[:, None]


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, y, post = s.ear, st["y"], st["post"]
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    storm, t = s.storm > 0.5, s.since
    second = s.drops >= 2
    scene = (s.scene + second) % 3 if storm else 0
    if f.discontinuity:
        st.update(flat=0.0, wild=0.0, climb=0.0, goal=0.0, ride=0.0, ride_to=0.0, ring=9.0)

    # --- what the sound does to water
    squeeze = min(1.0, 1.15 * h.level * (0.35 + 0.65 * s.drive))
    st["flat"] += (squeeze - st["flat"]) * (1 - np.exp(-beats / (0.05 if squeeze > st["flat"] else 0.30)))
    st["wild"] += (min(1.0, 0.25 + 0.6 * ear.voice + 0.5 * ear.air) - st["wild"]) * (1 - np.exp(-beats / 0.8))
    st["angle"] += beats * (0.5 + 3.0 * st["wild"])
    if ear.beat and ear.beats % 8 == 0:
        st["lobes"] = 3 + (st["lobes"] - 2) % 3
    if h.note:
        st["ring"] = 0.0
        if storm or s.opened > 32:
            st["goal"] += 1.0 if storm else 0.5
    if ear.beat:
        st["ride_to"] += 0.5
    st["ring"] += beats
    st["climb"] += (st["goal"] - st["climb"]) * (1 - np.exp(-beats / 0.22))
    st["ride"] += (st["ride_to"] - st["ride"]) * (1 - np.exp(-beats / 0.25))
    tremble = 0.012 * np.sin(9 * f.t + 2.1 * post) + 0.05 * (1 - s.drive) * np.sin(0.9 * f.t + 1.6 * post)

    # which neat place each light belongs to, and how far it is from the middle of it
    way = np.where(post % 2 == 0, 1.0, -1.0) if second else 1.0
    place = ((y - tremble) / GAP - way * st["climb"]).astype(np.float32)
    slot = np.round(place)
    off = np.abs(place - slot) * GAP
    count = 20 if s.drops else min(20, 4 + 4 * (s.opened // 16))
    full = np.zeros(20, bool)
    full[ORDER[:count]] = True
    who = post * 5 + (slot.astype(int) + 2) % 5
    here = full[who] & (np.abs(y) < 0.93)

    # --- the beads on the posts: a clear skin above and below, a speck in the middle
    knit = np.clip((t - 3.5) / 2.0, 0, 1) if storm else 1.0
    stacks = {0: 1.0, 1: 0.0, 2: 0.35}[scene] if t > 6 else 1.0
    lobe = np.cos(st["lobes"] * st["turn"] - st["angle"])
    tall = 0.145 * (1 - 0.82 * st["flat"]) * (1 + 0.60 * st["wild"] * lobe) * (0.3 + 0.7 * knit)
    if stacks > 0:
        shell = np.clip(1.6 - np.abs(off - tall) / 0.022, 0, 1) * here
        speck = np.clip(1.7 - off / 0.022, 0, 1) * here
        gain = alive * knit * stacks
        paint(rgb, st["col"], c["silver"], shell * gain * (0.50 + 0.55 * st["flat"]))
        paint(rgb, st["col"], c["aqua"], speck * gain * (1.0 - 0.3 * st["flat"]))
        paint(rgb, st["col"], c["deep"], (off < tall) * here * gain * 0.35)

    # --- the horns, and the ring of sound that leaves them with each bass note
    rgb[st["horn"]] += c["silver"] * (alive * (0.07 + 0.45 * st["flat"]))
    if st["ring"] < 1.0 and s.drive > 0.3:
        front = 1 - st["ring"]
        paint(rgb, st["col"], c["deep"], (np.abs(np.abs(y) - front) < 0.03) * (0.9 * alive * front))

    # --- beads riding the roof and the floor, opposite ways
    if storm and scene == 1 and t > 6:
        lap = (st["round"] * 12 - st["way"] * st["ride"]) % 1.0 - 0.5
        long = 0.26 * (1 - 0.70 * st["flat"])
        lap = np.abs(lap)
        paint(rgb, st["rail"], c["silver"], np.clip(1.6 - np.abs(lap - long) / 0.035, 0, 1) * (alive * (0.6 + 0.4 * st["flat"])))
        paint(rgb, st["rail"], c["aqua"], np.clip(1.6 - lap / 0.06, 0, 1) * alive)
        # and a single flat sheet of sound goes up and down between them
        level = 0.85 * np.sin(np.pi * st["ride"] / 4)
        paint(rgb, st["col"], c["lilac"], (np.abs(y - level) < 0.045) * alive)

    # --- one enormous bead, cut by the frame
    if storm and scene == 2 and t > 6:
        reach = 1.98 + 0.27 * np.cos(st["lobes"] * st["swirl"] - 0.5 * st["angle"]) * (1 - 0.6 * st["flat"])
        skin = np.abs(st["size"] + 0.25 * st["flat"] * np.abs(g.y) - reach)
        rgb += c["aqua"] * (np.clip(1.6 - skin / 0.045, 0, 1) * alive)[:, None]
        rgb += c["lilac"] * (np.clip(1.4 - np.abs(skin - 0.12) / 0.03, 0, 1) * (0.7 * alive * (0.4 + 0.6 * ear.thump)))[:, None]

    # --- the drop: burst, mist, shelves
    if storm and t < 32:
        mist = c["aqua"] if second else c["lilac"]
        cloud = np.clip(t / 0.8, 0, 1) if t < 2.5 else max(0.0, 1 - (t - 2.5) / 1.5)
        thick = 0.045 + 0.16 * cloud
        some = st["grain"] < 0.95 - 0.55 * np.clip(t / 2, 0, 1) if t < 4 else st["grain"] < 0.8
        fade = 1.0 if t < 6 else 0.85 * stacks
        shelf = (off < thick) * some * (np.abs(y) < 0.96)
        shelf = shelf if t < 5 else shelf * (slot.astype(int) % 2 == 0)
        paint(rgb, st["col"], mist, shelf * (alive * fade * (0.65 + 0.35 * ear.thump)))
        if t < 3:  # it blows out of the posts along the roof and the floor
            blown = (np.abs(g.arm - 0.15 - 0.85 * np.sqrt(t / 3)) < 0.14) & (g.grain < 0.75) & ~g.post
            rgb += mist * (blown * (1.1 * (1 - t / 3)))[:, None]
        if t < 0.7:
            paint(rgb, st["col"], c["silver"], (np.abs(off - 0.18 * t / 0.7) < 0.04) * (1.3 * (1 - t)))
    rgb *= s.light
    # the specks go out last
    if s.light < 0.95:
        speck = np.clip(1.7 - off / 0.022, 0, 1) * here
        paint(rgb, st["col"], c["aqua"], speck * (alive * s.hero_light * (1 - s.light)))
