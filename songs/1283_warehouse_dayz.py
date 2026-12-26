"""A forklift with the building to itself, long after everybody's gone home. Two yellow prongs slide in low on the
front posts, take the weight of a slab of cardboard and carry it up a notch at a time, then slot it into the racking
along the top with a judder. Four pallets fill the shelf, and it starts again. An amber beacon turns throughout.

When the drums come in it works at double speed: the kick rolls out across the concrete floor and the snare snaps on
the cold strip lights. On the drop it spins on the spot, prongs out, sweeping yellow through the frame, and tall
stacks go over like drunks: brown layers that lean, swing back and lean again. Then two lifts race each other, one a
post, and after that they do both. In a breakdown there's the beacon, one slow pallet, and a melody that lights the tape.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Warehouse Dayz", "artist": "Bachelors of Science", "bpm": 175, "seconds": 380}
SWATCHES = {"fork": "#ffd000", "card": "#a04a10", "tape": "#ffd9a0", "beacon": "#ff7600", "tube": "#a8d4ff", "steel": "#0c4a78"}


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    front = z > 0.7
    post = (np.abs(x) > 0.7) & (np.abs(z) > 0.7)
    return {
        "hero": Hero("lead", 400, 1200), "score": Score(), "x": x, "y": y, "z": z, "front": front, "post": post,
        "around": at.around.astype(np.float32), "ax": np.abs(x), "bay": np.clip(((x + 1) * 2).astype(int), 0, 3),
        "crate": front & (np.abs(((x + 1) * 2) % 1 - 0.5) < 0.40), "shelf": front & (y > 0.7),
        "floor": front & (y < -0.7), "tubes": (y > 0.7) & (np.abs(x) > 0.7) & (z < 0.7) & (z > -0.7),
        "near": np.where(front, 1.0, np.where(z > 0, 0.6, 0.0)).astype(np.float32),
        "upper": np.clip((y + 0.35) * 8, 0, 1).astype(np.float32),
        "job": 0.0, "went": 0.0, "full": 0, "judder": 0.0, "kick": 0.0, "snare": 0.0, "note": 0.0,
        "lamp": 0.0, "lean": 0.0, "swing": 0.0, "side": 1, "spin": 0.0, "goal": 0.0,
    }


def pallet(st, where, lift, part):
    """The prongs and the load on them, for the lights in ``part``."""
    y = st["y"]
    prongs = part & (np.abs(y - lift) < 0.075)
    load = part & (y > lift + 0.11) & (y < lift + 0.72)
    band = load & (np.abs(y - lift - 0.41) < 0.05)  # packing tape
    return prongs, load, band


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    x, y, z, front = st["x"], st["y"], st["z"], st["front"]
    alive, drive, storm, scene = min(1.0, 3 * f.energy), s.drive, s.storm, s.scene % 3
    way = 0 if f.freeze else 1
    if f.discontinuity:
        st.update(lean=0.0, swing=0.0, judder=0.0, kick=0.0, snare=0.0, full=0)
    st["kick"] = 1.0 if ear.kick else st["kick"] * np.exp(-beats / 0.8)
    st["snare"] = 1.0 if ear.snap else st["snare"] * np.exp(-beats / 0.9)
    st["note"] = 1.0 if h.note else st["note"] * np.exp(-beats / 1.2)
    st["judder"] *= np.exp(-beats / 0.8)
    hush = np.clip(s.togo / 8, 0.15, 1.0)

    # --- the job: in, up, in the rack, back down. Half the time when the drums play ---
    pace = 1 / (8.0 if drive > 0.5 else 16.0)
    st["job"] += way * beats * pace
    if st["job"] >= 1:
        st["job"] %= 1.0
        st["full"] = (st["full"] + 1) % 5
        st["judder"] = 1.0
    if s.drop:
        st["full"], st["job"], st["swing"], st["goal"] = 0, 0.0, 2.6, st["goal"] + 0.25

    def height(job):
        notch = job * 8  # up in eight notches, each with a jerk
        up = (np.floor(notch) + min(1.0, (notch % 1) * 3)) / 8
        return -0.88 + 1.5 * up

    # --- the building ---
    st["lamp"] = (st["lamp"] + way * beats / 8) % 1.0
    off = np.abs((st["around"] - st["lamp"] + 0.5) % 1.0 - 0.5)
    beam = np.clip((0.075 - off) * 60, 0, 1) * st["upper"]
    echo = np.clip((0.05 - np.abs(off - 0.5)) * 60, 0, 1) * st["upper"] * front
    rgb += ((beam + 0.6 * echo) * alive * (0.8 - 0.25 * storm))[:, None] * c["beacon"]
    rolled = np.clip((1.35 * (1 - st["kick"]) + 0.3 - st["ax"]) * 12, 0, 1)
    rgb += (st["floor"] * rolled * drive * hush * (0.3 + 0.7 * st["kick"]))[:, None] * c["steel"] * 1.5
    rgb += (st["tubes"] * np.clip(1.3 * st["snare"] - 0.15, 0, 1) * drive * hush * 0.8)[:, None] * c["tube"]

    # --- what's already on the shelf ---
    shake = 0.08 * st["judder"] * np.sin(40 * st["judder"])
    calm = 1 - storm
    if calm > 0.03:
        on = st["shelf"] & st["crate"] & (st["bay"] < st["full"])
        fresh = np.where(st["bay"] == st["full"] - 1, st["judder"], 0.0)
        rgb += (on * calm * alive * hush * (0.55 + 0.2 * st["kick"] * drive))[:, None] * c["card"]
        rgb += (on * calm * alive * fresh)[:, None] * c["tape"]

    # --- stacks that go over ---
    st["swing"] += dt * way * (-np.square(2 * np.pi / (8 * s.span)) * st["lean"]) - st["swing"] * (1 - np.exp(-beats / 9))
    if ear.snap and drive > 0.5 and storm > 0.3 and abs(st["swing"]) < 2.2:
        st["side"] = 1 if st["swing"] > 0 else -1
        st["swing"] += 0.9 * st["side"]
    st["lean"] = float(np.clip(st["lean"] + way * dt * st["swing"], -0.85, 0.85))
    if storm > 0.05 and scene != 1:
        tall = np.cos(st["lean"]) * (y + 0.95) + np.sin(st["lean"]) * x
        row = np.floor(tall / 0.3).astype(int)
        inside = np.abs(tall / 0.3 - row - 0.5) < 0.42
        box = inside & (row % 2 == 0)
        tape = inside & (row % 4 == 2)
        bump = 0.5 + 0.5 * st["kick"]
        rgb += (box * st["near"] * storm * bump)[:, None] * c["card"] * 1.4
        rgb += (tape * st["near"] * storm * (0.12 + 0.8 * st["note"]))[:, None] * c["tape"] * 0.7

    # --- the spin ---
    if storm > 0.05 and scene != 1:
        if ear.beat:
            st["goal"] += 0.0625 if s.drops < 2 else -0.0625
        st["spin"] += (st["goal"] - st["spin"]) * (1 - np.exp(-beats / 0.3))
        a = 2 * np.pi * st["spin"]
        across, ahead = np.cos(a) * x - np.sin(a) * z, np.sin(a) * x + np.cos(a) * z
        prong = np.clip((0.15 - np.abs(np.abs(across) - 0.42)) * 25, 0, 1) * np.where(ahead > 0, 1.0, 0.55 * front)
        rgb *= (1 - prong * storm)[:, None]
        rgb += (prong * storm * (0.7 + 0.4 * st["kick"]))[:, None] * c["fork"]
    rgb *= s.light

    # --- the lift itself. The melody shines on the tape ---
    shown = calm if scene != 1 or storm < 0.05 else 1.0
    if shown > 0.03:
        lifts = [(st["job"], front & st["post"])]
        if storm > 0.4:  # a race, one a post
            left = front & st["post"] & (x < 0)
            lifts = [((2 * st["job"]) % 1.0, left), ((2 * st["job"] + 0.5) % 1.0, front & st["post"] & (x > 0))]
        for job, part in lifts:
            prongs, load, band = pallet(st, x, height(job) + shake, part | (st["shelf"] & (st["bay"] == st["full"] % 4)))
            light = shown * alive * s.hero_light * hush
            rgb[load] *= 0.2
            rgb += (load * light * (0.65 + 0.35 * st["kick"] * drive))[:, None] * c["card"]
            rgb += (band * light * (0.25 + 0.75 * st["note"]))[:, None] * c["tape"]
            rgb[prongs] = c["fork"] * light * (0.85 + 0.15 * st["kick"])
        # the prongs also reach in along the floor before they take the weight
        reach = np.clip(1 - st["job"] * 8, 0, 1)
        slide = st["floor"] & (st["ax"] > 0.15 + 0.75 * (1 - reach)) & (storm < 0.4)
        rgb += (slide * (reach > 0) * alive * shown * s.hero_light * hush * 0.9)[:, None] * c["fork"]
