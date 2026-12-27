"""The red seam. A yard in Kingston with no streetlight working: all you can make out of the policeman is one
thin scarlet stripe down his trouser leg, dead straight on one front post. Every bar it's on the other one, and
the kick scatters low khaki shapes along the floor. That is all there is until the drop.

Then he turns side on: both front posts and the front top rail go solid scarlet, a wide black stance as big as
the front face that snaps to black on the bass, while a torch, a wide lemon beam, sweeps the whole front square
once a bar. Later he walks, a leg at a time, with the beam swinging under him. On the second drop the torch is in
charge: lemon front posts, and the red legs march round the sides. On the third two torches cross over the red.
In a breakdown one thin seam waits and breathes.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Third World Cop", "artist": "Ivy Lab", "bpm": 174, "seconds": 277}
SWATCHES = {"seam": "#ff0c14", "khaki": "#6a5230", "torch": "#f2ff2e"}
FOLK = 7


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    front = z > 0.72
    post = (np.abs(x) > 0.72) & (np.abs(z) > 0.72)
    legs = [post & (x * a > 0) & (z * b > 0) for a, b in ((-1, 1), (-1, -1), (1, -1), (1, 1))]  # round the yard
    # Turns of the clock round the front square, as the torch in the middle of it sees them, 0 straight down
    turn = np.where(front, np.arctan2(x, -y) / (2 * np.pi) % 1.0, 9.0)
    return {
        "hero": Hero("bass", 45, 260), "score": Score(), "y": y.astype(np.float32), "front": front, "post": post, "legs": legs,
        "seam": [legs[k] & front & (np.abs(x) > 0.93) for k in (0, 3)], "turn": turn.astype(np.float32),
        "shade": np.where(front, 1.0, np.where(z < -0.72, 0.45, 0.6)).astype(np.float32),
        "top": (y > 0.72) & front & ~post, "side": [(np.abs(z) < 0.72) & (x * a > 0) for a in (-1, 1)],
        "around": at.around.astype(np.float32), "floor": y < -0.72,
        "spot": np.arange(FOLK) / FOLK + 0.06, "run": np.zeros(FOLK), "tall": 0.35 + 0.65 * cube.rng.random(FOLK),
        "kick": 0.0, "snare": 0.0, "bass": 0.0, "snap": 9.0, "step": 0, "beats": 0, "full": 0.0, "clock": 0.0,
        "song": None, "starts": (),
    }


def marked(f, s, st):
    """Beats to the next chorus and since the last, which one that was, and whether it's still going."""
    song = f.track if f.track and f.track.phrase else None
    if song:
        parts = song.phrases
        if st["song"] != (song.id, len(parts)):
            st["song"] = (song.id, len(parts))
            st["starts"] = [b.time for a, b in zip(parts, parts[1:]) if b.kind == "chorus" != a.kind]
        starts, here = st["starts"], song.elapsed
        if starts:
            n = sum(t <= here for t in starts)
            return ((starts[n] - here) / s.span if n < len(starts) else 99.0,
                    (here - starts[n - 1]) / s.span if n else 999.0, n, song.phrase.kind == "chorus")
    return s.togo, s.since, s.drops, s.storm > 0.5


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, drive = s.ear, f.dt / s.span, float(s.drive)
    togo, since, nth, chorus = marked(f, s, st)
    y, shade = st["y"], st["shade"]
    alive = min(1.0, 3 * float(f.energy))
    if f.discontinuity:
        st.update(kick=0.0, snare=0.0, bass=0.0, snap=9.0)
    raging = nth > 0 and chorus and (drive > 0.3 or since < 8)
    if since < 999:
        st["clock"] = since
    else:
        st["clock"] += beats

    st["kick"] = 1.0 if ear.kick else st["kick"] * np.exp(-beats / 0.8)
    st["snare"] = 1.0 if ear.snap else st["snare"] * np.exp(-beats / 0.9)
    st["bass"] = 1.0 if h.note else st["bass"] * np.exp(-beats / 0.9)
    st["snap"] += beats
    if raging and since > 1.5 and (h.note or ear.kick) and st["snap"] > 1.8:  # he snaps to black, twice a bar at most
        st["snap"] = 0.0
    if ear.beat:
        st["beats"] += 1
        if st["beats"] % 4 == 0:
            st["step"] ^= 1
    if ear.kick:  # they scatter
        st["run"] = f.cube.rng.uniform(0.05, 0.16, FOLK) * f.cube.rng.choice([-1, 1], FOLK)
    st["spot"] = (st["spot"] + st["run"] * beats) % 1.0
    st["run"] = st["run"] * np.exp(-beats / 0.8)
    st["full"] += (raging - st["full"]) * (1 - np.exp(-beats / (0.05 if raging else 1.0)))
    full = st["full"]
    warn = float(np.clip((togo - 1) / 8, 0.0, 1.0)) if togo < 9 else 1.0  # two bars of one dim stripe, then a black beat
    light = 0.0 if togo < 1 else 1.0 if since < 4 else float(s.light)

    # --- people, low down and khaki. A kick makes them jump up
    folk = np.zeros(len(y), bool)
    for i in range(FOLK):
        off = np.abs((st["around"] - st["spot"][i] + 0.5) % 1.0 - 0.5)
        folk |= (off < 0.045) & (y < -0.72 + (0.35 + 1.0 * st["kick"] * drive) * st["tall"][i])
    crowd = folk * (0.35 + 0.65 * drive * (0.4 + 0.6 * st["kick"]))
    if drive > 0.4:  # and the ground jumps with them
        crowd = np.maximum(crowd, st["floor"] * 0.32 * drive * (0.6 + 0.8 * st["kick"]))
    rgb += (crowd * shade * alive * (1 - 0.75 * full) * (0.15 if togo < 9 else 1.0))[:, None] * c["khaki"]

    # --- before the drop and between drops: one thin stripe on one front post
    glow = alive * (0.55 + 0.45 * max(st["bass"], h.level))
    if full < 0.95:
        rgb[st["seam"][st["step"]]] = c["seam"] * (glow * (1 - full) * (0.35 + 0.65 * warn if togo > 9 else 0.38))

    # --- he turns side on
    if full > 0.02:
        clock, act = st["clock"], int(st["clock"] // 32) % 4
        lead = (nth - 1) % 3 if nth else 0
        red, lemon = np.zeros(len(y), np.float32), np.zeros(len(y), np.float32)
        shut = st["snap"] < 0.55
        # snapped shut, he comes back from the boots up
        back = y < -1.1 + 2.4 * min(1.0, max(0.0, st["snap"] - 0.55) / 0.35)
        if lead == 1:      # the torch is in charge
            lemon[st["legs"][0] | st["legs"][3]] = 0.0 if shut else 0.85
            pace = int(clock // 2)
            for k in (0, 2):  # two red legs march round, one of them always at the front or leaving it
                red[st["legs"][(pace + k) % 4]] = 1.0
            red[st["side"][pace % 2]] = 0.75
            wide, spins = 0.13, (clock / 4,) if act % 2 == 0 else (-clock / 4,)
        else:
            if act % 2 == 0:   # both legs and the belt
                stance = st["legs"][0] | st["legs"][3] | st["top"]
                red[stance & back] = 0.0 if shut else 1.0
                spins = (clock / 4,) if act == 0 else (-clock / 4,)
            else:              # he walks: a leg at a time, the side of the yard with it
                leg = int(clock // 2) % 2
                red[st["legs"][(0, 3)[leg]] & (back if not shut else False)] = 1.0
                red[st["side"][leg]] = 0.65
                red[st["top"]] = 0.0 if shut else 0.8
                spins = (0.22 * np.sin(np.pi * clock / 2),)       # the beam swings under him
            red[st["legs"][1] | st["legs"][2]] = 0.8 * st["bass"]
            wide = 0.095
            if lead == 2:      # two torches that cross
                spins = (clock / 4, -clock / 4)
        # The torch: hard-sided, a bar to go right round
        for spin in spins:
            off = np.abs((st["turn"] - spin + 0.5) % 1.0 - 0.5) * (st["turn"] < 2)
            beam = (off < wide + 0.02 * st["snare"]) & (st["turn"] < 2)
            lemon[beam] = 0.85 + 0.15 * st["bass"]
            red[beam] = 0.0
            edge = (off < wide + 0.055) & ~beam & (st["turn"] < 2)  # with black on both sides of it
            red[edge] = lemon[edge] = 0.0
        lemon[red > 0] = 0.0
        power = full * alive * shade
        rgb *= 1 - full * np.maximum(red > 0, lemon > 0)[:, None]
        rgb += (red * power * (0.8 + 0.2 * st["bass"]))[:, None] * c["seam"] + (lemon * power)[:, None] * c["torch"]
    rgb *= light
