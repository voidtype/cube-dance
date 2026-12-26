"""Only the back plates of the beast, the rest of it stays in the dark. A ragged row of jagged charcoal fins
runs up one front post and along the roof to the far corner, its head. Each bass note charges one more fin from the
tail up in sick electric blue. When the last is lit there's a held breath, and it lets go: a hard straight beam
from the head corner that rakes across the front of the frame. Under it the kicks are footsteps, left and right,
that crack the floor open and throw dust up the posts, and the snares are three claws torn across the bare post.
At the drop the breath doesn't stop: the beam sweeps the front and the floor square together and its line stays
glowing violet behind it while the fins gutter out one by one and the bass charges them again. Then the beast
turns round, and in the last act there are two of them, beams crossed. For ZeroFG's "Godzilla Dub"."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Godzilla Dub", "artist": "ZeroFG", "bpm": 134, "seconds": 162}
SWATCHES = {"charcoal": "#59636e", "charge": "#0a7dff", "core": "#d6f4ff", "violet": "#7a14ff"}
KNOBS = {"afterglow": Knob(1.0, 0.3, 2), "stomp": Knob(1.0, 0, 1.5)}
PADS = {"breath": Pad("hold", "charge"), "claw": Pad("fire", "core")}
M, FINS = 1.16, 15


def setup(cube):
    x, y, z = (v.astype(np.float32) for v in cube.xyz.T)
    front = np.flatnonzero(z > 0.95)
    x, y, z = x[front], y[front], z[front]
    floor = np.flatnonzero((cube.xyz[:, 1] < -0.95) & (cube.xyz[:, 2] <= 0.95))
    rng = cube.rng
    slant = rng.uniform(-0.10, 0.22, FINS + 1).astype(np.float32)
    wide = rng.uniform(0.52, 0.80, FINS + 1).astype(np.float32)
    bodies = []
    for turn in (1, -1):                       # tail at the foot of the right post, or of the left one
        u = x * turn
        spine = np.where((u > 0.95) & (y < 0.95), y + 1.3, np.where(y > 0.95, 2.3 + (1.3 - u), -1.0))
        cross = np.where(y > 0.95, y - M, u - M) + 0.5 * (z - M)
        length = 4.9 / FINS
        step = spine / length
        i = np.clip(np.floor(step), 0, FINS - 1).astype(int)
        lean = step - i + 2.6 * cross * (0.5 + slant[i])          # each plate is a leaning tooth
        fin = np.where((spine >= 0) & (np.abs(lean - 0.5) < wide[i] / 2), i, -1)
        bare = np.flatnonzero((u < -0.95) & (np.abs(y) < 0.95))
        # from the head corner: how far along and how far off a beam at any angle is worked out from these
        bodies.append({"fin": fin, "u": u + M, "down": M - y, "bare": bare,
                       "cut": y[bare] + 0.9 * (z[bare] - M) + 0.9 * (u[bare] + M),
                       "fu": cube.xyz[floor, 0].astype(np.float32) * turn + M, "fz": M - cube.xyz[floor, 2].astype(np.float32)})
    foot = np.flatnonzero((y < -0.95) | (np.abs(x) > 0.95) & (y < 0.1))
    away = np.where(y[foot] < -0.95, np.abs(np.abs(x[foot]) - M), y[foot] + M)
    grit = np.floor(rng.random(len(foot)) * 1 + (x[foot] + y[foot] + 3) * 11).astype(int) % 4 != 0
    return {"hero": Hero("bass", 40, 160), "score": Score(), "front": front, "floor": floor, "bodies": bodies,
            "foot": foot, "left": x[foot] < 0, "away": away.astype(np.float32), "grit": grit,
            "heat": np.zeros((2, FINS), np.float32), "up": 0, "wait": 9.0, "breath": 9.0, "held": -1.0,
            "glow": np.zeros(len(front), np.float32), "ember": np.zeros(len(floor), np.float32),
            "steps": [], "side": 0, "claws": [], "sweep": 0.0, "dark": 0.0}


def ray(along, off, angle, half):
    """Light that a hard straight beam from the head corner falls on."""
    a, b = np.cos(angle), np.sin(angle)
    return (np.abs(off * a - along * b) < half) & (along * a + off * b > -0.1)


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    move = 0.0 if f.freeze else beats
    alive = min(1.0, 3 * f.energy)
    drive = float(np.clip(s.drive, 0, 1))
    front, floor = st["front"], st["floor"]
    if f.discontinuity:
        st["heat"][:] = 0
        st["glow"][:] = 0
        st["ember"][:] = 0
        st["steps"].clear()
        st["claws"].clear()
        st.update(up=0, held=-1.0, breath=9.0)
    raging = s.drops > 0 and (s.since < 32 or s.storm > 0.45) or f.pad["breath"].held
    act = (s.scene + s.drops - 1) % 3 if raging else 0
    facing = [0, 1] if raging and act == 2 else [1] if raging and act == 1 else [0]

    # --- the charge: each bass note lights one more plate from the tail up --------------------
    st["wait"] += beats
    st["breath"] += move
    if s.drop:
        st.update(up=0, held=-1.0, sweep=0.0)
        st["heat"][:] = 1.0
    if (h.note or ear.kick and drive > 0.3) and st["wait"] > 0.22 and st["held"] < 0:
        st["wait"] = 0.0
        for _ in range(2 if drive > 0.5 else 1):   # a big beast on a full beat charges twice as fast
            if st["up"] < FINS:
                st["heat"][:, st["up"]] = 1.0
                st["up"] += 1
        if st["up"] >= FINS:
            st["held"] = 0.0
    if st["held"] >= 0:                        # the held breath, then it lets go
        st["held"] += move
        if st["held"] > 1.0:
            st.update(up=0, held=-1.0, breath=0.0)
    lit = np.arange(FINS) < st["up"]
    if raging:                                 # they gutter out one by one, head first
        st["heat"] *= np.exp(-beats / (0.7 + 2.6 * (1 - np.arange(FINS) / FINS)))
    else:
        keep = np.where(lit, 1 / 40, np.where(st["breath"] < 9, 1 / (0.5 + 2.5 * (1 - np.arange(FINS) / FINS)), 1 / 1.5))
        st["heat"] *= np.exp(-beats * keep)

    # --- the footsteps, and dust up the posts ---------------------------------------------------
    look = np.zeros((len(front), 3), np.float32)
    if ear.kick and drive > 0.3:
        st["side"] = 1 - st["side"]
        st["steps"].append([0.0, st["side"]])
    st["steps"] = [[v + beats, w] for v, w in st["steps"][-4:] if v < 1.3]
    foot, away = st["foot"], st["away"]
    for v, w in st["steps"]:
        near = (st["left"] == bool(w)) & st["grit"]
        crack = near & (away < 0.35 + 1.4 * v) & (away > 1.9 * v - 0.45)
        shade = c["core"] * 0.45 + c["charge"] * 0.35
        look[foot] += shade * (crack * (1 - v / 1.3) * k["stomp"])[:, None]
    # --- the claws ---------------------------------------------------------------------------------
    if ear.snap and drive > 0.3 or f.pad["claw"].pressed:
        st["claws"].append(0.0)
    st["claws"] = [v + beats for v in st["claws"][-2:] if v < 0.9]
    for v in st["claws"]:
        for b in facing:
            body = st["bodies"][b]
            tear = body["cut"]
            gash = (np.abs((tear + 0.1) % 0.42 - 0.21) < 0.085) & (np.abs(tear - 0.1) < 0.66) & (0.75 - 5 * v < tear)
            look[body["bare"][gash]] = c["core"] * (1 - 0.8 * v)

    # --- the breath -----------------------------------------------------------------------------------
    st["glow"] *= np.exp(-beats / (1.5 * k["afterglow"]))
    st["ember"] *= np.exp(-beats / (1.5 * k["afterglow"]))
    puff = st["breath"] < 2.0
    beam = np.zeros(len(front), bool)
    if raging or puff:
        st["sweep"] += move
        if raging:                             # down in two beats, back in two, with a jolt on each kick
            turn = st["sweep"] / 2 % 2
            turn = 1 - abs(1 - turn)
        else:
            turn = st["breath"] / 2
        half = (0.15 if raging else 0.10) + 0.05 * ear.thump
        for j, b in enumerate(facing):
            body = st["bodies"][b]
            angle = (turn if j == 0 else 1 - turn) * np.pi / 2
            hit = ray(body["u"], body["down"], angle, half)
            beam |= hit
            if raging:
                low = ray(body["fu"], body["fz"], angle, half)
                st["ember"][low] = 1.0
                rgb[floor[low]] += c["core"] * (0.9 * alive * s.light)
        st["glow"][beam] = 1.0
    look += c["violet"] * np.where(st["glow"] > 0.18, 0.9 * st["glow"], 0)[:, None]
    rgb[floor] += c["violet"] * (np.where(st["ember"] > 0.2, 0.8 * st["ember"], 0) * alive * s.light)[:, None]

    # --- the plates, last, so nothing hides them ------------------------------------------------------
    bristle = 0.15 * ear.crack * drive
    for b in facing:
        fin = st["bodies"][b]["fin"]
        on = fin >= 0
        heat = st["heat"][b][fin]
        if st["held"] >= 0:                    # full: they hold, humming brighter
            heat = np.maximum(heat, 0.8 + 0.2 * min(1.0, st["held"]))
        newest = (fin == st["up"] - 1) & (st["wait"] < 0.5) & (st["held"] < 0)
        tone = c["charcoal"] * (0.24 + bristle) + c["charge"] * (heat * (0.70 + 0.30 * ear.rumble))[:, None]
        tone = np.where((newest | (heat > 0.97) & (st["held"] >= 0))[:, None], c["core"], tone)
        look = np.where((on & ~beam)[:, None], np.maximum(tone, 0.8 * look * (heat < 0.3)[:, None]), look)
    look *= max(s.light, s.hero_light)
    look[beam] = c["core"] * s.hero_light
    rgb[front] = look * alive
    f.light("breath", c["charge"], 0.2 + 0.8 * st["up"] / FINS)
