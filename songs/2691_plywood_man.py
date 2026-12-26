"""The dummy in the window. A buttery lamp-lit blind hangs over the front, all hard slats, with a man's black
profile cut out of it, edged in copper: his head fills the roof beam, his shoulders the floor, his nose bites right
through whichever front post he faces. He turns his head
every eight bars and a page every two, at home all evening. Behind him it's wet slate blue, and a copper
dot, one hop for every note of the voice, is out over the roof beams, down the front and round again.

The drop is a shot. The whole blind goes on the first beat, leaving black and one white hole, and there was
only ever a flat plywood cut-out, turning on a gramophone: one great sheet that fills the front, narrows to its own
edge and opens again, quicker and quicker, until the next shot stops it dead. The second time it's sawn in two, and
the halves turn against each other.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Alibi (Enei Remix)", "artist": "SpectraSoul", "bpm": 174.0, "seconds": 272}
SWATCHES = {"butter": "#ffc53d", "slate": "#1d4f96", "copper": "#ff4a14", "ply": "#ff9a4a", "flash": "#fff6e4"}
SLATS = 13
LOOKS = (1.0, 0.45, -0.7, -1.0, -0.35, 0.8)              # which way he faces, one look after another
SHOTS = ((0.42, 1.0), (-0.5, -1.0), (-1.0, 0.25), (1.0, -0.2))   # where each bullet comes through, on the front
WAY = (2, 6, 7, 3, 1, 0)                                 # the copper dot's round


def bar(v, low, high, side=0.015):
    return np.clip((v - low) / side + 0.5, 0, 1) * np.clip((high - v) / side + 0.5, 0, 1)


def setup(cube):
    g = Place(cube)
    front = np.flatnonzero(g.z > 0.70)
    x, y, up = g.x[front], g.y[front], g.up[front]
    post = np.abs(x) > 0.70
    beam = np.abs(y) > 0.70
    walk = [cube.route(a, b) for a, b in zip(WAY, WAY[1:] + WAY[:1])]
    dot = np.concatenate([i for i, _ in walk])
    along = np.concatenate([p + n for n, (_, p) in enumerate(walk)])
    slat = np.floor(up * SLATS).astype(int)
    back = np.flatnonzero((g.z < -0.70) & ((np.abs(g.x) > 0.70) | (g.y > 0.70)))
    return {"hero": Hero("voice", 330, 1100), "score": Score(), "at": g, "front": front, "x": x, "y": y, "up": up,
            "post": post, "beam": beam, "slat": slat, "frac": up * SLATS - slat,
            "gone": [np.linalg.norm(np.stack((x - a, y - b), 1), axis=1) for a, b in SHOTS],
            "dot": dot, "along": along, "behind": g.z[dot] < 0.70, "back": back, "lane": g.lane[back], "wet": g.up[back],
            "px": g.x.astype(np.float32), "pz": g.z.astype(np.float32),
            "clock": 0.0, "look": 1.0, "torn": False, "cover": 1.0, "shot": 9.0, "which": 0, "spin": 0.0, "going": 0.0,
            "scene": 0, "place": 1.8, "goal": 1.8, "flap": 0.0, "page": 0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(torn=False, cover=1.0, shot=99.0, spin=0.0, going=0.0)
    alive = 0.3 + 0.7 * min(1.0, 3 * f.energy)
    st["clock"] += beats
    st["shot"] += beats
    st["flap"] = 1.0 if ear.beat else st["flap"] * np.exp(-beats / 0.5)
    flap = st["flap"] * s.drive
    x, y, up, post, beam = st["x"], st["y"], st["up"], st["post"], st["beam"]
    front = st["front"]

    # --- the shot, and a new blind once things have calmed down ----------------------------
    if s.drop:
        st.update(torn=True, shot=0.0, which=0 if s.drops % 2 else 1, spin=0.0, going=0.0, scene=s.scene)
    elif st["torn"] and s.scene != st["scene"] and s.since > 8:
        st.update(shot=0.0, which=(st["which"] + 1) % len(SHOTS), going=0.0, spin=0.0, scene=s.scene)
    if st["torn"] and s.calm > 8:
        st.update(torn=False, cover=0.0)
    if not st["torn"]:
        st["cover"] = min(1.0, st["cover"] + beats / 14)
    torn, shot = st["torn"], st["shot"]

    # --- wet roofs behind ---------------------------------------------------------------------
    back, wet, lane = st["back"], st["wet"], st["lane"]
    rain = (wet * 1.4 + lane * 7 + st["clock"] * (0.10 + 0.08 * lane)) % 1.0
    rgb[back] += c["slate"] * ((0.16 + 0.85 * (rain < 0.13) * (lane < 0.7)) * alive * (0.35 if torn else 1.0))[:, None]

    # --- the man at home ------------------------------------------------------------------------
    st["look"] += (LOOKS[int(st["clock"] // 32) % len(LOOKS)] - st["look"]) * (1 - np.exp(-beats / 1.6))
    look = st["look"]
    if not torn:
        side = np.where(x > 0, 1.0, -1.0)
        facing = np.clip(1.6 * side * look, 0, 1)
        head = np.abs(x - 0.10 * look)                          # his head covers the roof beam
        coat = np.abs(x + 0.06 * look)                          # and his shoulders the floor beam
        wide = np.where(y > 0, head - 0.50, coat - 0.60)
        nose = np.abs(up - 0.52) - 0.17 * facing                # and his nose goes right through the post
        flat = beam & ~post
        black = np.where(flat, wide < 0.12, post & ~beam & (facing > 0.1) & (nose < 0.035))
        outline = np.where(flat, (wide > 0) & (wide < 0.12), post & ~beam & (facing > 0.1) & (np.abs(nose) < 0.035))
        width = 0.66 - 0.30 * flap                              # the slats rattle on the beat
        light = np.where(flat, 1.0, st["frac"] < width) * ~black
        light = light * (0.30 + 0.05 * np.sin(st["clock"] * 0.7) + 0.08 * flap)
        drawn = 1 - up < st["cover"]                            # a new one is pulled down from the top
        rgb[front] += c["butter"] * (light * drawn * alive)[:, None]
        rgb[front] += c["copper"] * (outline * drawn * (0.65 + 0.25 * flap) * alive)[:, None]
        # A page goes over in his lap
        page = st["clock"] % 8
        if page < 1.2:
            at = 0.5 - page / 1.2
            rgb[front] += c["butter"] * (0.8 * (beam & ~post & (y < 0)) * bar(x, at - 0.07, at + 0.07) * alive)[:, None]

    # --- plywood on a gramophone --------------------------------------------------------------------
    if torn and shot >= 1:
        st["going"] += beats
        rate = min(0.30, 0.045 * 2 ** (st["going"] / 9)) * (0.4 + 0.6 * s.drive)
        st["spin"] += rate * beats * min(1.0, (shot - 1) / 3)
        crack = ear.crack * s.drive
        # Seen from the front: it fills the frame, narrows to its own edge, and opens again
        halves = ((np.ones(len(x), bool), 0.0),) if s.drops < 2 else ((y > 0, 0.0), (y <= 0, 0.25))
        for n, (where, on) in enumerate(halves):
            wide = 0.10 + 1.02 * abs(np.cos(TAU * (st["spin"] * (1 - 2 * n) + on)))
            inside = np.abs(x) < wide
            rim = inside & (np.abs(x) > wide - 0.13)
            rgb[front] += c["copper" if n else "ply"] * (where * inside * ~rim * (0.78 + 0.22 * flap))[:, None]
            rgb[front] += c["flash"] * (where * rim * (0.75 + 0.25 * crack))[:, None]
        # and the same sheet where it cuts the rest of the frame
        a, b = np.float32(np.cos(TAU * st["spin"])), np.float32(np.sin(TAU * st["spin"]))
        gap = np.abs(st["pz"] * a - st["px"] * b)
        sheet = np.flatnonzero((gap < 0.30) & (st["pz"] < 0.70))
        rgb[sheet] += c["ply"] * (0.65 + 0.20 * flap)
    rgb *= (1 - 0.15 * h.shine) * (1.0 if torn and s.since < 16 else s.light)

    # --- the shot: one beat of black with a white hole in it ------------------------------------------
    if torn and shot < 1:
        rgb[:] = 0
        r = st["gone"][st["which"]]
        rgb[front] += c["flash"] * (r < 0.55)[:, None]

    # --- out over the roofs ------------------------------------------------------------------------------
    if h.note:
        st["goal"] += 0.24 if not torn else 0.40
    st["goal"] += beats * 0.012
    st["place"] += (st["goal"] - st["place"]) * (1 - np.exp(-beats / 0.28))
    if torn and shot < 1:
        return
    many = 2 if torn else 1
    lap = len(WAY)
    behind = (st["place"] - st["along"] + 0.12) % (lap / many)
    hot = (behind < 0.20) * 1.0
    tail = np.clip(1 - (behind - 0.20) / 0.45, 0, 1) * (behind >= 0.20) * 0.5
    dot = st["dot"]
    near = np.flatnonzero((behind < 0.65) & (st["behind"] | (not torn)))  # the front is the sheet's once it's there
    rgb[dot[near]] *= 0.15                                       # it stands out against the blind
    shine = (hot + tail)[near] * (0.75 + 0.45 * h.level) * s.hero_light * alive
    rgb[dot[near]] = np.maximum(rgb[dot[near]], c["copper"] * shine[:, None])
