"""City lights through a wet taxi window. Out of focus, the front is a few big discs of sodium and magenta that
slide round it and overlap, bright at the rim like a lens makes them, with streaks of black rain running down
through them. Each note of the lead flares one disc.

The drop snaps the lens into focus. In a quarter of a beat every disc shrinks to a hard, tiny point, and there
are suddenly many: traffic, sodium one way and magenta the other, white where they pass. Now a note does the
opposite, and pulls one point back out into a disc. Every eight bars the view changes: traffic, a skyline of
windows switching, a fast road with long tail lights. In the second drop the road comes first and the lens
slips on every snare. The traffic leaves wet reflections on the road behind it, the long side rails carry headlight
beams towards you, and the back of the cube is the mirror: the same view the other way round, dimmer.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "City Lights (Original Mix)", "artist": "XOHNE, SIU", "bpm": 176, "seconds": 292}
SWATCHES = {"sodium": "#ff7a0c", "magenta": "#ff1488", "head": "#fff1d8", "wet": "#2436a8"}
MANY, FEW = 18, 6          # points in focus, and discs out of it
IN = 0.88                  # the middle of the truss, in units of half a cube


def loop(s):
    """A place on the front frame. Whole numbers are corners: bottom left, bottom right, top right, top left."""
    s = s % 4
    side, k = s.astype(int), 2 * IN * (s % 1) - IN
    x = np.choose(side, (k, IN, -k, -IN))
    y = np.choose(side, (-IN, k, IN, -k))
    return x, y


def setup(cube):
    g = Place(cube)
    front = np.flatnonzero(g.z > 0.72)
    x, y = g.x[front].astype(np.float32), g.y[front].astype(np.float32)
    # Round the truss every strip counts as its middle, so a point is a clean block of light
    mx = np.where(np.abs(x) > 0.74, np.sign(x) * IN, x).astype(np.float32)
    my = np.where(np.abs(y) > 0.74, np.sign(y) * IN, y).astype(np.float32)
    lane = np.floor((x + 1) * 5.5).astype(int) % 12
    offs = cube.rng.random(12)[lane]
    pace = (0.75 + 0.5 * cube.rng.random(12))[lane]
    deep = np.flatnonzero(np.abs(g.z) <= 0.72)
    deep = deep[(np.abs(g.x[deep]) > 0.7) & (np.abs(g.y[deep]) > 0.7)]
    # windows: the front frame in 32 blocks
    along = np.where(np.abs(my) >= IN, (mx + IN) / (2 * IN) * 9, (my + IN) / (2 * IN) * 9)
    block = np.floor(np.clip(along, 0, 8.99)).astype(int)
    side = np.where(my <= -IN, 0, np.where(my >= IN, 1, np.where(mx < 0, 2, 3)))
    middle = np.abs(along - block - 0.5) < 0.40
    # the mirror: each light at the back shows the one across from it at the front, left and right swapped
    back = np.flatnonzero(g.z < -0.72)
    twin = np.empty(len(back), int)
    for i in range(0, len(back), 256):
        k = back[i:i + 256]
        twin[i:i + 256] = np.argmin((g.x[k][:, None] + x) ** 2 + (g.y[k][:, None] - y) ** 2, axis=1)
    return {"hero": Hero("lead", 350, 1250), "score": Score(), "at": g, "front": front, "x": x, "y": y,
            "mx": mx, "my": my, "offs": offs.astype(np.float32), "pace": pace.astype(np.float32),
            "back": back, "twin": twin, "deep": deep, "dz": g.z[deep].astype(np.float32), "dtop": g.y[deep] > 0, "dleft": g.x[deep] < 0,
            "window": side * 9 + block, "pane": middle.astype(np.float32),
            "on": cube.rng.random(36) < 0.4, "warm": cube.rng.random(36) < 0.55, "fresh": np.zeros(36),
            "s": np.arange(MANY) * 4 / MANY, "way": np.where(np.arange(MANY) % 2 == 0, 1.0, -1.0) * (0.8 + 0.4 * cube.rng.random(MANY)),
            "flare": np.zeros(MANY), "turn": 0, "blur": 1.0, "rain": 0.0, "slide": 0.0, "slip": 0.0, "step": 0.0,
            "come": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["flare"][:] = 0
        st["blur"] = 1.0
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 4 * f.energy)
    sharp = s.drops > 0 and s.storm > 0.45
    scene = (s.scene + (2 if s.drops % 2 == 0 else 0)) % 3 if sharp else 0   # traffic, windows, road

    # --- the lens ----------------------------------------------------------------------
    goal = 0.0 if sharp else 1.0
    st["blur"] += (goal - st["blur"]) * (1 - np.exp(-beats / (0.09 if sharp else 3.0)))
    if s.drop:
        st["blur"] = 0.8
    if ear.snap and sharp and s.drops >= 2 and s.since > 4:
        st["slip"] = 1.0
    st["slip"] *= np.exp(-beats / 0.35)
    blur = min(1.0, st["blur"] + 0.10 * st["slip"])
    st["flare"] *= np.exp(-beats / (0.7 if sharp else 1.3))
    if h.note:
        # the next light along, so the notes go round
        st["turn"] = (st["turn"] + (5 if sharp else 1)) % (MANY if sharp else FEW)
        st["flare"][st["turn"]] = 1.0

    # --- the lights move: the discs drift, the traffic goes on the beat -------------------
    st["step"] = 1.0 if ear.beat else st["step"] * np.exp(-beats / 0.35)
    st["slide"] += way * beats * 0.12
    speed = 0.035 + 0.02 * ear.rumble if blur > 0.5 else (0.05 + 0.32 * st["step"]) * (2.2 if scene == 2 else 1)
    st["s"] = (st["s"] + way * beats * speed * (np.abs(st["way"]) if scene == 2 else st["way"])) % 4
    front, mx, my = st["front"], st["mx"], st["my"]
    part = np.zeros((len(front), 3), np.float32)
    px, py = loop(st["s"])
    use = np.arange(MANY) if blur < 0.5 else np.arange(FEW) * 3
    windows = scene == 1 and blur < 0.4
    tails = []
    for j, i in enumerate(use):
        flare = st["flare"][j]
        soft = max(blur, 0.65 * flare if sharp else 0.0)
        r = 0.075 + 0.50 * soft + (0.10 * flare if not sharp else 0.0)
        if windows and flare < 0.08:
            continue
        cx, cy = px[i], py[i]
        if soft > 0.5:   # out of focus they wander off the frame a little
            cx += 0.12 * np.sin(1.7 * st["slide"] * 3 + i)
            cy += 0.12 * np.cos(1.3 * st["slide"] * 3 + 2 * i)
        d = np.hypot(mx - cx, my - cy)
        k = np.flatnonzero(d < r + 0.02)
        d = d[k]
        body = np.clip((r + 0.02 - d) * (12 + 40 * (1 - soft)), 0, 1)
        colour = c["sodium"] if i % 2 == 0 else c["magenta"]
        if soft > 0.3:
            rim = np.clip(1 - np.abs(d - r + 0.05) / 0.06, 0, 1)
            power = (0.34 + 0.46 * rim) * (0.75 + 0.25 * ear.thump) + flare * (0.55 + 0.5 * rim)
            tone = colour + (c["head"] - colour) * (0.45 * flare * rim)[:, None]
            part[k] += tone * (body * power * (s.hero_light if flare > 0.2 else s.light))[:, None]
        else:
            hot = 0.04 + 0.22 * st["step"]
            part[k] += (colour + (c["head"] - colour) * hot) * (body * (0.85 + 0.15 * st["step"]) * s.light)[:, None]
        if not windows and soft < 0.3 and (scene == 0 or i % 3 == 0):   # tail lights: a streak behind, along its own side
            tails.append(i)

    if tails:
        i, n = np.array(tails), np.arange(6 if scene == 2 else 2)
        heading = 1.0 if scene == 2 else np.sign(st["way"][i])[:, None]
        tx, ty = (v.astype(np.float32).ravel() for v in loop(st["s"][i][:, None] - way * 0.075 * (n + 1) * heading))
        near = np.abs(np.subtract.outer(mx, tx)) + np.abs(np.subtract.outer(my, ty)) < 0.08
        dim = np.tile((0.75 - 0.11 * n) * s.light, len(i)).astype(np.float32)
        odd = np.repeat(i % 2 == 1, len(n))
        for which, name in ((~odd, "sodium"), (odd, "magenta")):
            if which.any():
                part = np.maximum(part, np.outer((near[:, which] * dim[which]).max(axis=1), c[name]).astype(np.float32))

    # --- a skyline: panes that switch on the beat ------------------------------------------
    st["fresh"] *= np.exp(-beats / 0.5)
    if ear.beat:
        pick = f.cube.rng.integers(0, 36, 5)
        st["on"][pick] = ~st["on"][pick]
        if st["on"].sum() > 24:
            st["on"][f.cube.rng.integers(0, 36, 8)] = False
        elif st["on"].sum() < 16:
            st["on"][f.cube.rng.integers(0, 36, 8)] = True
        st["fresh"][pick] = 1.0
    if windows:
        w = st["window"]
        lit = st["on"][w] * st["pane"] * (0.65 + 0.7 * st["fresh"][w]) * s.light
        tone = np.where(st["warm"][w][:, None], c["sodium"], c["magenta"])
        part += (tone + (c["head"] - tone) * (0.6 * st["fresh"][w])[:, None]) * lit[:, None]

    # --- rain on the glass: black streaks running down -----------------------------------------
    st["rain"] += way * beats * (0.16 + 0.10 * ear.air + 0.22 * st["step"] * s.drive)
    if blur > 0.3:
        fall = (st["y"] * 0.55 + st["rain"] * st["pace"] + st["offs"]) % 1.0
        dry = np.clip((fall - 0.26) * 14, 0, 1) + np.clip((0.02 - fall) * 14, 0, 1)
        drop = np.clip(1 - np.abs(fall - 0.02) / 0.02, 0, 1)      # the bead at the bottom of each streak
        wet = min(1.0, blur * 1.3)
        part *= (1 - wet * (1 - np.clip(dry, 0, 1)))[:, None]
        part += c["wet"] * (drop * 0.9 * wet * s.light)[:, None]
    rgb[front] += part * alive
    rgb[st["back"]] += part[st["twin"]] * (0.6 * alive)

    # --- in focus, headlights come down the four long edges towards the crowd ---------------------
    st["come"] += way * beats * 0.5
    if blur < 0.4:
        near = (st["dz"] * 0.69 + 0.5) - (st["come"] + 0.5 * (st["dtop"] ^ st["dleft"])) % 1.0
        beam = np.clip(1 + near / 0.40, 0, 1) * (near < 0.06) * 0.55  # its light on the wet road behind it
        lamp = np.maximum(np.abs(near) < 0.06, beam) * s.light * alive * (0.6 if scene == 1 else 1.0)
        rgb[st["deep"]] += np.where(st["dtop"][:, None], c["magenta"], c["head"]) * lamp[:, None]
