"""Footprints in snow, being forgotten. Someone walks the front of the cube: every note and beat presses
one warm block into the frame, along the floor, up a post, over the top and down again. Snow closes each
print from its edges inwards until it's gone, and the drift on the ground climbs with every bar.
At the drop one gust tears across and takes all the snow with it, and every step ever taken is back at
once: the whole frame marches left foot, right foot. Then the walkers run, the snow tries again, and the
second time the gust comes from the other side and the prints are the colour of a remembered face."""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Amnesia (Bring It Back)", "artist": "Krakota", "bpm": 174.0, "seconds": 215}
SWATCHES = {"step": "#ff7a1c", "heart": "#ffd9a0", "ember": "#c22a08", "snow": "#a9ccff", "deep": "#2b56c8",
            "rose": "#ff3f6e"}
CELLS = 6


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1)
    axis = np.abs(p).argmin(axis=1)
    u = np.clip((p[np.arange(at.n), axis] + 1) / 2, 0, 0.9999) * CELLS
    cell = u.astype(int)
    edge = {}
    for e in range(12):  # which edge is which, by the middle of its lights
        m = p[at.edge == e].mean(axis=0)
        edge[tuple(int(np.sign(v)) if abs(v) > 0.5 else 0 for v in m)] = e
    up, down = range(CELLS), range(CELLS - 1, -1, -1)

    def loop(z, flip):
        way = [edge[0, -1, z] * CELLS + c for c in up] + [edge[1, 0, z] * CELLS + c for c in up]
        way += [edge[0, 1, z] * CELLS + c for c in down] + [edge[-1, 0, z] * CELLS + c for c in down]
        return np.array(way[::-1] if flip else way)

    sides = [edge[1, -1, 0] * CELLS + c for c in down] + [edge[-1, -1, 0] * CELLS + c for c in up]
    sides += [edge[1, 1, 0] * CELLS + c for c in down] + [edge[-1, 1, 0] * CELLS + c for c in up]
    ways = [loop(1, False), loop(-1, True), np.array(sides)]
    order = np.zeros(12 * CELLS, int)
    for w in ways:
        order[w] = np.arange(len(w))
    return {"hero": Hero("lead", 420, 1200), "score": Score(), "at": at, "print": at.edge * CELLS + cell,
            "off": np.abs(u - cell - 0.5).astype(np.float32) * 2,  # 0 in the middle of a print, 1 at its edge
            "ways": ways, "order": order, "age": np.full(12 * CELLS, 99.0), "hot": np.zeros(12 * CELLS),
            "place": [0, 6, 12], "front": np.where(at.z > 0.6, 1.0, np.where(at.z < -0.6, 0.5, 0.7)),
            "wait": 9.0, "depth": 0.15, "foot": 0, "stomp": 0.0, "puffs": [], "fall": 0.0, "run": 0.0, "seen": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, b = s.ear, dt / s.span
    if f.discontinuity:
        st["age"][:] = 99.0
        st["puffs"].clear()
    alive = min(1.0, 4 * f.energy)
    drive, storm = s.drive, s.storm
    scene = s.scene % 4 if storm > 0.4 else -1
    second = s.drops % 2 == 0 and s.drops > 0
    close = np.clip(s.togo / 6, 0.0, 1.0)  # the last bars before a drop: buried
    warm = c["step"] if not second else c["rose"] * 0.75 + c["step"] * 0.25

    # --- the walkers
    st["age"] += b
    st["wait"] += b
    kick = ear.beat or ear.kick
    if (h.note or kick or ear.snap and drive > 0.5) and st["wait"] > 0.45:
        st["wait"] = 0.0
        who = [0] if drive < 0.4 else [0, 1, 2]
        for w in who:
            way = st["ways"][w]
            stride = 2 if drive > 0.6 and w == 0 and ear.snap else 1
            for _ in range(stride):
                st["place"][w] = (st["place"][w] + 1) % len(way)
                st["age"][way[st["place"][w]]] = 0.0
            if drive > 0.5 and w == 0:  # a second walker on the far side of the same loop
                st["age"][way[(st["place"][w] + len(way) // 2) % len(way)]] = 0.0
    if kick:
        st["foot"] += 1
        st["stomp"] = 1.0
    st["stomp"] *= np.exp(-b / 0.6)
    st["run"] += b * 2
    st["seen"] += (h.on - st["seen"]) * (1 - np.exp(-dt / (0.04 if h.on else 0.3)))

    # --- the snow
    goal = 0.08 + 0.18 * min(1.0, s.opened / 96) + 0.10 * (1 - drive)
    if storm > 0.4 and s.since < 60:
        goal = 0.45 if scene == 2 else 0.04
    if s.drop:
        st["depth"] = 0.0
    st["depth"] += (goal - st["depth"]) * (1 - np.exp(-b / (12 if goal > st["depth"] else 3)))
    st["fall"] += b * (0.10 + 0.25 * drive)
    drift = st["depth"] * (1 + 0.45 * np.sin(2.3 * g.x + 1.1 * g.z + 0.8 * st["fall"]))
    bed = np.clip((drift - g.up) * 14, 0, 1)
    crest = np.clip(1 - np.abs(drift - g.up) / 0.035, 0, 1)
    flake = (g.up * 1.3 + st["fall"] * (0.7 + 0.6 * g.lane) + 5 * g.lane) % 1.0 < 0.09
    glow = bed * (0.20 + 0.16 * g.grain + 0.22 * ear.rumble * drive) + 0.55 * crest
    glow += flake * (g.lane < 0.55) * (g.up > drift) * 0.42 * (1 - 0.7 * storm)
    snow = 1.5 * glow * alive * (0.35 + 0.65 * close)

    # --- the prints: warm in the middle, and the snow closes in from both ends
    age, off = st["age"][st["print"]], st["off"]
    last = 5.0 - 2.4 * drive
    open_ = 0.74 * np.clip(1 - age / last, 0, 1) ** 0.7
    pressed = np.clip((open_ - off) * 12, 0, 1)
    filled = np.clip((0.74 - off) * 12, 0, 1) * (1 - pressed) * np.clip(1.2 - age / last, 0, 1) * 1.4 * (age < 90)
    fresh = np.exp(-age / 0.8)
    snow = snow * (1 - pressed) + filled * 0.38 * alive * (1 - storm)
    body = pressed * (0.42 + 0.5 * fresh) * st["front"] * alive * (0.25 + 0.75 * close) * (1 - storm)

    # --- the drop: all of them, left foot and right foot
    order = st["order"][st["print"]]
    block = np.clip((0.72 + 0.16 * st["stomp"] - off) * 12, 0, 1)
    if scene == 1:  # they run
        on = np.clip(1.9 - np.abs((order - st["run"]) % 6 - 1.6), 0, 1)
    elif scene == 3:  # pairs
        on = ((order // 2 + st["foot"]) % 2).astype(float)
    else:
        on = ((order + st["foot"]) % 2).astype(float)
    reach = 1.0
    way = -1 if second else 1
    gust = s.since / 1.5
    line = (way * g.x + 0.35 * g.y) / 1.35
    if gust < 1.3:  # one gust
        nose = -1.1 + 2.3 * gust
        reach = np.clip((nose - line) * 8, 0, 1)
        on = np.maximum(on, 1 - 0.6 * gust)
    march = block * on * storm * reach * (0.55 + 0.4 * st["stomp"]) * st["front"]
    if scene == 2:
        march *= np.clip((g.up - drift) * 10, 0, 1)
    snow = snow * (1 - storm * reach * (0.0 if scene == 2 else 0.7))

    rgb += (c["deep"] * 0.55 + c["snow"] * 0.45) * (snow * (1 - 0.35 * st["seen"]))[:, None]
    rgb += warm * (body + 1.05 * march)[:, None]
    rgb += c["ember"] * (block * (1 - on) * storm * reach * 0.07 * st["front"])[:, None]

    # --- each snare throws a sheet of powder across
    if ear.snap and drive > 0.5 and (not st["puffs"] or st["puffs"][-1][0] > 0.8):
        st["puffs"] = st["puffs"][-1:] + [[0.0, 1 if len(st["puffs"]) and st["puffs"][-1][1] < 0 else -1]]
    for puff in st["puffs"]:
        puff[0] += b
        far = puff[0] * 1.7
        if far < 2.6:
            gap = puff[1] * g.x + 0.3 * g.y - (far - 1.25)
            sheet = np.clip(1 - np.abs(gap) / 0.13, 0, 1) + 0.35 * np.clip(1 + gap / 0.7, 0, 1) * (gap < 0) * (g.grain > 0.6)
            rgb += c["snow"] * (sheet * 0.6 * drive * st["front"] * close)[:, None]
    rgb *= s.light
    if gust < 1.3:
        rgb += c["snow"] * (np.clip(1 - np.abs(line - nose) / 0.16, 0, 1) * 1.1)[:, None]

    # --- the step just taken, by the one we're watching
    now = st["ways"][0][st["place"][0]]
    top = (st["print"] == now) * np.clip((0.95 - off) * 12, 0, 1) * np.exp(-st["age"][now] / 1.2)
    rgb += c["heart"] * (top * (0.7 + 0.5 * st["seen"]) * alive * s.hero_light)[:, None]
