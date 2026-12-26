"""Three per cent battery. The top bar facing the crowd is a charge meter of ten chunky lamps, draining green to
amber to one red blinker, while the posts grope up and down for signal. While the beat plays the feed scrolls up the
posts a notch a kick and the phone buzzes on the floor. The drop finds a charger: blue-white surges out of one bottom
corner, first as packets of current, then as signal arcs, then as meters slamming full. The second drop plugs in both
corners, and the third overcharges into green."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Nomophobia (Original Mix)", "artist": "James Egbert", "bpm": 128, "seconds": 195}
SWATCHES = {"volt": "#1f6bff", "white": "#d8f0ff", "full": "#20ff62", "low": "#ff9a00", "dying": "#ff1408"}


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    axis = np.abs(np.stack((x, y, z), 1)).argmin(1)

    def lamps(mask):
        return mask.astype(np.float32)
    front = z > 0
    left, right = (x + 1 + y + 1 + 1 - z) / 2, (1 - x + y + 1 + 1 - z) / 2  # edges from a socket
    return {"hero": Hero("lead", 330, 900), "score": Score(),
            "x": x, "y": y, "cell": np.clip((x + 1) * 5, 0, 9.99).astype(int),
            "meter": lamps((axis == 0) & (y > 0) & front) * (np.abs(((x + 1) * 5) % 1 - 0.5) < 0.40),
            "floor": lamps((axis == 0) & (y < 0) & front), "post": lamps((axis == 1) & front),
            "far": lamps((axis == 1) & ~front), "side": lamps(axis == 2), "front": lamps((axis != 2) & front),
            "step": np.clip((y + 1) * 2.5, 0, 4.99).astype(int), "notch": np.abs(((y + 1) * 2.5) % 1 - 0.5) < 0.38,
            "one": left.astype(np.float32), "two": np.minimum(left, right).astype(np.float32),
            "arc": np.hypot(x, y + 1).astype(np.float32),
            "feed": cube.rng.random((2, 64)) < 0.55, "lane": (x > 0).astype(int),
            "charge": 0.6, "scroll": 0.0, "goal": 0.0, "flow": 0.0, "push": 0.0, "bars": np.zeros(2), "turn": 0,
            "kick": 0.0, "snare": 0.0, "spark": 9.0, "place": 0, "clock": 0.0}


def render(f, rgb):
    st, col = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["charge"], st["spark"] = 0.6, 9.0
    alive = min(1.0, 4 * f.energy)
    paint = {name: np.zeros(len(rgb), np.float32) for name in SWATCHES}

    def add(name, much):
        paint[name] += much

    st["kick"] = 1.0 if ear.beat or ear.kick else st["kick"] * np.exp(-beats / 0.4)
    st["snare"] = 1.0 if ear.snap else st["snare"] * np.exp(-beats / 0.45)
    st["clock"] += beats
    st["spark"] += beats
    if ear.beat:
        st["goal"] += 1
        st["push"] += 0.5
    st["scroll"] += (st["goal"] - st["scroll"]) * (1 - np.exp(-beats / 0.10))
    st["push"] += beats * 0.35
    st["flow"] += (st["push"] - st["flow"]) * (1 - np.exp(-beats / 0.12))
    kick, snare, low = st["kick"], st["snare"], ear.rumble
    storm = float(np.clip(1.6 * s.storm - 0.5, 0, 1)) if s.since < 990 else 0.0
    last = float(np.clip(1 - s.togo / 16, 0, 1)) if s.since > 20 else 0.0
    work = float(np.clip((s.drive - 0.35) * 2.5, 0, 1)) * (1 - storm) * (1 - last)
    front, post, floor, y = st["front"], st["post"], st["floor"], st["y"]

    # The battery. It only ever runs down until something is plugged in.
    if storm > 0.5:
        st["charge"] = min(1.0, max(st["charge"], (ear.beats - s._began) % 16 / 10 + 0.1) if s.since > 1 else 0.1)
        if (ear.beats - s._began) % 16 == 0:
            st["charge"] = 0.1
    else:
        st["charge"] = max(0.04, min(st["charge"] - beats / 110, 1 - 0.96 * last))
    left = int(np.ceil(st["charge"] * 10))
    on = st["meter"] * (st["cell"] < left)
    if storm < 0.99:
        colour = "full" if left > 5 else "low" if left > 2 else "dying"
        blink = 1.0 if left > 2 else 0.35 + 0.65 * (st["clock"] % 1 < 0.5)
        add(colour, on * (0.95 * blink * (1 - storm) * alive))
        add("volt", st["meter"] * (0.17 * (1 - storm) * (1 - last) * alive))  # the empty cells

    # Hunting for signal: each note tries another bar on one post, and it slips away again
    if h.note:
        st["turn"] ^= 1
        st["bars"][st["turn"]] = min(5.0, st["bars"][st["turn"]] + 1.6 + 2 * h.pitch)
        st["spark"], st["place"] = 0.0, int(np.clip(h.pitch * 10, 0, 9))
    st["bars"] *= np.exp(-beats / 2.5)
    hunt = (1 - storm) * (1 - work) * alive * (1 - 0.7 * last)
    if hunt > 0.01:
        got = np.maximum(st["bars"], 0.9 + 0.7 * np.sin(st["clock"] * np.array([0.8, 0.55])))[st["lane"]]
        lit = st["notch"] * (st["step"] < got)
        add("volt", (post + 0.45 * st["far"]) * lit * (0.75 * hunt))
        add("white", post * st["notch"] * (np.abs(st["step"] + 0.5 - got) < 0.5) * (0.6 * hunt))
        sweep = 1.1 * np.sin(st["clock"] * np.pi / 8)
        add("volt", floor * (np.abs(st["x"] - sweep) < 0.22) * (0.8 * hunt))

    if work > 0.01:  # the feed scrolls, the phone buzzes, messages ping
        at = (y + 1) * 3.0 - st["scroll"]
        row = np.floor(at).astype(int)
        card = st["feed"][st["lane"], row % 64] & (at - row > 0.14)
        add("volt", (post + 0.5 * st["far"]) * card * (work * (0.45 + 0.5 * kick)))
        add("white", post * card * (row % 3 == 0) * (work * (0.25 + 0.75 * kick)))
        shake = 0.07 * np.sign(np.sin(st["clock"] * np.pi * 4))
        buzz = np.abs(((st["x"] + shake) * 2.5) % 1 - 0.5) < 0.12 + 0.22 * low
        add("volt", floor * buzz * (work * (0.3 + 0.7 * low)))
        add("low", st["side"] * (np.abs(y) > 0.8) * (y > 0) * (snare > 0.35) * (work * 0.7 * snare))

    if storm > 0.01:
        turn = max(0, s.drops - 1)
        away = st["one"] if turn % 3 == 0 else st["two"]
        main, hot = ("volt", "white") if turn % 3 < 2 else ("full", "white")
        near = front + 0.6 * st["side"] * (y < 0) + 0.4 * st["side"] * (y > 0)
        act = (s.scene + turn) % 3
        if act == 0:  # packets of current, shoved out of the socket by each kick
            phase = (away * 1.6 - st["flow"] * 1.6) % 1.0
            add(main, near * (phase < 0.30 + 0.20 * low) * (storm * (0.55 + 0.45 * kick)))
            add(hot, near * (phase < 0.12 + 0.10 * snare) * (storm * (0.45 + 0.6 * kick)))
        elif act == 1:  # signal: arcs from the middle of the floor, one more each beat
            step = (ear.beats - s._began) % 4
            ring = np.floor(st["arc"] / 0.56)
            solid = np.abs((st["arc"] / 0.56) % 1 - 0.5) < 0.30 + 0.12 * low
            add(main, front * solid * (ring <= step) * (storm * (0.5 + 0.4 * kick)))
            add(hot, front * solid * (ring == step) * (storm * (0.3 + 0.8 * kick)))
            add(main, st["side"] * (np.abs(st["one"] % 1 - 0.5) < 0.5 * snare) * (0.6 * snare * storm))
        else:  # meters slamming full: kick one post, snare the other, bass along the floor
            tall = np.where(st["lane"] == (ear.beats % 2), kick, snare) * 5
            add(main, (post + 0.5 * st["far"]) * st["notch"] * (st["step"] < tall + 1) * (0.9 * storm))
            add(hot, post * st["notch"] * (np.abs(st["step"] - tall) < 0.6) * storm)
            add(main, floor * (np.abs(st["x"]) < 0.2 + 0.9 * low) * (storm * (0.5 + 0.5 * kick)))
        # the battery filling, a cell a beat
        add("full", on * (storm * (0.75 + 0.3 * kick)))
        add("white", st["meter"] * (st["cell"] == left - 1) * (storm * kick))
        if s.since < 4:  # plugged in
            head = 0.5 + 2.6 * s.since
            wave = np.clip((head - away) * 12, 0, 1)
            for sheet in paint.values():
                sheet *= wave
            fade = 1 - s.since / 4
            add(main, (away < head) * near * fade)
            add(hot, near * np.clip(1 - np.abs(away - head) * 3.5, 0, 1) * 1.3)
            add(hot, (st["two" if turn else "one"] < 0.22) * front * fade * 1.2)

    for sheet in paint.values():
        sheet *= s.light if last < 0.01 else max(s.light, 0.15)
    # The hero: each note arcs over the lamp of its pitch, on the meter and mirrored on the floor
    glow = float(np.exp(-st["spark"] / 0.45)) * s.hero_light * alive
    if glow > 0.03:
        here = np.abs(st["x"] - (st["place"] + 0.5) / 5 + 1)
        line = front * (np.abs(y) > 0.8)
        paint["white"] += line * (here < 0.13 + 0.10 * h.level) * (1.3 * glow)
        paint["volt"] += line * (here < 0.34) * (0.7 * glow)
    rgb += np.stack(list(paint.values()), 1) @ np.stack([col[name] for name in paint])
