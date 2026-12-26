"""Office ink wanting its weekend, done as paper chromatography.

The front face is a strip of blotting paper with sensible black ink at its foot. Water creeps up a
notch with every kick, and the black comes apart into bands: plum first, then hot pink, brassy yellow
and a very loud aqua. The voice is the waterline, a white edge that thickens as it's sung. Before a
chorus the colours crowd up against the top edge and the paper dries out behind them.

A chorus is five o'clock. The colours peel off the top and drop down the posts as dancers: they jump
on the kick, swap posts on the clap, and leave wet dye where they've been. The first ones out
are pink and brass, and from the second chorus the aqua leads. Later they join hands round the front frame, and there's no black left.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The Weekend - Radio Edit", "artist": "Michael Gray", "bpm": 127.01, "seconds": 192}
SWATCHES = {"ink": "#2a1c78", "plum": "#8c12d8", "pink": "#ff1478", "brass": "#ffb400", "aqua": "#00f0d2",
            "water": "#f2f4ff"}
RISE = np.array([0.34, 0.56, 0.77, 0.97])  # how far each colour travels with the water


def setup(cube):
    at = Place(cube)
    front = np.clip((at.z + 1.0) / 1.6, 0, 1)
    # The front square as a lap, 0 to 1 clockwise from the top left, for holding hands
    lap = (0.625 - np.arctan2(at.y, at.x) / (2 * np.pi)) % 1.0
    # which post a light belongs to: left is 0, right is 1, and the back pair cross over
    side = (at.x > 0).astype(int) ^ (at.z < 0).astype(int)
    return {"hero": Hero("voice", 280, 1400), "score": Score(), "at": at, "lap": lap, "side": side,
            "paper": (0.24 + 0.76 * front ** 1.5).astype(np.float32), 
            "column": np.abs(at.x) > 0.70, "top": at.up > 0.90, "foot": at.up < 0.10,
            "wet": 0.25, "goal": 0.25, "hop": 0.0, "clap": 0.0, "swap": 0, "slide": 1.0,
            "turn": 0.0, "turned": 0.0, "way": 1, "steps": 0, "ooze": 0.0, "splash": [], "count": 0, "dye": np.zeros((cube.n, 3), np.float32)}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["splash"].clear()
        st["dye"][:] = 0
        st["wet"] = st["goal"] = 0.25
    out = min(3, 1 + s.drops)  # colours let out so far, besides plum
    hues = [c["plum"], c["pink"], c["brass"], c["aqua"]]
    party = s.storm > 0.75 and s.drops > 0 and s.scene % 4 != 3
    crowd = float(np.clip((8 - s.togo) / 7, 0, 1)) if s.togo < 8 else 0.0

    # --- what's heard
    st["hop"] = 1.0 if ear.beat else st["hop"] * np.exp(-beats / 0.40)
    clap = ear.snap and st["clap"] < 0.30
    st["clap"] = 1.0 if clap else st["clap"] * np.exp(-beats / 0.45)
    st["ooze"] += beats * (0.05 + 0.20 * ear.rumble)
    if ear.beat:
        st["steps"] += 1
        st["goal"] += 0.05
        st["turned"] += 0.125 * st["way"]
        if st["steps"] % 2 == 0:
            st["swap"] ^= 1
            st["slide"] = 0.0
        if st["steps"] % 8 == 0:
            st["way"] = -st["way"]
    st["goal"] += 0.012 * beats  # it creeps on by itself when the drums are away
    if st["goal"] > 1.18:  # a fresh strip of paper
        st["goal"] = 0.48
    if s.drop:
        st["goal"], st["slide"], st["dye"][:] = 0.45, 1.0, 0
    st["wet"] += (st["goal"] - st["wet"]) * (1 - np.exp(-beats / 0.16))
    st["slide"] = min(1.0, st["slide"] + beats / 0.55)
    st["turn"] += (st["turned"] - st["turn"]) * (1 - np.exp(-beats / 0.14))

    up = g.up
    if not party:
        # --- the strip of paper: the water, the ink at the foot, and the colours leaving it
        wet = st["wet"] + (1.04 - st["wet"]) * crowd
        smile = 0.05 * g.x ** 2 + 0.022 * np.sin(5 * g.x + 6 * st["ooze"]) + 0.016 * np.sin(9 * g.x - 4 * st["ooze"])
        y = up + smile - 0.03
        paper = st["paper"] * alive
        damp = np.clip((wet - y) * 30, 0, 1) * (1 - crowd)
        rgb += c["ink"] * (damp * paper * (0.15 + 0.06 * ear.rumble))[:, None]
        blot = 0.13 + 0.13 * ear.rumble * s.drive + 0.04 * st["hop"]
        rgb += c["ink"] * (np.clip((blot - y) * 25, 0, 1) * paper * 0.9 * (1 - crowd))[:, None]
        many = 3 if s.drops < 1 else 4
        for k in range(many):
            rise = RISE[k] + (0.95 - RISE[k]) * crowd
            mid = rise * wet + 0.025 * st["hop"] * s.drive
            half = (0.062 + 0.004 * k + 0.035 * st["clap"] * s.drive) * min(1.0, 0.35 + wet) * (1 - 0.6 * crowd)
            d = y - mid
            band = np.clip((half - np.abs(d)) * 45, 0, 1)
            tail = np.clip(1 + d / (0.16 + 0.10 * ear.rumble), 0, 1) ** 2 * (d < 0) * 0.24 * (1 - crowd)
            m = np.maximum(band, tail)[:, None]
            rgb *= 1 - 0.9 * m
            rgb += hues[k] * (m * (paper * (0.85 + 0.25 * st["clap"]))[:, None])
        line = y - wet - 0.02
        rgb *= (1 - 0.35 * h.shine * (np.abs(line) > 0.10))[:, None]
    else:
        # --- five o'clock
        dye = st["dye"]
        dye *= np.exp(-beats / 0.30)
        fresh = np.zeros_like(rgb)
        pair = [hues[1], hues[out]] if out > 1 else [hues[1], hues[0]]
        back = [hues[2 if out > 2 else 0], hues[0 if out < 3 else 1]]
        if s.scene % 2 == 0:
            # Dancers on the posts, a pair in front and a pair behind
            jump = st["hop"] if s.since > 1 else 0.0
            peel = min(1.0, s.since / 1.0)
            for who in (0, 1):
                post = who ^ st["swap"]
                lift = jump if (who + st["steps"]) % 2 else 0.45 * (1 - jump)
                mid = (0.36 + 0.34 * lift) * peel + 0.92 * (1 - peel)
                half = 0.30 - 0.09 * lift
                body = np.clip((half - np.abs(up - mid)) * 30, 0, 1) * st["column"] * (st["side"] == post)
                # on the way over they run along the top, or the floor
                run = st["slide"]
                if run < 1:
                    head = (run * 2.6 - 1.3) * (1 if post else -1)
                    rail = st["top"] if who else st["foot"]
                    x = g.x * np.where(g.z < 0, -1, 1)
                    body = np.maximum(body * run, rail * np.clip((0.42 - np.abs(x - head)) * 12, 0, 1))
                hue = np.where((g.z > 0)[:, None], pair[who], back[who])
                fresh = np.maximum(fresh, hue * (body * (0.55 + 0.45 * st["paper"]))[:, None])
        else:
            # Hands joined: arcs of colour go round the frame a step a beat
            many = max(2, out + 1)
            seat = (st["lap"] * 2 - st["turn"] * 1.0 + 0.10 * (g.z < 0)) % 1.0 * many
            k = seat.astype(int) % many
            arc = np.clip((0.25 + 0.12 * st["hop"] - np.abs(seat % 1.0 - 0.5)) * 14, 0, 1)
            fresh += np.array(hues[:many])[k] * (arc * st["paper"] * (0.75 + 0.25 * st["clap"]))[:, None]
        if s.since < 1.5:  # it's five: every colour lets go of the top edge at once
            fall = np.clip((0.10 + 0.25 * s.since - np.abs(up - 0.96)) * 20, 0, 1) * np.clip(1.5 - s.since, 0, 1)
            k = np.clip(((g.x + 1) * 2).astype(int), 0, 3)
            fresh = np.maximum(fresh, np.array(hues)[k] * (fall * st["paper"])[:, None])
        np.maximum(dye, fresh * (0.40 * (st["paper"] > 0.6))[:, None], out=dye)
        rgb += np.maximum(dye, fresh)
        # The bass is the wet floor they dance on, and the clap rings the top edge
        pool = np.clip((0.06 + 0.10 * ear.rumble - up + 0.02 * np.sin(8 * g.x + 9 * st["ooze"])) * 25, 0, 1)
        rgb += hues[0] * (pool * 0.65 * ear.rumble * (g.z > -0.5))[:, None]
        rgb += pair[1] * (st["top"] * np.clip((st["clap"] * 1.3 - np.abs(g.x)) * 6, 0, 1) * st["clap"] * 0.7)[:, None]
        rgb *= 1 - 0.30 * h.shine
        line = None
    rgb *= alive * s.light

    # --- the voice, last
    if h.note and h.level > 0.4:
        st["count"] += 1
        st["splash"] = st["splash"][-3:] + [[0.0, (-1) ** st["count"] * (0.75 - 0.75 * h.pitch)]]
    for one in st["splash"]:
        one[0] += beats
    st["splash"] = [one for one in st["splash"] if one[0] < 1.4]
    if line is not None:
        thick = 0.014 + 0.05 * h.level * h.shine
        edge = np.clip((thick - np.abs(line)) * 60, 0, 1) * st["paper"]
        rgb += c["water"] * (edge * alive * s.hero_light * (0.35 + 0.75 * h.shine))[:, None]
    else:
        # each syllable is a splash on the top edge that runs out along it and down the posts
        reach = np.abs(up - 0.96) * 1.6
        for age, x in st["splash"]:
            ring = np.abs(np.abs(g.x - x) + reach - 1.5 * age)
            mark = np.clip((0.17 - ring) * 14, 0, 1) * (g.z > 0.4) * (up > 0.45) * (1 - age / 1.4)
            rgb += c["water"] * (mark * alive * s.hero_light)[:, None]
