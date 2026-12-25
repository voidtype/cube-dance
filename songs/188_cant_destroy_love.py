"""Two trees stand on opposite posts, one jade and one violet. The other two posts are empty air.
Their roots run along the floor and meet underground, so one line joins crown to crown.

* The voice is rose sap. Each note lights in one trunk at its own height, runs down, splits both
  ways through the roots and climbs the other tree to the same height. The next note comes back.
* Intro: bare floor and two stumps that grow a notch with every kick.
* Breakdown: the trunks go dark. Slow growth rings spread from each, rose only where they cross.
* Snares are the axe. A tilted sheet cuts a black gap with steel lips, and the sap closes it.
* Drop: the love that was underground bursts out of the two places where the roots meet and
  climbs both trees. Later scenes are growth rings, two swaying crowns that overlap, and a braid.
* Late in the song, or from the second drop, the empty posts grow shoots, and the crowns finally touch overhead.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score, ball, inside, skin, slab, turned

API = 1
SONG = {"title": "Can't Destroy Love", "artist": "Atlantic Connection", "bpm": 172, "seconds": 363}
SWATCHES = {"jade": "#00d68a", "violet": "#4a22e8", "rose": "#ff1f5e", "blush": "#ff7f86", "steel": "#b9dcff"}


def setup(cube):
    at = Place(cube)
    x, up, z = cube.xyz01.T
    d = x + z  # 0 at the jade tree, 2 at the violet one, 1 where the roots meet
    first, second = (x < 0.14) & (z < 0.14), (x > 0.86) & (z > 0.86)
    trunk = first | second
    floor, roof = (up < 0.13) & ~trunk, (up > 0.87) & ~trunk
    # One line through both trees: crown -2..-1, trunk -1..0, roots 0..2, trunk 2..3, crown 3..4
    line = np.where(first, -up, np.where(second, 2 + up, np.where(floor, d, np.where(d < 1, -1 - d, 5 - d))))
    wood = trunk | floor | roof
    flat = cube.xyz[:, [0, 2]]
    trees = cube.corner_xyz[[0, 5]]
    return {
        "hero": Hero("voice", 400, 1000), "score": Score(), "at": at,
        "line": line.astype(np.float32), "wood": wood, "trunk": trunk, "floor": floor, "roof": roof,
        "shoot": ~wood, "up": up.astype(np.float32),
        "from_meet": np.abs(line - 1).astype(np.float32),
        "ring": [np.linalg.norm(flat - t[[0, 2]], axis=1).astype(np.float32) for t in trees],
        "mine": (d < 1).astype(np.float32),
        "notes": [], "turn": 0, "beats": [], "cuts": [], "axe": 0, "wait": 0.0,
        "grown": 0.12, "clock": 0.0, "shoots": 0.0,
    }


def band(gap, half, edge=0.025):
    """1 inside, with a hard side."""
    return np.clip((half - gap) / edge + 0.5, 0, 1)


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, line, up, wood = s.ear, st["line"], st["up"], st["wood"]
    if f.discontinuity:
        for name in ("notes", "beats", "cuts"):
            st[name].clear()
        st["grown"], st["shoots"] = 0.12, 0.0
    step = dt / s.span
    st["clock"] += step
    st["wait"] -= step
    clock, alive = st["clock"], min(1.0, 3 * f.energy)
    storm, calm = s.storm, float(np.clip((s.calm - 2) / 6, 0, 1))
    scene = (s.scene + 2 * max(0, s.drops - 1)) % 4 if storm > 0.3 else 0
    own = c["jade"] * st["mine"][:, None] + c["violet"] * (1 - st["mine"])[:, None]
    far = st["from_meet"]
    late = s.drops >= 2 or s.drops == 1 and s.scene >= 7 and s.since < 990  # or 56 bars on

    # --- the two trees: they grow with the kicks, crowns last
    goal = 3.0 if s.drops else min(2.6, 1.1 + 1.5 * s.opened / 96)
    st["grown"] += (goal - st["grown"]) * (1 - np.exp(-step / 3))
    reach = st["grown"] if s.since > 3 else min(3.0, 1.6 * s.since)
    body = wood * band(far, reach - (0 if late else 0.22) * (reach > 2.7))
    grain = 1.0 * (np.sin(line * 44 + 0.4 * np.sin(clock * 0.4)) > 0.5)  # bark
    dim = (0.20 + 0.16 * ear.thump) * (1 - 0.9 * calm) * (1 - 0.6 * (storm > 0.3 and scene in (1, 2)))
    rgb += own * (body * grain * np.where(st["floor"], 0.5, 1.0) * dim * alive)[:, None]
    tip = wood * band(np.abs(far - reach), 0.05)
    rgb += own * (tip * (1 - calm) * (0.4 + 0.8 * ear.thump) * alive * (reach < 2.7))[:, None]

    # --- each kick pumps love out of the meeting places
    if ear.beat and s.drive > 0.4:
        st["beats"] = st["beats"][-2:] + [[0.0, ear.beats]]
    for one in st["beats"]:
        one[0] += step
    st["beats"] = [b for b in st["beats"] if b[0] < 3]
    if scene in (0, 3) or storm < 0.3:
        size = 0.07 + 0.17 * storm
        for age, n in st["beats"]:
            head = 1.15 * age
            if scene == 3 and storm > 0.3:  # a braid: each tree sends its own colour to the other
                p = -1.6 + 1.5 * age if n % 2 else 3.6 - 1.5 * age
                tone = c["jade"] if n % 2 else c["violet"]
                rgb += tone * (wood * band(np.abs(line - p), 0.26) * storm * 1.3)[:, None]
            else:
                lit = wood * band(np.abs(far - head), size) * np.clip(1.4 - head / 3, 0, 1)
                rgb += c["rose"] * (lit * (0.25 + 0.65 * storm) * (1 - calm) * alive)[:, None]

    # --- growth rings, slow in a breakdown and one a beat in the drop
    rings = max(calm, storm * (scene == 1))
    if rings > 0.02:
        widths = []
        for i, away in enumerate(st["ring"]):
            pace = clock * (0.22 if calm > 0.3 else 0.5)
            phase = (away / 1.25 - pace + 0.5 * i) % 1.0
            widths.append(band(np.abs(phase - 0.5), 0.085 if calm > 0.3 else 0.12, 0.03) * np.clip(1.25 - away / 3.4, 0, 1))
        both = np.minimum(*widths)
        power = rings * alive * (0.40 if calm > 0.3 else 1.0)
        rgb += (c["jade"] * widths[0][:, None] + c["violet"] * widths[1][:, None]) * ((1 - both) * power)[:, None]
        rgb += c["rose"] * (both * power * 2)[:, None]
    # the roots keep a slow heartbeat when everything above is dark
    if calm > 0:
        beat = 0.10 + 0.32 * (0.5 + 0.5 * np.sin(clock * np.pi / 4))
        rgb += c["rose"] * (st["floor"] * band(np.abs(line - 1), beat) * 0.7 * calm * alive)[:, None]

    # --- two crowns, swaying into each other
    if storm > 0.05 and scene == 2:
        lean = 0.62 + 0.40 * np.sin(clock * np.pi / 8)
        crowns = []
        for sign in (-1, 1):
            middle = (sign * (1.3 - lean), 0.55 + 0.35 * np.sin(clock * np.pi / 4 + sign), sign * (1.3 - lean))
            crowns.append(ball(f.cube.xyz - np.array(middle, np.float32), 1.35 + 0.14 * ear.thump))
        rgb += c["jade"] * (skin(crowns[0], 0.13) * storm * 1.2)[:, None]
        rgb += c["violet"] * (skin(crowns[1], 0.13) * storm * 1.4)[:, None]
        rgb += c["rose"] * (inside(np.maximum(*crowns)) * storm * 0.9)[:, None]

    # --- new shoots on the empty posts, after the second drop
    st["shoots"] += ((1.0 if late and s.drive > 0.4 else 0.0) - st["shoots"]) * (1 - np.exp(-step / 10))
    if st["shoots"] > 0.02:
        leaf = (up * 7 - clock * 0.5) % 1.0 < 0.38
        rgb += c["rose"] * (st["shoot"] * band(up, st["shoots"]) * leaf * (0.35 + 0.3 * ear.thump) * alive)[:, None]

    # --- the axe. It cuts everything but the love
    if ear.snap and s.drive > 0.4 and st["wait"] <= 0 and s.since > 2:
        st["axe"] += 1
        st["wait"] = 0.9
        n = st["axe"]
        tilt = (0.5, -0.45, 0.2, -0.7)[n % 4]
        sheet = turned(f.cube.xyz, yaw=np.pi / 4, roll=tilt, at=(0, (0.1, 0.5, -0.4, 0.3)[n % 4], 0))
        st["cuts"] = st["cuts"][-1:] + [[0.0, slab(sheet, 0.0)]]
    for cut in st["cuts"]:
        cut[0] += step
        width = 0.34 * np.clip(1.5 - cut[0], 0, 1)
        if width > 0.01:
            rgb *= (1 - band(cut[1], width))[:, None]
            lip = band(np.abs(cut[1] - width - 0.03), 0.035) * (wood | st["shoot"])
            rgb += c["steel"] * (lip * (0.35 + 0.35 * storm) * width / 0.34 * alive)[:, None]

    # --- the drop: it breaks out from underground
    if s.since < 3.2:
        head = 1.25 * s.since
        rgb *= (0.15 + 0.85 * band(far, head, 0.1))[:, None]
        rgb += c["rose"] * (wood * band(np.abs(far - head + 0.55), 0.55))[:, None]
        rgb += c["blush"] * (wood * band(np.abs(far - head), 0.09))[:, None]
        if late:  # and up the empty posts too
            rgb += c["rose"] * (st["shoot"] * band(np.abs(up - head / 2), 0.16))[:, None]
    rgb *= (1 - (0.6 - 0.35 * storm) * h.shine) * s.light

    # --- the voice: rose sap from one tree to the other
    if h.note and alive > 0.1 and (not st["notes"] or st["notes"][-1][0] > 0.45):
        st["turn"] ^= 1
        st["notes"] = st["notes"][-2:] + [[0.0, st["turn"], 0.3 + 0.65 * float(np.clip(h.pitch, 0, 1))]]
    keep = []
    for note in st["notes"]:
        note[0] += step
        age, way, high = note
        gone = max(0.0, age - 0.2) * 1.7  # it speaks first, then runs
        if gone > 2 + 2 * high + 0.8:
            continue
        keep.append(note)
        along = line + high if way else 2 + high - line
        body = np.clip(1 - (gone - along) / 0.5, 0, 1) * band(along - gone, 0.0) * (along > -0.02)
        head = band(np.abs(along - gone), 0.12 * f.size)
        live = (wood & (along < 2 + 2 * high + 0.1)) * alive * s.hero_light
        rgb += c["rose"] * (body * live * 0.8)[:, None] + c["blush"] * (head * live * 1.05)[:, None]
    st["notes"] = keep
    np.clip(rgb, 0, 1, out=rgb)
