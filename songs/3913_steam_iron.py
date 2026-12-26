"""A steam iron on a slow afternoon. A wide sheet of dusty mauve hangs over two sides of the cube, all crumpled
zigzags. A blunt chrome wedge glides along the top of it and back along the bottom, pushed on by the voice, and
leaves one dead-flat line behind it, with a lazy puff of white at the end of every bar.

Then the phone rings, and it's left standing face down. The drop is the burn: a perfect iron-shaped hole opens
on the near post and eats outwards, charred black, with a crawling amber rim and red glowing behind it. Later
scorch marks are stamped one after another, the last scraps shrink away in the dark, and the iron comes back red
hot and draws a burning line. The second time there are two holes, one of them upside down.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Housewife", "artist": "Dr. Dre featuring Kurupt & Hittman", "bpm": 92.9, "seconds": 242}
SWATCHES = {"mauve": "#b0628f", "fold": "#4f2b55", "chrome": "#dfeaf5", "steam": "#ffffff", "amber": "#ff7406",
            "red": "#d40d04", "phone": "#58ffe0"}


def setup(cube):
    g = Place(cube)
    sheet = (g.z > 0.78) | (g.x > 0.78)
    u, v = (g.x - g.z).astype(np.float32), g.y.astype(np.float32)  # along the sheet, 0 on the near post, and up it
    # Strips on the same edge take turns, so a crumple zigzags between them and a flat line is just one or two
    side, seen = np.zeros(cube.n, int), {}
    for run in cube.runs:
        key = (int(np.bincount(g.edge[run]).argmax()), bool(g.corner[run].mean() > 0.5))
        side[run] = seen.get(key, 0) % 2
        seen[key] = seen.get(key, 0) + 1
    along = np.where(g.post, v, u)
    fold = (np.floor(along * 5.5).astype(int) + side) % 2 == 0
    shade = np.where(np.floor(along * 5.5 / 2).astype(int) % 2 == 0, 1.0, 0.15)
    return {"hero": Hero("voice"), "score": Score(), "at": g, "sheet": sheet, "u": u, "v": v,
            "line": side == 0, "fold": fold, "shade": shade, "row": np.where(v > 0, 1, -1),
            "far": np.hypot(g.x + 1, g.z + 1).astype(np.float32), "corner": g.corner,
            "flat": np.zeros(cube.n, bool), "iron": -2.3, "going": 1, "push": 0.0, "puffs": [], "holes": [],
            "rage": False, "thin": 9.0, "crawl": 0.0, "scene": -1, "stamp": 0, "trail": np.zeros(cube.n, np.float32)}


def add(rgb, colour, amount):
    lit = np.flatnonzero(amount)
    rgb[lit] += amount[lit, None] * colour


def footprint(u, v, size, way):
    """How far each light is outside the shape of an iron: flat at the heel, curved in to a point."""
    tall = 1.5 * size
    q = way * v + 0.55 * size
    half = 0.75 * size * (1 - np.clip(q / tall, 0, 1) ** 2.3)
    return np.maximum(np.maximum(np.abs(u) - half, -q), q - tall)


def render(f, rgb):
    st, c, h, g = f.state, f.colour, f.state["hero"], f.state["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, min(f.dt / s.span, 0.25)
    alive = min(1.0, 3 * f.energy)
    u, v, sheet = st["u"], st["v"], st["sheet"]
    if f.discontinuity:
        st["flat"][:], st["trail"][:] = False, 0
        st["iron"], st["going"], st["rage"], st["scene"] = -2.3, 1, False, -1
        st["puffs"], st["holes"] = [], []
    # A hole in the beat isn't the end of the chorus, but a verse is
    chorus = bool(f.track and f.track.phrase and f.track.phrase.kind == "chorus" and s.drops)
    st["thin"] = 0.0 if s.storm > 0.62 or chorus and f.energy > 0.15 else st["thin"] + beats
    raging = st["rage"] = s.storm > 0.7 or st["rage"] and st["thin"] < 4
    scene = s.scene % 4 if raging else -1
    if s.since < 15:
        scene = 0
    ringing = not raging and s.togo < 8
    row = st["going"]

    # --- the burn: which holes there are
    if s.drop or scene != st["scene"]:
        st["scene"], st["stamp"] = scene, 0
        st["holes"] = []
        st["flat"][:] = scene >= 0
        st["trail"][:] = 0
        if scene == 0:  # [age, where, which way up, size at first, size in the end, beats it takes]
            st["holes"] = ([[0.0, 0.0, 1, 0.75, 2.1, 9.0]] if s.drops % 2 else
                           [[0.0, -1.0, 1, 0.80, 1.7, 9.0], [0.0, 1.0, -1, 0.80, 1.7, 9.0]])
        elif scene == 2:
            st["holes"] = [[0.0, 0.0, 1, 1.9, 2.9, 26.0]]
        st["iron"] = -2.3 if scene in (-1, 3) else st["iron"]
    if scene == 1 and ear.beat:
        st["stamp"] += 1
        if st["stamp"] % 4 == 1:
            k = st["stamp"] // 4
            st["holes"] = st["holes"][-2:] + [[0.0, (0.0, -1.35, 1.35, -0.6, 0.7)[k % 5], 1 - 2 * (k % 2), 1.0, 1.5, 6.0]]
    st["crawl"] += beats
    t = st["crawl"]

    if raging and scene != 3:
        gap = np.full(g.n, 9.0, np.float32)
        for hole in st["holes"]:
            hole[0] += beats
            age, where, way, first, last, takes = hole
            size = first + (last - first) * (1 - np.exp(-2.2 * age / takes))
            np.minimum(gap, footprint(u - where, v, size, way), out=gap)
        gap += 0.035 * np.sin(9 * u + 1.9 * t) + 0.03 * np.sin(13 * v - 2.7 * t)  # the rim crawls
        kept = sheet & (gap > 0.0)
        add(rgb, c["mauve"], kept * st["line"] * (0.62 + 0.9 * np.exp(-s.since / 1.5) if scene != 2 else 0.25) * (1 - 0.25 * h.level))
        # Red deep inside, black where it's charred
        inside = sheet & (gap < -0.24)
        add(rgb, c["red"], inside * st["line"] * (0.22 + 0.55 * ear.thump))
        rim = sheet & (np.abs(gap) < 0.10 + 0.12 * np.exp(-s.since / 1.5))
        rgb[rim] = 0
        add(rgb, c["amber"], rim * np.minimum(1.25, 0.80 + 0.35 * h.level + 0.25 * ear.thump))
        glow = sheet & (gap < 0) & (gap > -0.24) & (g.grain > 0.90)
        add(rgb, c["amber"], glow * (0.35 + 0.35 * np.sin(5 * t + 40 * g.grain)))
        # What's behind the sheet
        reach = 0.6 + 1.6 * (1 - np.exp(-s.since / 5)) if scene == 0 else 1.5
        behind = ~sheet & (st["far"] < reach) & st["line"]
        add(rgb, c["red"], behind * (0.35 + 0.65 * ear.thump + 0.6 * np.exp(-s.since / 2)))
        if scene == 2:  # embers floating up out of the dark
            rise = (v * 0.5 + 0.5 - 0.09 * t * (0.6 + g.lane) + 3 * g.lane) % 1.0
            add(rgb, c["amber"], (g.post & (rise < 0.035)) * 0.95)

    # --- the iron at work
    hot = scene == 3
    if not raging or hot:
        st["push"] += (h.level - st["push"]) * (1 - np.exp(-beats / 0.25))
        if not ringing:
            st["iron"] += beats * ((0.26 + 0.42 * st["push"]) if not hot else 1.0)
        if st["iron"] > 2.45:
            st["iron"] = -2.3
            if row < 0 or hot:
                st["flat"][:] = hot  # done. Here's the next one, just as creased
            st["going"] = row = -row
        nose = row * st["iron"]  # it goes right along the top and comes back along the bottom
        back = (nose - u) * row  # how far behind the nose a light is
        mine = sheet & (st["row"] == row)
        under = mine & (np.abs(v - 0.88 * row) < 0.07 + 0.50 * np.clip(back / 0.7, 0, 1)) & (back > 0) & (back < 0.95)
        st["flat"] |= mine & (back > 0.4)
        flat = st["flat"]
        dim = (1.0 if not hot else 0.5) * (1.0 if s.drive > 0.5 else 0.6) * alive
        add(rgb, c["mauve"], (sheet & flat & st["line"]) * 0.55 * dim)
        crease = sheet & ~flat & st["fold"]
        add(rgb, c["mauve"], crease * st["shade"] * (0.80 + 0.20 * ear.thump) * dim)
        add(rgb, c["fold"], (sheet & ~flat & ~st["fold"]) * 0.22 * dim)
        if hot:  # a burning line behind it
            st["trail"] *= np.exp(-beats / 2.2)
            st["trail"][mine & (back > 0.3) & (back < 0.9)] = 1.0
            burnt = st["trail"]
            rgb[burnt > 0.05] = 0
            add(rgb, c["amber"], np.where(burnt > 0.55, burnt, 0) * 0.95)
            add(rgb, c["red"], np.where((burnt > 0.05) & (burnt <= 0.55), 0.25 + burnt, 0) * (0.6 + 0.5 * ear.thump))
            add(rgb, c["red"], (~sheet & st["line"]) * (0.10 + 0.60 * ear.thump))
        rgb[under] = 0
        plate = (0.60 + 0.65 * h.level * (1 if s.drive > 0.2 else 0.5)) * alive
        rest = np.clip(1.15 - 0.55 * back, 0.5, 1)  # the light catches its nose
        add(rgb, c["chrome"] if not hot else c["red"] * 0.5 + c["amber"] * 0.7, under * rest * plate * 1.05)
        if ear.beat and ear.beats % 4 == 0 and not ringing:
            st["puffs"] = st["puffs"][-2:] + [[0.0, nose - 0.5 * row, 0.9 * row]]

    # --- steam, slow and round
    for puff in st["puffs"]:
        puff[0] += beats
        age, x, y = puff
        size = 0.18 + 0.62 * (1 - np.exp(-age / 0.9))
        off = np.hypot(u - x, v - y - 0.22 * age)
        cloud = sheet & (off < size) & (off > size - 0.30 + 0.08 * age) & (g.grain > 0.15 + 0.35 * age)
        add(rgb, c["steam"], cloud * 0.75 * np.exp(-age / 0.8) * alive)
    st["puffs"] = [puff for puff in st["puffs"] if puff[0] < 2.2]
    rgb *= s.light if s.since > 1 else 1.0

    # --- the phone, over at the end of the hall: ring ring, then nothing
    if ringing:
        beat = (ear.beats % 4) + float(f.audio.beat)
        if beat % 4 < 0.7 or 1.0 <= beat % 4 < 1.7:
            phone = (g.x > 0.7) & (g.z < -0.7) & (v > 0.7)
            rgb[phone] = 0
            add(rgb, c["phone"], phone * 1.0 * max(0.4, s.hero_light))
