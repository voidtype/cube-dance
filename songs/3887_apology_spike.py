"""The spike on a desk where dead apologies go. One back post is a bare steel needle and the rest is dark. Each phrase
she hears sends in a slip of paper, blush, cream or baby blue, rocking along the roof with a line of begging crawling
over it. It waits over the tip, and the clap slams it down on top of the others: heard it, next. The pile climbs.
In the breakdown nobody slams, so the slips just hang there and plead. The drop yanks the needle out through the roof
and the whole pile slides over sideways in a hot fuchsia fan, where each sung note turns one card white. Later the
cards spin round the bare post like a desk index, or spill down out of the roof from the opposite corner."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "Sorry (with Madonna) (Original Mix)", "artist": "Darmon, Eran Hersh, BLOND:ISH, Madonna", "bpm": 124.0,
        "seconds": 295}
SWATCHES = {"steel": "#7f9cc8", "glint": "#f2f7ff", "blush": "#ff6f8e", "cream": "#ffd896", "blue": "#58a8ff",
            "fuchsia": "#ff0a78", "plum": "#7a0050"}
PAPER = ("blush", "cream", "blue")
FOOT, TIP = 4, 6  # the needle runs up this back post
WAYS = ((3, 7, 6), (3, 2, 6), (0, 2, 6), (5, 7, 6))
CARDS = 6


def fan(xyz, pivot, down):
    """Degrees above the pivot, from lying flat to standing up, and metres from it."""
    flat = np.hypot(xyz[:, 0] - pivot[0], xyz[:, 2] - pivot[2])
    rise = (pivot[1] - xyz[:, 1]) if down else (xyz[:, 1] - pivot[1])
    return np.degrees(np.arctan2(np.maximum(rise, 0), flat + 0.02)).astype(np.float32), np.hypot(flat, rise).astype(np.float32)


def setup(cube):
    xyz = np.array(cube.xyz, np.float32)
    at = np.asarray(cube.corner_xyz, np.float32)
    post = np.zeros(cube.n, bool)
    post[cube.route(FOOT, TIP)[0]] = True
    dx, dz = np.abs(xyz[:, 0]), np.abs(xyz[:, 2])
    inner = (np.abs(dx - 1.33) < 0.02) & (np.abs(dz - 1.02) < 0.02) | (np.abs(dx - 1.02) < 0.02) & (np.abs(dz - 0.97) < 0.02)
    outer = (np.abs(dx - 1.28) < 0.02) & (np.abs(dz - 1.33) < 0.02)
    p = np.flatnonzero(post)
    index = np.degrees(np.arctan2(xyz[:, 2] + 1.15, 1.15 - xyz[:, 0])).astype(np.float32) % 360
    kinds = [fan(xyz, at[FOOT], False), (index, xyz[:, 1] + 1.3), fan(xyz, at[3], True)]
    return {"hero": Hero("voice", 300, 1100), "score": Score(), "at": Place(cube), "xyz": xyz, "corner": at, "p": p,
            "up": xyz[p, 1] + 1.3, "side": xyz[p, 0] - 1.15 + xyz[p, 2] + 1.15, "needle": (inner | outer)[p],
            "kinds": kinds, "slips": [], "count": 0, "tall": 0.0, "hit": 9.0, "gap": 9.0, "made": 0,
            "field": 0.0, "open": 0.0, "act": None, "shown": 0, "turn": 0.0, "card": 0, "lit": np.zeros(CARDS + 1),
            "ink": 0.0}


def where(st, slip):
    """The path in over the roof, rocking like a falling leaf, then straight down the needle."""
    way = WAYS[slip["way"]]
    u = np.clip(slip["u"] + 0.10 * np.sin(slip["rock"]) * (slip["u"] < 1.95), 0, 2)
    leg = min(1, int(u))
    a, b = st["corner"][way[leg]], st["corner"][way[leg + 1]]
    at = a + (b - a) * (u - leg)
    at[[0, 2]] *= 0.885  # the middle of the truss, not its corner
    at[1] *= 0.885
    return at


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["slips"], st["count"], st["tall"], st["act"] = [], 0, 0.0, None
        st["lit"][:] = 0
    storm = s.storm > 0.7 and s.drops > 0
    if s.drop:
        st["field"], st["slips"], st["count"], st["tall"] = 1.0, [], 0, 0.0
    st["field"] += (storm - st["field"]) * (1 - np.exp(-beats / (0.15 if storm else 0.8)))
    field = st["field"]
    st["gap"] += beats
    st["hit"] += beats
    st["ink"] += beats * (0.15 + 0.5 * h.level)

    # --- the needle, the pile on it, and the slips on their way
    if field < 0.98:
        room = 1 - field
        slips = st["slips"]
        if not storm and h.note and st["gap"] > 1.5 and len(slips) < 5:
            slips.append({"way": st["made"] % 4, "u": 0.0, "rock": 0.0, "down": 0.0, "ink": PAPER[st["made"] % 3], "wait": 0.0})
            st["made"] += 1
            st["gap"] = 0.0
        ready = [x for x in slips if x["u"] >= 1.9 and not x["down"]]
        if ear.snap and ready and s.drive > 0.4 and not any(x["down"] for x in slips):
            ready[0]["down"] = 0.01
        top = st["tall"]
        p, up = st["p"], st["up"]
        steel = st["needle"] * (0.22 + 0.25 * ear.thump * s.drive + 0.5 * (np.abs(up - (st["ink"] * 1.3 % 5.2)) < 0.12))
        rgb[p] += (steel * alive * room * s.hero_light)[:, None] * c["steel"]
        # The pile: each slip a little crooked. Every clap squashes it, and it's packed down when it gets too high.
        thick = 0.2
        if st["count"] > 11:
            st["count"] = 5
        st["tall"] += (st["count"] * thick - st["tall"]) * (1 - np.exp(-beats / 0.12))
        squash = 1 + 0.12 * np.exp(-st["hit"] / 0.25)
        n = np.floor(up * squash / thick)
        crook = np.sin(n * 2.4) * 0.22
        place = (up * squash + crook * st["side"]) / thick
        n = np.floor(place)
        sheet = (place % 1.0 < 0.72) & (up < top)
        newest = n >= st["count"] - 1
        bright = sheet * (0.58 + 0.50 * newest * np.exp(-st["hit"] / 1.2) + 0.35 * np.exp(-st["hit"] / 0.3))
        shades = np.stack([c[k] for k in PAPER])
        rgb[p] *= (1 - sheet * room)[:, None]
        rgb[p] += (bright * alive * room * s.light)[:, None] * shades[n.astype(int) % 3]
        rest = []
        for j, x in enumerate(slips):
            last = j == len(slips) - 1
            if x["down"]:
                x["down"] += beats * 3.2
                goal = top - 1.2
                at = where(st, x)
                at[1] += (goal - at[1]) * min(1.0, x["down"]) ** 2
                roll = 0.0
                if x["down"] >= 1:
                    st["count"] += 1
                    st["hit"] = 0.0
                    continue
            else:
                pace = 0.30 + 0.22 * s.drive
                queue = 2.0 - 0.34 * [y for y in slips if not y["down"]].index(x)
                x["u"] = min(queue, x["u"] + beats * pace)
                x["rock"] += beats * (1.0 + 0.5 * s.drive)
                at, roll = where(st, x), 0.55 * np.cos(x["rock"])
            rest.append(x)
            q = turned(st["xyz"], roll=roll, pitch=roll, at=at)
            card = (np.abs(q[:, 1]) < 0.15) & (np.abs(q[:, 0]) < 0.30) & (np.abs(q[:, 2]) < 0.30)
            i = np.flatnonzero(card)
            line = ((q[i, 0] + q[i, 2]) * 5 - st["ink"] * 4) % 1.0 < 0.35  # the begging, in dark ink
            glow = (0.45 + 0.75 * h.level * (last or x["u"] > 1.9)) * (1 - 0.8 * line * (h.shine if last else 0.5))
            if x["down"]:
                glow = 1.2
            colour = c[x["ink"]] if not x["down"] else c["glint"]
            rgb[i] = (np.asarray(glow) * np.ones(len(i)) * alive * room * s.hero_light)[:, None] * colour
        st["slips"] = rest

    # --- the drop: the needle goes out through the roof and the pile slides over
    if field > 0.02:
        act = (s.scene + 2 * (s.drops - 1)) % 3
        if s.drop or act != st["act"]:
            st["act"], st["open"], st["lit"][:] = act, 0.0, 0
        st["open"] += beats
        angle, far = st["kinds"][act]
        t = st["open"]
        spread = 1 - np.exp(-t / 0.7) * np.cos(t * 2.2)  # slides past, then settles
        st["turn"] += beats
        if h.note:
            st["card"] = (st["card"] + 1) % CARDS
            st["lit"][st["card"]] = 1.0
        st["lit"] *= np.exp(-beats / 0.8)
        if act == 1:  # a desk index: it flicks round one card on every beat
            step = np.floor(st["turn"]) + min(1.0, (st["turn"] % 1.0) * 3.5) ** 2
            v = angle / 15.0 + step
            n = np.floor(v).astype(int) % CARDS
            on = (v % 1.0 < 0.42) & (far < 0.05 + 2.8 * min(1.0, t))
        else:
            sway = 0.25 * np.sin(np.pi * st["turn"] / 4) * min(1.0, t / 4)
            v = (90 - angle) / max(1.8, 15.0 * spread) + sway
            n = np.floor(v).astype(int)
            on = (v % 1.0 < 0.42 + 0.10 * ear.crack) & (n >= 0) & (n < CARDS)
            n = np.clip(n, 0, CARDS)
        hot = st["lit"][n]
        words = (far * 4 - st["ink"] * 5) % 1.0 < 0.3
        body = on * (0.46 + 0.32 * ear.thump)
        shade = np.where((n % 4 == 3)[:, None], c["plum"], c["fuchsia"])
        rgb += (body * (1 - hot) * field * alive * s.light)[:, None] * shade
        rgb += (on * hot * (1 - 0.7 * words) * field * alive * s.hero_light * (0.8 + 0.4 * h.level))[:, None] * (
            c["glint"] * 0.6 + c["blush"] * 0.4)
        # the needle leaving, and the light it leaves in the corner above
        if s.since < 3:
            p, up = st["p"], st["up"]
            gone = s.since * 2.6
            rgb[p] *= (up < gone)[:, None] * 0.6 + 0.4 * (s.since > 1)
            rgb[p] += (st["needle"] * (up > gone) * 1.2)[:, None] * c["glint"]
            tip = st["at"].gaps[:, TIP] < 0.16
            rgb[tip] += c["glint"] * max(0.0, 1 - abs(s.since - 1) * 1.4)
