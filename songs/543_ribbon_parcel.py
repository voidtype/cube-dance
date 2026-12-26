"""A brown-paper parcel tied up in tangerine satin. The ribbon crosses the paper halfway along every side and ends
in a fat bow on the top front corner, and each phrase someone teases the bow a little looser. Before a drop the box
goes dark but for the bow and one band, and then black for a beat. The drop pops the lid: turquoise bursts from the
top of the front down both posts, and only two beats later does the ribbon tear off along the edges as a running tail.
From then on the kick is the glow thumping the lid, which jumps, hangs and slaps back down, the snare cracks the
ribbon, and it keeps finding new ways round the box: one long tail, two that cross, then a spiral up the front posts.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "You Give Me Something", "artist": "Jamiroquai", "bpm": 120.51, "seconds": 199}
SWATCHES = {"satin": "#ff5000", "sheen": "#ffd9a0", "paper": "#8a5a34", "glow": "#00e0c8", "deep": "#006a80"}
# Corners are numbered 4x + 2y + z, so 1, 3, 5 and 7 are the crowd's side. Each tour keeps coming back there.
TOURS = ((7, 5, 1, 3, 7, 6, 2, 3, 1, 5), (3, 1, 5, 7, 3, 2, 6, 7, 5, 1))


def setup(cube):
    x, y, z = np.asarray(cube.xyz, np.float32).T
    legs = []
    for tour in TOURS:
        legs.append([cube.route(a, b) for a, b in zip(tour, tour[1:] + tour[:1])])
    ax, ay, az = np.abs(x), np.abs(y), np.abs(z)
    # The tie: three loops round the box, each crossing four edges in the middle
    tie = np.minimum(np.minimum(ax, ay), az)
    # The bow on the top front right corner: two loops along the edges and two tails hanging
    bow = np.sqrt((x - 1.15) ** 2 + (y - 1.15) ** 2 + (z - 1.15) ** 2)
    left = np.where((y > 0.9) & (z > 0.9), 1.15 - x, 9.0)
    down = np.where((x > 0.9) & (z > 0.9), 1.15 - y, 9.0)
    back = np.where((y > 0.9) & (x > 0.9), 1.15 - z, 9.0)
    wall = np.where(ax > az, z, x)
    crease = np.where(np.abs((x * 1.3 + y * 0.9 - z) % 0.62 - 0.31) < 0.06, 1.0, 0.0).astype(np.float32)
    return {"crease": crease, "fan": (np.arctan2(y + 1.6, wall) * 5).astype(np.float32),
            "hinge": np.clip(0.5 + 0.5 * (z + 1.3) / 2.6, 0.5, 1).astype(np.float32), "around": np.arctan2(z, x).astype(np.float32) / np.pi,
            "hero": Hero("voice"), "score": Score(fade=False), "x": x, "y": y, "z": z,
            "legs": legs, "tie": tie, "bow": bow, "left": left, "down": down, "back": back,
            "satin": ((x + y + z) * 0.9).astype(np.float32), "loose": 0.0, "lid": 0.0, "speed": 0.0, "run": 0.0,
            "crack": 0.0, "thump": 0.0, "wait": 0.0, "one": ax.astype(np.float32),
            "side": np.where(z > 0.95, 1.0, 0.45).astype(np.float32), "face": np.flatnonzero(z > 0.95), "slap": 0.0, "shine": 0.0, "clock": 0.0, "tied": 1.0}


def _tail(st, which, head, length, n):
    """A ribbon lying along the edges behind a running head. 0 to 1 along it, or -1 where there is none."""
    out = np.full(n, -1.0, np.float32)
    legs = st["legs"][which]
    for k, (idx, along) in enumerate(legs):
        behind = (head - k - along) % len(legs)
        on = behind < length
        out[idx[on]] = np.maximum(out[idx[on]], 1 - behind[on] / length)
    return out


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    x, y, z = st["x"], st["y"], st["z"]
    alive, drive = min(1.0, 3 * f.energy), s.drive
    if f.discontinuity:
        st["lid"], st["speed"], st["loose"], st["tied"], st["wait"] = 0.0, 0.0, 0.0, 1.0, 0.0
    st["clock"] += beats
    st["crack"] = 1.0 if ear.snap else st["crack"] * np.exp(-beats / 0.45)
    st["thump"] = 1.0 if ear.kick else st["thump"] * np.exp(-beats / 0.5)
    st["slap"] *= np.exp(-beats / 0.3)
    st["shine"] += beats * (0.25 + 0.9 * h.level)

    # Tied until the first drop, and tied again whenever the weight goes for a while
    open_ = s.drops > 0 and s.calm < 6
    st["tied"] += ((0.0 if open_ else 1.0) - st["tied"]) * (1 - np.exp(-beats / (0.35 if open_ else 1.5)))
    tied = st["tied"]
    st["loose"] = min(1.0, st["loose"] + beats / 48) if not open_ else 0.0
    if s.drop:
        st["lid"], st["speed"], st["run"], st["tied"], tied = 0.0, 1.9, 0.0, 0.0, 0.0
    # Held back for two bars before a drop, black for the last beat and until the drop is really there
    late = float(np.clip((8 - s.togo) / 1.5, 0, 1))
    st["wait"] = 0.0 if s.drop else 2.5 if s.togo < 1.1 else max(0.0, st["wait"] - beats)
    since = s.since if s.drops else 99.0
    ripped = float(np.clip((since - 2) / 0.3, 0, 1))

    # --- the lid: a weight that the kick throws and gravity brings back
    if ear.kick and drive > 0.3:
        st["speed"] = max(st["speed"], (1.35 if open_ else 0.35) * (1 - 0.9 * late))
    st["speed"] -= beats * 3.2
    st["lid"] += beats * st["speed"]
    rest = (0.44 if open_ else 0.0) * min(1.0, drive + 0.2) * (1 - 0.8 * late)
    if st["lid"] < rest:
        if st["speed"] < -0.6:
            st["slap"] = 1.0
        st["lid"], st["speed"] = rest, max(0.0, -0.25 * st["speed"])
    lid = min(st["lid"], 1.15)
    # The lid hinges at the back, so the crowd sees it gape
    under = 1.02 - float(lid * 1.5) * st["hinge"]  # how far down the glow shows
    gap = np.clip((y - under) / 0.03, 0, 1) * np.clip((1.02 - y) / 0.03, 0, 1)

    # --- brown paper, creased
    rgb += c["paper"] * (st["crease"] * (1 - gap) * st["side"] * float(alive * (1 - late)
                         * (0.16 + 0.34 * st["thump"] * drive) * (0.35 + 0.65 * tied)))[:, None]
    top = y > 0.95
    rgb += c["paper"] * (top * np.float32(alive * 1.2 * st["slap"] * (since > 2)))[:, None]

    # --- the glow inside, let out under the lid in shafts that fan as it moves
    if lid > 0.01:
        fan = st["fan"] + float(0.25 * st["clock"])
        shaft = np.where(np.abs(fan - np.floor(fan) - 0.5) < 0.36, np.float32(1), np.float32(0.12))
        far = np.clip((1.02 - y) / 2.0, 0, 1)
        tone = c["glow"] + (c["deep"] - c["glow"]) * far[:, None]
        rgb += tone * (gap * shaft * st["side"] * float(alive * (1 - 0.6 * late) * (0.70 + 0.30 * ear.rumble + 0.25 * st["thump"])))[:, None]
        # light from the gap also catches the floor
        rgb += c["glow"] * ((y < -0.9) * (z > 0.95) * shaft * float(alive * (1 - tied) * (1 - late) * 0.55 * st["thump"]))[:, None]
        lip = np.abs(y - under) < 0.045
        rgb += c["glow"] * (lip * st["side"] * np.float32(alive * (1 - tied) * (1 - late) * 0.8))[:, None]

    # --- the pop: all of the front, from the top down, before there's any ribbon
    if since < 5:
        idx, down = st["face"], 1.35 - 2.8 * (1 - float(np.exp(-since / 0.3)))
        fade = float(np.clip((5 - since) / 3, 0, 1))
        beam = np.clip((y[idx] - down) / 0.05, 0, 1) * np.where(np.abs(st["fan"][idx] % 1.0 - 0.5) < 0.42, 1.0, 1 - 0.8 * min(1.0, since / 2))
        rgb[idx] = np.maximum(rgb[idx], c["glow"] * (beam * fade * alive * (0.85 + 0.25 * st["thump"]))[:, None])
        edge = np.clip(1.5 - np.abs(y[idx] - down) / 0.08, 0, 1) * (since < 2)
        rgb[idx] += c["sheen"] * (edge * alive * 0.8)[:, None]

    # --- the ribbon. Satin: bands of sheen slide along it, faster when he sings
    slide = st["satin"] - float(st["shine"])
    sheen = np.clip(1 - np.abs(slide - np.floor(slide) - 0.5) * 6, 0, 1)
    satin = c["satin"] * 0.9 + (c["sheen"] - c["satin"] * 0.9) * (sheen * float(0.20 + 0.50 * h.level))[:, None]
    if tied > 0.02:
        wide = (0.26 + 0.05 * st["crack"]) * (1 - 0.45 * late)
        band = np.maximum((st["tie"] < wide) * (1 - late), (st["one"] < wide) * late) * np.where(np.abs(st["tie"] - wide * 0.72) < 0.02, 0.3, 1.0)
        sag = 0.14 * st["loose"] * np.sin(np.pi * st["clock"] / 2)
        reach = 0.55 + 0.30 * st["loose"] + 0.12 * st["crack"] * drive + sag
        loops = (np.minimum(st["left"], st["back"]) < reach) | (st["down"] < reach * (0.8 + 0.7 * st["loose"]))
        far = np.minimum(np.minimum(st["left"], st["back"]), st["down"])
        fold = np.where(np.abs((far * 3 / reach) % 1.0 - 0.5) < 0.14, 0.3, 1.0)
        knot = st["bow"] < 0.26
        shape = np.maximum(np.maximum(band * 0.8, loops * fold), knot * 1.2) * min(1.0, tied * 1.3)
        cover = np.clip(shape * 2, 0, 1)
        rgb *= (1 - cover)[:, None]
        rgb += satin * (shape * alive * (1 - 0.35 * late) * (0.60 + 0.35 * st["crack"] + 0.15 * drive))[:, None]
    if tied < 0.98:
        free = (1 - tied) * ripped
        st["run"] += (since > 2) * beats * (0.55 + 0.9 * np.exp(-max(0.0, since - 2) / 3) + 0.5 * st["crack"]) * (0.3 + 0.7 * drive)
        scene = (s.scene + s.drops - 1) % 3
        length = (1.2 + 0.25 * st["crack"]) * (1 - 0.5 * late)
        ribbon = _tail(st, 0, st["run"], length, len(x))
        if scene == 1:
            ribbon = np.maximum(_tail(st, 0, st["run"], 0.95, len(x)), _tail(st, 1, st["run"], 0.95, len(x)))
        if scene == 2:  # wound round the four posts like a barber's pole, with one tail still running
            ribbon = _tail(st, 1, st["run"], 0.95, len(x))
            turn = st["around"] + y * 0.75 - float(0.25 * st["clock"])
            ribbon = np.maximum(ribbon, np.where((turn - np.floor(turn) < 0.17) & (z > 0), 0.75, -1))
        on = ribbon > 0
        head = np.clip((ribbon - 0.84) / 0.10, 0, 1)
        wave = np.where(np.sin(2 * np.pi * (ribbon * 4.0)) > -0.75, 1.0, 0.3)
        shape = on * wave * (0.45 + 0.6 * np.clip(ribbon, 0, 1)) * free
        rgb *= (1 - 0.9 * on * free)[:, None]
        rgb += satin * (shape * alive * (1 - 0.5 * late) * (0.80 + 0.3 * st["crack"]))[:, None]
        rgb += c["sheen"] * (head * free * alive * (1.0 - 0.6 * late))[:, None]
    rgb *= s.light * (0.0 if st["wait"] > 0 else 1.0)
