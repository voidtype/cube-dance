"""Weather in the stomach. Tangerine rain falls down the front posts in the swing of the hats, and every
drop that lands opens two wings and flutters up again to the middle of the roof. The kick rings the puddle, which
lies all down both sides of the floor and gets wider as the song fills out.
In the chorus they all land on one post: it becomes the body, the faces beside it are its wings, and the
kick beats them open until the tips fold round the next post, tangerine at the shoulder, raspberry at the tip. The body then moves to the other
post, to both at once with the wings clapping in the middle, and last to the middle of the front itself.
The singer is a cream butterfly that hops across the front, its wings as wide as the voice is loud."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Gotta Be Love", "artist": "Joey Youngman", "bpm": 176.0, "seconds": 253}
SWATCHES = {"tangerine": "#ff7a00", "raspberry": "#f0104f", "cream": "#fff0c8", "puddle": "#5a1fd0"}

# Where the singer's butterfly hops to: side, and how far up from the middle of the floor (0) to the roof (4)
HOPS = ((1, 1.6), (-1, 2.0), (1, 2.5), (-1, 3.3), (1, 3.5), (-1, 2.6), (1, 2.1), (-1, 1.5))


def setup(cube):
    g = Place(cube)
    # v goes from the middle of the floor (0), out to the corner (1), up the post (3), to the middle of the roof (4).
    # Everything small is drawn on a line of 801 points for each side, then looked up by every light.
    ax, wide = np.abs(g.x), np.abs(g.x) >= np.abs(g.y)
    v = np.where(wide, 2 + g.y, np.where(g.y < 0, ax, 4 - ax))
    face = np.abs(g.z) > 0.8  # front and back squares, without the rails that join them
    front = g.z > 0.8
    weight = np.where(front, 1.0, 0.55) * face
    pond = np.flatnonzero((np.abs(g.z) <= 0.8) & (g.y < -0.8))  # the puddle down both sides, seen from the front
    cell = np.clip(v * 200, 0, 800).astype(int) + 801 * (g.x >= 0)
    # How far along a wing each light is, for each place a body can be. 9 is no wing, 0-1 the rails, then the post.
    post, rail = np.asarray(g.post), np.abs(g.y) > 0.8
    fold = 1 + (1 - np.abs(g.y)) * 0.9
    ways = []
    for to in (1, -1):
        d = np.where(front, (1 - to * g.x) / 2, np.where(g.x * to > 0, (1 - g.z) / 2, 9.0))
        d = np.where(post, np.where(front & (g.x * to < 0) | ~front & (g.x * to > 0), fold, 9.0), d)
        ways.append((d, front & post & (g.x * to > 0)))
    d = np.where(front, 1 - ax, (1 - g.z) / 2)
    ways.append((np.where(post, np.where(front, 9.0, fold), d), front & post))
    d = np.where(front, ax, 1 + (1 - g.z) / 2)
    ways.append((np.where(post, np.where(front, fold, 9.0), d), np.zeros(cube.n, bool)))
    ways = [(np.clip(d * 200, 0, 599).astype(int), b.astype(np.float32)) for d, b in ways]
    return {"hero": Hero("voice", 300, 1100), "score": Score(), "cell": cell, "weight": weight.astype(np.float32),
            "v": np.tile(np.arange(801) / 200, 2), "side": np.repeat((-1, 1), 801), "ways": ways,
            "far": np.where(front, 1.0, 0.6).astype(np.float32), "y": g.y.astype(np.float32),
            "eyes": (g.corner & front).astype(np.float32), "rain": [], "flies": [], "rings": [], "turn": 0, "air": 0.0,
            "wait": 0.0, "open": 0.0, "beatin": 0.0, "flap": 0.0, "hop": 0, "hopped": 9.0, "old": [0, 9.0],
            "wing": 0.0, "blush": 0.0,
            "pond": pond, "away": (1 - g.z[pond]).astype(np.float32), "wet": 0.0}


def bars(gap, reach, thick):
    """Two hard bars, one each side of a body."""
    return np.clip((thick - np.abs(np.abs(gap) - reach)) * 14 + 0.5, 0, 1)


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["rain"], st["flies"], st["rings"] = [], [], []
        st["open"] = 0.0
    v, side, storm, drive = st["v"], st["side"], s.storm, s.drive
    # Columns: tangerine, raspberry, cream, puddle
    paint = np.stack((c["tangerine"], c["raspberry"], c["cream"], c["puddle"])).astype(np.float32)
    line = np.zeros((1602, 4), np.float32)

    # Rain: a drop for each hat, left and right in turn
    st["wait"] -= beats
    tick = ear.air > st["air"] + 0.05 or ear.snap
    st["air"] = min(ear.air, st["air"] + 4 * f.dt) if tick else max(ear.air, st["air"] - 3 * f.dt)
    if (tick and st["wait"] <= 0 or st["wait"] < -3) and alive > 0.3:
        st["wait"] = 0.9 if drive > 0.5 else 1.3
        st["turn"] += 1
        st["rain"].append([(1, -1, -1, 1)[st["turn"] % 4], 3.3])
    if ear.beat and drive > 0.4 or ear.kick:
        if not st["rings"] or st["rings"][-1] > 0.35:
            st["rings"] = st["rings"][-2:] + [0.0]
    st["flap"] += beats
    for drop in st["rain"]:
        drop[1] -= 1.7 * beats
        behind = v - drop[1]
        here = (side == drop[0]) * (v < 3.3)
        line[:, 0] += here * (behind > 0) * np.clip(1.15 - behind / 0.8, 0, 1)
        line[:, 2] += here * (np.abs(behind) < 0.08)
        if drop[1] < 1.0:
            st["flies"] = st["flies"][-6:] + [[drop[0], 1.0, 0.0]]
    st["rain"] = [d for d in st["rain"] if d[1] >= 1.0]
    for k, fly in enumerate(st["flies"]):
        fly[2] += beats
        fly[1] = 1.0 + 0.48 * fly[2] + 0.22 * np.sin(2.6 * fly[2])  # up, and a little down, and up
        beat = abs(np.sin(np.pi * (0.75 * st["flap"] + 0.3 * k)))
        shape = (side == fly[0]) * bars(v - fly[1], 0.12 + 0.22 * beat, 0.12) * np.clip((6.6 - fly[2]) * 2, 0, 1)
        line[:, 0] += shape * 0.55
        line[:, 1] += shape * 0.6
    st["flies"] = [b for b in st["flies"] if b[2] < 6.6]
    line *= 1 - 0.35 * storm

    # The puddle: each kick rings it, from the middle of the floor out and a little up the posts
    st["rings"] = [r + 2.0 * beats for r in st["rings"] if r < 2.4]
    for r in st["rings"]:
        line[:, 3] += (np.abs(v - r) < 0.2) * max(0.0, 1.1 - r / 2.4)
    line[:, 3] += (v < 1.0) * (0.12 + 0.3 * ear.rumble)

    st["wet"] += (0.35 + 0.65 * drive - st["wet"]) * (1 - np.exp(-beats / 4))
    away = st["away"]
    wave = (away * 2.6 - 0.35 * st["flap"]) % 1.0 < 0.62  # ripples running to the back
    water = wave * (away < 0.2 + 2.0 * st["wet"]) * (0.26 + 0.34 * ear.rumble)
    for r in st["rings"]:
        water += (np.abs(away - r) < 0.22) * max(0.0, 0.8 - r / 3)

    # The singer: a butterfly with room made round it
    st["hopped"] += beats
    st["old"][1] += beats
    if h.note and st["hopped"] > 0.9:
        st["old"] = [st["hop"], 0.0]
        st["hop"] = (st["hop"] + 1) % len(HOPS)
        st["hopped"], st["wing"] = 0.0, 0.0
    st["wing"] += (h.level * h.shine - st["wing"]) * (1 - np.exp(-beats / 0.22))
    to, there = HOPS[st["hop"]]
    gap = np.where(side == to, v - there, 9.0)
    room = 1 - 0.92 * h.shine * (np.abs(gap) < 0.85)
    voice = bars(gap, 0.10 + 0.42 * st["wing"], 0.07 + 0.14 * st["wing"]) * min(1.0, 1.5 * h.shine)
    if st["old"][1] < 0.8:
        to, there = HOPS[st["old"][0]]
        voice = voice + np.where(side == to, bars(v - there, 0.15, 0.1), 0) * (0.8 - st["old"][1]) * 0.6

    cell, weight = st["cell"], st["weight"] * alive
    full = line[cell] * weight[:, None]

    # The big butterfly. The kick beats its wings, and they fold again on the bass's way out.
    st["beatin"] = 0.6 if ear.kick else st["beatin"] - beats
    goal = 1.85 if st["beatin"] > 0 else 0.25 + 0.4 * ear.rumble
    st["open"] += (goal - st["open"]) * (1 - np.exp(-beats / (0.16 if goal > st["open"] else 0.5)))
    st["blush"] += (min(1.0, s.since / 48) - st["blush"]) * min(1.0, beats)
    big = max(storm, 0.6 * drive * (s.opened > 24)) * alive
    if big > 0.02:
        which, body = st["ways"][(s.scene + max(0, s.drops - 1)) % 4]
        d, reach = np.arange(600) / 200, st["open"]
        wing = (d < reach) * (0.30 + 0.70 * ((d * 5 + 0.25) % 1.0 < 0.66)) * (0.6 + 0.35 * ear.thump)
        mix = np.clip(d * 0.75 + 0.45 * st["blush"], 0, 1)
        shape = np.stack((wing * (1 - mix), wing * mix, 0.75 * (np.abs(d - reach) < 0.08), 0 * d), 1).astype(np.float32)
        shape[599] = 0
        full += shape[which] * (st["far"] * big)[:, None]
        # The body blushes, with bands that run up it on the bass
        band = ((st["y"] * 2.5 - 0.5 * st["flap"]) % 1.0 < 0.35 + 0.45 * ear.rumble) * body * (big * 0.9)
        pink = 0.35 + 0.65 * st["blush"]
        full[:, 0] += band * (1 - pink)
        full[:, 1] += band * pink
        full[:, 2] += st["eyes"] * (min(1.0, ear.crack) * big * 0.55)  # eyespots, on the snare
        if s.since < 1.5:  # everybody lands at once
            full[:, 2] += body * (np.abs(st["y"]) > 0.7 - 2.5 * s.since) * ((1.5 - s.since) * 0.9)
    full *= (room[cell] * s.light)[:, None].astype(np.float32)
    full[:, 2] += voice[cell] * weight * (s.hero_light * 1.15)
    rgb += full @ paint
    rgb[st["pond"]] += (water * alive * s.light)[:, None].astype(np.float32) * paint[3]
