"""Three climbers want the same post. A white vine winds up it clockwise, a violet one the same way, and a
copper one comes down off the top rail winding the other way. Every stab of the riff lets the next of the
three squeeze: it swells bright round the front post while the other two are choked down to a glimmer.
The intro is one bare post being climbed, one vine at a time. In a breakdown they let go and feel their way
out along the rails, each its own way. The drop plaits all three into one tight braid and heaves the light
out of the post sideways, so three-coloured lengths of it slide off along the frame into the next posts.
Later the braid itself is dragged from post to post, or the three split up and rush back together."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Ménage Á Trois", "artist": "Wolfgang Gartner", "bpm": 128, "seconds": 397}
SWATCHES = {"white": "#e8f4ff", "violet": "#7a1cff", "copper": "#ff5a1e"}
KNOBS = {"squeeze": Knob(1.0, 0, 1.4), "heave": Knob(1.0, 0, 1.5)}
PADS = {"squeeze": Pad("fire", "violet"), "braid": Pad("hold", "copper")}
MID = 1.16
POSTS = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]], np.float32) * MID   # the front one first


def setup(cube):
    x, y, z = (v.astype(np.float32) for v in cube.xyz.T)
    ax, az = np.abs(x) - MID, np.abs(z) - MID
    column = (np.abs(ax) < 0.215) & (np.abs(az) < 0.215)
    which = np.where(z > 0, np.where(x > 0, 0, 1), np.where(x < 0, 2, 3))
    cols, rails = [], []
    for i, (a, b) in enumerate(POSTS):
        idx = np.flatnonzero(column & (which == i))
        turn = np.arctan2(z[idx] - b, x[idx] - a) / TAU
        wide = ((x[idx] - a) * np.sign(a) - (z[idx] - b) * np.sign(b)) / 0.33
        cols.append((idx, y[idx], turn, wide))
        ways = []
        for along, over, sx in ((x, z, a), (z, x, b)):          # the two ways out of this post
            other = b if along is x else a
            r = np.flatnonzero((np.abs(over - other) < 0.215) & (np.abs(y) > 0.95))
            ways.append((r, np.abs(along[r] - sx), y[r] > 0))
        rails.append(ways)
    return {"hero": Hero("stab", 220, 1400), "score": Score(), "at": Place(cube), "cols": cols, "rails": rails,
            "top": 0, "flare": 0.0, "climb": np.zeros(3), "turn": 0.0, "loose": 0.0, "braid": 0.0,
            "packs": [], "march": 0.0, "grip": np.array([1.0, 0.3, 0.3])}


def vine(col, k, turn, pitch, half):
    """A vine wound round a post, 1 where it is. The copper one winds the other way."""
    _, y, a, _ = col
    way = -1 if k == 2 else 1
    gap = np.abs((y / pitch + way * a - turn * way + k * 0.31) % 1.0 - 0.5)
    return np.clip((half - gap) / 0.03, 0, 1)


def plait(col, turn, tones, grip):
    """Three strands passing over and under one another."""
    _, y, _, wide = col
    best, out = np.full(len(y), -9.0), np.zeros((len(y), 3))
    for k in range(3):
        a = TAU * (y / 1.25 - turn + k / 3)
        on = np.abs(wide - 0.95 * np.sin(a)) < 0.62
        over = np.where(on, np.cos(a), -9.0)
        win = over > best
        out[win] = tones[k] * grip[k]
        best = np.maximum(best, over)
    edge = ((y / 1.25 - turn) * 6) % 1.0 < 0.14            # the dark crossings
    return out * (1 - 0.9 * edge)[:, None]


def render(f, rgb):
    st, k = f.state, f.knob
    tones = [f.colour[n] for n in ("white", "violet", "copper")]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["packs"].clear()
        st.update(loose=0.0, braid=0.0, climb=np.zeros(3))

    # Who's on the post yet: one more every few bars, all three once the song is under way
    here = [1, s.opened >= 24 or s.drops > 0, s.opened >= 56 or s.drops > 0]
    if h.note or f.pad["squeeze"].pressed:
        st["top"], st["flare"] = (st["top"] + 1) % sum(map(int, here)), 1.0
    st["flare"] *= np.exp(-beats / 0.6)
    want = np.where(np.arange(3) == st["top"], 1.0, max(0.0, 1 - 0.68 * k["squeeze"]))
    st["grip"] += (want - st["grip"]) * (1 - np.exp(-beats / 0.12))
    grip = np.clip(st["grip"], 0.06, 1) * alive

    knot = s.since < 24 or s.drops > 0 and s.storm > 0.42 or f.pad["braid"].held
    st["braid"] = 1.0 if s.drop else st["braid"] + (knot - st["braid"]) * (1 - np.exp(-beats / 1.0))
    letgo = s.calm > 6 and not knot
    st["loose"] += (letgo - st["loose"]) * (1 - np.exp(-beats / (6.0 if letgo else 0.8)))
    loose = st["loose"]
    st["turn"] += way * beats * (0.05 + 0.20 * s.drive + 0.10 * st["flare"])

    for i in range(3):
        if s.drive > 0.4 and here[i]:
            st["climb"][i] = min(1.0, st["climb"][i] + beats / 14)
        elif not here[i]:
            st["climb"][i] = 0.0
        elif not s.drops and s.opened < 2:
            st["climb"][i] = max(st["climb"][i], 0.35)
    if s.drops:
        st["climb"][:] = np.maximum(st["climb"], 0.6)

    if st["braid"] < 0.5:                                   # the fight for the front post
        col = st["cols"][0]
        idx, y = col[0], col[1]
        lit = np.zeros((len(idx), 3))
        for i in np.argsort(grip):                          # the one on top is drawn last and covers the rest
            tall = -1.35 + 2.75 * st["climb"][i]
            reach = (y < tall) if i < 2 else (y > -tall)
            on_top = i == st["top"]
            half = 0.15 + 0.11 * on_top * (0.4 + 0.6 * st["flare"]) - 0.05 * loose
            v = vine(col, i, st["turn"] * (1 + 0.3 * i), 1.2 + 1.2 * loose, half) * reach
            tip = np.clip(1 - np.abs(np.abs(y - (tall if i < 2 else -tall))) / 0.07, 0, 1) * (st["climb"][i] < 1)
            power = grip[i] * (0.9 + 0.35 * st["flare"] * on_top) * (1 - 0.45 * loose)
            lit = lit * (1 - v)[:, None] + tones[i] * (v * power)[:, None] + tones[0] * (tip * v * 0.6 * alive)[:, None]
        rgb[idx] += lit
        # Where they come from, and in a breakdown where they wander off to
        for i, (side, high) in enumerate(((0, False), (1, False), (int(s.opened // 64) % 2, True))):
            if not here[i]:
                continue
            r, d, up = st["rails"][0][side]
            far = 1.0 + 1.6 * loose * (0.75 + 0.25 * np.sin(TAU * (st["turn"] * 0.9 + i / 3)))
            wave = np.abs((d * 1.35 - st["turn"] * 1.5 + i * 0.3) % 1.0 - 0.5) < 0.30 + 0.12 * loose
            body = (up == high) * (d < far) * wave
            tip = (up == high) * np.clip(1 - np.abs(d - far) / 0.10, 0, 1) * loose
            rgb[r] += tones[i] * (body * grip[i] * (0.7 + 0.2 * loose))[:, None]
            rgb[r] += tones[i] * (tip * 1.3 * alive)[:, None]
    else:                                                   # plaited
        scene = (s.scene + (s.drops > 1)) % 3
        st["march"] = 0.0 if s.drop else st["march"] + beats * way
        step = st["march"]
        strain = 0.55 + 0.45 * ear.thump
        held = np.clip(0.30 + grip, 0, 1.15) * alive * strain
        homes, power = [0], [1.0]
        if scene == 1:                                      # the braid is dragged on to the next post every bar
            n, part = int(step // 4), step % 4
            homes = [n % 4]
            power = [1.0 if part < 3 else 0.12]
            if ear.beat and part >= 2.8:
                st["packs"].append([0.0, n % 4, 0 if n % 2 == 0 else 1, 1.0])
        elif scene == 2:                                    # three posts, one each, then all of them on one
            if step % 8 < 5:
                for i in range(3):
                    col = st["cols"][(i + int(step // 8) + (i > 0)) % 4]
                    v = vine(col, i, st["turn"] * 1.6, 0.8, 0.20)
                    rgb[col[0]] += tones[i] * (v * held[i] * 1.1)[:, None]
                homes = []
            else:
                homes, power = [0, 2], [1.0, 0.7]
        elif s.drops > 1:                                   # the later drops tie two knots, corner to corner
            homes, power = [0, 2], [1.0, 1.0]
        for i, much in zip(homes, power):
            col = st["cols"][i]
            rgb[col[0]] += plait(col, st["turn"] * 1.8, tones, held) * much
        if s.drop or ear.beat and scene != 1 and homes and int(step + 0.5) % 2 == 0:
            for i in homes:
                st["packs"] += [[0.0, i, 0, k["heave"]], [0.0, i, 1, k["heave"]]]

    # What's heaved out: a white, a violet and a copper length, one behind the other, then the next post catches it
    st["packs"] = [p for p in st["packs"][-8:] if p[0] < 2.6]
    for p in st["packs"]:
        p[0] += beats
        r, d, _ = st["rails"][p[1]][p[2]]
        head = 2.75 * (1 - (1 - min(1.0, p[0] / 1.5)) ** 2)
        back = head - d
        for i in range(3):
            on = (back > 0.03 + 0.36 * i) & (back < 0.33 + 0.36 * i)
            rgb[r] += tones[i] * (on * (1.0 - 0.25 * p[0] / 2.6) * p[3] * alive)[:, None]
        if p[0] > 1.0:
            there = (p[1] + (1 if (p[2] == 0) == (p[1] % 2 == 0) else 3)) % 4
            idx, y, _, _ = st["cols"][there]
            t = p[0] - 1.0
            for i in range(3):
                on = np.abs(np.abs(y) - (1.25 - 1.0 * t) - 0.17 * i) < 0.075
                rgb[idx] += tones[i] * (on * (1 - t / 1.6) * p[3] * alive)[:, None]
    rgb *= max(s.light, 0.0) * 0.4 + 0.6 * s.hero_light if s.hero_light < 1 else 1.0
    np.minimum(rgb, 1.0, out=rgb)
    f.light("squeeze", tones[st["top"]], 0.3 + 0.7 * st["flare"])
