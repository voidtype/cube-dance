"""Pairs skating at midnight. A silver star and a midnight-blue one swing past each other in long curves, down
one front post, over the ice and up the other, and leave their tracks glowing. Each kick cuts the ice open in a
ring. Then the lift: he stands at the foot of a front post and presses her up it on one straight arm of blue.

At the drop he lets go. The arm falls away and she twists three times round the dark roof, one turn a beat, and
on the fourth he catches her: both front arms slam full, the ice cracks outwards, and she's carried down and
off again. At the second chorus he jumps too, the other way round. The singer sets how large she shines.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "b1-the_supermen_lovers_feat._mani_hoffman-starlight_(original_version)", "artist": "",
        "bpm": 127.29, "seconds": 367}
SWATCHES = {"silver": "#e8f0ff", "midnight": "#1226ff", "ice": "#6fc4e8", "deep": "#0a1a8c", "rose": "#ff9ac0"}
MID = 1.17  # the middle of an edge's truss, in metres


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    at = Place(cube)
    front = z > 0.85
    return {"hero": Hero("voice", 330, 1200), "score": Score(), "at": at, "xyz": cube.xyz.astype(np.float32),
            "x": x, "z": z, "up": (y / 2.6 + 0.5), "phase": 0.0, "mode": False, "side": 1,
            "arms": [front & (x < -0.85), front & (x > 0.85)], "rear": (np.abs(x) > 0.85) & (z < -0.85),
            "roof": y > 0.9, "floor": y < -0.9, "turn": (np.arctan2(x, z) / (2 * np.pi)) % 1.0,
            "tracks": np.zeros((2, cube.n), np.float32), "cuts": [], "caught": 9.0,
            "rink": ((y < -0.9) & (z > -0.4)).astype(np.float32), "groove": np.sin(9 * x + 5 * z) > 0.2}


def swing(u):
    """A point on the U of the front face: -1 is up the left post, 0 mid ice, 1 up the right post."""
    d = u * 3.0 * MID
    if abs(d) <= MID:
        return np.array([d, -MID, MID], np.float32)
    return np.array([np.sign(d) * MID, -MID + abs(d) - MID, MID], np.float32)


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["tracks"][:] = 0
        st["cuts"], st["phase"], st["mode"] = [], 0.0, False
    st["phase"] += beats
    if ear.beat:  # skate on the beat
        st["phase"] += np.clip(round(st["phase"]) - st["phase"], -0.12, 0.12)
    storm = s.since < 20 or s.storm > (0.6 if st["mode"] else 0.75)
    if s.drop or storm != st["mode"]:
        st["phase"], st["mode"] = 0.0, storm
        st["caught"] = 9.0
    st["caught"] += beats
    tracks, up = st["tracks"], st["up"]
    tracks *= np.exp(-beats / (2.2 if not storm else 1.0))
    full = s.drive > 0.6
    size = 0.26 + 0.16 * h.level

    def star(p, r):
        gap = np.sqrt(np.square(st["xyz"] - p).sum(axis=1))
        return np.clip((r - gap) / 0.05, 0, 1) + 0.8 * ((gap < r * 2.1) & (g.grain > 0.86))

    # The ice, with a ring cut into it by every kick
    stars = []
    where = np.array([0.0, -MID, MID])
    if not storm:
        ph = st["phase"] % 16
        if ph < 8:
            u = float(np.cos(np.pi * ph / 4)) * (0.93 if full else 0.75)
            her, him = swing(-u), swing(u)
            where = him
        else:
            if ph < 8 + 2 * beats + 1e-6:
                st["side"] = -st["side"]
            reach = float(np.clip((ph - 8) / 2.5, 0, 1) * np.clip((16 - ph) / 1.5, 0, 1))
            reach = reach * reach * (3 - 2 * reach) * (0.75 + 0.25 * max(h.level, h.held))
            for side in ((-1, 1) if full else (st["side"],)):
                arm = st["arms"][side > 0]
                held = arm & (up < reach) & (up > 0.1)
                rgb[held] += c["midnight"] * (0.45 + 0.45 * ear.thump * s.drive)
                if side != st["side"]:
                    stars.append((star((side * MID, -MID + reach * 2 * MID, MID), size * 0.85), "silver"))
            where = np.array([st["side"] * MID, -MID, MID])
            her, him = where + np.array([0, reach * 2 * MID, 0]), where
        for k, (p, r) in enumerate(((her, size), (him, 0.27))):
            shape = star(p, r)
            np.maximum(tracks[k], np.minimum(shape, 1) * (0.75 if ph < 8 else 0.3), out=tracks[k])
            stars.append((shape, ("silver", "midnight")[k]))
    else:
        ph = st["phase"] % 8
        # Three turns of the roof in three beats, then the catch
        if ph < 4:
            spin = min(ph, 3.6) * 1.0
            tail = 0.62 * np.clip((3.9 - ph) * 3, 0, 1)
            behind = (spin - 0.125 - st["turn"]) % 1.0
            hot = st["roof"] * np.clip(1 - behind / max(tail, 0.05), 0, 1)
            rgb += (0.25 * (hot > 0) + 0.75 * hot * hot)[:, None] * c["silver"]
            if s.drops > 1:
                behind = (spin - 0.125 + st["turn"]) % 1.0
                hot = st["roof"] * np.clip(1 - behind / max(tail, 0.05), 0, 1)
                rgb += hot[:, None] * c["midnight"]
            # His hands, reaching up under her, a push on every kick
            hands = 0.38 + 0.22 * ear.thump
            for arm in st["arms"]:
                rgb[arm & (up < hands)] += c["midnight"] * 0.85
            if s.scene % 2:  # the twist runs down the posts as well
                thread = ((up * 3 + st["turn"] + spin) % 1.0 < 0.3) & g.post & (up > 0.38)
                rgb[thread] += c["ice"] * 0.8
        else:
            if st["caught"] > 4:
                st["caught"] = 0.0
                st["cuts"] += [[-MID, 0.0], [MID, 0.0]]
            hit = float(np.exp(-st["caught"] / 0.8))
            drop = np.clip(ph - 5, 0, 3) / 3  # carried down again, then up for the next throw
            tall = 1 - 0.85 * np.sin(np.pi * drop)
            for side, arm in zip((-1, 1), st["arms"]):
                rgb[arm & (up < tall)] += c["midnight"] * 0.9 + (c["silver"] - c["midnight"] * 0.9) * 0.8 * hit
                p = np.array([side * MID, -MID + tall * 2 * MID, MID])
                stars.append((star(p, size + 0.12 * hit), "silver"))
            if s.drops > 1 or s.scene % 2:
                rgb[st["rear"] & (up < tall)] += c["midnight"] * 0.7
            rgb[st["roof"] & (np.abs(st["x"]) < 1.3 * hit) & (st["z"] > 0.85)] += c["silver"] * 0.7 * hit
    if ear.kick and s.drive > 0.3:
        st["cuts"].append([float(where[0]), 0.0])
    ice = st["rink"] * (0.10 + 0.22 * st["groove"])
    for cut in st["cuts"]:
        cut[1] += beats
        away = np.hypot(st["x"] - cut[0], st["z"] - MID)
        ice = np.maximum(ice, st["floor"] * (np.abs(away - 2.6 * cut[1]) < 0.2) * max(0, 1 - cut[1] / 1.4))
    st["cuts"] = [cut for cut in st["cuts"] if cut[1] < 1.4][-6:]
    rgb += (ice * (1.0 if storm else 0.8))[:, None] * c["ice"]
    if s.drive < 0.4:  # the lights go down: a few stars over the rink
        sky = (g.grain > 0.94) * (up > 0.5) * (0.35 + 0.3 * np.sin(st["phase"] * 0.8 + g.grain * 900))
        rgb += sky[:, None].clip(0, 1) * c["ice"]
    rgb += tracks[0][:, None] * 0.6 * c["ice"] + tracks[1][:, None] * 0.75 * c["midnight"]
    rgb *= s.light
    for shape, name in stars:
        core = np.minimum(shape, 1)[:, None]
        rgb *= 1 - 0.8 * core
        rgb += core * c[name] * (0.75 + 0.25 * h.level if name == "silver" else 1.0) * s.hero_light
    np.clip(rgb, 0, 1, out=rgb)
