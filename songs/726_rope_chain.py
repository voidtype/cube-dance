"""A heavy gold medallion on a thick rope chain, over a floor of oxblood and black tiles.

The chain is draped over the top of the front and hangs down its two posts. The bassline is the hero: every
bass note yanks the chain one link along and slides a white glint over the gold. The disc swings slow and low,
and as it goes one way the chain on the other post is pulled up. Snares swap the red and black tiles.
On the drop, and again as each eight bars turn over, the medallion swings straight at you until it fills the
front face with turning rays. Between those it spins like a coin, splits into a pair, or rolls round the frame.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Hypnotize - 2014 Remaster", "artist": "The Notorious B.I.G.", "bpm": 187.68, "seconds": 246}
SWATCHES = {"gold": "#ffa310", "deep": "#9a4a00", "glint": "#fff3cf", "oxblood": "#7d0612"}
KNOBS = {"gold": Knob(1.0, 0.3, 1.4), "tiles": Knob(1.0, 0.0, 1.6)}
PADS = {"swing": Pad("fire", "gold")}


def setup(cube):
    x, y, z = np.asarray(cube.xyz, np.float32).T
    cell = [np.clip(((v + 1.35) / 0.45).astype(int), 0, 5) for v in (x, y, z)]
    front = z > 1.0
    post = (np.abs(x) > 1.0) & (np.abs(z) > 1.0)
    # Metres of chain from the middle of the top, over the corner and down the post
    twist = np.where(post, np.arctan2(z - np.sign(z) * 1.18, x - np.sign(x) * 1.18), np.arctan2(y - 1.18, z - 1.18))
    arc = np.where(post, 2.6 - y, np.abs(x)) + 0.16 * twist / np.pi
    rows = sum(cell)
    return {
        "hero": Hero("bass"), "score": Score(), "at": Place(cube), "x": x, "y": y, "front": front,
        "face": np.where(front, 1.0, np.where(z < -1.0, 0.45, 0.0)).astype(np.float32),
        "arc": arc.astype(np.float32), "post": post,
        "hung": np.where(front, 1.0, np.where(post, 0.6, 0.0)).astype(np.float32),
        "top": front & (y > 1.0) & ~post, "side": np.sign(x),
        "red": [front & (rows % 2 == k) | ~front & (y < -1.0) & (rows % 2 == k) | ~front & (rows % 6 == 7)
                for k in (0, 1)],
        "low": np.clip(0.9 - (y + 1.35) / 2.7, 0, 1),
        "pos": 0.0, "pull": 0.0, "pulled": 0.0, "shine": 9.0, "swap": 0, "waited": 9.0, "lunge": 99.0, "last": 0, "hit": 0.0,
    }


def render(f, rgb):
    s_, k, c = f.state, f.knob, f.colour
    h, x, y = s_["hero"], s_["x"], s_["y"]
    s = s_["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        s_.update(lunge=99.0, shine=9.0)
    alive = min(1.0, 4 * f.energy)
    s_["pos"] += beats * (0.45 + 0.55 * s.drive)
    s_["lunge"] += beats
    s_["shine"] += beats
    s_["waited"] += beats
    s_["hit"] = 1.0 if ear.beat and ear.beats % 2 == 0 else s_["hit"] * np.exp(-beats / 0.7)
    if h.note:
        s_["pull"] += 1.0
        if s_["shine"] > 1.4:
            s_["shine"] = 0.0
    s_["pulled"] += (s_["pull"] - s_["pulled"]) * (1 - np.exp(-beats / 0.22))
    if ear.snap and s_["waited"] > 1.7:
        s_["swap"], s_["waited"] = 1 - s_["swap"], 0.0
    if s.drop or f.pad["swing"].pressed or s.scene != s_["last"] and s.drive > 0.6 and s.since > 24:
        s_["lunge"] = 0.0
    s_["last"] = s.scene
    pos, hit = s_["pos"], s_["hit"]

    # --- the tiles: a stage floor climbing the walls, lit from below on the kick
    red = s_["red"][s_["swap"]]
    rgb += c["oxblood"] * (red * k["tiles"] * alive * (0.50 + 0.25 * s.drive + 0.6 * hit * s_["low"] * s.drive))[:, None]

    # --- where the medallion is
    lunge, big = s_["lunge"], 1.0
    turn, wide = 0.10 * pos, 1.0
    a = np.pi * pos / 8
    if lunge < 14:
        # straight at you: it lands on the beat already as wide as the frame, then swings back
        r = 1.25 + 0.68 * min(1.0, lunge / 1.2) - 1.1 * np.clip((lunge - 9) / 5, 0, 1) ** 2
        discs, turn, big = [(0.0, -0.75 * np.clip((lunge - 9) / 5, 0, 1))], 0.35 * lunge, 1.15
    elif s.drive < 0.5 or s.scene % 4 in (0,):
        r = 0.86
        discs = [(0.95 * np.sin(a), -0.85 + 0.4 * np.sin(a) ** 2)]
    elif s.scene % 4 == 1:  # a coin spinning on its edge
        r, wide = 1.62, max(0.07, abs(np.cos(a)))
        discs = [(0.0, 0.0)]
    elif s.scene % 4 == 2:  # a pair, one up as the other goes down
        r = 0.62
        discs = [(-1.15, 0.85 * np.sin(a)), (1.15, -0.85 * np.sin(a))]
    else:  # rolls round the front square, a side in four beats
        r, u = 0.74, pos / 4 % 4
        side, along = int(u), 2.3 * (u % 1 - 0.5)
        discs = [[(along, -1.15), (1.15, along), (-along, 1.15), (-1.15, -along)][side]]
        discs.append((-discs[0][0], -discs[0][1]))
        turn = -1.6 * pos
    r *= 1 + 0.07 * hit * s.drive

    # --- the rope: fat links with black between them. It runs one link along on every bass note
    sway = np.sin(a) if len(discs) == 1 else 0.0
    end = -0.25 - 0.55 * s_["side"] * sway  # the slack side hangs low, the tight side is pulled up
    draped = s_["hung"] * (s_["post"] & (y > end) | s_["top"])
    link = (s_["arc"] / 0.46 - s_["pulled"]) % 1.0
    ring = np.clip((0.50 - link) * 20, 0, 1) * np.clip(link * 20, 0, 1)
    round_ = 0.35 + 0.65 * np.sin(np.pi * np.clip(link / 0.5, 0, 1))
    chain = draped * ring * round_ * (0.55 + 0.75 * h.level * np.exp(-h.since / (0.6 * s.span)))
    rgb += c["gold"] * (chain * k["gold"] * alive * (0.60 + 0.15 * s.drive))[:, None]
    rgb *= s.light

    # --- the medallion, last, cut out of everything behind it
    glint_at = -1.2 + 1.5 * s_["shine"]
    for cx, cy in discs:
        dx, dy = (x - cx) / wide, y - cy
        d = np.hypot(dx, dy)
        on = np.clip((r - d) * 25, 0, 1) * s_["face"]
        rgb *= (1 - 0.95 * s_["front"] * np.clip((r + 0.30 - d) * 12, 0, 1))[:, None]  # it hangs in its own black
        lit = np.flatnonzero(on > 0)
        if not len(lit):
            continue
        d, on, dx, dy = d[lit], on[lit], dx[lit], dy[lit]
        rays = np.sin((7 if lunge < 14 else 3) * (np.arctan2(dy, dx) - turn)) > 0
        rim = d > r - 0.13
        groove = np.abs(d - r + 0.19) < 0.05
        bright = np.where(rim, 1.0, np.where(rays, 0.92, 0.30 if lunge < 14 else 0.55)) * ~groove
        glint = np.clip(1.6 - np.abs(dx * 0.8 + dy * 0.6 - glint_at * r) / 0.13, 0, 1)
        gold = c["deep"] + (c["gold"] - c["deep"]) * np.clip(bright, 0, 1)[:, None]
        tone = gold * (bright * (0.78 + 0.22 * hit))[:, None] * big + c["glint"] * (1.1 * glint * (1 - 0.8 * groove))[:, None]
        rgb[lit] = rgb[lit] * (1 - on)[:, None] + tone * (on * k["gold"] * alive * s.hero_light)[:, None]
    f.light("swing", c["gold"], 0.3 + 0.7 * hit)
