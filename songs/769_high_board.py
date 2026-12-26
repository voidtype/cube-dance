"""The nerves before a high dive. Pairs of small wings, mint with hot coral tips, open and shut in the lower
half of the cube, out of step with each other, and every chop of the voice startles another few wide open.
Up on the board, one roof edge, a small white diver edges out and back. At the drop the diver steps off:
a white streak falls down a post while all the wings clap together once and burst upward past it.
Afterwards the flock keeps rising in wingbeats, and a new diver goes every two bars. The second drop turns
the flock coral with mint tips and sends a pair of divers down opposite posts.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Butterflies (Extended Mix)", "artist": "Four Tet, Skrillex, Starrah", "bpm": 128, "seconds": 330}
SWATCHES = {"mint": "#2cf5a8", "coral": "#ff3f3c", "diver": "#f4fbff", "pool": "#0a5a6e"}
KNOBS = {"nerves": Knob(1.0, 0.2, 2.0), "span": Knob(1.0, 0.6, 1.5)}
PADS = {"startle": Pad("fire", "coral"), "dive": Pad("fire", "diver")}
R = 1.24
# Where they sit: the body, then the way each wing points. Corners first, then the floor edges, then the posts.
SEATS = ([((x, -R, z), (-x, 0, 0), (0, 0, -z)) for x in (-R, R) for z in (-R, R)]
         + [((x, -R, 0), (0, 0, 1), (0, 0, -1)) for x in (-R, R)] + [((0, -R, z), (1, 0, 0), (-1, 0, 0)) for z in (-R, R)]
         + [((x, -0.35, z), (0, 1, 0), (0, -1, 0)) for x in (-R, R) for z in (-R, R)])


def setup(cube):
    p, seats = cube.xyz, []
    for body, *wings in SEATS:
        near, reach = [], []
        for w in wings:
            w = np.array(w, np.float32) / np.abs(w).max()
            off = p - np.array(body, np.float32)
            along = off @ w
            aside = np.sqrt(np.maximum((off * off).sum(1) - along * along, 0))
            i = np.flatnonzero((along > 0.02) & (along < 1.0) & (aside < 0.34))
            near.append(i), reach.append(along[i])
        seats.append((np.concatenate(near), np.concatenate(reach)))
    n = len(seats)
    y = p[:, 1]
    # height for the rising flock: up a post, then outward from each corner along the roof
    roof = y > 1.0
    side = np.maximum(np.abs(p[:, 0]), np.abs(p[:, 2]))
    slim = np.minimum(np.abs(p[:, 0]), np.abs(p[:, 2]))
    climb = np.where(roof, 2.6 + (1.3 - slim), y + 1.3)
    climb = np.where((y < -1.0) & (slim < 1.0), slim - 1.0, climb)  # and in from the floor edges
    return {"hero": Hero("voice", 380, 1250), "score": Score(), "at": Place(cube), "seats": seats,
            "open": np.zeros(n), "start": np.zeros(n), "phase": cube.rng.random(n), "pace": 0.7 + 0.6 * cube.rng.random(n),
            "climb": climb.astype(np.float32), "side": side, "turn": 0, "rise": 0.0, "clap": 9.0, "falls": [], "board": 0.0, "post": 3,
            "roof": np.flatnonzero(roof & (p[:, 2] > 1.0))}


def render(f, rgb):
    st, c, k, xyz = f.state, f.colour, f.knob, f.cube.xyz
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    second = s.drops >= 2 and s.drops % 2 == 0
    body, tip = (c["coral"], c["mint"]) if second else (c["mint"], c["coral"])
    storm, n = s.storm, len(st["seats"])
    if f.discontinuity:
        st["falls"].clear()
        st["start"][:] = 0

    # --- startled wings: each chop opens the next three, scattered about
    if h.note or f.pad["startle"].pressed:
        for j in range(3 if storm < 0.5 else 4):
            st["start"][(st["turn"] * 5 + j * 7) % n] = 1.0
        st["turn"] += 1
    st["start"] *= np.exp(-beats / 0.9)
    st["phase"] += beats * st["pace"] * k["nerves"] * (0.22 + 0.13 * s.drive + 0.25 * s.ear.lift)
    flutter = np.maximum(0, np.sin(6.283 * st["phase"])) ** 1.5
    awake = np.clip(s.opened / 10 + 0.5 - np.arange(n) * 0.09, 0, 1) if not s.drops else 1.0
    st["clap"] += beats
    if s.drop:
        st["clap"], st["rise"] = 0.0, 0.0
    # just before they go the wings all shut
    goal = np.clip(0.12 + 0.55 * flutter + 0.9 * st["start"], 0, 1) * awake
    st["open"] += (goal - st["open"]) * (1 - np.exp(-beats / 0.09))
    sit = 1 - np.clip(storm * 1.3 - 0.1, 0, 1) if s.drops else 1.0
    if st["clap"] < 1.2:
        st["open"][:], sit = np.clip(st["clap"] * 5, 0, 1), np.clip(1.6 - 1.4 * st["clap"], 0, 1)
    for i in range(n):
        idx, reach = st["seats"][i]
        wide = (0.10 + 0.62 * st["open"][i]) * k["span"] * f.size**0.5
        if sit < 0.02:
            break
        lit = np.clip((wide - reach) * 40, 0, 1)
        edge = np.clip(1.5 - np.abs(reach - wide + 0.07) / 0.05, 0, 1) * lit
        eye = np.abs(reach - 0.55 * wide) < 0.05 * wide / 0.5
        fill = lit * (0.30 + 0.45 * st["start"][i]) * (1 - eye) * (1 - edge) * (reach > 0.055)
        rgb[idx] += (body * fill[:, None] + tip * (edge * (0.75 + 0.6 * st["start"][i]))[:, None]) * (sit * alive * (0.75 + 0.35 * s.ear.thump * s.drive))

    # --- the flock in flight: wings opening round dark bodies, all rising on the beat
    if storm > 0.03 and s.drops:
        a = f.audio.beat
        flap = 0.5 + 0.5 * np.cos(6.283 * a)               # wide on the beat, shut between
        st["rise"] += beats * (0.30 + 0.55 * flap + 1.6 * np.exp(-st["clap"] / 0.8))
        gap = 1.5
        lane = 0.75 * (g.quarter % 2) * (s.scene % 2 == 1)   # some scenes two posts are half a wing behind
        where = (st["climb"] - st["rise"] + lane) / gap
        off = np.abs(where - np.round(where)) * gap        # metres from the nearest body
        first = st["climb"] < st["rise"] + 0.5             # nothing above the first of them yet
        wing = 0.13 + 0.40 * flap
        lit = np.clip((wing - off) * 40, 0, 1) * (off > 0.05) * first
        edge = np.clip(1.5 - np.abs(off - wing + 0.06) / 0.05, 0, 1) * lit
        odd = np.round(where).astype(int) % 2 == 1
        show = storm * alive * (1 - 0.55 * (odd & (s.scene % 4 == 2)))
        rgb += body * (lit * (1 - edge) * (0.35 + 0.3 * s.ear.thump) * show)[:, None]
        rgb += tip * (edge * 1.1 * show)[:, None]
        # chops startle a few of the ones still sitting on the floor
        for i in range(8):
            if st["start"][i] > 0.05:
                idx, reach = st["seats"][i]
                rgb[idx] += tip * (np.clip((0.7 * st["start"][i] - reach) * 40, 0, 1) * st["start"][i] * storm)[:, None]

    rgb *= s.light * (1 - 0.25 * h.shine * (1 - storm))
    # --- the diver, out along the board and back, a little further each time
    going = s.drop or f.pad["dive"].pressed or storm > 0.5 and s.ear.beat and int(s.since + 0.3) % 8 == 0 and s.since > 4
    if going and not any(o[0] < 1 for o in st["falls"]):
        for m in range(1 + second):
            st["falls"].append([0.0, st["post"] ^ 3 * m])
        st["post"] = (st["post"] + 1) % 4 if not second else st["post"] ^ 1
    if storm < 0.5 and not st["falls"]:
        st["board"] += beats * (0.5 / 8 + 0.1 * s.ear.lift)
        out = 0.9 - 1.5 * abs((st["board"] * 2) % 2 - 1) + 0.03 * np.sin(6.283 * f.t * 5) * (h.shine + s.ear.lift)
        i = st["roof"]
        me = np.clip((0.12 - np.abs(xyz[i, 0] + out)) * 40, 0, 1)
        rgb[i] += c["diver"] * (me * (0.8 + 0.4 * h.level) * alive * s.hero_light)[:, None]
    for one in st["falls"]:
        one[0] += beats
        age, (sx, sz) = one[0], (((-1, -1), (-1, 1), (1, -1), (1, 1))[one[1]])
        mine = (xyz[:, 0] * sx > 0.98) & (xyz[:, 2] * sz > 0.98)
        i = np.flatnonzero(mine)
        y = 1.35 - 0.75 * age**2 * 1.6                      # falls faster and faster
        up = xyz[i, 1] - y
        trail = np.where(up >= 0, np.exp(-np.maximum(up, 0) / (0.15 + 0.35 * age)), np.clip(1 + up * 30, 0, 1))
        fade = np.clip((2.6 - age) * 1.5, 0, 1)
        rgb[i] *= (1 - 0.9 * np.clip(trail * 2, 0, 1) * fade)[:, None]
        rgb[i] += c["diver"] * (1.4 * trail * fade)[:, None]
        if age > 1.45:                                     # the splash runs out along the floor
            low = np.flatnonzero(xyz[:, 1] < -1.0)
            d = np.hypot(xyz[low, 0] - 1.3 * sx, xyz[low, 2] - 1.3 * sz)
            ring = np.clip(1.3 - np.abs(d - 1.9 * (age - 1.45)) / 0.13, 0, 1) * np.clip((3.6 - age) / 1.5, 0, 1)
            rgb[low] += (c["pool"] + 0.5 * c["diver"]) * ring[:, None]
    st["falls"] = [o for o in st["falls"] if o[0] < 3.6]
    f.light("startle", c["coral"], 0.3 + 0.7 * h.shine)
