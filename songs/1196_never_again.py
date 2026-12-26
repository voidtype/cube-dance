"""A Prince Rupert's drop: a tadpole of glass you can hit with a hammer. The fat clear bulb rests in the front
bottom corner, its thin tail curling up the post and along the top. The snare smacks the bulb square on and it
only rings: steel-blue bands inside it, and a hard blue shell of sound that runs off through the frame. The voice
is at the far end, two warm fingers holding the tail, reaching along the rail and down the post as it sings.
The drop is one snip up there: a crack runs down the curl and the unbreakable part is white powder, thrown
across the cube and hanging in the air. The second time there are four, and each one sets off the next.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Never Again", "artist": "Maduk", "bpm": 174, "seconds": 314}
SWATCHES = {"steel": "#2f7cff", "glass": "#cfe9ff", "skin": "#ff7a2c", "stress": "#a03cff", "deep": "#0a2a90"}
KNOBS = {"powder": Knob(1.0, 0.2, 1.4), "ring": Knob(1.0, 0.2, 1.4)}
PADS = {"hammer": Pad("fire", "glass"), "snip": Pad("fire", "skin")}
# Where each glass drop's bulb rests, and the corners its tail goes past. The two front ones come first.
DROPS = ((5, 7, 3), (1, 3, 7), (4, 6, 7), (0, 2, 3))
SIZE = 1.22  # metres across the bulb's belly


def setup(cube):
    at, rng = Place(cube), cube.rng
    drops = []
    for path in DROPS:
        foot = cube.corner_xyz[path[0]]
        gap = np.linalg.norm(cube.xyz - foot * 0.92, axis=1).astype(np.float32)
        tail, along = [], []
        for n in (0, 1):  # only the lights nearest one thin wavy line along each leg
            idx, far = cube.route(path[n], path[n + 1])
            axis = int(np.abs(cube.corner_xyz[path[n + 1]] - cube.corner_xyz[path[n]]).argmax())
            flat = [a for a in range(3) if a != axis]
            off = cube.xyz[idx][:, flat] - cube.corner_xyz[path[n]][flat]
            side = off @ np.sign(-cube.corner_xyz[path[n]][flat])  # 0 outside, bigger towards the middle
            curl = 0.10 + 0.10 * np.sin(far * 9 + 2 * n)
            keep = np.abs(side - curl) < 0.10 - 0.03 * (far + n) / 2
            tail.append(np.asarray(idx)[keep])
            along.append(((far + n) / 2)[keep])
        square = np.abs(cube.xyz - foot * np.array([0.98, 0.9, 0.98])).max(axis=1).astype(np.float32)
        drops.append({"gap": gap, "bulb": np.flatnonzero(gap < SIZE * 1.15), "tail": np.concatenate(tail),
                      "along": np.concatenate(along), "box": square})
    x, y, z = cube.xyz.T
    front = z > 1.0
    rail = np.flatnonzero(front & (y > 1.0))                # one finger lies along the top front rail
    post = np.flatnonzero(front & (x < -1.0) & (y <= 1.0))  # the other hangs down the front left post
    flake = rng.random(cube.n // 5 + 1).astype(np.float32)[np.arange(cube.n) // 5]  # chunks big enough to see from afar
    dust = np.flatnonzero(flake < 0.62)
    return {"hero": Hero("voice", 300, 1200), "score": Score(), "drops": drops,
            "rail": rail, "rail_at": x[rail] + 1.3, "post": post, "post_at": 1.0 - y[post],
            "dust": dust, "grain": flake[dust] / 0.62, "dy": at.up[dust].astype(np.float32),
            "dx": at.x[dust].astype(np.float32), "dz": at.z[dust].astype(np.float32),
            "dgap": [one["gap"][dust] for one in drops],
            "blow": 0, "since": 9.0, "rings": [], "puffs": [], "gone": 0, "drift": 0.0, "snip": 9999.0,
            "squeeze": 0.2, "mend": 0.0}


def draw_drop(f, rgb, st, one, whole, tailed, level, c):
    """A whole glass drop: a clear belly with stress bands in it, a hard rim, and the hair of a tail."""
    ear = st["score"].ear
    idx = one["bulb"]
    r = one["gap"][idx] / (SIZE * (1 + 0.14 * ear.thump))   # each kick swells the belly
    glass = r < 1
    body = np.zeros((len(idx), 3), np.float32)
    body += c["deep"] * (0.45 + 0.55 * ear.rumble)
    body[(r + 0.4 * st["drift"]) % 0.30 < 0.05 + 0.10 * ear.rumble] = c["steel"] * 0.65
    for ring in st["rings"]:                 # each blow runs in to the heart and back out, blue then violet
        if ring < 3.1:
            on = np.abs(r - abs(1 - ring / 1.6)) < 0.10
            body[on] = (c["glass"] if ring < 1.6 else c["stress"]) * (max(0.0, 1.15 - 0.3 * ring) * f.knob["ring"])
    body[r > 0.90] = c["glass"] * 0.85
    rgb[idx] += body * (glass * level * whole)[:, None]
    rgb[one["tail"]] += c["glass"] * ((one["along"] < tailed) * level * 0.75)[:, None]


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity:
        st["rings"], st["puffs"], st["gone"], st["snip"], st["mend"], st["since"] = [], [], 0, 9999.0, 0.0, 9.0
    alive = min(1.0, 5 * f.energy)
    second = s.drops > 0
    if s.drop or f.pad["snip"].pressed:
        st["snip"], st["puffs"], st["gone"], st["mend"], st["rings"] = 0.0, [], 0, 0.0, []
        st["squeeze"] = -0.2
    elif st["snip"] > 5000 and s.storm > 0.85:   # joined in the middle of a chorus: it's already powder
        st["snip"], st["gone"] = 30.0, 9
    st["snip"] = min(9999.0, st["snip"] + step)
    st["since"] += step
    st["drift"] += step * (0.10 + 0.25 * ear.rumble)
    broken = st["snip"] < 5000 and (s.storm > 0.3 or st["snip"] < 24)
    if not broken:
        st["snip"] = 9999.0
        st["mend"] = min(1.0, st["mend"] + step * (f.energy > 0.03) / 20)
    st["rings"] = [r + step for r in st["rings"] if r < 4]

    chain = st["drops"] if second else st["drops"][:1]
    if (ear.snap and ear.crack > 0.5 and st["since"] > 0.9) or f.pad["hammer"].pressed:
        st["since"], st["blow"] = 0.0, st["blow"] + 1
        if not broken:
            st["rings"] = st["rings"][-2:] + [0.0]
        elif st["snip"] > 4:                 # nothing left to hit: the blow just throws up the powder again
            st["puffs"] = st["puffs"][-2:] + [[0.0, st["blow"] % 2]]
    many = 4 if s.drops else 2 if s.opened > 64 else 1  # there are more on the table each time

    if not broken:
        # --- The unbreakable drop. It draws itself first, tail last.
        grow = st["mend"]
        for n in range(many):
            draw_drop(f, rgb, st, st["drops"][n], min(1.0, grow * 2), max(0.0, grow * 2 - 0.9),
                      alive * (0.95 if n < 2 else 0.5), c)
        struck = st["drops"][st["blow"] % min(many, 2)]
        for ring in st["rings"]:             # the sound of it, running off through the frame
            reach = SIZE + 0.05 + 1.25 * ring
            shell = np.flatnonzero((struck["gap"] < reach) & (struck["gap"] > max(SIZE, reach - 0.42)))
            rgb[shell] += c["steel"] * (max(0.0, 1 - ring / 3) * alive * k["ring"] * grow)
        t = st["since"]
        if t < 0.7:                          # the hammer: a hard square block
            box = struck["box"]
            rgb[box < 0.64 - 0.12 * t] *= 0.25
            rgb[(box < 0.64 - 0.12 * t) & (box > 0.36 - 0.12 * t)] = c["glass"] * float(np.exp(-t / 0.32)) * alive
    else:
        # --- Snip. The crack goes down the hair, the bulb goes, and what's left is powder.
        t = st["snip"]
        for n, one in enumerate(chain):
            mine = t - 1.5 * n
            if mine < 0:                     # still waiting its turn, whole
                draw_drop(f, rgb, st, one, 1.0, 1.0, 0.9, c)
            elif mine < 0.35:                # the crack, white, from the fingers to the belly
                edge = 1 - mine / 0.35
                idx, far = one["tail"], one["along"]
                rgb[idx] += c["glass"] * (0.5 * (far < edge) + 1.0 * (np.abs(far - edge) < 0.22))[:, None]
                body = one["bulb"]
                r = one["gap"][body] / SIZE
                rgb[body] += c["glass"] * ((r < 1) * (0.45 + 0.55 * (r > 1.1 - 0.9 * (1 - edge))))[:, None]
            elif st["gone"] <= n:
                st["gone"] = n + 1
                st["puffs"] = st["puffs"][-3:] + [[0.0, n]]
        grain, dy = st["grain"], st["dy"]
        scene = s.scene % 4
        white = np.zeros(len(grain), np.float32)
        opening = t < 14
        for puff in st["puffs"]:             # a hard shell of powder thrown out from where a bulb was
            puff[0] += step
            if puff[0] < 4:
                reach = 0.45 + 4.4 * (1 - np.exp(-puff[0] / 1.5))
                gap = st["dgap"][puff[1]]
                shell = (gap < reach) & (gap > reach - (1.2 if opening else 0.62))
                white += shell * (grain < 1.0 - 0.14 * puff[0]) * (1.0 - puff[0] / 4)
        st["puffs"] = [p for p in st["puffs"] if p[0] < 4]
        # What hangs there: specks in slow sheets, each going in and out as it turns
        wide = 0.10 * ear.rumble
        if scene == 1:                       # a torch beam swings through it
            swing = np.sin(st["drift"] * 1.7) * 1.1
            hang = np.abs(st["dx"] * np.cos(swing) + st["dz"] * np.sin(swing) - 0.25 * dy) < 0.20 + wide
        elif scene == 2:                     # it lies like snow on whatever is level
            hang = (dy < 0.12 + wide) | (dy > 0.90)
        else:
            hang = (dy * 2.2 + 0.35 * st["dx"] - st["drift"]) % 1 < 0.17 + wide
        turn = (grain * 11 + st["drift"] * (0.6 + grain)) % 1
        white += hang * (turn < 0.60) * 0.7
        # Every kick lifts what has settled on the floor, a drift on the front that jumps up the posts
        bank = dy < (0.10 + 0.62 * ear.thump * (0.55 + 0.45 * grain)) * (0.7 + 0.3 * st["dz"])
        white += bank * (0.35 + 0.5 * ear.thump)
        if opening:                          # the air is thick with it, and thins out
            white += (st["dgap"][0] < 1.0 + 1.3 * t) * (grain < 0.55 - 0.035 * t) * 0.7 * (t > 0.35)
        white = np.minimum(white, 1) * k["powder"] * max(alive, 0.2)
        tint = np.where((grain > 0.62)[:, None], c["stress"] if second else c["steel"], c["glass"])
        rgb[st["dust"]] += tint * white[:, None]
        if scene == 3 and t > 3:             # for a moment the powder remembers its shape
            for one in st["drops"][:2]:
                idx = one["bulb"]
                rim = np.abs(one["gap"][idx] - SIZE * (0.6 + 0.4 * ear.thump)) < 0.09
                rgb[idx[rim]] = c["stress"] * 0.95
        if st["since"] < 1.2 and t > 4:      # the hammer still falls, on nothing: just its empty outline
            rim = np.abs(st["drops"][st["blow"] % 2]["box"] - 0.66) < 0.07
            rgb[rim] = c["steel"] * float(np.exp(-st["since"] / 0.5))
    rgb *= (1 - 0.35 * h.shine) * s.light

    # --- The voice: two warm fingers at the far end, holding the hair between them
    want = 0.03 if h.on else 0.16
    st["squeeze"] += (want - st["squeeze"]) * (1 - np.exp(-step / 0.4))
    open_, reach = max(0.0, st["squeeze"]), 0.25 + 0.95 * h.level
    middle = 0.42 + 0.16 * float(np.clip(h.pitch, 0, 1))
    warm = alive * s.hero_light * (0.18 + 0.95 * h.level)
    for idx, way in ((st["rail"], st["rail_at"] - middle), (st["post"], st["post_at"])):
        on = (way > open_) & (way < open_ + reach)
        rgb[idx[on]] = rgb[idx[on]] * 0.15 + c["skin"] * warm
        nail = on & (way < open_ + 0.09)     # the fingertips are the brightest part
        rgb[idx[nail]] += c["glass"] * (0.5 * h.level * alive * s.hero_light)
    np.clip(rgb, 0, 1, out=rgb)
