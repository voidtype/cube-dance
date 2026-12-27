"""A Prince Rupert's drop: a tadpole of glass you can hit with a hammer. The fat clear bulb rests in the front
bottom corner, its thin tail curling up the post and along the top. The snare smacks the bulb square on and it
only rings: steel-blue bands inside it, and a hard blue shell of sound that runs off through the frame. The voice
is at the far end, two warm fingers holding the tail, reaching along the rail and down the post as it sings.
The drop is one snip up there. The fingers fly apart, the bulb is a solid white burst, and one thick shell of
light crosses to the far corner with darkness behind it. Only then does it crumble into drifts of powder. The second
time there are four, each setting off the next, and the powder is violet, cut in two by a slow pair of scissors.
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
    grain = np.zeros(cube.n, np.float32)                    # powder falls in chunks a dozen lights long
    for part in cube.runs:
        part = np.arange(cube.n)[part]
        size = len(part) / max(1, round(len(part) / 12))
        chunk = (np.arange(len(part)) / size).astype(int)
        grain[part] = rng.random(chunk[-1] + 1)[chunk]
    return {"hero": Hero("voice", 300, 1200), "score": Score(), "drops": drops,
            "rail": rail, "rail_at": x[rail] + 1.3, "post": post, "post_at": 1.0 - y[post],
            "grain": grain, "dy": at.up.astype(np.float32), "dx": at.x.astype(np.float32), "dz": at.z.astype(np.float32),
            "blow": 0, "since": 9.0, "rings": [], "puffs": [], "drift": 0.0, "snip": 9999.0,
            "squeeze": 0.2, "hold": 0.4, "mend": 0.0}


def draw_drop(f, rgb, st, one, whole, tailed, level, c):
    """A whole glass drop: a clear belly with stress bands in it, a hard rim, and the hair of a tail."""
    ear = st["score"].ear
    idx = one["bulb"]
    r = one["gap"][idx] / (SIZE * (1 + 0.14 * ear.thump))   # each kick swells the belly
    glass = r < 1
    body = np.zeros((len(idx), 3), np.float32)
    body += c["deep"] * (0.22 + 0.70 * ear.rumble)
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
        st["rings"], st["puffs"], st["snip"], st["mend"], st["since"] = [], [], 9999.0, 0.0, 9.0
    alive = min(1.0, 5 * f.energy)
    # The later drop, by count or because the deck is already past the middle of the song
    here, whole = getattr(f.track, "elapsed", None), getattr(f.track, "duration", None)
    second = s.drops > 0 and s.drops % 2 == 0 or bool(here and whole and here > 0.5 * whole)
    if s.drop or f.pad["snip"].pressed:
        st["snip"], st["puffs"], st["mend"], st["rings"] = 0.0, [], 0.0, []
    elif st["snip"] > 5000 and s.storm > 0.85:   # joined in the middle of a chorus: it's already powder
        st["snip"] = 30.0
    st["snip"] = min(9999.0, st["snip"] + step)
    st["since"] += step
    st["drift"] += step * (0.10 + 0.25 * ear.rumble)
    broken = st["snip"] < 5000 and (s.storm > 0.3 or st["snip"] < 24)
    if not broken:
        st["snip"] = 9999.0
        st["mend"] = min(1.0, st["mend"] + step * (f.energy > 0.03) / 20)
    st["rings"] = [r + step for r in st["rings"] if r < 4]

    if (ear.snap and ear.crack > 0.5 and st["since"] > 0.9) or f.pad["hammer"].pressed:
        st["since"], st["blow"] = 0.0, st["blow"] + 1
        if not broken:
            st["rings"] = st["rings"][-2:] + [0.0]
        elif st["snip"] > 8:                 # nothing left to hit: the blow just throws up the powder again
            st["puffs"] = st["puffs"][-2:] + [[0.0, st["blow"] % 2]]
    many = 4 if s.drops or second else 2 if s.opened > 64 else 1  # there are more on the table each time

    if not broken:
        # --- The unbreakable drop. It draws itself first, tail last.
        grow = st["mend"]
        for n in range(many):
            draw_drop(f, rgb, st, st["drops"][n], min(1.0, grow * 2), max(0.0, grow * 2 - 0.9),
                      alive * (0.95 if n < 2 else 0.4), c)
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
        # --- Snip. First it's solid light, and only afterwards powder.
        t, grain, dy, dx, dz = st["snip"], st["grain"], st["dy"], st["dx"], st["dz"]
        main, spice = (c["stress"], c["glass"]) if second else (c["glass"], c["steel"])
        if second:
            for n, which in enumerate((0, 3, 1, 2)):   # front, back, front, back: each sets off the next
                one, mine = st["drops"][which], t - 1.5 * n
                if mine < 0:                 # still waiting its turn, whole but hardly there
                    draw_drop(f, rgb, st, one, 1.0, 1.0, 0.3, c)
                elif mine < 3:
                    reach = 1.55 - 0.55 * np.exp(-mine / 0.25)
                    left = 1.0 if mine < 1.5 else 1.0 - (mine - 1.5) / 1.5
                    on = (one["gap"] < reach) & (grain <= left)
                    rgb[on] = c["stress"] * (0.5 + 0.5 * left)
                    rgb[on & (one["gap"] < reach * (0.72 if mine < 1.5 else 0.0))] = c["glass"]
        elif t < 6:
            gap = st["drops"][0]["gap"]
            if t < 2:                        # the bulb goes, a solid ball of white bigger than it ever was
                rgb[gap < 1.55 - 0.45 * np.exp(-t / 0.25)] = c["glass"]
            else:                            # one thick shell crosses to the far corner, nothing behind it
                edge = 1.55 + 0.95 * (t - 2)
                rgb[(gap < edge) & (gap > edge - 0.9)] = c["steel"]
                rgb[(gap < edge) & (gap > edge - 0.55)] = c["glass"]
        if t < 0.5:                          # the crack that started it, down the hair from the fingers
            one = st["drops"][0]
            rgb[one["tail"]] = np.maximum(rgb[one["tail"]], c["glass"] * ((one["along"] < 1.2 - 2.4 * t) * 1.0)[:, None])

        settled = float(np.clip(t - 5, 0, 1))
        if settled > 0:
            scene, wide = s.scene % 4, 0.10 * ear.rumble
            if second and scene % 2 == 0:    # the scissors: two sheets that cross, opening and closing
                angle = 0.8 + 0.45 * np.sin(st["drift"] * 2.5)
                a, b, lean = np.cos(angle) * dx, np.sin(angle) * (2 * dy - 1), 0.2 * dz
                drift = np.minimum(np.abs(a + b + lean), np.abs(a - b + lean)) < 0.20 + wide
            elif scene == 1:                 # a torch beam swings through it
                swing = 0.6 * np.sin(st["drift"] * 1.7)
                drift = np.abs(dx * np.cos(swing) + dz * np.sin(swing) - 0.25 * (2 * dy - 1)) < 0.30 + wide
            elif scene == 2:                 # it lies like snow along the front, low and high
                drift = (dz > 0.1) & ((dy < 0.16 + wide) | (dy > 0.86))
            elif scene == 3:                 # for a moment the powder remembers its shape
                drift = np.minimum(st["drops"][0]["gap"], st["drops"][1]["gap"]) < SIZE * (0.72 + 0.3 * ear.thump)
            else:                            # one deep sheet sinking slowly, leaning over
                drift = (dy + 0.14 * dx + st["drift"] * 0.6) % 1.15 < 0.34 + wide
            powder = drift * (grain < 0.86) * (0.62 + 0.38 * ear.rumble)
            # Every kick throws a drift off the floor and up the two front posts
            bank = (dz > 0.3) & (dy < 0.06 + 0.66 * ear.thump * (0.7 + 0.3 * grain))
            powder = np.maximum(powder, bank * (0.4 + 0.6 * ear.thump))
            powder = powder * (settled * k["powder"] * max(alive, 0.2))
            rgb += np.where((grain > 0.66)[:, None], spice, main) * powder[:, None]
        for puff in st["puffs"]:             # the snare: a smaller solid shell from one front corner, then the other
            puff[0] += step
            gap, edge = st["drops"][puff[1]]["gap"], 0.5 + 3.4 * (1 - np.exp(-puff[0] / 1.3))
            on = (gap < edge) & (gap > edge - 0.55)
            rgb[on] = np.maximum(rgb[on] * 0.4, main * (max(0.0, 1 - puff[0] / 3) * alive))
        st["puffs"] = [p for p in st["puffs"] if p[0] < 3]
        if st["since"] < 1.2 and t > 8:      # the hammer still falls, on nothing: just its empty outline
            rim = np.abs(st["drops"][st["blow"] % 2]["box"] - 0.66) < 0.07
            rgb[rim] = c["steel"] * float(np.exp(-st["since"] / 0.5))
    rgb *= (1 - (0.0 if broken and st["snip"] < 7 else 0.3) * h.shine) * s.light

    # --- The voice: two warm fingers at the far end, holding the hair between them
    # When it's snipped they let go: one flies along the rail, the other down the post, and they stay apart.
    if broken:
        want = 0.95 + 0.25 * np.sin(st["drift"] * 1.3) + 0.55 * np.exp(-st["snip"] / 1.5)
    else:
        want = 0.03 if h.on else 0.16
    st["squeeze"] += (want - st["squeeze"]) * (1 - np.exp(-step / (0.10 if broken else 0.4)))
    st["hold"] += (0.25 + 0.6 * float(np.clip(h.pitch, 0, 1)) - st["hold"]) * (1 - np.exp(-step / 0.8))
    open_, reach = max(0.0, st["squeeze"]), 0.25 + 0.95 * h.level
    middle = 0.3 if broken else st["hold"]
    warm = alive * s.hero_light * (0.18 + 0.95 * h.level)
    for idx, way in ((st["rail"], st["rail_at"] - middle), (st["post"], st["post_at"])):
        on = (way > open_) & (way < open_ + reach)
        rgb[idx[on]] = rgb[idx[on]] * 0.15 + c["skin"] * warm
        nail = on & (way < open_ + 0.09)     # the fingertips are the brightest part
        rgb[idx[nail]] += c["glass"] * (0.5 * h.level * alive * s.hero_light)
    np.clip(rgb, 0, 1, out=rgb)
