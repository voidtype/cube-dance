"""A cat keeping up with the sun. One oblong of honey light lies on the front floor, creeping along so slowly you only
notice once it has moved, with the window it comes through hanging faintly on the roof rail above. A plump dark loaf
with a violet back sleeps in the middle, breathing, and shuffles over whenever the sun has left it behind. As the
drums come in the light spreads up the posts. The drop is the dream: the oblong peels off the floor both ways, stands
up and folds over the roof into one warm road round the whole front, and the cat runs it at full stretch with mint
eyes, chasing the tiles that the melody lights just ahead of its nose. Later dreams turn it round, or add a kitten.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Sundream", "artist": "RÜFÜS", "bpm": 122.0, "seconds": 275}
SWATCHES = {"honey": "#ff8c14", "sun": "#ffd98a", "shade": "#7a3cff", "fur": "#3a1470", "eye": "#5dffa8"}
TILES = 20  # paving round the road, five to a side


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    big = np.maximum(np.maximum(np.abs(x), np.abs(y)), 1e-3)
    # Once round the front: floor 0-1 left to right, up the right post, back over the roof, down the left. 0.5 is mid-floor.
    a, b = x / big, y / big
    flat = np.abs(y) >= np.abs(x)
    ring = np.where(flat, np.where(y < 0, (1 + a) / 2, 2 + (1 - a) / 2), np.where(x > 0, 1 + (1 + b) / 2, 3 + (1 - b) / 2)) % 4
    rail = ~at.post & ~at.corner
    return {"hero": Hero("lead", 330, 1000), "score": Score(), "at": at, "ring": ring, "front": z > 0.7,
            "tile": (ring * TILES / 4).astype(int) % TILES, "grout": np.abs(ring * TILES / 4 % 1.0 - 0.5) < 0.43,
            "window": rail & (y > 0) & (z > 0.7), "pane": np.abs(x * 2 % 1.0 - 0.5) < 0.40,
            "sun": 0.0, "half": 0.42, "cat": 0.5, "stretch": 0.0, "breath": 0.0, "tread": 9.0, "goal": 0.5,
            "road": 0.0, "glow": np.zeros(TILES), "held": 0, "hit": 0.0, "crack": 0.0, "ripple": 9.0, "beats": 0}


def wrap(d):
    return (d + 2) % 4 - 2


def render(f, rgb):
    st, c, h, g = f.state, f.colour, f.state["hero"], f.state["at"]
    s = st["score"].follow(f, h)
    ear, step, ring, front = s.ear, f.dt / s.span, st["ring"], st["front"]
    if f.discontinuity:
        st.update(road=0.0, half=0.42, cat=0.5, goal=0.5, stretch=0.0, ripple=9.0, beats=0)
        st["glow"][:] = 0
    drive, alive = s.drive, min(1.0, 3 * f.energy)
    busy = float(np.clip((drive - 0.25) / 0.4, 0, 1))
    if ear.beat:
        st["hit"], st["ripple"] = 1.0, 0.0
        st["beats"] += 1
    if ear.snap:
        st["crack"] = 1.0
    st["hit"] *= np.exp(-step / 0.5)
    st["crack"] *= np.exp(-step / 0.45)
    st["ripple"] += step
    hush = float(np.clip((s.togo - 0.5) / 7, 0, 1))
    dream = busy > 0.4 and (s.storm > 0.6 or s.since < 24 or s.drops > 0 and drive > 0.6)

    # The sun creeps over the floor and back, once in 128 beats. Before a drop the patch shrinks to a slit.
    st["sun"] += step / 128
    middle = 0.5 + 0.22 * np.sin(6.283 * st["sun"])
    st["road"] += (float(dream) - st["road"]) * (1 - np.exp(-step / (0.45 if dream else 1.5)))
    road = st["road"]
    calm_half = (0.30 + 0.32 * busy + 0.06 * st["hit"] * busy) * (0.35 + 0.65 * hush)
    half = calm_half + (2.02 - calm_half) * road

    # The cat: asleep in the patch, or running it at a side every couple of beats
    way = -1 if s.drops % 2 == 0 and s.drops else 1
    if s.scene % 4 == 2 and s.drops:
        way = -way
    if road > 0.3:
        st["cat"] = (st["cat"] + way * step * (0.42 + 0.35 * st["hit"])) % 4
        st["goal"], st["tread"] = middle, 9.0
    else:
        if abs(middle - st["goal"]) > 0.13:
            st["goal"], st["tread"] = middle + 0.05 * np.sign(np.cos(6.283 * st["sun"])), 0.0
        st["cat"] = (st["cat"] + float(wrap(st["goal"] - st["cat"])) * (1 - np.exp(-step / 1.2))) % 4
    st["tread"] += step
    st["breath"] += step / 8
    st["stretch"] += (road - st["stretch"]) * (1 - np.exp(-step / 0.6))
    fidget = 0.05 * np.sin(6.283 * st["tread"] / 2) * (st["tread"] < 4)
    lope = 0.10 * np.sin(6.283 * st["beats"] / 2 + 3.14 * st["ripple"]) * st["stretch"]
    body = 0.135 + 0.014 * np.sin(6.283 * st["breath"]) + 0.26 * st["stretch"] + lope * 0.6
    ahead = wrap(ring - st["cat"] - fidget) * way             # in front of the cat's middle is positive

    # --- the light on the floor, then the road --------------------------------------------
    away = np.abs(wrap(ring - middle))
    lit = away < half
    deep = np.where(road > 0.3, 0.72 - 0.55 * ear.rumble * busy, 0.72 - 0.5 * ear.rumble)
    bed = lit & (g.z > deep) & (st["grout"] | (road < 0.3))
    wave = np.clip(1 - np.abs(np.abs(ahead) - 1.7 * st["ripple"]) / 0.30, 0, 1) * np.exp(-st["ripple"] / 1.1)
    worn = np.where(ahead < 0, np.exp(ahead / 0.8), 0.25)     # warm where it has just run, cooler ahead
    warm = (0.62 + 0.25 * ear.rumble) * (1 - road) + road * (0.42 + 0.45 * worn + 0.38 * st["hit"])
    rgb += c["honey"] * (bed * warm * (0.55 + 0.45 * hush))[:, None]
    rgb += c["sun"] * (bed * wave * busy * (0.35 + 0.55 * road))[:, None]
    edge = front & (np.abs(away - half) < 0.03) & (road < 0.9)
    rgb += c["sun"] * (edge * 0.8 * (1 - road))[:, None]

    # The shade: lilac at the back, and a tail of it swinging on the front posts while the cat's asleep
    curtain = ~front & g.post & (np.abs(g.up - 0.5 - 0.3 * np.sin(6.283 * (st["breath"] / 2 + g.around))) < 0.12 + 0.3 * st["crack"])
    rgb += c["shade"] * (curtain * (0.30 + 0.75 * st["crack"] * busy) * (0.5 + 0.5 * hush))[:, None]
    asleep = 1 - road
    if asleep > 0.02:
        tip = 0.70 + 0.16 * np.sin(6.283 * (st["breath"] + 0.25 * (g.x > 0))) + 0.08 * st["crack"]
        tail = front & g.post & ~lit & (np.abs(g.up - tip) < 0.09 + 0.05 * busy)
        rgb += c["shade"] * (tail * asleep * (0.55 + 0.5 * st["crack"] * busy))[:, None]
        # The window above, sliding the other way to its patch
        sill = st["window"] & st["pane"] & (np.abs(g.x + 0.8 * (middle - 0.5)) < 0.55 + 0.4 * busy)
        rgb += (0.5 * c["shade"] + 0.4 * c["sun"]) * (sill * asleep * (0.32 + 0.3 * st["hit"] * busy))[:, None]

    rgb *= (0.35 + 0.65 * hush) * s.light * (0.25 + 0.75 * alive)

    # --- the melody: the tile it wants next ---------------------------------------------------
    if h.note:
        if road > 0.3:
            where = st["cat"] + way * (body + 0.16 + 0.9 * h.pitch)
        else:
            where = middle + (h.pitch * 2 - 1) * max(0.1, half - 0.1)
        st["held"] = int(where % 4 * TILES / 4) % TILES
        st["glow"][st["held"]] = 1.0
    st["glow"] *= np.exp(-step / 0.7)
    if h.on:
        st["glow"][st["held"]] = max(st["glow"][st["held"]], 0.9 * h.level)
    notes = st["glow"][st["tile"]] * front * (st["grout"] | (road < 0.3))
    rgb += c["sun"] * (notes * 1.05 * s.hero_light * alive)[:, None]

    # --- the cat, cut out of the light -----------------------------------------------------------
    def cat(ahead, body, much):
        on = front & (np.abs(ahead) < body)
        rgb[on] *= 1 - 0.97 * much
        spine = 0.45 + 0.55 * np.clip(1 - np.abs(ahead[on]) / body, 0, 1)
        rgb[on] += c["fur"] * (spine * much * (0.75 + 0.35 * st["hit"] * busy))[:, None]
        rim = front & (np.abs(np.abs(ahead) - body) < 0.022)
        rgb[rim] = c["shade"] * (0.8 * much)
        eyes = front & (np.abs(ahead - body + 0.075) < 0.028)
        open_ = max(st["stretch"], 0.9 * (st["tread"] < 4))
        rgb[eyes] += c["eye"] * (1.2 * much * open_)

    seen = s.hero_light * (0.3 + 0.7 * alive)
    cat(ahead, body, seen)
    if s.drops >= 2 and road > 0.5:                 # a kitten, half a lap behind
        cat(wrap(ahead + 2), body * 0.5, seen)
