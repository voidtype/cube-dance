"""Cold Heart. A freezer nobody has opened for years: blue-white frost has furred the frame so thick that only slots of
dark are left in it, and something coral glows behind. Every sung line warms it. The fur thins from the middle of each
edge, drips run down the posts and a teal puddle creeps out along the floor from their feet.

At the drop the whole slab of ice lets go of the front and crashes down, and there they are: a pair of enormous
star-shaped glasses, one lens on each half of the front, five hot coral points each with gold tips where the star
meets the frame. They wink on the beat, left, then right, and the singer opens them wider. Later the
stars turn against each other, and every so often the frost grows back and another slab has to fall.
"""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Cold Heart - PNAU Remix", "artist": "Elton John, Dua Lipa, PNAU", "bpm": 116, "seconds": 202}
SWATCHES = {"frost": "#a8d4ff", "ice": "#2a6cff", "coral": "#ff3a3c", "gold": "#ffc018", "pink": "#ff2a8a",
            "teal": "#00c8b4", "bead": "#e8fbff"}


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    # One lens in the middle of each half of the front. The back wears a smaller, dimmer pair.
    right = x > 0
    dx, dy = np.where(right, x - 0.5, x + 0.5), y * 0.8
    angle = (np.arctan2(dx, dy) / TAU * 5).astype(np.float32)  # in points of the star, 0 is straight up
    turn = np.where(right, 1, -1).astype(np.float32)
    # Fur: lumps along every edge, thinnest halfway along
    lump = 0.5 + 0.25 * np.sin(9 * x + 4 * z + 3 * y) + 0.25 * np.sin(13 * y - 5 * x + 7 * z)
    fur = np.clip(0.55 * at.arm / max(at.arm.max(), 1e-3) + 0.30 * lump + 0.15 * at.grain, 0, 1)
    post = (np.abs(x) > 0.8) & (np.abs(z) > 0.8)
    return {"hero": Hero("voice", 200, 1100), "score": Score(), "y": y, "angle": angle, "turn": turn, "right": right,
            "front": np.where(z > 0.75, 1.0, np.where(z < -0.75, 0.45, 0.0)).astype(np.float32),
            "side": np.abs(z) <= 0.75, "fur": fur.astype(np.float32), "lump": lump.astype(np.float32), "grain": at.grain,
            "posts": [np.flatnonzero(post & (x * a > 0) & (z * b > 0)) for a, b in ((-1, 1), (1, 1), (1, -1), (-1, -1))],
            "floor": np.flatnonzero((y < -0.8) & (z > -0.4)), "foot": np.minimum(1 - np.abs(x), 1 - np.abs(z)).astype(np.float32),
            "reach": np.maximum(1 - np.abs(x), 1 - np.abs(z)).astype(np.float32), "tilt": 0.22 * x, "forward": z > -0.3, "near": z > -0.6,
            "ice": 0.95, "spin": 0.0, "open": np.ones(2), "drips": [], "slab": 99.0, "puddle": 0.0, "splash": 9.0,
            "n": 0, "last": -1}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, 0.0 if f.freeze else f.dt / s.span
    y = st["y"]
    alive = float(min(1.0, 3 * f.energy))
    voice = float(min(1.0, h.level))
    if f.discontinuity:
        st["drips"].clear()
        st["ice"], st["slab"], st["puddle"], st["splash"], st["last"] = 0.95, 99.0, 0.0, 9.0, -1
    big = s.drops > 0 and s.storm > 0.5
    scene = s.scene % 4
    if s.drop:
        st["ice"], st["slab"], st["puddle"], st["last"] = 0.0, 0.0, 0.3, s.scene
    elif big and s.scene != st["last"]:
        if st["last"] >= 0 and scene % 2 == 0:  # the frost had grown back: off it comes
            st["slab"], st["ice"] = 0.0, 0.0
        st["last"] = s.scene

    # --- frost: singing thins it, quiet and the last eight beats of a scene bring it back -------------------
    inside = ear.beats - s._began - 32 * s.scene if big else 0
    if big:
        goal = 0.62 if scene % 2 and inside >= 20 else 0.12
        st["ice"] += (goal - st["ice"]) * (1 - np.exp(-beats / 5))
    else:
        st["ice"] = float(np.clip(st["ice"] + beats * (0.012 - 0.03 * voice), 0.45, 0.95))
    ice = float(st["ice"])
    furred = (st["fur"] < ice * 0.60) & st["near"]
    cold = furred * (0.16 + 0.16 * st["lump"]) * (1.0 if big else 0.85 + 0.3 * voice)
    rgb += (c["frost"] * 0.6 + c["ice"] * 0.6) * (cold * alive)[:, None]

    # --- the puddle -------------------------------------------------------------------------------------------
    st["puddle"] = float(np.clip(st["puddle"] + beats * (0.012 if s.drive > 0.4 or voice > 0.3 else -0.01), 0, 1.0))
    st["splash"] += beats
    low = st["floor"]
    reach = st["reach"][low]
    wet = reach < 0.25 + st["puddle"]
    wave = 0.5 + 0.5 * np.sin(14 * reach - 5 * float(st["splash"]))
    rgb[low] += c["teal"] * (wet * (0.16 + (0.25 + 0.35 * ear.thump) * wave) * alive)[:, None]

    # --- the glasses ---------------------------------------------------------------------------------------------
    if ear.beat:
        st["n"] += 1
    n = st["n"]
    way = -1 if f.reverse else 1
    st["spin"] += way * beats * ((0.0, 0.25, 0.125, 0.5)[scene] if big else 0.03)
    if big and scene == 0:
        st["spin"] += (round(st["spin"]) - st["spin"]) * (1 - np.exp(-beats / 0.5))  # straight again to wink
    want = np.ones(2)
    if big and scene in (0, 2):
        want[n % 2] = 0.0 if n % 8 != 7 else 1.0
    elif big:
        want[:] = 1.0 if n % 4 != 3 else 0.0  # both blink together
    st["open"] += (want - st["open"]) * (1 - np.exp(-beats / 0.09))
    lens = st["right"].astype(int)
    lid = st["open"].astype(np.float32)[lens]
    point = st["angle"] - st["turn"] * float(st["spin"])
    off = np.abs(point - np.round(point))  # 0 on a point of the star, a half between two
    wide = (0.21 + 0.12 * voice) if big else 0.13 + 0.10 * voice
    star = (off < wide) & (np.abs(y) < 1.05 * lid + 0.02)
    tip = off < wide * 0.30
    shut = (lid < 0.5) & (np.abs(y) < 0.16)  # a closed lens is one gold line
    power = float(alive * (0.75 + 0.25 * ear.thump if big else 0.45 + 0.45 * voice) * s.hero_light)
    shine = (star | shut) * st["front"] * (1.0 if big else ~furred * 0.8 + 0.2)
    rgb *= s.light

    # --- the slab that lets go ---------------------------------------------------------------------------------------
    st["slab"] += beats
    age = float(st["slab"])
    if age < 2.0:
        place = 1.1 - 0.15 * age - 0.95 * age * age
        gap = y - place - st["tilt"] * (1 + age)
        plate = (gap < 0.0) & (gap > -0.75) & st["forward"]
        rgb[plate] = c["frost"] * 0.7
        rgb[plate & (gap < -0.65)] = c["bead"]
        if place < -0.9 and st["splash"] > 1:
            st["splash"] = 0.0
            st["puddle"] = 1.0
    bang = float(np.exp(-st["splash"] / 0.7))
    if bang > 0.05:
        chips = (y < -1 + 1.1 * bang * st["grain"]) & (st["grain"] > 0.3)
        rgb[chips] += c["bead"] * (0.7 * bang * alive)

    hot = c["pink"] if big and scene >= 2 else c["coral"]
    lit = np.flatnonzero(shine > 0.01)
    gold = (tip | shut)[lit][:, None]
    rgb[lit] = np.maximum(rgb[lit] * 0.25, np.where(gold, c["gold"], hot) * (shine[lit] * power)[:, None])
    # The arms of the glasses run back along both sides, on the snare
    if big:
        arms = st["side"] & (y > 0.9)
        rgb[arms] += hot * float((0.12 + 0.6 * ear.crack) * alive * s.hero_light)

    # --- drips: one for each sung note, and one a beat while it thaws -----------------------------------------------------
    if (h.note or ear.beat and s.drive > 0.4) and len(st["drips"]) < 8:
        last = st["drips"][-1][1] if st["drips"] else 1
        st["drips"].append([0.0, (last + 1) % 2])
    for one in st["drips"]:
        one[0] += beats
        fall = 0.95 - 0.25 * one[0] - 0.35 * one[0] ** 2
        for k in (one[1], one[1] + 2):
            idx = st["posts"][k]
            gap = y[idx] - float(fall)
            bead = (gap > -0.07) & (gap < 0.07 + 0.12 * one[0])
            rgb[idx[bead]] = c["bead"] * float(0.95 * alive * s.hero_light)
    st["drips"] = [one for one in st["drips"] if one[0] < 2.2]
