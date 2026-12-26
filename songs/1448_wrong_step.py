"""Minesweeper on the frame. Fifty-six blank grey tiles, each just a lit bevel, and from one safe corner
somebody opens one a beat. An open tile shows coloured ticks, really counting the mines close by, and a
little red flag goes in where there is one. The MC is the hand on the mouse: a white square round the next
tile, dithering between neighbours on each syllable. "Step away": in the breakdown only flags and hand are left.
The drop is the wrong step, in the far corner. It goes off and sets off the next, tile by tile round the
frame: square black holes with a hot orange rim, up to one corner that stays mint green and untouched.
Then square blasts are cut out of the board on every snare, then the numbers count down four, three, two,
one and it goes again. The second drop has two mines, and the chains meet.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Step Away", "artist": "Chase & Status/MC Singing Fats", "bpm": 175, "seconds": 247}
SWATCHES = {"tile": "#a8b4c4", "one": "#1238ff", "two": "#00c832", "three": "#ff1020", "four": "#8a18ff",
            "blast": "#ff4a00", "hot": "#ffd890", "safe": "#38ffb0", "hand": "#ffffff"}
KNOBS = {"board": Knob(1.0, 0.2, 1.6), "chain": Knob(1.0, 0.5, 2.0)}
PADS = {"wrong step": Pad("fire", "blast"), "new game": Pad("fire", "tile")}
SIDE = 6  # tiles along an edge


class Weight:
    """Hears the full beat come back after a lighter stretch, in songs whose big parts aren't marked."""

    def __init__(self):
        self.heavy, self.light_for, self.since, self.count, self.full = False, 0.0, 999.0, 0, 0.0

    def follow(self, f, s):
        ear, beats = s.ear, f.dt / s.span
        if f.discontinuity:
            self.__init__()
        self.since += beats
        self.light_for = self.light_for + beats if ear.drive < 0.6 else 0.0 if ear.drive > 0.72 and self.heavy else self.light_for
        back = not self.heavy and self.light_for > 8 and ear.drive > 0.72 and ear.beat and s.togo > 8
        if self.heavy and self.since > 28 and self.light_for > 6:
            self.heavy = False
        self.full = self.full + beats if ear.drive > 0.9 and f.energy > 0.3 else 0.0
        # Without a deck, or cued into the middle of a loud part, only the weight can say so
        phrase = f.track.phrase.kind if f.track and f.track.phrase else ""
        here = not self.heavy and self.full > 128 and ear.beat and not phrase
        fired = s.drop or back or here
        if fired:
            self.heavy, self.light_for, self.since = True, 0.0, 0.0
            self.count += 1
        return fired


def setup(cube):
    g = Place(cube)
    xyz = cube.xyz
    wide = 2.72 / SIDE
    axis = np.abs(xyz).argmin(axis=1)
    spot = np.clip(np.floor((xyz + 1.36) / wide), 0, SIDE - 1).astype(int)
    for k in range(3):  # across an edge there's only ever one tile
        off = axis != k
        spot[off, k] = np.where(xyz[off, k] > 0, SIDE - 1, 0)
    code = spot @ np.array([SIDE * SIDE, SIDE, 1])
    names, tile = np.unique(code, return_inverse=True)
    tile = tile.reshape(-1)
    where = np.stack((names // SIDE**2, names // SIDE % SIDE, names % SIDE), 1)
    a = np.take_along_axis(xyz, axis[:, None], 1)[:, 0]
    centre = -1.36 + wide * (np.take_along_axis(spot, axis[:, None], 1)[:, 0] + 0.5)
    u = (a - centre) / (wide / 2)  # -1 to 1 along the tile
    # Steps between tiles along the frame
    near = np.abs(where[:, None] - where[None]).sum(axis=2) == 1
    steps = np.where(near, 1, 99) * (1 - np.eye(len(names), dtype=int))
    for k in range(len(names)):
        steps = np.minimum(steps, steps[:, k:k + 1] + steps[k:k + 1])
    corners = [int(np.flatnonzero((where == np.array(c) * (SIDE - 1)).all(axis=1))[0])
               for c in ((1, 0, 1), (0, 0, 1), (1, 0, 0), (0, 1, 1))]
    outer = (np.abs(np.take_along_axis(xyz, ((axis + 1) % 3)[:, None], 1)[:, 0]) > 1.15)
    state = {"hero": Hero("voice", 220, 1200), "score": Score(), "weight": Weight(), "at": g, "tile": tile, "u": u,
             "steps": steps, "corners": corners, "outer": outer, "count": len(names), "where": where,
             "middle": -1.36 + wide * (where + 0.5), "bits": [np.flatnonzero(tile == k) for k in range(len(names))],
             "blasts": [], "fire": np.full(len(names), 99.0), "chain": 99.0, "part": -1, "hop": 0, "handglow": 0.0,
             "tag": 4, "last": 0}
    deal(state, cube.rng, 0)
    return state


def deal(st, rng, safe):
    """A new game: mines, the true numbers, and the order somebody careful would open them in."""
    n, steps = st["count"], st["steps"]
    st["safe"] = st["corners"][safe % 4]
    far = steps[st["safe"]]
    mines = np.zeros(n, bool)
    mines[rng.choice(np.flatnonzero(far > 1), 15, replace=False)] = True
    st["mines"] = mines
    st["number"] = np.minimum(4, ((steps <= 2) & mines[None]).sum(axis=1))
    st["order"] = np.argsort(far + rng.random(n) * 1.6)
    st["opened"], st["age"] = 0, np.full(n, 99.0)
    st["seen"] = np.zeros(n, bool)


def ticks(u, number, half=0.13):
    """One to four short bars across a tile."""
    first = -(number - 1) * 0.2
    k = np.clip(np.round((u - first) / 0.4), 0, np.maximum(number - 1, 0))
    return (np.abs(u - first - 0.4 * k) < half) & (number > 0)


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h, tile, u = st["hero"], st["tile"], st["u"]
    s = st["score"].follow(f, h)
    ear, w, rng = s.ear, st["weight"], f.cube.rng
    beats = f.dt / s.span
    launched = w.follow(f, s) or f.pad["wrong step"].pressed
    raging = w.heavy or st["chain"] < 12
    part = int(min(w.since, 900) // 32) if raging else -1
    fresh, st["part"] = part != st["part"], part
    if f.discontinuity:
        st["blasts"], st["chain"] = [], 99.0
        st["fire"][:] = 99.0
    if f.pad["new game"].pressed or (fresh and not raging):
        deal(st, rng, w.count)
    scene = (0, 1, 2, 1)[part % 4] if raging else -1
    calm = not raging and s.calm > 6
    tone_of = np.stack([c["tile"], c["one"], c["two"], c["three"], c["four"]])
    lum = np.zeros((g.n, 3), np.float32)
    bevel = u < -0.66
    side = np.abs(u)

    def go_off(starts):
        """Each tile burns when the chain gets to it, half a beat a tile. The first few go at once."""
        far = np.min([st["steps"][k] for k in starts], axis=0)
        st["fire"] = -(np.maximum(far - 3, 0) * 0.5 + 0.35 * rng.random(st["count"]) * (far > 3)) / f.knob["chain"]
        st["chain"] = 0.0

    if launched or (fresh and raging and scene == 0):
        deal(st, rng, w.count)
        far = st["steps"][st["safe"]]
        worst = np.argsort(-far)
        go_off([worst[0]] if w.count % 2 else [worst[0], worst[1 + int(np.argmax(st["steps"][worst[0]][worst[1:12]]))]])
        st["blasts"] = []
    st["chain"] += beats
    st["fire"] += beats
    st["age"] += beats
    home = st["steps"][st["safe"]] <= 1  # the corner nobody touches

    if not raging:
        # One careful tile a beat
        if ear.beat and not calm:
            if st["opened"] >= st["count"]:
                deal(st, rng, w.count)
            k = st["order"][st["opened"]]
            st["seen"][k], st["age"][k] = True, 0.0
            st["opened"] += 1
        seen, mine = st["seen"][tile], st["mines"][tile]
        new = np.exp(-st["age"] / 1.1)[tile]
        # The board is only drawn a little way ahead of what's been opened
        reach = st["steps"][st["safe"]] <= 3 + st["opened"] // 5
        blank = ~seen & reach[tile] & bevel
        if not calm:
            lum[blank] = c["tile"] * (0.34 * f.knob["board"])
            number = st["number"][tile]
            mark = seen & ~mine & ticks(u, number)
            lum[mark] = tone_of[number[mark]] * (0.62 + 0.38 * new[mark])[:, None]
            flash = seen & ~mine & (new > 0.45)  # the lid coming off
            lum[flash & (side > 0.80)] = c["tile"]
        else:
            low = blank & (g.y < -0.7)
            lum[low] = c["tile"] * 0.16
        flag = seen & mine & (side < np.where(st["outer"], 0.62, 0.22))
        wave = 0.55 + 0.45 * np.cos(2 * np.pi * (f.t / (8 * s.span) - g.around)) if calm else 0.6 + 0.4 * new
        lum += c["three"] * (flag * wave)[:, None]
    elif scene == 0:
        # The chain. A tile flares, then it's a square hole with a hot rim, then only the rim, cooling
        age = st["fire"][tile]
        lit, waits = age >= 0, age < 0
        lum[waits & bevel] = c["tile"] * 0.30
        core = lit & (age < 0.55) & (side < 0.72)
        rim = lit & (side > 0.60)
        cool = np.exp(-np.maximum(age, 0) / 5.0)
        lum[rim] = (c["blast"] * (0.12 + 0.95 * cool[rim])[:, None])
        fierce = rim & (age < 1.1)
        lum[fierce] = c["hot"]
        lum[core] = c["blast"]
        # Afterwards the kick keeps finding ones that hadn't gone off
        if ear.kick and st["chain"] > 9:
            st["fire"][rng.choice(st["count"], 5, replace=False)] = 0.0
    elif scene == 1:
        # Square blasts cut out of the board: black inside, a hot shell going outwards
        if (ear.snap or ear.kick and w.count % 2 == 0) and len(st["blasts"]) < 4:
            far = np.flatnonzero(st["steps"][st["safe"]] > 4)
            st["blasts"].append([0.0, st["middle"][rng.choice(far)]])
        board = bevel | (ticks(u, st["number"][tile], 0.07) & (st["part"] % 4 == 3))
        lum[board] = c["tile"] * 0.36
        for one in st["blasts"]:
            one[0] += beats
            size = 1.55 * (1 - np.exp(-one[0] / 0.9)) + 0.12
            d = np.abs(f.cube.xyz - one[1]).max(axis=1) - size
            fade = np.clip(1.25 - one[0] / 2.4, 0, 1)
            lum[d < 0] *= 1 - fade
            shell = np.abs(d) < 0.03 + 0.10 * fade
            lum[shell] = c["blast"] * fade
            if one[0] < 0.9:
                lum[np.abs(d) < 0.05] = c["hot"]
        st["blasts"] = [one for one in st["blasts"] if one[0] < 3]
    else:
        # Four, three, two, one on half the board, and then a ring of it goes
        if ear.beat:
            st["tag"] = st["tag"] - 1 if st["tag"] > 0 else 4
            if st["tag"] == 0:
                far = np.flatnonzero(st["steps"][st["safe"]] > 3)
                go_off([rng.choice(far), rng.choice(far)])
        if st["tag"] > 0:
            number = np.full(g.n, st["tag"])
            on = ticks(u, number, 0.13) & (st["where"].sum(axis=1)[tile] % 2 == st["tag"] % 2)
            lum[on] = tone_of[st["tag"]] * (0.7 + 0.3 * ear.thump)
        age = st["fire"][tile]
        rim = (age >= 0) & (side > 0.62)
        lum[rim] = np.maximum(lum[rim], c["blast"] * np.exp(-age[rim] / 1.1)[:, None])
        lum[rim & (age < 0.4)] = c["hot"]
    rgb += lum
    rgb *= s.light

    # --- the MC's hand
    level = h.level * h.shine
    st["handglow"] += (level - st["handglow"]) * (1 - np.exp(-f.dt / (0.03 if level > st["handglow"] else 0.18)))
    if h.note:
        st["hop"] += 1
    glow = st["handglow"] * s.hero_light
    if not raging:
        k = int(st["order"][min(st["opened"], st["count"] - 1)])
        if st["hop"] % 3:  # not sure: look at a neighbour, or the one after
            k = int(np.flatnonzero(st["steps"][k] == 1)[0]) if st["hop"] % 3 == 1 else int(st["order"][(st["opened"] + 1) % st["count"]])
        i = st["bits"][k]
        ring = side[i] > 0.58
        rgb[i] = 0
        rgb[i[ring]] = c["hand"] * max(0.30 * s.hero_light, min(1.0, glow * 1.1))
        rgb[i[~ring]] = c["hand"] * (0.55 * glow * (glow > 0.5))
        if calm and glow > 0.1:  # step away: squares opening out from it, one a syllable
            d = np.abs(f.cube.xyz - st["middle"][k]).max(axis=1)
            out = np.abs(d - 0.25 - 1.5 * min(1.0, h.since / (2.5 * s.span))) < 0.035
            rgb[out] = np.maximum(rgb[out], c["hand"] * (0.8 * glow))
    else:
        i = np.flatnonzero(home[tile])
        rgb[i] = 0
        ring = side[i] > 0.5 - 0.5 * min(1.0, glow)
        rgb[i[ring]] = c["safe"] * max(0.45 * s.hero_light, min(1.0, 0.45 + 0.6 * glow))
    np.clip(rgb, 0, 1, out=rgb)
