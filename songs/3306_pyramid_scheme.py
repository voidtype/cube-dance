"""Robbers inside the pyramid. The frame is courses of dark stone, and one paraffin-orange lamp creeps round
the front of it: it goes a few steps, stops, listens, and creeps on, lighting only the blocks beside it. Once a
bar a stone grates across behind it and shuts off the way back. With the drums the whole masonry works: each
kick drops a pair of courses, each snare drags the top and bottom rows of blocks sideways.
On the drop the lamp finds the last room, a hoard of gold and lapis blocks on every side. Then the roof slab
lets go. It comes down a notch a beat and the blocks under it are squashed flatter and brighter, until all the
gold is one thin line round the floor with the lamp racing in it, and jets of it burst up the front posts.
Next the side wall does the same towards one front post, then roof and floor close on a belt."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "06 Pyramid Scheme", "artist": "", "bpm": 128.0, "seconds": 210}
SWATCHES = {"lamp": "#ff6a0c", "flame": "#ffd9a0", "gold": "#ffb21c", "lapis": "#1236ff", "stone": "#a8481c"}
KNOBS = {"hoard": Knob(1.0, 0.2, 1.4), "lamp": Knob(1.0, 0.2, 1.4)}
PADS = {"slab": Pad("fire", "gold")}
ROWS = 8


class Slam:
    """Hears the real drop: the bass drops out for a beat or more, then all the weight lands at once."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.low = self.full = self.mean = self.gap = 0.0
        self.since, self.count, self.hit = 999.0, 0, False

    def hear(self, f, span):
        beats = f.dt / span
        self.since, self.hit = min(999.0, self.since + beats), False
        wave = f.audio.wave
        if wave is None or len(wave) < 64 or f.dt <= 0:
            return self
        mono = np.asarray(wave, np.float32).mean(axis=1)
        total = np.cumsum(mono)
        loud, low = float(mono.std()), float(((total[26:] - total[:-26]) / 26).std())
        self.low = max(low, self.low * np.exp(-f.dt / 0.12))
        self.full = max(self.low, self.full * np.exp(-f.dt / 60), 1e-3)
        if self.gap > 1.3 and self.low > 0.6 * self.full and loud > 1.3 * self.mean and self.since > 6 and self.mean > 0.02:
            self.hit, self.since, self.count = True, 0.0, self.count + 1
        self.gap = self.gap + beats if self.low < 0.42 * self.full else 0.0
        self.mean += (loud - self.mean) * (1 - np.exp(-f.dt / 5))
        return self


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    front = z > 0.75
    # Distance round the front face: floor to the left, up, roof to the right, down. One side is 1.
    sides = np.stack((np.abs(y + 1), np.abs(x + 1), np.abs(y - 1), np.abs(x - 1)))
    nearest = sides.argmin(axis=0)
    ring = np.choose(nearest, ((1 - x) / 2, 1 + (y + 1) / 2, 2 + (x + 1) / 2, 3 + (1 - y) / 2))
    facing = np.abs(z) > np.abs(x)
    for name in ("x", "y", "z", "up"):
        setattr(at, name, getattr(at, name).astype(np.float32))
    return {
        "hero": Hero("stab", 250, 1800), "score": Score(), "slam": Slam(), "at": at, "front": front.astype(np.float32),
        "ring": ring.astype(np.float32), "row": np.minimum((at.up * ROWS).astype(int), ROWS - 1),
        "u": np.where(facing, x, z).astype(np.float32), "face": np.where(facing, z > 0, 2 + (x > 0)).astype(np.int32),
        "seam": at.up * ROWS % 1.0 > 0.14, "brick": (0.27 * (np.minimum((at.up * ROWS).astype(int), ROWS - 1) % 2) + 20).astype(np.float32),
        "odds": cube.rng.random(4096).astype(np.float32),
        "shift": np.zeros(ROWS, np.float32), "goal": np.zeros(ROWS), "drag": np.zeros(ROWS), "fall": np.zeros(ROWS),
        "clock": 0.0, "lamp": 0.4, "lamp_to": 0.4, "shut": 0.0, "shut_to": 0.0, "grate": 0.0, "bar": 0,
        "room": 0.0, "found": 0.0, "open": 1.0, "thud": 0.0, "glint": 0, "jet": 9.0, "stab": 0.0, "heavy": 0.0, "weight": 0.0, "loud": False,
    }


def render(f, rgb):
    v, c, k = f.state, f.colour, f.knob
    g, h, dt = v["at"], v["hero"], f.dt
    s = v["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        v["slam"].clear()
    slam = v["slam"].hear(f, s.span)
    known = f.track is not None and bool(f.track.phrase)
    landed = slam.hit or known and s.drop and slam.since > 16
    since, drops = min(slam.since, s.since if known else 999.0), slam.count + (s.drops if known else 0)
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        v.update(clock=0.0, bar=0, room=0.0, found=0.0, open=1.0, jet=9.0, heavy=0.0)
        v["fall"][:] = v["drag"][:] = 0

    def ease(name, to, up, down=None):
        v[name] += (to - v[name]) * (1 - np.exp(-beats / (up if to > v[name] else down or up)))

    # --- the time, in beats, pulled gently on to the ones that are heard
    v["clock"] += beats
    if ear.beat:
        v["clock"] += 0.5 * (round(v["clock"]) - v["clock"])
    # The last room is only for the full weight of the song. Its middle stretch goes back to the passage.
    ease("weight", s.drive, 3.0)
    was, v["loud"] = v["loud"], v["weight"] > (0.84 if v["loud"] else 0.93)
    event = landed or f.pad["slab"].pressed or v["loud"] and not was and since > 16 and drops > 0
    v["heavy"] = v["heavy"] + beats if s.drive > 0.8 else max(0.0, v["heavy"] - 2 * beats)
    if event:
        v["clock"], v["found"], v["room"], v["bar"] = 0.0, 1.0, 1.0, -1
    inside = (s.drive > 0.5 or since < 16) and (since < 16 or v["loud"] and (drops > 0 or v["heavy"] > 40))
    ease("room", float(inside), 0.6, 2.0)
    room, drive = v["room"], s.drive
    clock = v["clock"]
    v["found"] *= np.exp(-beats / 1.2)
    v["thud"] = 1.0 if ear.beat or ear.kick else v["thud"] * np.exp(-beats / 0.45)
    v["stab"] = 1.0 if h.note else v["stab"] * np.exp(-beats / 0.5)
    v["jet"] += beats

    # --- stones: courses that thud, and rows that are dragged sideways
    v["fall"] *= np.exp(-beats / 0.8)
    v["drag"] *= np.exp(-beats / 0.9)
    v["shift"] += (v["goal"] - v["shift"]) * (1 - np.exp(-beats / 0.22))
    if ear.beat:
        n = ear.beats
        v["fall"][[(5 * n) % ROWS, (5 * n + 4) % ROWS]] = 1.0
        v["glint"] += 1
    if ear.snap:
        way = 1 if ear.beats % 4 < 2 else -1
        for row in (0, ROWS - 1, 1 + ear.beats % 6):
            v["goal"][row] += 0.27 * way * (1 if row else -1)
            v["drag"][row] = 1.0
    row = v["row"]
    along = (v["u"] + v["shift"].astype(np.float32)[row] + v["brick"]) * np.float32(1 / 0.54)
    block = along.astype(np.int32)
    joint = (along - block > 0.14) & v["seam"]
    odds = v["odds"][(block * 37 + row * 11 + v["face"] * 101) & 4095]
    stone = joint * (0.45 + 0.55 * odds)

    # --- the lamp creeps, stops, listens. Each bar the way back is shut
    bar = int(clock // 4)
    if bar != v["bar"]:
        v["bar"] = bar
        v["shut_to"] = v["lamp_to"] - 0.35
        v["grate"] = 1.0
    creeping = clock % 4 < 2.2 or drive > 0.5
    v["lamp_to"] += beats * (0.55 * room + (1 - room) * creeping * (0.10 + 0.13 * drive))
    v["lamp"] += (v["lamp_to"] + 0.012 * np.sin(1.9 * clock) - v["lamp"]) * (1 - np.exp(-beats / 0.3))
    v["shut"] += (v["shut_to"] - v["shut"]) * (1 - np.exp(-beats / 0.15))
    v["grate"] *= np.exp(-beats / 0.6)
    ahead = (v["ring"] - v["lamp"] + 2) % 4 - 2
    gone = np.clip(v["lamp"] - v["shut"], 0.2, 1.7)

    ink = {name: np.zeros(g.n, np.float32) for name in ("lamp", "flame", "gold", "lapis", "stone")}
    dark = 1 - room
    if dark > 0.01:
        # the pool of light on the blocks beside the lamp, and the passage behind up to the stone
        reach = 0.34 + 0.16 * drive + 0.05 * h.level
        pool = np.clip((reach - np.abs(ahead)) / 0.05, 0, 1) * np.clip(1.15 - np.abs(ahead) / (1.4 * reach), 0, 1)
        behind = (ahead < 0) & (ahead > -gone)
        door = np.abs(ahead + gone) < 0.07
        front = v["front"] * alive * dark
        ink["lamp"] += (front * (0.95 * pool * (0.35 + 0.65 * joint) + 0.42 * behind * stone))
        ink["lapis"] += (front * door * (0.35 + 0.9 * v["grate"]))
        # the working masonry, on every side while the drums play
        pulled = v["drag"][row]
        thud = v["fall"][row] * np.clip(1 - 2.5 * pulled, 0, 1) * (0.45 + 0.55 * v["front"])
        ink["stone"] += (thud * stone * drive * dark * alive * 1.1)
        ink["lapis"] += (pulled * stone * drive * dark * alive * (0.5 + 0.5 * v["front"]))
        # and a course that stays warm with the bass, climbing one row a bar
        ink["stone"] += ((np.abs(row - bar % ROWS) < 2) * (pulled < 0.2) * stone * drive * dark * alive * (0.25 + 0.5 * ear.rumble))

    if room > 0.01:
        # --- the hoard, and the slab that squeezes it: 12 beats down, 3 held, then it springs open
        turn = clock % 16
        step = min(np.floor(turn) + min(1.0, 3.5 * (turn % 1)), 12)
        goal = 1.0 if turn > 15 else max(0.09, 1.0 - 0.0758 * step)
        ease("open", goal, 0.18, 0.08)
        gap, act = v["open"], int(clock // 32) % 3
        if act == 0:
            deep = g.up
        elif act == 1:  # the side wall, towards one front post and then the other
            deep = (1 + g.x * (1 if clock % 32 < 16 else -1)) / 2
            deep = np.maximum(deep, 0.55 * (1 - g.z) / 2)
        else:  # roof and floor together, on to a belt
            deep = np.abs(g.y) * 0.98
        within = deep < gap
        layer = np.minimum((deep / gap * 5).astype(int), 5)  # the blocks are squashed with the room
        flat = (deep / gap * 5 % 1.0 > 0.16) | (gap < 0.2)
        pick = v["odds"][(block * 53 + layer * 17 + v["face"] * 211 + act * 7) & 4095]
        spark = v["odds"][(block * 29 + layer * 71 + v["face"] * 13 + v["glint"] * 5) & 4095] > 0.80
        press = 1 - gap
        full = room * alive * k["hoard"]
        jewel = (within & flat & (along - block > 0.10)) * full
        blue = pick < 0.36
        some = pick < 0.74 + 0.4 * press
        power = 0.50 + 0.45 * press + 0.20 * v["thud"]
        ink["gold"] += (jewel * (some & ~blue) * power)
        ink["lapis"] += (jewel * blue * (0.75 + 0.35 * v["thud"]))
        ink["flame"] += (jewel * spark * (0.25 + 0.55 * ear.crack))
        # the slab: a hard bright lip, and the stone above it answering each kick
        lip = (deep >= gap) & (deep < gap + 0.055)
        ink["flame"] += (lip * full * (0.35 + 0.65 * v["thud"]))
        ink["stone"] += ((deep > gap + 0.10) & (deep < gap + 0.42)) * (stone * full * (0.04 + 0.7 * v["thud"]))
        # nothing left but a line: the gold bursts up the front posts on every kick
        if gap < 0.22 and turn > 10:
            if ear.beat or ear.kick:
                v["jet"] = 0.0
            rise = min(1.0, 2.4 * v["jet"])
            high = np.abs(g.y) if act == 2 else g.up if act == 0 else np.abs(g.x * 0.5 + 0.5 - (clock % 32 >= 16))
            jet = (high < rise) & (high > rise - 0.55 + 0.4 * v["jet"]) & (g.z > 0.7)
            ink["gold"] += (jet * full * max(0.0, 1 - 0.8 * v["jet"]))
        # a stab from the synth lights the lapis in the corners of the front
        ink["lapis"] += (g.corner * v["front"] * v["stab"] * full * 0.8)

    if v["found"] > 0.02:  # the lamp's light runs out over the treasure from where it stands
        spread = (1 - v["found"]) * 5
        rim = np.abs(np.abs(ahead) + (1 - g.z) * 1.2 - spread) < 0.22
        ink["flame"] += (rim * v["found"] * alive)
    for name, amount in ink.items():
        rgb += amount[:, None] * c[name]
    # The bass has gone and something is about to land: only the lamp is left, listening
    rgb *= s.light * (1 - 0.88 * np.clip((slam.gap - 0.9) / 0.5, 0, 1) * (drops > 0 or drive > 0.3 or v["weight"] > 0.3))

    # --- the lamp itself, with a shadow round it so it stands out in the gold
    size = 0.075 + 0.05 * room + 0.02 * h.level
    near = v["front"] * np.clip((size * 2.6 - np.abs(ahead)) / 0.03, 0, 1) * room
    rgb *= (1 - 0.9 * near * alive)[:, None]
    core = v["front"] * np.clip((size - np.abs(ahead)) / 0.03, 0, 1) * alive * k["lamp"] * s.hero_light
    rgb += (c["flame"] * 0.12 + c["lamp"] * 1.0) * (core * (0.8 + 0.4 * h.level))[:, None]
    f.light("slab", c["gold"], 0.2 + 0.8 * v["thud"])
