"""Bathing the cat. A white enamel tub with an inch of pale blue waits on the floor, and above it the cat has turned
itself into a star: four stiff legs braced against four posts, white claws out, two lime eyes on the crowd. The
synth pushes from above in cobalt, the cat drops a notch and scrabbles back up, and a snare is three white claw
marks slashed across the front. Now and then it gets loose and tears round every edge. When the weight comes back
after the quiet part it goes in: a bar of nothing but foam, then two soaked streaks with furious eyes. When the
song only steps up, the streaks burst out of the middle of the tub first, and the foam comes after.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Kicking & Screaming", "artist": "The Presets", "bpm": 128.98, "seconds": 344}
SWATCHES = {"enamel": "#e8f2ff", "water": "#4fb4ff", "push": "#1b3cff", "fur": "#4a3a78", "lime": "#a4ff00", "foam": "#d4ecff"}
# A way round every edge that is hardly ever off the front. Corners are numbered x, y, z: 3 is top left, 7 top right.
TOUR = (3, 7, 5, 1, 3, 7, 6, 4, 5, 1, 0, 2, 3)
LEGS = len(TOUR) - 1
FULL = 999.0


class Weight:
    """Hears the first hard kick after a thin stretch, and the song stepping up while it's already going."""
    def __init__(self):
        self.full = 1e-3
        self.clear()

    def clear(self):
        self.usual, self.thin, self.quick, self.slow, self.heard, self.rest = 1.0, 0.0, 0.0, 0.0, 0.0, 99.0
        self.lands = self.steps = False

    def hear(self, wave, ear, dt, beats):
        self.lands = self.steps = False
        if wave is None or len(wave) < 64 or dt <= 0:
            return
        mono = np.asarray(wave).mean(axis=1)
        spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 1024)) / len(mono)
        low, loud = float(np.sqrt(np.square(spec[7:28]).sum())), float(np.sqrt(np.square(mono).mean()))
        self.full = max(low, self.full * np.exp(-dt / 900))
        self.heard, self.rest = self.heard + beats, self.rest + beats
        self.usual += (ear.drive - self.usual) * (1 - np.exp(-beats / 6))
        self.quick += (loud - self.quick) * (1 - np.exp(-beats / 2))
        self.slow += (loud - self.slow) * (1 - np.exp(-beats / (20 if self.heard > 20 else 3)))
        if self.usual < 0.7:
            self.thin += beats
        if self.thin > 6 and (low > 0.83 * self.full and low > 0.1 or self.usual > 0.85):
            self.lands, self.thin, self.rest = True, 0.0, 0.0
        elif self.usual > 0.85:
            self.thin = 0.0
            if self.heard > 24 and self.rest > 32 and ear.beat and self.quick > 1.17 * self.slow:
                self.steps, self.rest = True, 0.0


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32) / 1.3
    at = Place(cube)
    rng = cube.rng
    blobs = cube.xyz[rng.integers(0, cube.n, 60)] / 1.3  # bubbles sit on the frame, big and small
    size = rng.uniform(0.24, 0.72, 60)
    foam = (np.linalg.norm(cube.xyz[:, None] / 1.3 - blobs[None], axis=2) / size).min(axis=1)
    slashes = []
    for tilt in (0.75, -0.75, 1.9, -1.9):  # three claws, four ways to swipe
        line = (x + tilt * y) / np.hypot(1, tilt) + 0.12 * z
        slashes.append((np.abs(line) < 0.11) | (np.abs(np.abs(line) - 0.40) < 0.11))
    front = np.where(z > 0.75, 1.0, np.where(z > -0.75, 0.55, 0.12)).astype(np.float32)
    legs = np.flatnonzero((np.abs(x) > 0.68) & (z > 0.68))  # the two posts the crowd sees
    tub = np.flatnonzero((y < -0.68) & (z > -0.75))
    return {"hero": Hero("bass", 60, 420), "score": Score(), "x": x, "y": y, "z": z,
            "front": front,
            "post": legs, "py": y[legs], "pfuzz": at.grain[legs], "pf": front[legs],
            "tub": tub, "tx": np.abs(x[tub]), "tf": front[tub], "wave": (7 * x[tub], 5 * z[tub]), "paint": np.zeros((cube.n, 5), np.float32),
            "tail": np.flatnonzero((y > 0.68) & (z <= 0.75) & (z > -0.75)), "eye": np.flatnonzero((y > 0.68) & (z > 0.75)),
            "foam": foam.astype(np.float32), "slashes": [v.astype(np.float32) for v in slashes],
            "swipe": (x * 0.5 + 0.5).astype(np.float32), "fuzz": at.grain,
            "legs": [cube.route(a, b) for a, b in zip(TOUR[:-1], TOUR[1:])],
            "h": 0.45, "press": 0.0, "slash": 9.0, "which": 0, "run": 0.0, "splash": 0.0, "wag": 0.0, "scene": 0.0, "blink": 0.0,
            "beats": 0.0,
            "since": FULL, "dives": 0, "dim": 1.0, "first": False, "weight": Weight()}


def streak(st, rgb, c, head, long, bright, eyes):
    """A wet cat going flat out: eyes first, a ribbed body, then the scratches it leaves."""
    first, reach = int(np.floor(head)), long + 1.6
    for leg in range(first - int(reach) - 1, first + 1):
        idx, along = st["legs"][leg % LEGS]
        a, b = np.searchsorted(along, (head - leg - reach, head - leg + 0.02))  # only the lights it's near
        if a >= b:
            continue
        idx, along = idx[a:b], along[a:b]
        gap = head - leg - along  # edges since the head went by
        rib = (gap > 0.20) & (gap < long) & (np.sin(26 * gap) > -0.75)
        torn = (gap >= long) & (np.sin(50 * along) > 0.3)
        eye = gap <= 0.20
        rgb[idx] = (rgb[idx] * np.where(gap < long, 1 - 0.95 * min(1.0, bright), 1.0)[:, None] + c["water"] * (rib * bright)[:, None]
                    + c["lime"] * (eye * bright * eyes)[:, None]
                    + c["enamel"] * (torn * np.clip(1 - (gap - long) / 1.6, 0, 1) * bright * 0.7)[:, None])


def render(f, rgb):
    st, c = f.state, f.colour
    h, x, y, front, post, py, pf = st["hero"], st["x"], st["y"], st["front"], st["post"], st["py"], st["pf"]
    paint = st["paint"]  # how much enamel, water, push, fur and foam there is on each light
    paint[:] = 0
    s = st["score"].follow(f, h)
    ear = s.ear
    if f.discontinuity:
        st["slash"], st["since"], st["dives"] = 9.0, FULL, 0
        st["weight"].clear()
    beats = float(f.dt / s.span)
    alive, drive = min(1.0, 3 * float(f.energy)), float(max(s.drive, ear.drive if s.opened >= 8 else 0))
    decay = lambda n: float(np.exp(-beats / n))
    st["beats"] += beats

    # In it goes on the first hard kick after the thin part. If the song only steps up, it bolts first.
    low = st["weight"]
    low.hear(f.audio.wave, ear, f.dt, beats)
    st["since"] = min(FULL, st["since"] + beats)
    if low.lands or (low.steps or s.drop) and st["since"] > 24:
        st["first"] = not low.lands or st["dives"] % 2 == 1  # streaks first, foam second
        st["since"], st["dives"], st["dim"], st["splash"] = 0.0, st["dives"] + 1, 1.0, 1.0
        st["run"] = LEGS * 10.0 + 2.5  # both start in the middle of the tub, at the front
    since, dives = st["since"], st["dives"]
    if since < 16:
        drive = 1.0
    quiet = low.thin > 3 and since > 8
    st["dim"] += ((0.3 if quiet else 1.0) - st["dim"]) * (1 - decay(1.0))

    # Which game it is: holding on, holding on harder, loose, back in with bubbles
    act = (ear.beats // 32) % 4 if not dives else 2 + int(since // 32) % 4  # 2 3 4 5 after the drop
    bath = since - 8 if st["first"] else since
    plunge = float(np.clip((8 - bath) / 5, 0, 1)) if dives and bath >= 0 else 0.0
    loose = drive * (act in (2, 4)) if not dives else drive * (act in (2, 3, 5))
    if dives and since < 16:
        loose = float(st["first"] or since > 3)
    st["scene"] = 1.0 if dives and st["first"] and since < 1 else st["scene"] + (float(loose) - st["scene"]) * (1 - decay(0.4))
    loose = st["scene"]
    hold = (1 - loose) * (1 - plunge)

    # --- the tub, and an inch of water that jumps up the posts on the kick ------------------------
    st["splash"] = 1.0 if ear.kick else st["splash"] * decay(0.5)
    wet = st["splash"] * drive
    tub, tx = st["tub"], st["tx"]
    tank = st["tf"] * alive
    rim = tx > 0.82 + 0.1 * (1 - wet)
    paint[tub, 0] = tank * rim * (0.28 + 0.6 * wet) * (1 - 0.6 * loose)
    slop = np.sin(st["wave"][0] + 3 * st["beats"]) + np.sin(st["wave"][1] - 4 * st["beats"]) > 0.3
    paint[tub, 1] = tank * slop * ~rim * (0.45 + 0.4 * wet)
    splash = (py > -0.68) & (py < -0.68 + 0.55 * wet) & (st["pfuzz"] > 0.45)
    paint[post, 1] += splash * pf * alive * 0.9

    # --- three claws across the front on the snare --------------------------------------------------
    st["slash"] += beats
    if ear.snap and drive > 0.35:
        st["slash"], st["which"] = 0.0, st["which"] + 1
    if st["slash"] < 1.6:
        n = st["which"] % 4
        cut = np.clip((st["slash"] * 6 - (st["swipe"] if n % 2 else 1 - st["swipe"])) * 10, 0, 1)
        paint[:, 0] += st["slashes"][n] * (y > -0.68) * cut * front * ((1 - st["slash"] / 1.6) ** 1.3 * drive * alive)

    # --- the push from above, and the cat that won't go down -----------------------------------------
    if h.note:
        st["press"] = 1.0
        st["h"] = max(-0.40, st["h"] - 0.20)
    st["press"] *= decay(0.7)
    st["h"] = min(0.62, st["h"] + beats * (0.22 + 0.10 * (act == 1)))
    level = st["h"] + 0.03 * float(np.sin(23 * st["beats"])) * drive  # scrabbling
    if hold > 0.01:
        push = max(st["press"], 0.5 * float(h.level)) * hold * alive
        above = (py > level + 0.42) & (np.sin(20 * (py + 0.8 * st["beats"])) > -0.3 + 0.7 * (1 - st["press"]))
        paint[post, 2] += above * pf * (push * (0.35 + 0.65 * drive))
        paw = (py > level - 0.48) & (py < level)
        paint[post, 3] += paw * pf * (hold * alive * 2.1)
        claws = (py > level) & (py < level + 0.40) & ((py - level) % 0.14 < 0.095)
        paint[post, 0] += claws * pf * (hold * alive)
        # its tail, a bottle brush along the roof
        st["wag"] += beats * (0.25 + 0.5 * drive)
        tip, tail = 0.75 * float(np.sin(np.pi * st["wag"])), st["tail"]
        brush = np.abs(x[tail] - tip) + 0.25 * st["fuzz"][tail] < 0.28 + 0.10 * st["press"]
        paint[tail, 3] += brush * (hold * alive * 1.8)

    # --- foam: hard round bubbles ------------------------------------------------------------------------
    grow = plunge * (0.75 + 0.35 * ear.thump)
    if act in (3, 4) and drive > 0.3:
        grow = max(grow, 0.27 * drive * (0.7 + 0.5 * ear.thump))
    if grow > 0.05:
        bubble = np.clip(((1.15 + 0.75 * plunge) * grow - st["foam"]) * 9, 0, 1) * np.where(st["foam"] < 0.5 * grow, 0.55, 1.0)
        paint[:, 4] = bubble * front * (alive * (1 + 0.3 * plunge) * (0.55 + 0.45 * plunge))
    if loose > 0.02:  # the hands that nearly had it: the synth shoves at the top corners
        paint[post, 2] += (py > 1.0 - 0.75 * st["press"]) * pf * (st["press"] * loose * alive * 0.9)
    rgb += paint @ np.stack([c[name] for name in ("enamel", "water", "push", "fur", "foam")])

    # --- loose ------------------------------------------------------------------------------------------
    st["run"] = (st["run"] + beats * (0.85 + 0.55 * ear.thump + 0.6 * max(0.0, 1 - since / 4) * st["first"])) % (LEGS * 50)
    if loose > 0.02:
        glare = 0.75 + 0.6 * float(h.level)
        streak(st, rgb, c, st["run"], 1.6, loose * alive, glare)
        if dives or drive > 0.5:
            streak(st, rgb, c, st["run"] + LEGS / 2, 1.6, loose * alive, glare)

    # In the quiet part all but the cat goes dark
    rgb *= float(s.light) * (0.25 + 0.75 * drive) * st["dim"]

    # --- two lime eyes, always on the crowd, wide when it's pushed ----------------------------------------
    st["blink"] = st["blink"] - beats if st["blink"] > -15 else 0.4
    if st["blink"] <= 0 or drive > 0.5:
        look = 0.10 * float(np.sin(0.4 * st["beats"])) * hold
        wide = 0.09 + 0.10 * max(st["press"], 0.4 * float(h.level))
        wide += 0.04 * drive
        brow = st["eye"]
        eyes = (np.abs(np.abs(x[brow] - look) - 0.42) < wide) * (hold * alive * float(s.hero_light))
        rgb[brow] = rgb[brow] * (1 - 0.9 * eyes)[:, None] + c["lime"] * eyes[:, None]
