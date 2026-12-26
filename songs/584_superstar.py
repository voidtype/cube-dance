"""A star's dressing-room mirror. Sixteen warm round bulbs frame only the front face, and each synth stab
makes one of them flare and blow, while behind the glass the ego swells: a fat magenta outline creeping
from the middle of every other edge towards the corners. The drop kicks the mirror away: the whole
frame slams on in magenta with white-gold boxes in every corner, then for eight bars that light jumps from face to
face on the kick, leaving the last one glowing. A breakdown is only the little gold bulbs again, and they go out for
a beat before the weight comes back. After the first eight bars the bulbs are
suddenly enormous, eight glass globes with burning filaments on the far face, popping like flashguns on the
stabs, and a slab of magenta struts out from between them, one hip-swinging step a beat, to strike a pose
in the front frame, trailing a long dark cape. Every eight bars the star turns to another side of the cube. In the second drop it's a
hall of mirrors: globes at both ends and two stars strutting at each other. In the third they cross like
a catwalk corner, one to the front and one to the side.
"""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Superstar", "artist": "Knife Party", "bpm": 128, "seconds": 255}
SWATCHES = {"bulb": "#ff9a3c", "flash": "#fff0d8", "star": "#ff0a8c", "shade": "#7a0060"}
KNOBS = {"bulbs": Knob(1.0, 0.0, 1.4), "ego": Knob(1.0, 0.0, 1.5)}
PADS = {"flashgun": Pad("fire", "flash"), "strut": Pad("hold", "star")}
R = 1.29
SMALL, BIG = 16, 8
SHARE = 0.20
ORDER = (0, 3, 0, 3, 1, 0, 3, 2)  # the faces it jumps to, mostly the two out front


def _ring(count, turn):
    """Points round one upright face, in order. turn 0 is the front, then left, back, right."""
    out = []
    for i in range(count):
        w = 4 * (i + (0.5 if count == SMALL else 0)) / count
        k, u = int(w), 2 * (w % 1) - 1
        a, b = ((u, 1), (1, -u), (-u, -1), (-1, u))[k]
        out.append(((a, b, 1), (-1, b, a), (-a, b, -1), (1, b, -a))[turn])
    return np.array(out, np.float32) * R


def _nearest(xyz, points):
    gap = np.linalg.norm(xyz[:, None] - points[None], axis=2)
    which = gap.argmin(axis=1)
    return which, gap[np.arange(len(xyz)), which].astype(np.float32)


def setup(cube):
    xyz = cube.xyz.astype(np.float32)
    gap = np.linalg.norm(xyz[:, None] - cube.corner_xyz[None], axis=2).min(axis=1)
    order = cube.rng.permutation(SMALL)
    return {"hero": Hero("stab", 320, 1900), "score": Score(), "floor": Floor(), "place": 0.0, "xyz": xyz,
            "small": _nearest(xyz, _ring(SMALL, 0)), "big": [_nearest(xyz, _ring(BIG, t)) for t in range(4)],
            "box": np.flatnonzero(cube.corners), "faces": [np.flatnonzero(d > 1.0) for d in (xyz[:, 2], -xyz[:, 0], -xyz[:, 2], xyz[:, 0])],
            "glow": np.zeros(4), "turn": 0, "off": 0.0, "hush": 0.0, "behind": xyz[:, 2] < 1.1, "mid": (1.3 - gap).astype(np.float32),  # 0 half way along an edge
            "order": order, "blown": 0, "life": np.zeros(SMALL), "pop": np.zeros(SMALL), "gun": np.zeros(BIG),
            "ego": 0.0, "shot": 0, "step": 0, "stride": 9.0, "kicked": 0.0, "was": False, "relit": 0.0}


class Floor:
    """Whether the bottom end is really there. This song switches it off and on like a light."""

    def __init__(self):
        self.full = self.most = 0.0
        self.count = 0
        self.jump()

    def jump(self):
        """The music was moved: forget the moment, but not how heavy the song gets."""
        self.low = self.heard = self.steady = self.share = 0.0
        self.quiet = 9.0
        self.on = self.hit = False

    def hear(self, f, beats, drive):
        wave, self.hit = f.audio.wave, False
        if beats <= 0:
            return self
        now, loud = 0.35 * f.audio.bass, 0.0
        if wave is not None and len(wave) >= 64:
            mono = np.asarray(wave).mean(axis=1)
            part = np.fft.rfft(mono * np.hanning(len(mono)))[1:6]
            now = float(np.sqrt(np.square(np.abs(part)).sum())) / len(mono)
            loud = float(np.sqrt(np.square(mono).mean()))
        self.low += (now - self.low) * (1 - np.exp(-f.dt / (0.03 if now > self.low else 0.15)))
        self.heard += beats * (f.energy > 0.05)
        # In a drop the bottom end is most of the sound, in a build-up it isn't, however loud
        self.share += ((self.low / max(loud, 0.02) if loud else 0.3) - self.share) * (1 - np.exp(-f.dt / 0.10))
        need = 0.62 * self.full if self.full else 1.55 * self.most
        weight = self.low > max(need, 0.02) and self.heard > (4 if self.full else 20) and self.share > SHARE
        self.steady = self.steady + beats if drive > 0.8 and self.share > SHARE else 0.0
        self.quiet = 0.0 if self.low > 0.45 * self.full else self.quiet + beats
        if not self.on and (weight or self.steady > 10):
            self.on = self.hit = True
            self.count += 1
        elif self.on and self.quiet > (1.2 if drive < 0.3 else 3):
            self.on = False
        if self.low > self.most:  # the loudest so far, learnt slowly so a drop stands out from it
            self.most += (self.low - self.most) * (1 - np.exp(-f.dt / 0.6))
        if self.on:
            self.quiet = min(self.quiet, 3.0)
            self.full = max(self.full * np.exp(-beats / 400), self.low)
        return self


def _globes(m, c, rgb, side, light, turn):
    """The enormous bulbs: a glass outline and a filament inside."""
    which, gap = m["big"][side]
    gun = m["gun"][(which + turn) % BIG]
    glass = np.clip(1.5 - np.abs(gap - 0.36) / 0.045, 0, 1) * (0.5 + 0.5 * gun)
    wire = np.clip(1.4 - gap / 0.10, 0, 1) * (0.45 + 0.55 * gun)
    full = (gap < 0.34) * gun ** 1.5
    rgb += (light * np.maximum(glass, 0.6 * full))[:, None] * c["bulb"]
    rgb += (light * np.maximum(wire * (0.4 + 0.6 * gun), 0.55 * full))[:, None] * c["flash"]


def _star(m, c, rgb, facing, depth, sway, light):
    """The strutting outline: a leaning slab, solid, with darker edges trailing behind it."""
    way = np.array(((0, 0, 1), (-1, 0, 0), (0, 0, -1), (1, 0, 0))[facing], np.float32)
    flat = m["xyz"] @ way  # towards the way it faces
    side = m["xyz"] @ np.array([way[2], 0, -way[0]], np.float32)
    d = flat - depth - sway * (0.20 * side + 0.16 * m["xyz"][:, 1])  # one shoulder and one hip forward
    body = np.clip(0.5 - (np.abs(d) - 0.32) / 0.04, 0, 1)
    cape = (d < -0.32) * (0.35 + 0.65 * np.clip(1 + (d + 0.32) / 1.2, 0, 1)) * (flat > -1.12)
    rgb *= 1 - 0.85 * (body * min(1.0, light))[:, None]
    rgb += (light * body)[:, None] * c["star"] + (0.55 * light * cape)[:, None] * c["shade"]


def render(f, rgb):
    m, c, k = f.state, f.colour, f.knob
    h = m["hero"]
    s = m["score"].follow(f, h)
    beats = f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        m["floor"].jump()
    floor = m["floor"].hear(f, beats, s.ear.drive)
    strut = floor.on or f.pad["strut"].active
    show = (floor.count - 1) % 3  # alone, the hall of mirrors, the catwalk corner
    if f.discontinuity:
        m["life"][:], m["ego"], m["blown"] = 0, 0.0, 0
    m["kicked"] += beats
    m["pop"] *= np.exp(-beats / 0.35)
    m["gun"] *= np.exp(-beats / 0.5)
    m["stride"] += beats
    stab = h.note or f.pad["flashgun"].pressed
    if strut and not m["was"]:
        m["kicked"], m["step"], m["stride"], m["place"] = 0.0, 3, 0.0, 0.0  # he lands in his pose
        m["gun"][:] = 1.0
        m["glow"][:], m["turn"] = 1.0, 0
    if m["was"] and not strut:  # a fresh set of bulbs, screwed in one at a time
        m["blown"], m["ego"], m["relit"] = 0, 0.0, 0.0
        m["life"][:] = 0
        m["off"] = floor.quiet
    m["was"] = strut

    if not strut:
        # Alone at the mirror
        m["relit"] += beats
        m["off"] += beats
        # Dark for the last beat: when four bars of breakdown are up, or a loud build-up loses its bottom end
        m["hush"] = m["hush"] + beats if s.ear.rumble < 0.08 and f.energy > 0.75 else 0.0
        dark = 0.06 if floor.count and (14.5 < m["off"] < 17 or m["hush"] > 0.9) else 1.0
        for i in np.flatnonzero(m["life"] == 0)[:0 if f.energy < 0.03 else SMALL]:
            if m["relit"] * 2 > i:
                m["life"][i], m["pop"][i] = 1.0, 0.5
        grow = 1 / 40 if floor.count == 0 else 1 / 100
        m["ego"] = min(1.0, m["ego"] + beats * grow * (f.energy > 0.05))
        if s.togo < 16:
            m["ego"] = max(m["ego"], 1 - s.togo / 40)
        if stab and m["relit"] > (8 if floor.count == 0 else 2):
            i = m["order"][m["shot"] % SMALL]
            m["shot"] += 1
            m["pop"][i] = 1.0
            # They blow as fast as the ego lets them; the last two hang on
            if floor.count == 0 and m["blown"] < m["ego"] * 15 and m["life"][i] > 0:
                m["life"][i], m["blown"] = -1.0, m["blown"] + 1
        away = 1.0 if floor.count == 0 else 0.0  # after a drop there's only the bulbs
        swell = 1.22 * m["ego"] * (0.93 + 0.07 * s.ear.thump)
        line = m["behind"] * np.clip((swell - m["mid"]) / 0.03, 0, 1)
        lip = line * (m["mid"] > swell - 0.16)
        rgb += (k["ego"] * away * alive * (0.10 + 0.08 * m["ego"]) * line)[:, None] * c["shade"]
        rgb += (k["ego"] * away * alive * (0.05 * line + 0.75 * lip) * (0.6 + 0.4 * s.ear.thump))[:, None] * c["star"]
        rgb *= s.light
        which, gap = m["small"]
        on = (m["life"] > 0) * (0.42 + 0.10 * h.level)
        ball = np.clip(1.5 - 1.5 * gap / 0.17, 0, 1)
        wide = np.clip(1.5 - 1.5 * gap / 0.30, 0, 1)
        glow = max(0.4, alive) * s.hero_light * k["bulbs"] * dark
        rgb += (glow * ball * on[which])[:, None] * c["bulb"]
        rgb += (glow * wide * m["pop"][which])[:, None] * c["flash"]
        return

    # On stage
    if stab:
        m["shot"] += 1
        i = m["shot"] * 3 % BIG
        m["gun"][i] = m["gun"][(i + 4) % BIG] = 1.0
    if s.ear.beat and m["kicked"] > 0.4:
        m["step"], m["stride"] = m["step"] + 1, 0.0
    m["place"] += beats
    if s.ear.beat and m["kicked"] > 0.6:
        m["turn"] += 1
        m["glow"][ORDER[m["turn"] % 8]] = 1.0
        if show:  # later on the face across from it answers, shorter
            m["glow"][(ORDER[m["turn"] % 8] + 2) % 4] = 1.0
    held = m["glow"] * np.exp(-beats / 0.32)  # the face before goes out as fast as the next one comes on
    now = ORDER[m["turn"] % 8]
    held[now] = m["glow"][now] * np.exp(-beats / 6)
    m["glow"] = held
    if m["place"] % 64 < 32:
        # The star is the whole mirror now: one face after another, never all of them after the first beat
        light = k["ego"] * s.hero_light * max(0.6, alive)
        lit = np.full(len(rgb), 0.04, np.float32)
        for face, g in zip(m["faces"], m["glow"]):
            lit[face] = np.maximum(lit[face], 0.04 + 0.96 * g)
        if m["kicked"] < 1.5:
            lit = np.maximum(lit, min(1.0, 2.5 - 1.6 * m["kicked"]))
        rgb += (lit * light)[:, None] * c["star"]
        gold = lit[m["box"]] * (0.75 + 0.25 * m["gun"].max()) * light * k["bulbs"]
        rgb[m["box"]] = gold[:, None] * (0.65 * c["flash"] + 0.35 * c["bulb"])
        return
    scene = int(m["place"] // 32) // 2 % 4
    facing = (0, 3, 0, 1)[scene]  # the front, the right, the front, the left
    behind = (facing + 2) % 4
    glow = max(0.4, alive)
    _globes(m, c, rgb, behind, glow * k["bulbs"] * s.light, 0)
    other = behind if show == 1 else (facing + 3) % 4 if show == 2 else None
    if other is not None:
        _globes(m, c, rgb, (other + 2) % 4, 0.7 * glow * k["bulbs"] * s.light, 2)
    # Four steps: out from between the bulbs, two across the floor, and the pose, held to the end of the beat
    n = m["step"] % 4
    spots = (-1.28, -0.45, 0.42, 1.28)
    e = 1 - np.exp(-m["stride"] / 0.13)
    start = -1.9 if n == 0 else spots[n - 1]
    if m["kicked"] < 1 and n == 3:
        start = 1.28
    depth = start + (spots[n] - start) * e
    sway = (1 if n % 2 else -1) * (0.0 if n == 3 else 1.0) * e
    light = k["ego"] * glow * s.hero_light * (0.72 + 0.28 * np.exp(-m["stride"] / 0.4))
    if scene == 2 and show == 0:  # an encore, walked backwards
        depth, sway = -depth, -sway
    _star(m, c, rgb, facing, depth, sway, light)
    if other is not None:
        _star(m, c, rgb, other, depth, sway, light)
