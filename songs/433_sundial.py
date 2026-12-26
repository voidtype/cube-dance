"""A sundial stood upright in front of the crowd, after the sun has gone. Twelve grey hour marks ring the
front face and one cold hand turns over them, dragging a stepped wedge of blue dusk. It moves an hour for
each syllable, and once the drums are in it also ticks an hour on every beat, the dusk covers half the dial,
the bass pulls it longer and the snare makes all the hours swell. Down in the front right corner a warm patch
survives where she used to sit: only an ember, until he sings and it swells along its three edges.

While he sings alone thin ember rays gather along the ground, then a bar of near darkness. The drop gives the
sun back for four bars, marigold rays blazing out of a front top corner with the hand ticking through them as
a black shadow. Then a lid slides down over it and only embers are left. It comes back every sixteen bars, from
the other corner each time. In between: one hand; two that part and meet; the dial laid flat, two blue rings
with one front post at a time filling up between them; and a blind, broad blue slats with daylight in the cracks.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Ain't No Sunshine", "artist": "Aries, David Boomah", "bpm": 175, "seconds": 274}
SWATCHES = {"slate": "#8fb4e0", "dusk": "#1a48a0", "hour": "#5a6068", "marigold": "#ff8a00", "ember": "#e03800",
            "noon": "#ffd070"}
KNOBS = {"warmth": Knob(1.0, 0.2, 1.6), "shadow": Knob(1.0, 0.2, 1.4), "hours": Knob(1.0, 0, 2.0)}
PADS = {"sun": Pad("fire", "marigold"), "gone": Pad("hold", "dusk")}
HOURS, HER = 12, 5  # hour marks, and the corner she sat in
SUN = 16.2          # beats the sun stays, the lid included
RISES = (3, 7)      # the front top corners the sun comes back to, in turn


def setup(cube):
    p = cube.xyz.astype(np.float32)
    way = (np.arctan2(p[:, 0], p[:, 1]) / (2 * np.pi)) % 1.0  # clockwise from the top, as the crowd sees it
    near = np.abs((way * HOURS + 0.5) % 1.0 - 0.5) / HOURS
    rail = np.abs(p[:, 1]) > 1.0
    side = np.abs(p[:, 0]) > 1.0
    # How far along its own edge each light is, for the blind
    along = np.where(~rail, p[:, 1], np.where(~side, p[:, 0], p[:, 2]))
    home = cube.corner_xyz[HER]
    off = np.abs(p - home)
    suns = []
    for corner in RISES:
        d = p - cube.corner_xyz[corner] * 1.25
        far = np.linalg.norm(d, axis=1)
        # Rays: which spoke out of the sun a light is on, measured across the edge it sits on
        out = np.arctan2(d[:, 1], np.hypot(d[:, 0], d[:, 2])) * 3 + np.arctan2(d[:, 2], d[:, 0])
        suns.append((far.astype(np.float32), (out * 3.2).astype(np.float32)))
    flat = (np.arctan2(p[:, 2], p[:, 0]) / (2 * np.pi)) % 1.0
    f4 = np.float32
    # Two dials: upright, facing the crowd, and laid flat. Each light's angle and distance from the pin
    dials = [(way.astype(f4), np.hypot(p[:, 0], p[:, 1])), (flat.astype(f4), np.hypot(p[:, 0], p[:, 2]))]
    flat_near = np.abs((flat * HOURS + 0.5) % 1.0 - 0.5) / HOURS
    return {"dials": dials, "rail": rail.astype(f4), "flat_near": np.where(rail, flat_near, 9.0).astype(f4),
            "post": (np.floor(flat * 4) / 4 + 0.125).astype(f4), "climb": np.clip((p[:, 1] + 1.0) / 2.0, 0, 1).astype(f4), "hero": Hero("voice", 250, 1000), "score": Score(fade=False),
            "y": p[:, 1].copy(), "near": np.where(np.abs(p[:, 2]) > 1.0, near, 9.0).astype(f4), "along": along.astype(f4),
            "front": np.where(p[:, 2] > 0, 1.0, 0.55).astype(f4), "hour": np.round(way * HOURS).astype(int) % HOURS,
            "home": off.max(axis=1).astype(f4), "suns": suns, "began": 0,
            "at": 3.0, "to": 3.0, "sun": 99.0, "rise": -1, "told": False, "warm": 0.3, "slat": 0.0, "slat_to": 0.0,
            "lit": np.zeros(HOURS), "still": 0.0, "eve": 0.0, "hot": 0.0}


def _line(dial, turn, sense, wide):
    """A hard line where a half-sheet standing on the pin cuts the frame, and how far each light trails it."""
    way, far = dial
    behind = ((turn - way) * sense) % 1.0
    side = np.abs(far * np.sin(np.float32(2 * np.pi) * behind))
    ahead = np.abs(behind - 0.5) > 0.25
    return np.clip((wide - side) * 40, 0, 1) * ahead, behind


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, y = st["hero"], st["y"]
    s = st["score"].follow(f, h)
    beats = f.dt / s.span
    ear = s.ear
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(sun=99.0, told=False, still=0.0, eve=0.0, hot=0.0, began=ear.beats)
    count = ear.beats - st["began"]

    # A break breathes, so remember the drums for a few beats: only a real breakdown calms the dial
    st["hot"] = float(np.clip(st["hot"] + (beats if ear.drive > 0.45 else -beats), 0, 12))
    roll = max(s.drive, 0.85 * min(1.0, st["hot"] / 8)) * alive

    # The sun: on a drop, whenever the low end comes back, and every sixteen bars after
    first = st["still"] > 8 and ear.drive > 0.45 and st["sun"] > 40
    # Dropped into the middle of the song, or drums that crept in
    first = first or not st["told"] and st["hot"] > 6 and st["eve"] > 50 and ear.beat
    st["still"] = 0.0 if ear.drive > 0.45 else st["still"] + beats
    again = ear.beat and roll > 0.5 and count > 0 and count % 64 == 0 and st["sun"] > 40
    if s.drop and st["sun"] > 24 or first or again or f.pad["sun"].pressed:
        if not again:
            st["began"], count = ear.beats, 0
        st["told"], st["sun"], st["rise"] = True, 0.0, (st["rise"] + 1) % len(RISES)
    st["sun"] += beats
    sun = st["sun"]
    # The night before the first sun: how near the dawn is, 0 to 1, after a dozen bars of him alone
    st["eve"] += f.dt * SONG["bpm"] / 60 * (f.energy > 0.05)
    dawn = 1.0 if st["told"] else float(np.clip((st["eve"] - 26) / 24, 0, 1)) ** 1.5
    day = float(np.clip(sun * 6, 0, 1)) if sun < SUN else 0.0
    if f.pad["gone"].held:
        day = 0.0

    # Then a bar of near darkness, which lifts again if no drums come
    night = 1.0
    if not st["told"]:
        night -= 0.92 * float(np.clip((st["eve"] - 51.5) * 2, 0, 1) * np.clip((66 - st["eve"]) / 2, 0, 1))

    # The shadow: an hour for each syllable. With nobody singing it creeps an hour every two bars
    if h.note:
        st["to"] += -1 if f.reverse else 1
    elif not f.freeze:
        st["to"] += beats / 8 * alive
    if ear.beat and roll > 0.5 and not f.freeze:
        st["to"] += -1 if f.reverse else 1
    st["at"] += (st["to"] - st["at"]) * (1 - np.exp(-beats / 0.22))
    turn = st["at"] / HOURS
    scene = count // 32 % 4 if st["told"] else 0
    calm = 1 - roll
    busy = roll if st["told"] else 0.0
    hush = 0.35 if st["told"] and roll > 0.5 and count % 64 >= 60 else 1.0  # the bar before the sun

    # --- hour marks ----------------------------------------------------------------
    st["lit"] *= np.exp(-beats / 1.5)
    st["lit"][int(round(st["at"])) % HOURS] = 1.0
    mark = st["flat_near" if scene == 2 else "near"] < 0.008 + (0.003 + 0.010 * ear.crack) * busy
    hour = mark * (0.26 + 0.75 * busy + 0.65 * st["lit"][st["hour"]] + 0.8 * ear.crack * busy) * (alive * k["hours"] * hush)
    ember = np.zeros(len(y), np.float32)
    gold, noon = ember, ember

    # --- the shadow ----------------------------------------------------------------
    wide = 0.10 + (0.12 + 0.14 * ear.thump) * busy
    cold = st["front"] * (alive * k["shadow"] * (0.75 + 0.25 * ear.thump) * hush)
    drag = 0.10 + busy * (0.28 + 0.12 * ear.rumble)
    dusk, slate = ember, ember
    up, flat = st["dials"]
    if scene == 1:    # one goes on, the other goes back
        hands, drag = [(up, turn, 1), (up, -turn, -1)], drag * 0.62
    elif scene == 2:  # the dial laid flat, so two hands sweep the posts past the crowd
        hands, drag = [(flat, turn, 1), (flat, turn + 0.5, 1)], drag * 0.75
        hour = hour * (1 - 0.5 * busy)
    else:
        hands = [(up, turn, 1)] if scene == 0 else []
    for dial, at, sense in hands:
        line, behind = _line(dial, at, sense, wide)
        step = np.floor(behind * (2 * HOURS)) / (2 * HOURS)  # the dusk goes in half hours, each one darker
        dusk = np.maximum(dusk, (behind < drag) * (1 - 0.5 * step / drag)) * (1 - line)
        slate = np.maximum(slate, line)
        hour = hour * (1 - line)
    if scene == 2:    # the dusk lies in the two rings, and one front post at a time fills by thirds between them
        dusk, slate = dusk * st["rail"], slate * st["rail"]
        gone = ((turn + 0.125 - st["post"]) % 0.5) * 4
        full = (gone < 1) * (st["climb"] <= np.floor(gone * 3 + 1) / 3) * (1 - st["rail"])
        slate = np.maximum(slate, full)
    if scene == 3:    # a blind: broad slats step along every edge with the beat, daylight in one crack of three
        if ear.beat:
            st["slat_to"] += 1 / 3
        st["slat"] += (st["slat_to"] - st["slat"]) * (1 - np.exp(-beats / 0.12))
        row = st["along"] / 0.52 + st["slat"]
        whole = np.floor(row)
        part = row - whole
        slat = part < 0.46 + 0.14 * ear.thump
        pick = whole % 3 == int(round(st["at"])) % 3
        dusk, hour = slat * 1.0, ember
        noon = (pick & (part > 0.68) & (part < 0.92)) * (alive * hush * (0.6 + 0.4 * ear.crack))
    dusk = dusk * cold * (1.05 + (0.45 + 0.45 * ear.thump) * busy)
    slate = slate * cold

    # --- the first light, before the first sun ------------------------------------------
    if not st["told"] and dawn > 0.02 and not f.pad["gone"].held:
        far, ray = st["suns"][(st["rise"] + 1) % len(RISES)]
        spokes = np.clip((np.sin(ray + 0.12 * st["eve"]) - 0.1 + 0.3 * dawn) * 9, 0, 1)
        ember = spokes * (y < -1.7 + 1.0 * dawn) * ((0.30 + 0.25 * dawn + 0.10 * h.shine) * alive)

    # --- four bars of sun --------------------------------------------------------------
    if day > 0:
        far, ray = st["suns"][st["rise"]]
        lid = 1.45 - 2.9 * np.clip((sun - SUN + 1.4) / 1.3, 0, 1) ** 1.3  # and then it's taken away
        reach = 3.4 * (1 - np.exp(-sun / 0.2)) + 0.25 * ear.thump
        spokes = np.clip((np.sin(ray + 0.5 * sun) + 0.45) * 9, 0, 1)
        blaze = np.maximum(np.clip((1.5 - far) * 12, 0, 1), spokes * np.clip((reach - far) * 8, 0, 1)) * (y < lid)
        shade, _ = _line(up, turn, 1, 0.26)  # with the sun out, the hand is a shadow
        blaze = blaze * (1 - shade * (far > 0.9))
        heat = np.clip(1.6 - far / 1.5, 0, 1)
        blaze = blaze * (day * (0.8 + 0.2 * ear.thump))
        gold, noon = blaze * (1 - heat), blaze * heat
        hour, dusk, slate = hour * 0.12, dusk * 0.12, slate * 0.12
        if sun > SUN - 1.4:
            slate = slate + 0.9 * (np.abs(y - lid) < 0.05)
    elif sun < SUN + 16:  # the rays shrink back to embers, and the marks stay warm for a while, like stone does
        far, ray = st["suns"][st["rise"]]
        ebb = np.exp(-(sun - SUN) / 5)
        spokes = np.clip((np.sin(ray + 4.0) + 0.15 - 0.9 * (1 - ebb)) * 9, 0, 1) * (far < 1.0 + 2.2 * ebb)
        keep = 1 - np.maximum(spokes, mark) * min(1.0, 1.5 * ebb)
        hour, dusk, slate = hour * keep, dusk * keep, slate * keep
        ember = np.maximum(spokes, mark) * (0.8 * ebb * alive)

    # --- where she used to sit --------------------------------------------------------
    home = st["home"]
    sung = h.level * h.shine
    goal = 0.17 + 1.15 * sung ** 1.5 + 0.03 * np.sin(2 * np.pi * f.t / (16 * s.span)) * calm
    st["warm"] += (goal - st["warm"]) * (1 - np.exp(-beats / (0.10 if goal > st["warm"] else 0.7)))
    size = st["warm"] * k["warmth"] * f.size * (0.60 + 0.40 * dawn)
    patch = np.clip((size - home) * 14, 0, 1)
    glow = (0.40 + 0.70 * h.shine) * (0.4 + 0.6 * night) * min(1.0, 5 * f.energy) * s.hero_light * k["warmth"]
    rest = (1 - patch) * (s.light * night)
    core = np.clip(1.1 - home / max(size, 0.1), 0, 1) * float(np.clip(4 * (size - 0.2), 0, 1))  # no gold in an ember
    tip = np.clip(1.5 - 1.5 * np.abs(home - size) / 0.05, 0, 1) * h.shine  # his voice reaching for her
    ember = ember * rest + patch * (1 - core) * glow
    gold = gold * rest + patch * core * glow
    noon = noon * rest + tip * glow
    layers = np.stack((hour * rest, dusk * rest, slate * rest, ember, gold, noon), 1).astype(np.float32)
    paint = np.array([c[n] for n in ("hour", "dusk", "slate", "ember", "marigold", "noon")], np.float32)
    rgb += layers @ paint
    f.light("sun", c["marigold"], max(0.15, day))
