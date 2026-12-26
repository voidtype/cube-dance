"""A flame test. One burner stands on one corner, a hard blue cone in the dark. A white-hot wire loop
slides down the post, dips into it, and the fire comes back up in another metal: copper green, strontium
crimson, potassium lilac, sodium amber. Every growl of the bass throws one torn tongue up a post.
In a breakdown one flame stands lonely with a low one across from it, and salt grains fall through the dark into it.
Before the drop the gas is choked: one low flame on one front post, and the blue burners lit one by one.
The drop is the whole jar at once: four jets, four metals, up the posts in a quarter of a beat, and the front
two run along the top rail until they meet in the middle. They hold there for eight beats. Then they trade places in pairs, wind into one two-coloured fire whirl, and
burn upside down from the lid. The second drop swaps the metals and starts from the lid.
Whenever the drums are on, the fire has the whole cube: both front burners roar with the bass, each kick throws the coals
along the floor into a new pattern, and each snare sends sheets of flame out under the lid."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Bonfire", "artist": "Knife Party", "bpm": 174.0, "seconds": 272}
SWATCHES = {"copper": "#00ff5a", "strontium": "#ff0a1e", "potassium": "#a64dff", "sodium": "#ff8c00",
            "gas": "#0a35ff", "wire": "#fff1d8"}
KNOBS = {"flame": Knob(1.0, 0.2, 1.5)}
PADS = {"salt": Pad("fire", "copper")}
METALS = ("copper", "strontium", "potassium", "sodium")


def setup(cube):
    g = Place(cube)
    up = g.up.astype(np.float32)
    side = np.maximum(1 - np.abs(g.x), 1 - np.abs(g.z)) / 2  # 0 at a post, 0.5 half way along a rail
    flat = side.astype(np.float32)
    off = flat > 0.07
    climb = np.where(off, np.where(up > 0.5, 0.93 + flat, 9.0), up).astype(np.float32)  # up a post, then out along the lid
    hang = np.where(off, np.where(up > 0.5, 9.0, 0.93 + flat), 1 - up).astype(np.float32)  # the same, upside down
    rng = cube.rng
    q8 = (np.abs(g.x) > np.abs(g.z)).astype(int)
    return {"hero": Hero("bass", 60, 330), "score": Score(), "at": g, "climb": climb, "hang": hang,
            "foot": np.where(off & (up < 0.5), flat, up).astype(np.float32) * (1 + 0.5 * (off & (up < 0.5))),
            "lane": g.lane.astype(np.float32), "post": g.post | g.corner & ~off,
            "phase": (rng.random(4) * 9).astype(np.float32), "reach": np.zeros(4, np.float32),
            "burn": np.zeros(4, np.float32), "licks": [], "count": 0, "metal": 0, "clock": 0.0, "flick": 0.0,
            "wound": (g.around * 2 - 1.1 * g.up).astype(np.float32),
            "salty": np.flatnonzero((g.lane < 0.22) & (g.post | g.corner)), "feet": np.flatnonzero(flat + up < 0.4),
            "loop": 0.0, "dips": 0, "flare": 0.0, "jar": 0.0, "home": 0,
            "coals": np.flatnonzero(off & (up < 0.5)), "lid": np.flatnonzero(off & (up > 0.5)),
            "coal": (np.floor(flat * 18).astype(int) + 11 * q8 + 37 * g.quarter)[off & (up < 0.5)] % 97,
            "deal": rng.random((32, 97)).astype(np.float32), "kicks": 0, "poke": 9.0, "sheet": 9.0, "sheets": 0, "bass": 0.0,
            "blast": 99.0, "heat": 0.0, "hold": np.flatnonzero(~off | (up > 0.5) & (np.abs(g.z) > np.abs(g.x))),
            }


def torn(st, along, reach, quarter):
    """A flame with a hard, ragged tip: each strand of the truss burns to its own height. Only the lights it can reach."""
    near = np.flatnonzero(along < (reach * 1.3).astype(np.float32)[quarter])
    t, lane, along, quarter = float(st["flick"]), st["lane"][near], along[near], quarter[near]
    rag = 0.10 * np.sin(1.9 * t + 40 * lane) + 0.07 * np.sin(3.1 * t + 97 * lane)
    tip = reach[quarter] * (1 + rag * 1.6)
    left = tip - along
    lit = np.clip(left * 14, 0, 1)
    holes = np.clip(2.2 * np.sin(along * 19 - 2.6 * t + 12 * lane) + 1.0 + 7 * left, 0, 1)  # licks break off near the tip
    return near, lit * holes * (0.45 + 0.55 * np.clip(1 - left * 1.5, 0, 1)), left


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["licks"].clear()
        st["reach"][:] = 0
        st["burn"][:] = 0
        st["jar"] = 0.0
        st["poke"] = st["sheet"] = 9.0
        st["blast"], st["heat"] = 99.0, 0.0
    way = -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    metal = np.array([c[m] for m in METALS], np.float32)
    storm, home, q = s.storm, st["home"], g.quarter
    st["flick"] += beats * (1.1 + 1.2 * h.level)
    st["clock"] += beats
    # How loud it really is. The beat can thin out for a bar while the fire should keep roaring
    wave = f.audio.wave
    now = float(np.sqrt(np.square(np.asarray(wave).mean(axis=1)).mean())) if wave is not None and len(wave) else 0.0
    full = max(s.drive, float(np.clip((now / h.loudest - 0.45) / 0.3, 0, 1)))
    st["heat"] += (full - st["heat"]) * (1 - np.exp(-beats / (0.4 if full > st["heat"] else 1.5)))
    heat = st["heat"]
    act = min(3, s.opened // 48) if heat > 0.5 else 0
    if s.drop or f.pad["salt"].pressed:
        st["jar"] = 1.0
        st["metal"] += 1
        st["licks"].clear()
        st["blast"], st["loop"] = 0.0, 4.0
    else:
        st["blast"] += beats
    blast = st["blast"]
    held = blast < 8                              # the whole jar: all four, flat out
    choked = s.togo < 26 and not held and s.since > 20  # the gas is turned down before a drop
    st["jar"] *= np.exp(-beats / 5)

    # The wire loop: slides down the burner's post for four beats, then sits in the fire
    was, st["loop"] = st["loop"], (st["loop"] + beats) % 8
    if was < 4 <= st["loop"]:
        st["metal"] += way
        st["flare"] = 1.0
    st["flare"] *= np.exp(-beats / 1.6)

    # Before the jar goes in, a long loud stretch gets the paired jets and the whirl, never all four
    big = held or storm > 0.6 or s.drops > 0 and heat > 0.6
    raging = not choked and (big or s.opened >= 48 and heat > 0.7)
    go = heat * alive * (not choked)
    st["bass"] += (ear.rumble * heat - st["bass"]) * (1 - np.exp(-dt / (0.03 if ear.rumble > st["bass"] else 0.14)))
    scene = -1 if not raging else 0 if held else (s.scene + 1 + 2 * (s.drops > 1)) % 4 if big else 2 - s.opened // 32 % 2
    want = np.zeros(4, np.float32)
    beat = ear.beats // 2
    if raging:
        push = max(1.0 if s.drops else 0.85, 0.45 + 0.75 * h.level + 0.25 * ear.thump)
        if scene in (0, 3):  # everyone roars, each a little out of step
            want[:] = push * (0.95 + 0.30 * np.sin(st["clock"] * TAU / 8 + np.arange(4) * TAU / 4))
        elif scene == 1:  # two and two, so one front post is always up
            pair = beat % 2
            want[pair::2] = 1.35 * push
            want[1 - pair::2] = 0.40 + 0.45 * st["bass"]
    elif choked:
        want[home] = 0.30 + 0.16 * h.level
    else:
        want[home] = 0.16 + (0.20 + 0.30 * heat) * h.level + 0.45 * st["flare"]
        if heat < 0.4:  # a breakdown: the last flame stands tall and alone, a low one answers it at the other end
            want[home] = max(want[home], 0.42 + 0.50 * h.level)
            want[(home + 1) % 4] = 0.15 + 0.25 * h.level
        if act >= 2:
            want[(home + 2) % 4] = 0.14 + 0.4 * h.level * (beat % 2)
        if go > 0.3:  # the two front burners answer each other, as high as the bass is loud
            roar = go * (0.25 + 0.55 * h.level + 0.45 * st["bass"])
            want[home] = max(want[home], roar * (1.0 if beat % 2 else 0.7), 0.75 * heat * (beat % 2))
            want[(home + 1) % 4] = max(want[(home + 1) % 4], roar * (0.7 if beat % 2 else 1.0), 0.75 * heat * (1 - beat % 2))
    st["reach"] += (want - st["reach"]) * (1 - np.exp(-dt / np.where(want > st["reach"], 0.045, 0.16)))

    # --- the flames ---------------------------------------------------------------------
    tint = metal[(np.arange(4) + st["metal"]) % 4]
    along = st["hang"] if scene == 3 else st["climb"]
    power = float(f.knob["flame"] * alive * (0.72 + 0.28 * h.level if raging else 0.62 + 0.38 * h.level))
    if held:  # up the posts in a quarter of a beat, then they meet in the middle of the top rail, front and back
        idx = st["hold"]
        tip = min(1.0, 4 * blast) * 1.02 + 0.62 * float(np.clip((blast - 0.25) / 0.75, 0, 1))
        rag = 0.05 * np.sin(1.9 * st["flick"] + 40 * st["lane"][idx]) * (blast < 1.2)
        left = tip + rag - st["climb"][idx]
        lick = 0.88 + 0.22 * np.sin(st["climb"][idx] * 11 - 3.0 * st["flick"] + 9 * st["lane"][idx])
        fire = np.clip(left * 14, 0, 1) * lick * (0.95 + 0.25 * ear.thump) * f.knob["flame"] * alive
        core = np.clip(1 - np.abs(left) * 9, 0, 1) * (left > 0)
        rgb[idx] += tint[q[idx]] * (fire * 1.3)[:, None] + c["wire"] * (core * 0.4 * alive)[:, None]
    elif scene == 2:  # the fire whirl: two metals wound round each other, climbing
        wind = (st["wound"] + float(way * st["clock"] / 4 % 2) + 0.03 * np.sin(float(st["flick"] * 2) + 30 * st["lane"])) % 2
        ribbon = np.clip((float(0.17 + 0.09 * h.level) - np.abs(wind % 1 - 0.5)) * 22, 0, 1)
        on = np.flatnonzero(ribbon)
        rgb[on] += metal[((wind[on] >= 1) + st["metal"]) % 4] * (ribbon[on] * power * 1.1)[:, None]
    else:
        near, body, left = torn(st, along, st["reach"], q)
        core = np.clip(1 - np.abs(left) * 9, 0, 1) * (body > 0.2)  # the tip burns hottest
        body = np.maximum(body, 0.62 * (body > 0.4)) if raging else body
        rgb[near] += tint[q[near]] * ((body * 1.1 + core * 0.45) * power)[:, None] + c["wire"] * (core * power * 0.25)[:, None]

    # The coals: every kick throws them into a new pattern. The snare: sheets of flame under the lid
    st["poke"] += beats
    st["sheet"] += beats
    if (ear.kick or s.drop) and st["poke"] > 0.6:
        st["poke"], st["kicks"] = 0.0, st["kicks"] + 1
    if ear.snap and not ear.kick and st["sheet"] > 1.5 and heat > 0.4:
        st["sheet"], st["sheets"] = 0.0, st["sheets"] + 1
    if go > 0.08:
        idx = st["coals"]
        dealt = st["deal"][st["kicks"] % 32][st["coal"]]
        idx = idx[np.flatnonzero(dealt < 0.32 + 0.20 * st["bass"])]
        rgb[idx] += tint[q[idx]] * float((0.45 + 0.60 * np.exp(-st["poke"] / 0.5)) * go * f.knob["flame"])
        if st["sheet"] < 1.5 and scene != 3 and not held:
            idx = st["lid"]
            out = st["climb"][idx] - 0.93  # 0 at a post, 0.5 where two sheets meet
            rag = 0.05 * np.sin(2.3 * st["flick"] + 50 * st["lane"][idx])
            gap = 0.10 + 0.75 * st["sheet"] + rag - out
            sheet = np.clip(gap * 30, 0, 1) * np.clip((0.42 - gap) * 14, 0, 1)
            other = metal[(q[idx] + st["metal"] + 1 + st["sheets"] % 3) % 4]
            rgb[idx] *= (1 - sheet)[:, None]
            rgb[idx] += (0.85 * other + 0.15 * c["wire"]) * (sheet * go * f.knob["flame"])[:, None]

    # Loose tongues, one for each growl
    if h.note and not raging and not choked and heat > 0.35:
        st["count"] += 1
        turn = (0, st["count"] % 2 * 2, st["count"] % 2 * 2, st["count"])[act]
        st["licks"] = st["licks"][-3:] + [[0.0, (home + way * turn) % 4, (st["count"] + st["metal"]) % 4, 0.7 + 0.5 * h.pitch]]
    for lick in st["licks"]:
        lick[0] += beats
        head = 0.12 + lick[3] * 0.62 * lick[0]
        tail = 0.08 + 0.42 * max(0.0, lick[0] - 0.35)
        if tail > 1.45:
            continue
        near = np.flatnonzero((q == lick[1]) & (st["climb"] < head + 0.06))
        a = st["climb"][near] + 0.05 * np.sin(float(2.3 * st["flick"]) + 50 * st["lane"][near])
        tongue = np.clip((head - a) * 20, 0, 1) * np.clip((a - tail) * 9, 0, 1)
        rgb[near] += metal[lick[2]] * (tongue * 1.15 * f.knob["flame"] * alive * max(0.0, 1.1 - 0.35 * lick[0]))[:, None]
    st["licks"] = [x for x in st["licks"] if x[0] < 3.2]

    # Salt: grains that fall into the fire in a breakdown, and burst up off the drop
    grains = 0.0 if choked else (1 - heat) * 0.8 * alive + st["jar"]
    if grains > 0.05:
        idx = st["salty"]
        fall = (g.up[idx] + (st["clock"] * (0.16 if st["jar"] < 0.1 else -0.6)) * (0.6 + g.lane[idx]) + 7 * g.lane[idx]) % 1.0
        idx = idx[fall < 0.035]
        rgb[idx] += metal[(g.run[idx] + st["metal"]) % 4] * min(1.0, grains)
    rgb *= s.light

    # --- the burner and the wire stay to the last --------------------------------------------
    feet = st["feet"]
    foot = st["foot"][feet]
    lit = np.zeros(4, np.float32)
    lit[home] = 1
    if raging:
        lit[:] = 0 if held or scene in (2, 3) else 0.7
    elif s.togo < 32:  # one more burner is lit every eight beats before the drop
        for i in range(1, 4):
            lit[(home + i) % 4] = s.togo < 32 - 8 * i
    cone = np.clip((0.13 + 0.02 * ear.thump - foot) * 26, 0, 1) * lit[q[feet]]
    rgb[feet] += c["gas"] * (cone * 0.95 * max(alive, 0.35) * s.hero_light)[:, None]
    if not raging and not choked:
        down = 1.0 - min(1.0, max(0.0, st["loop"]) / 4) ** 1.5 * 0.9 if st["loop"] < 4 else 0.10
        fade = 1.0 if st["loop"] < 4 else max(0.0, 1 - (st["loop"] - 4) / 3)
        wire = np.clip((0.045 - np.abs(st["climb"] - down)) * 60, 0, 1) * (q == home) * st["post"]
        on = np.flatnonzero(wire)
        rgb[on] += c["wire"] * (wire[on] * 1.2 * fade * max(alive, 0.3) * s.hero_light)[:, None]
    f.light("salt", metal[st["metal"] % 4], 0.3 + 0.7 * h.level)
