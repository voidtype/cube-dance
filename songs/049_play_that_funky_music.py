"""A rock band is told to play funk, and a cold cube turns into a seventies stage.

The guitar is the hero. Its neck is one line bent round three edges of the cube, and every
note is a hard block of fire on a fret, left glowing as the next one lands. The intro is only
that and the fret marks, in steel blue: the rock band before it gives in. In the verse a pair of flared trousers
dances: two posts are the legs, and on each beat one foot kicks a striped bell-bottom out along
the floor. Marquee bulbs frame them in some scenes. The chorus is a five-pointed star, far too
big for the cube, so only its points show, cut by the frame. It lands cream hot, bursts out from the
middle and turns in funky steps, a tenth of a turn a beat with an overshoot. Every eight bars the
chorus changes: one solid star, then a small star beating inside a gold outline, then two stars turning
against each other that go cream where they cross. The second chorus opens on the crossed pair, and its
single star is fire orange. After the first chorus the trousers come back in plum and mustard.
Only if the band really drops out does the star hang there as a thin plum outline.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, skin, inside

API = 1
SONG = {"title": "Play That Funky Music", "artist": "Wild Cherry", "bpm": 108.83, "seconds": 192}
SWATCHES = {"cherry": "#e8002a", "fire": "#ff5a00", "cream": "#ffdca0", "mustard": "#ffa200",
            "steel": "#2a6cff", "plum": "#7a0a78"}
KNOBS = {"guitar": Knob(1.0, 0, 1.5), "flare": Knob(1.0, 0.4, 1.6), "star": Knob(1.0, 0.3, 1.3)}
PADS = {"star": Pad("fire", "cherry"), "bulbs": Pad("hold", "mustard")}

# Three edges end to end, as corners: up a post, along the top, away. One for each scene.
NECKS = ((1, 3, 7, 6), (4, 6, 2, 3), (7, 5, 1, 0), (2, 0, 4, 5))
FRETS = 12
TIP, NOTCH = 2.25, 0.6  # metres: where the star's points and its waist are


def setup(cube):
    necks = []
    for chain in NECKS:
        place = np.full(cube.n, -9.0, np.float32)
        for i, (a, b) in enumerate(zip(chain, chain[1:])):
            which, far = cube.route(a, b)
            new = place[which] < -1
            place[which[new]] = i + far[new]
        necks.append(place / 3 * FRETS)
    feet = np.array([cube.corner_xyz[i] for i in (1, 5, 4, 0)])  # going round the floor
    xyz = cube.xyz
    out = np.stack([np.hypot(xyz[:, 0] - p[0], xyz[:, 2] - p[2]) for p in feet])
    along = xyz.sum(axis=1) / 0.24
    return {"hero": Hero("stab", 170, 900), "score": Score(), "at": Place(cube), "necks": necks,
            "out": out.astype(np.float32), "floor": xyz[:, 1] < -1.13, "roof": xyz[:, 1] > 1.13,
            "bulb": np.floor(along).astype(int), "glass": along % 1 < 0.42,
            "planes": [(np.hypot(xyz[:, a], xyz[:, b]), np.arctan2(xyz[:, b], xyz[:, a]))
                       for a, b in ((0, 1), (2, 1), (0, 2))],
            "heat": np.zeros(cube.n, np.float32), "fret": 5, "kick": np.zeros(2), "beats": 0,
            "turn": 0.0, "goal": 0.0, "speed": 0.0, "burst": 9.0, "act": 0.0, "quiet": 0.0, "float": 0.0, "side": 1, "low": 0.35, "high": 0.65}


def star(plane, turn, size, notch=NOTCH):
    """Metres to the edge of a five-pointed star, negative inside."""
    r, angle = plane
    a = np.abs((angle - turn + np.pi / 5) % (2 * np.pi / 5) - np.pi / 5)
    tip, nx, ny = TIP * size, notch * size * np.cos(np.pi / 5), notch * size * np.sin(np.pi / 5)
    long = np.hypot(tip - nx, ny) + 1e-6
    return ((r * np.cos(a) - tip) * ny + r * np.sin(a) * (tip - nx)) / long


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, s = st["hero"], st["score"].follow(f, st["hero"])
    ear, beat = s.ear, f.dt / s.span
    if f.discontinuity:
        st["heat"][:] = 0
        st["kick"][:] = 0
        st.update(turn=0.0, goal=0.0, speed=0.0, burst=9.0, beats=0)
    alive = min(1.0, 4 * f.energy)
    if ear.beat:
        st["beats"] += 1
        st["kick"][st["beats"] % 2] = 1.0
        st["goal"] += np.pi / 5  # one step: a point goes where a gap was
    st["kick"] *= np.exp(-beat / 0.7)
    if s.drop or f.pad["star"].pressed:
        st["burst"] = 0.0
    st["burst"] = min(99.0, st["burst"] + beat)
    # A spring, so each step swings past and settles
    for _ in range(3):
        step = min(beat, 0.2) / 3
        st["speed"] += step * (170 * (st["goal"] - st["turn"]) - 13 * st["speed"])
        st["turn"] += step * st["speed"]
    st["float"] += beat * 0.06
    scene = int(s.scene)
    # The deck knows a chorus. Without one, trust the drop for 96 beats: this live band is too loose for s.storm.
    phrase = f.track.phrase if f.track else None
    chorus = (phrase.kind == "chorus" if phrase else s.since < 96 or s.storm > 0.7) and s.drops > 0 or st["burst"] < 4
    st["act"] += (chorus - st["act"]) * (1 - np.exp(-beat / 0.25))
    act = st["act"] if st["burst"] > 1 else 1.0
    # Any drum at all means the band is still on: funk leaves holes that s.calm takes for a breakdown
    drums = max(ear.thump, ear.crack) > 0.3
    st["quiet"] = 0.0 if drums else st["quiet"] + beat
    calm = float(np.clip((st["quiet"] - 3) / 3, 0, 1)) * (s.calm > 4) * (s.opened >= 8)
    intro = s.drops == 0 and s.opened < 16
    second = s.drops > 0 and s.drops % 2 == 0
    look = (scene + 2 * second) % 3  # solid star, star in a star, crossed stars

    # --- the trousers: two legs on one side, and a striped flare kicked out along the floor
    legs = (1 - act) * (1 - calm) * (not intro) * alive
    if legs > 0.02:
        first = (st["beats"] // 16) % 4
        for leg in range(2):
            out, kick = st["out"][(first + leg) % 4], st["kick"][leg]
            wide = (0.36 + 0.84 * kick) * k["flare"]
            post = (out < 0.24) & ~st["roof"]
            rgb[post] += c["plum" if s.drops else "cherry"] * legs * (0.32 + 0.6 * kick)
            band = np.floor(out / wide * 3).astype(int)
            for i, name in enumerate(("mustard", "plum", "cream") if s.drops else ("cream", "fire", "cherry")):
                rgb[st["floor"] & (band == i)] += c[name] * legs * (0.42 + 0.58 * kick)

    # --- marquee bulbs, one in three, stepping twice a beat
    show = max(f.pad["bulbs"].held, alive * (1 - calm) * (not intro) * (
        (0.75 if second or scene % 2 else 0) * act + (0.6 if scene % 2 else 0) * (1 - act)))
    if show > 0.02:
        tick = 2 * st["beats"] + (f.audio.beat > 0.5)
        lit = st["glass"] & ((st["bulb"] - tick) % 3 == 0) & st["roof"]
        rgb[lit] += c["mustard"] * show

    # --- the star: only the parts the frame cuts
    if act > 0.02:
        b = st["burst"]
        size = min(1.0, 0.7 + 0.5 * b) + 0.22 * np.exp(-((b - 1.0) / 0.45) ** 2) + 0.05 * st["kick"].max()
        hot = 1.0 if b < 1 else float(np.exp(-(b - 1) / 0.3))  # the first beat of a drop is cream
        kick = st["kick"].max()
        plane = scene % 2
        power = act * k["star"]
        turn = st["turn"] + np.pi / 2
        d = star(st["planes"][plane], turn, size, 0.5 if look == 2 else NOTCH)
        body = inside(d)
        rgb *= 1 - (body * act)[:, None]
        if look == 2:  # two stars against each other, cream where they cross
            e = star(st["planes"][1 - plane], np.pi / 2 - st["turn"], size, 0.5)
            other = inside(e)
            rgb *= 1 - (other * act)[:, None]
            rgb += np.outer(body * (1 - other) * power * (0.75 + 0.25 * kick), c["cherry"] * (1 - hot) + c["cream"] * hot)
            rgb += np.outer(other * (1 - body) * power * (0.65 + 0.25 * kick + 0.35 * hot), c["fire"])
            rgb += np.outer(body * other * power * (0.5 + 0.5 * kick), c["cream"])
        elif look == 1:  # a small star beats inside a gold outline of the big one
            rgb *= 1 - (body * act)[:, None]
            rgb += np.outer(inside(np.abs(d) - 0.055) * power, c["mustard"])
            small = inside(star(st["planes"][plane], np.pi / 2 - st["turn"], 0.62 + 0.1 * kick, NOTCH * 1.5))
            rgb += np.outer(small * body * power * (0.45 + 0.55 * kick), c["cherry"])
        else:
            main = c["fire" if second else "cherry"]
            rgb += np.outer(body * power * (0.6 + 0.35 * kick + 0.4 * hot), main * (1 - hot) + c["cream"] * hot)
            rgb += np.outer(skin(d, 0.07) * power * 0.8, c["cream"] * (1 - hot) + main * hot)
    if calm > 0.02:
        d = star(st["planes"][2], st["float"], 0.95)
        rgb += np.outer(skin(d, 0.16) * calm * alive * 0.8, c["plum"])

    rgb *= s.light
    # --- the guitar: each note a block on the neck, the last ones cooling behind it
    neck = st["necks"][scene % 4]
    heat = st["heat"]
    heat *= np.exp(-beat / 0.55)
    heat[heat < 0.2] = 0  # a cooled fret goes out, it doesn't fade to a haze
    if h.note:
        # Stretch the range played lately over the whole neck
        st["low"] = min(h.pitch, st["low"] + 0.012)
        st["high"] = max(h.pitch, st["high"] - 0.012, st["low"] + 0.12)
        fret = int(np.clip((h.pitch - st["low"]) / (st["high"] - st["low"]) * FRETS, 0, FRETS - 1))
        if fret == st["fret"]:  # the same note again still moves: bounce to the next fret
            st["side"] = -st["side"]
            fret = int(np.clip(fret + st["side"], 0, FRETS - 1))
        st["fret"] = fret
        heat[np.floor(neck) == fret] = 1.0
    now = np.floor(neck) == st["fret"]
    heat[now] = np.maximum(heat[now], 0.9 * h.level * h.shine)
    glow = heat * k["guitar"] * s.hero_light
    string = ((neck > -1) & (neck % 1 < 0.28)) * 0.11 * alive * s.hero_light * (1 - act)
    cold = 1.0 if intro else 0.0
    warm = c["fire"] * (1 - cold) + c["steel"] * cold
    rgb *= 1 - 0.9 * np.minimum(1, heat)[:, None]
    rgb += np.outer(np.minimum(1.0, glow * 1.2) + string, warm)
    rgb += np.outer(np.clip(glow - 0.6, 0, 1) * 1.6, c["cream"])
    np.clip(rgb, 0, 1, out=rgb)
