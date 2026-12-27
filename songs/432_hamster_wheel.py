"""A hamster wheel. A peach dot trots along the bottom of a candy-blue ring, and every kick rolls the
ring under him. Each sung syllable makes him jump ahead and drop a pink seed, which sticks to the
wheel and is carried round with it. When a rung passes a corner of the cube, that whole edge lights.

Intro: one rim, him, and not much else. Breakdown: the wheel only rocks and he dozes at the bottom.
Drop: the wheel stops dead and he doesn't. He goes over the top, twice round, legs in the air, and
then it rolls again. Every eight bars the wheel lies another way: facing you, sideways, three of them
in it at once, flat like a plate. In the second drop two of them loop opposite ways and cross at the top. The
third is the pink one: the wheel tips flat and is flung round all four sides of the cube, twice, before he
gets it rolling again. Through every drop the rungs run together into long bright bars.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "piri & tommy - on & on (Sudley Remix)", "artist": "", "bpm": 174, "seconds": 272}
SWATCHES = {"candy": "#0a5cff", "ice": "#9fdcff", "peach": "#ff7a30", "belly": "#ffc070", "seed": "#ff1f7a"}
KNOBS = {"pace": Knob(1.0, 0.2, 2.0), "hamster": Knob(1.0, 0.6, 1.6), "wheel": Knob(1.0, 0.2, 1.3)}
PADS = {"loop": Pad("fire", "peach"), "brake": Pad("hold", "candy")}
RUNGS, FLOOR = 8, 0.75  # rungs in the wheel, and where its lowest point is, in turns


def _wheel(cube, axle, u, v):
    """The cube seen as a wheel turning about one axle: how far round, which rim, which rungs."""
    p = cube.xyz / 1.3
    way = np.arctan2(p[:, v], p[:, u]) / (2 * np.pi) % 1.0
    end = np.abs(p[:, axle]) > 0.74
    bar = ~end
    snapped = (np.floor(way * 4) + 0.5) / 4  # all of a long bar is one rung
    outer = np.maximum(np.abs(p[:, u]), np.abs(p[:, v])) > 0.9
    return {"way": np.where(bar, snapped, way).astype(np.float32), "bar": bar, "front": end & (p[:, axle] > 0),
            "back": end & (p[:, axle] < 0), "u": p[:, u].astype(np.float32), "v": p[:, v].astype(np.float32),
            "outer": outer}


def _spot(turn):
    """A place on the square rim, this many turns round."""
    a = 2 * np.pi * turn
    c, s = np.cos(a), np.sin(a)
    m = 0.9 / max(abs(c), abs(s))
    return c * m, s * m


def _gap(way, turn):
    return np.abs((way - turn + 0.5) % 1.0 - 0.5)


def _which(track, heard):
    """Which drop this is. The deck knows it even if the song was joined halfway, otherwise it's what was heard."""
    if track is None or track.elapsed is None or not track.phrases:
        return heard
    kinds = [""] + [q.kind for q in track.phrases]
    return max(heard, sum(q.kind == "chorus" and was != "chorus" and q.time < track.elapsed + 0.5
                          for q, was in zip(track.phrases, kinds)))


def setup(cube):
    return {"hero": Hero("voice", 280, 1100), "score": Score(),
            "wheels": (_wheel(cube, 2, 0, 1), _wheel(cube, 0, 2, 1), _wheel(cube, 1, 0, 2)),
            "roll": 0.0, "rate": 0.0, "lead": 0.0, "want": 0.0, "step": 0.0, "hop": 0.0, "loop": 99.0,
            "way": 1.0, "seeds": [], "rock": 0.0, "scene": 0, "nth": 0, "hush": 1.0}


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    dt, beats = f.dt, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["seeds"].clear()
        st.update(loop=99.0, lead=0.0, want=0.0)
    if s.drop:
        st["nth"] = _which(f.track, s.drops)
    second = s.drops > 0 and st["nth"] > 0 and st["nth"] % 2 == 0
    pink = s.drops > 0 and st["nth"] % 4 == 3
    calm = s.calm > 4 and s.since > 12
    scene = s.scene % 4 if s.drops else 0
    inside = (s.ear.beats - s._began) % 32

    # He goes over the top on a drop, and once more as each eight bars run out
    if s.drop or f.pad["loop"].pressed:
        st["loop"], st["laps"] = 0.0, 2
    elif s.drops and s.ear.beat and inside == 28 and s.drive > 0.5 and st["loop"] > 8:
        st["loop"], st["laps"] = 4.0, 1
    st["loop"] += beats
    looping = st["loop"] < 8
    if s.drop:
        st["way"] = -st["way"]
        st["seeds"].clear()
    way = st["way"] * (-1 if f.reverse else 1)

    # The wheel: kicks push it, a drop stops it dead
    stopped = looping and st.get("laps") == 2 or f.pad["brake"].held or f.freeze
    push = 0.0 if stopped else (0.035 + 0.13 * s.ear.thump) * s.drive * k["pace"]
    st["rate"] = 0.0 if stopped else st["rate"] + (push - st["rate"]) * (1 - np.exp(-beats / 0.18))
    st["roll"] += way * st["rate"] * beats
    st["rock"] += beats
    sway = 0.045 * np.sin(2 * np.pi * st["rock"] / 16) if calm else 0.0
    roll = st["roll"] + sway

    # Him: a syllable sends him ahead, the wheel brings him back
    if h.note:
        st["want"] = min(0.17, st["want"] + 0.055)
        st["hop"] = 1.0
    st["want"] *= np.exp(-beats / 1.6)
    st["lead"] += (st["want"] - st["lead"]) * (1 - np.exp(-beats / 0.16))
    st["hop"] *= np.exp(-beats / 0.45)
    st["step"] += beats * (2.0 if not calm else 0.25)
    at = FLOOR - way * (st["lead"] - 0.03) + (0.6 * sway if calm else 0.0)
    if looping:
        go = st["loop"] / 8 if st["laps"] == 2 else (st["loop"] - 4) / 4
        at -= way * st["laps"] * (go + 0.06 * np.sin(2 * np.pi * go))
    clear = not st["seeds"] or _gap(at - roll, st["seeds"][-1][1]) > 0.07  # seeds never touch
    if h.note and not looping and clear:
        st["seeds"] = st["seeds"][-3:] + [[0.0, at - roll]]

    flung = pink and looping and st["laps"] == 2     # flat, and round all four sides
    w = st["wheels"][2 if flung else (0, 1, 0, 2)[scene]]
    candy = c["seed"] if pink else c["candy"]
    both = s.drops > 0 and not calm

    # --- the wheel -------------------------------------------------------------------
    turned = (w["way"] - roll) % 1.0
    if second and scene != 2:  # its two rims turn against each other
        turned = np.where(w["back"], (w["way"] + roll) % 1.0, turned)
    long = both and s.storm > 0.6              # in a drop they join up into three long bars
    cell = turned * (3 if long else RUNGS)
    rung = (cell % 1.0) < (0.38 if long else 0.25)
    pale = rung & (cell.astype(int) % (3 if long else 4) == 0)  # one of them is ice, so you can see it turn
    where = w["front"] * 1.0 + (w["back"] & w["outer"]) * (0.8 if both else 0.0) + w["bar"] * (0.9 if both else 0.0)
    if calm:
        where = where * (_gap(w["way"], FLOOR) < 0.19)
    if not s.drops and s.opened < 32 and not calm:
        where = where * (_gap(w["way"], FLOOR) < 0.13 + 0.012 * s.opened)  # the ring builds up from under him
    glow = ((0.72 + 0.35 * s.ear.thump) if long else (0.5 + 0.45 * s.ear.thump)) * (0.5 if stopped and looping else 1.0) * (0.5 if calm else 1.0)
    glow *= k["wheel"] * alive * (1 - (0.15 if long else 0.35) * h.shine)
    if flung:                                  # a third of the ring at a time, a hard white-hot front and a long tail
        go = st["loop"] / 8
        front = way * 2 * (1 - (1 - go) ** 1.6)
        back = (way * (front - w["way"])) % 1.0
        ring = np.clip(1.15 - back / 0.55, 0, 1) * (back < 0.36)
        hit = np.exp(-st["loop"] / 0.45) * w["bar"]     # and all four posts at once as it goes
        rgb += c["seed"] * (np.maximum(ring, hit) * alive * 1.1)[:, None] + c["ice"] * ((back < 0.05) * 0.8 * alive)[:, None]
        glow = 0.0
    rgb += candy * ((rung & ~pale) * where * glow)[:, None]
    rgb += c["ice"] * (pale * where * glow * 0.8)[:, None]
    if looping and st["laps"] == 2:  # brakes: the whole near rim, one hard ice-blue line, dying away
        grip = np.exp(-st["loop"] / 0.9)
        rgb += candy * (w["front"] & w["outer"])[:, None] * (1.0 * grip)

    # Seeds ride round with the rungs
    for seed in st["seeds"]:
        seed[0] += beats
        left = 1 - seed[0] / 10
        if left > 0:
            on = (_gap(w["way"], seed[1] + roll) < 0.02) & (w["front"] | w["bar"])
            rgb[on] = c["seed"] * (min(1.0, 1.6 * left) * alive * (0.5 if looping else 1.0))
    # The two bars before a drop sink to a third, so that it has somewhere to come from
    st["hush"] += ((0.33 if s.togo < 8 else 1.0) - st["hush"]) * (1 - np.exp(-beats / (0.05 if s.since < 1 else 0.6)))
    rgb *= s.light * (1.0 if s.since < 1 else st["hush"])

    # --- the hamster, last -----------------------------------------------------------
    size = 0.20 * k["hamster"] * f.size
    who = [(at, 1.0)]
    if scene == 2 and s.drops and not calm:
        who += [(at + 0.085, 0.75), (at - 0.085, 0.75)]
    if looping and second:
        who = [(at, 1.0), (2 * FLOOR - at, 1.0)]  # the other one goes the other way
    bright = s.hero_light * alive * (0.55 + 0.45 * np.sin(np.pi * st["rock"] / 4) ** 2 if calm and not h.on else 1.0)
    near = w["front"] | w["bar"] | (w["back"] if both else False)
    for turn, big in who:
        if looping:  # what's left in the air behind him
            behind = (way if turn == at else -way) * (w["way"] - turn) % 1.0
            tail = np.clip(1 - behind / 0.22, 0, 1) ** 1.5 * near
            rgb *= (1 - 0.8 * np.minimum(1, 2 * tail))[:, None]
            rgb += c["peach"] * (0.75 * tail * bright)[:, None]
        u, v = _spot(turn)
        far = np.hypot(w["u"] - u, w["v"] - v)
        body = np.clip((size * big * (1 + 0.45 * st["hop"]) - far) * 14, 0, 1) * near
        clear = np.clip((size * big + (0.16 if not flung else 0.08) - far) * 14, 0, 1) * near
        rgb *= (1 - clear)[:, None]
        rgb += (c["peach"] + (c["belly"] - c["peach"]) * 0.75 * st["hop"] ** 2)[None] * (body * bright)[:, None]
        # Two pairs of legs, swapping over as he trots and flung wide when he's in the air
        for j, foot in enumerate((-0.062, 0.062)):
            down = 1.0 if looping else float((st["step"] + 0.5 * j) % 1.0 < 0.5)
            leg = (_gap(w["way"], turn + foot * (1.35 if looping else 1.0)) < 0.009) & near & ~w["bar"]
            rgb[leg] = c["peach"] * (bright * (0.15 + 0.85 * down))
    f.light("loop", c["peach"], 0.3 + 0.7 * st["hop"])
