"""Three yellow barrels bob in a row on flat night-blue water, tied to something nobody can see.
The waterline is just under the top of the cube, so the barrels ride the front rail and all the rest
is depth. Every bass note tugs one: the outer two are dragged down the front posts, the middle one
goes straight under and shows up on the floor, and then they pop back up. The kick slaps the surface,
the snare throws foam, and every eight bars they line up and are towed round the cube.

In the long silence the sea goes out and one dim barrel is left. Seven bars in, the line is struck: three
gold barrels snap taut and are yanked down each front post, a white ring of foam stays on the top rail, and
a grey snout shoves up the lower posts and waits. When the weight lands it bursts up through the floor. From then on it's also the jaws' song: two grey jaws with white teeth
bite shut across the front on the beat, with a barrel or two still caught in between.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Body Language", "artist": "M.A.N.D.Y.", "bpm": 125.16, "seconds": 329}
SWATCHES = {"water": "#0a2cc0", "line": "#4a86ff", "foam": "#dff0ff", "steel": "#6f8494", "gum": "#d3122b", "barrel": "#ffae00"}
INKS = ("water", "line", "foam", "steel", "gum", "barrel")
LINE = 0.66  # the surface
HOME = np.array([-0.58, 0.0, 0.58])


def setup(cube):
    g = Place(cube)
    F = np.float32
    front = g.z > 0.72
    return {
        "hero": Hero("bass", 45, 240), "score": Score(), "x": g.x.astype(F), "y": g.y.astype(F), "z": g.z.astype(F),
        "front": front.astype(F), "near": (0.15 + 0.85 * front).astype(F), "around": g.around.astype(F),
        "top": (g.y > 0.72).astype(F), "slope": (g.y + 1 + 0.55 * np.abs(g.x) + 0.5 * (1 - g.z)).astype(F),
        "tooth": (0.12 + 0.20 * g.lane).astype(F), "lane": g.lane.astype(F),
        # on the rails the teeth stand side by side, on the posts they hang at different lengths
        "row": ((np.mod(g.x * 3.5 + 0.25, 1.0) < 0.52) & (np.abs(g.y) > 0.72) & (np.abs(g.x) < 0.8)).astype(F),
        "rail": ((np.abs(g.y) > 0.72) & (np.abs(g.x) < 0.8)).astype(F),
        "swell": (7 * g.x + 5 * g.z).astype(F), "deep": (4.5 * g.y).astype(F),
        "tug": np.full(3, 9.0), "turn": 0, "time": 0.0, "slap": 0.0, "froth": 0.0, "tow": 0.0, "towed": 0.0, "bite": 9.0,
        "jaws": 0.0, "fin": 0.0, "hush": 0.0, "head": 0.0, "low": (g.y < 0.72).astype(F),
        "side": (np.abs(g.x) > 0.72).astype(F),
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    x, y, front = st["x"], st["y"], st["front"]
    if f.discontinuity:
        st["tug"][:] = 9
        st["towed"] = st["jaws"] = st["hush"] = st["head"] = 0.0
    alive = float(min(1.0, 3 * f.energy))
    on = float(s.drive)
    ink = np.zeros((len(INKS), len(x)), np.float32)
    water, line, foam, steel, gum, barrel = ink
    st["time"] += beats
    st["slap"] = 1.0 if ear.beat else float(st["slap"] * np.exp(-beats / 0.40))
    st["froth"] = 1.0 if ear.snap else float(st["froth"] * np.exp(-beats / 0.35))
    # The long silence, counted in the song's own beats since nothing steady is left to hear
    tempo = f.audio.bpm if 118 < f.audio.bpm < 133 else SONG["bpm"]
    if s.drop:
        st["head"] = 2.4 if st["hush"] > 28.4 else 0.0  # the snout is already halfway up
    st["hush"] = 0.0 if s.drop else st["hush"] + dt * tempo / 60 if on < 0.5 else max(0.0, st["hush"] - 0.5 * beats)
    ebb = float(np.clip((st["hush"] - 6) / 6, 0, 1))
    hit = st["hush"] - 28.4 if s.drops == 0 or s.since > 24 else -1.0  # beats since the line was struck
    since, scene = s.since + st["head"], s.scene % 4
    towing = scene in (1, 3) and on > 0.5 and since > 8
    chomping = s.drops > 0 and on > 0.4 and (scene in (0, 2) or since < 16) and since > 3.4
    ease = 1 - float(np.exp(-beats / 0.8))
    st["towed"] += (towing - st["towed"]) * ease
    st["jaws"] += (chomping - st["jaws"]) * (1.0 if chomping and since < 8 else ease)
    jaws, towed = float(st["jaws"]), float(st["towed"])

    # Which barrel goes under. Each trip down and back takes two and a half beats.
    st["tug"] += beats
    if s.drop:
        st["tug"][:] = 0.0
    elif (h.note or ear.beat and ear.beats % 4 == 0) and since > 4:
        i = (0, 2, 1, 2, 0, 1)[st["turn"] % 6]
        if st["tug"][i] > 2.0:
            st["tug"][i] = 0.0
            st["turn"] += 1

    # What's left of the water: a flat bright line, light coming down through it, and deep blue
    gone = float(np.clip(since * 1.6, 0, 1) * np.clip((3.2 - since) * 1.5, 0, 1)) if since < 3.4 else 0.0
    shafts = np.sin(st["deep"] + st["lane"] * 9 + float(st["time"] * 0.8)) > 0.15
    under = y < LINE
    body = 0.12 + 0.04 * on + 0.20 * ear.rumble * on + 0.20 * st["slap"] * on
    water += under * (0.35 + 0.65 * shafts) * st["near"] * float(body * 2.2 * (1 - 0.8 * gone) * (1 - 0.55 * jaws))
    # the slap runs down the posts from the surface as a second, paler line
    fall = LINE - 1.7 * (1 - st["slap"]) ** 1.0
    line += np.clip(1.5 - np.abs(y - fall) / 0.10, 0, 1) * st["near"] * float(st["slap"] ** 0.5 * on * 0.85 * (1 - jaws))
    ripple = LINE + 0.05 * np.sin(st["swell"] + float(st["time"] * 1.6))
    line += np.clip(1.5 - np.abs(y - ripple) / 0.07, 0, 1) * st["near"] * float(0.55 + 0.45 * st["slap"] * on)
    if st["froth"] > 0.03:
        spray = (st["top"] > 0) & (np.mod(st["lane"] * 5 + np.abs(x) * 6 + st["turn"] * 0.31, 1.0) < 0.34)
        foam += spray * st["near"] * float(st["froth"] * (0.25 + 0.55 * on))

    # Something passes underneath: a dark gap, then a grey fin, going round the floor
    st["fin"] = (st["fin"] + beats / (16 if on < 0.5 else 8)) % 1.0
    off = np.mod(st["around"] - float(st["fin"]) + 0.5, 1.0) - 0.5
    fin = np.clip(1.4 - np.abs(off) / 0.045, 0, 1) * (y < -0.55 - 4 * np.abs(off))
    steel += fin * float(1.0 * (1 - jaws))
    water *= 1 - 0.9 * (np.abs(off) < 0.11) * (y < -0.4)

    # In the long quiet the sea goes out almost to nothing
    ink *= 1 - 0.96 * ebb
    if hit >= 0:  # the strike: foam along the front top rail, and the snout shoving up the lower posts
        ring = np.clip(1.5 - np.abs(y - 0.93) / 0.16, 0, 1) * front
        foam += ring * float(1.05 * np.clip(hit * 8, 0, 1) * (0.72 + 0.28 * np.exp(-max(0.0, hit - 2) / 2)))
        shove = float(1.5 * (1 - np.exp(-max(0.0, hit - 0.9) / 0.5)) + 0.07 * np.sin(hit * np.pi))
        if shove > 0.05:
            nose = np.clip((shove - st["slope"]) * 9, 0, 1) * front
            steel += nose * 0.95
            foam += np.clip(1.4 - np.abs(shove - st["slope"] - 0.10) / 0.13, 0, 1) * front * 1.05

    # The snout: up through the middle of the floor, wider and wider
    if 1.7 < since < 4.2:
        rise = float((since - 1.7) / 1.5 * 3.1)
        grey = np.clip((rise - st["slope"]) * 8, 0, 1) * float(np.clip((4.2 - since) * 1.5, 0, 1))
        lip = np.clip(1.4 - np.abs(rise - st["slope"] - 0.15) / 0.20, 0, 1)
        water *= 1 - grey
        steel += grey * 0.95
        foam += lip * 1.1
        gum += np.clip(1.4 - np.abs(rise - st["slope"] - 0.52) / 0.12, 0, 1) * 0.9

    # The jaws: open over a beat, shut on the next, everything between them dark
    if ear.beat and (ear.beats % 2 == 0 or since < 16 or scene == 2):
        st["bite"] = 0.0
    st["bite"] += beats
    if jaws > 0.02:
        opened = float(np.clip((st["bite"] - 0.15) / 0.75, 0, 1))
        gap = 0.10 + 0.62 * opened * opened * (3 - 2 * opened)
        reach = np.abs(y + 0.05) - gap  # above 0 is inside a jaw
        flesh = np.clip((reach - st["tooth"]) * 20, 0, 1) * (1 - st["rail"])
        teeth = np.clip(reach * 20, 0, 1) * (1 - flesh) * (1 - st["rail"])
        pink = np.clip(1.4 - np.abs(reach - st["tooth"] - 0.07) / 0.07, 0, 1) * (1 - st["rail"])
        inside = front * jaws
        ink *= 1 - 0.9 * inside
        steel += inside * (flesh * 0.92 + st["rail"] * (1 - st["row"]) * 0.32)
        gum += inside * pink * 0.9
        foam += inside * (teeth + st["row"]) * float(0.75 + 0.35 * (1 - opened))

    ink *= float((1 - 0.25 * h.shine) * s.light)
    # The barrels, on top of everything
    down = np.where(st["tug"] < 2.5, np.sin(np.pi * np.clip(st["tug"] / 2.5, 0, 1)) ** 0.7, 0.0)
    if since < 4:  # all three hauled under, and held there
        down = np.full(3, min(1.0, since / 0.7))
    bob = 0.05 * np.sin(st["time"] * np.pi / 2 + np.arange(3) * 1.9) + 0.06 * st["slap"] * on
    st["tow"] += beats / 12
    held = np.zeros(len(x), np.float32)
    shown = 1.0 if since > 1.0 else 1.0 - max(0.0, since - 0.7) / 0.3
    if since > 3.4 or since < 1.0:
        for i in range(3):
            pull = float(np.clip(down[i] * 2.4, 0, 1))
            to = (-0.93, 0.0, 0.93)[i]
            bx = float(HOME[i] + 0.09 * np.sin(st["time"] * np.pi / 4 + i) + (to - HOME[i]) * pull)
            by = float(0.90 + bob[i] - 1.85 * np.clip((down[i] - 0.25) / 0.75, 0, 1))
            if towed < 0.5:
                d = np.maximum(np.abs(x - bx) - 0.20, np.abs(y - by) - 0.24)
                held = np.maximum(held, np.clip(0.5 - d * 14, 0, 1) * front * (1.0 if i == 1 else 1 - ebb))
            else:  # in line, one behind the other, twice round so the front is never empty
                a = np.mod((st["around"] + float(st["tow"]) - i * 0.105) * 2, 1.0)
                a = np.minimum(a, 1 - a)
                low = 0.9 - 1.8 * float(np.clip((down[i] - 0.25) / 0.75, 0, 1)) * (i == st["turn"] % 3)
                held = np.maximum(held, np.clip((0.075 - a) * 40, 0, 1) * (np.abs(y - low) < 0.26))
    held = held * float(shown * (0.80 + 0.35 * h.level) * (1 - 0.6 * ebb) * s.hero_light)
    if hit >= 0:  # all three snap taut at the top of both posts, then down they go, one behind the other
        went = 2.6 * float(np.clip((hit - 0.5) / 1.6, 0, 1)) ** 1.6
        held *= 0
        for i in range(3):
            held = np.maximum(held, (np.abs(y - (0.95 - 0.52 * i) + went) < 0.20) * front * st["side"])
    ink *= np.clip(1 - 1.1 * held, 0, 1)
    barrel += held * 1.1
    # and the mark they leave on the floor and the posts: their light on the water
    barrel += np.clip(0.30 - 0.5 * np.abs(y - LINE + 0.12), 0, 1) * front * under * float(0.8 * (1 - jaws) * shown * (0.4 + 0.6 * h.level) * (1 - ebb))
    ink *= alive
    rgb += ink.T @ np.stack([c[k] for k in INKS]).astype(np.float32)
