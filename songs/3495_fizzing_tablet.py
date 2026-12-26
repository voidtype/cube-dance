"""A headache tablet in a glass. A chalk-white disc drops through the glass, lands on the floor ring and spins
there with a ragged rim, while blue-silver beads tear up the front posts and a red ache pounds in the front top
corner on every kick. Tablet and ache shrink together. Each sung word lets go one fat bubble that rises up the glass.
The drop snaps the tablet in two: the halves race apart along the floor, up the posts and crack together over the
crowd, foam boils along the rim, and the ache turns cool lime. Then the broken tablet tumbles through the glass.
On the second drop there are four pieces, passing each other on the front posts."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "I Need A Painkiller (Club Mix)", "artist": "Armand Van Helden Vs. Butter Rush", "bpm": 125.0, "seconds": 325}
SWATCHES = {"chalk": "#fff6ea", "silver": "#2f8fd8", "ache": "#f0060c", "lime": "#86ff18"}
CHALK, SILVER, ACHE, LIME = range(4)


def setup(cube):
    g = Place(cube)
    side = np.minimum(np.abs(g.x), np.abs(g.z)).astype(np.float32)  # 0 in the middle of a rail, 1 at a post
    roof, floor = g.y > 0.86, g.y < -0.86
    # The way a broken half goes: out along the floor, up a post, in along the rim. 0 to 4.
    way = np.where(roof, 4 - side, np.where(floor, side, 2 + g.y)).astype(np.float32)
    cell = ((g.x + 1) * 5.5).astype(int) * 169 + ((g.y + 1) * 5.5).astype(int) * 13 + ((g.z + 1) * 5.5).astype(int)
    front = g.z > 0.8
    return {"hero": Hero("voice", 280, 1200), "score": Score(), "at": g, "side": side, "way": way, "roof": roof, "level": floor | roof,
            "front": front, "y": g.y.astype(np.float32), "foam": cube.rng.random((16, 2400)).astype(np.float32)[:, cell],
            "bead": (~roof & ~floor & (front | (g.lane > 0.75))), "lane": g.lane.astype(np.float32),
            "around": g.around.astype(np.float32), "gaps": g.gaps.astype(np.float32),
            "age": 0.0, "spin": 0.0, "rise": 0.0, "fizz": 0.3, "cool": 0.0, "kick": 0.0, "clap": 0.0, "roll": 0.0,
            "turn": 0.0, "run": 0.0, "boil": 0, "bubbles": [], "scene": 0, "burst": 0.0}


def render(f, rgb):
    st, h, c = f.state, f.state["hero"], f.colour
    g, y, side, front, level = st["at"], st["y"], st["side"], st["front"], st["level"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats, alive, drive, storm = dt / s.span, min(1.0, 3 * f.energy), s.drive, s.storm
    if f.discontinuity:
        st["bubbles"].clear()
        st.update(age=0.0, cool=0.0, run=0.0, burst=0.0)
    if s.drop or s.scene != st["scene"]:
        st["scene"], st["age"], st["run"] = s.scene, 0.0, 0.0
    if s.drop:
        st["burst"] = 1.0
    broken = storm > 0.5 and s.drops > 0
    st["age"] += beats
    st["kick"] = 1.0 if ear.beat else st["kick"] * np.exp(-beats / 0.6)
    st["clap"] = 1.0 if ear.snap and st["clap"] < 0.2 else st["clap"] * np.exp(-beats / 0.6)
    st["burst"] *= np.exp(-beats / 2.0)
    st["cool"] += (float(broken) - st["cool"]) * (1 - np.exp(-beats / (0.15 if broken else 3.0)))
    st["fizz"] += ((0.45 + 0.55 * max(storm, min(1.0, s.opened / 64))) * (0.35 + 0.65 * drive) - st["fizz"]) * (1 - np.exp(-beats / 2))
    st["spin"] += beats * (0.25 + 0.75 * drive)
    st["rise"] += beats * (0.3 + 0.5 * drive)
    st["boil"] += ear.beat
    kick, clap, cool = st["kick"] * (0.35 + 0.65 * drive), st["clap"], st["cool"]
    size = 1 - 0.55 * min(1.0, st["age"] / 32)
    ink = np.zeros((4, len(y)), np.float32)

    # Beads: hard dashes tearing up the front posts, as high as the tablet fizzes
    dash = (y * 1.1 - st["rise"] * (0.7 + 0.5 * st["lane"]) + 7 * st["lane"]) % 1.0
    ink[SILVER] = st["bead"] * (dash < 0.24) * (y < 2 * st["fizz"] - 0.7) * (0.55 + 0.35 * ear.air)
    # Foam along the rim, new clumps each beat. On the drop it runs down over the posts.
    froth = 0.06 + 0.10 * drive + 0.07 * cool + 0.35 * st["burst"]
    foam = (st["foam"][st["boil"] % 16] < froth) & (y > 0.86 - 0.9 * st["burst"])
    ink[SILVER] += foam * (0.6 * st["fizz"])
    # The snare fizzes along the front floor and rim, out from the middle
    ink[SILVER] += (front & level & (np.abs(side - (1 - clap)) < 0.22)) * (clap * drive)

    # The tablet
    white = ink[CHALK]
    if not broken:
        fall = min(1.0, st["age"] / 2)
        high = 0.95 - 1.9 * fall * fall
        teeth = (st["around"] * 8 - st["spin"]) % 1.0
        thick = 0.17 + 0.12 * (teeth > 0.6) + 0.30 * kick * size
        white += (np.abs(y - high) < thick) * (side < 0.40 + 0.65 * size) * (teeth > 0.3) * (0.65 + 0.35 * kick)
        splash = max(0.0, 1 - abs(st["age"] - 2.6) / 0.9)
        if splash > 0:
            ink[SILVER] += (np.abs(y + 1 - 1.6 * (st["age"] - 2)) < 0.12) * splash
    elif s.scene % 2 == 0:
        # Two halves race for the rim. They lurch on the beat and crack together over the crowd.
        st["run"] = (st["run"] + beats * (0.35 + 1.1 * st["kick"])) % 4.6
        for piece, at in enumerate((st["run"], 4.2 - st["run"]) if s.drops > 1 else (st["run"],)):
            behind = (at - st["way"]) * (1 - 2 * piece)
            white += (np.abs(behind) < 0.30 + 0.16 * front) * (0.7 + 0.3 * front)
            ink[LIME if piece or s.drops < 2 else SILVER] += front * (behind > 0.48) * (behind < 1.5) * (g.grain > 0.25 + 0.4 * behind) * 0.7
        met = max(0.0, st["run"] - 3.8) / 0.8
        if met > 0:
            white += (st["way"] > 4 - 0.9 * met) * (0.9 * (1 - 0.5 * met))
    else:
        # What's left tumbles through the glass, a quarter turn on each snare
        st["turn"] += (ear.snap and st["clap"] == 1.0) * 0.25
        st["roll"] += (st["turn"] + 0.06 * st["spin"] - st["roll"]) * (1 - np.exp(-beats / 0.25))
        p = turned(f.cube.xyz, 0.5 * np.sin(0.4 * st["spin"]), 0.35, np.pi * st["roll"])
        for flip in range(2 if s.drops > 1 else 1):
            gap, wide = np.abs(p[:, 0] if flip else p[:, 1]), 0.20 + 0.10 * kick
            white += (gap < wide) * (0.75 + 0.25 * kick)
            ink[LIME] += (gap > wide + 0.05) * (gap < wide + 0.20) * 0.7

    # The ache: a pounding ball in one top corner. Nothing else shows through it.
    both = cool > 0.5
    gap = np.minimum(st["gaps"][:, 3], st["gaps"][:, 7]) if both else st["gaps"][:, 3]
    ball = gap < (0.16 + (0.52 if both else 0.68) * kick) * (0.5 + 0.5 * size)
    ink *= 1 - 0.95 * ball
    ink[ACHE] += ball * ((0.5 + 0.5 * kick) * (1 - cool))
    ink[LIME] += ball * ((0.5 + 0.5 * kick) * cool)
    ink *= s.light * alive * (0.42 + 0.58 * storm)

    # The voice: each word is one fat bubble up the front of the glass
    if h.note and (not st["bubbles"] or st["bubbles"][-1] > 0.9):
        st["bubbles"] = st["bubbles"][-2:] + [0.0]
    st["bubbles"] = [b + beats * 0.9 for b in st["bubbles"] if b < 2.2]
    for b in st["bubbles"]:
        near = np.abs(y + 0.95 - b)
        ink *= 1 - 0.95 * (front & (near < 0.20) & (near > 0.11))  # a dark skin keeps it clear of the rest
        ink[CHALK] += front * (near < 0.11) * (1.1 * s.hero_light * alive)
    rgb += ink.T @ np.stack([c["chalk"], c["silver"], c["ache"], c["lime"]])
    np.clip(rgb, 0, 1, out=rgb)
