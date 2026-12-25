"""A box from the attic with a lamp burning inside it and something in front of the lamp.

The lid is hinged along the back: every kick knocks it up and a wedge of amber leaks out,
tall at the front and nothing at the hinge. Snares spring the two brass latches. Between the
knocks light comes through split planks, or one keyhole that searches the frame. The thing
inside has a head and five limbs and is only ever seen as what it blocks: a black shape
cut out of the lamplight that takes a new pose on each stab, with cold green at its fingertips.
In a breakdown the box shuts and just the fingertips feel their way along the edges.
First drop: the lid is flung back and lamplight pours out of the open mouth round a huge
shadow. Second drop: the planks burst outward, box after box, and the lantern swings loose.
Nothing is timed to the recording. The song decides how far the lid has worked open.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, box, cone, inside, skin, turned

API = 1
SONG = {"title": "Tamebsz", "artist": "", "bpm": 0, "seconds": 477}
SWATCHES = {"lamp": "#ff9a24", "brass": "#ffd98a", "thing": "#10ffa0", "attic": "#3a20c8"}
KNOBS = {"lid": Knob(1.0, 0.3, 2.0), "shadow": Knob(1.0, 0.4, 1.8)}
PADS = {"knock": Pad("fire", "lamp"), "open": Pad("hold", "brass")}
SEAM = 0.35  # metres above the middle, where the lid meets the box


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)


def setup(cube):
    rng = cube.rng
    xyz = np.asarray(cube.xyz, np.float32)
    front = np.clip((xyz[:, 2] + 1.3) / 2.6, 0, 1)
    latches = [np.linalg.norm(xyz - np.array([sx * 1.3, SEAM, 1.3]), axis=1) for sx in (-1, 1)]
    # Split planks: flat sheets of light through the lamp, each with its own lean
    planks = np.stack([np.abs(xyz @ n.astype(np.float32)) for n in unit(rng.normal(size=(9, 3)))])
    poses = unit(rng.normal(size=(64, 6, 3)) * [1, 0.75, 1])  # where the head and the limbs point
    return {"hero": Hero("stab"), "score": Score(), "at": Place(cube), "xyz": xyz, "front": front,
            "ray": unit(xyz).astype(np.float32), "latch": latches, "planks": planks, "poses": poses,
            "pose": poses[0].copy(), "n": 0, "fingers": Walkers(cube, 5), "knock": 0.0, "side": 0,
            "click": 0.0, "glint": 0.0, "clock": 0.0, "open": 0.0, "kicks": 0,
            "since": 999.0, "shut": 0.0, "drops": 0, "heard": 0}


def thing(st, wide):
    """The shadow (1 where the lamp is blocked) and the light on the tips of the limbs."""
    d, (head, *limbs) = st["ray"], st["pose"].astype(np.float32)
    dark = d @ head > 1 - 0.16 * wide
    tips = np.zeros(len(d), np.float32)
    for tip in limbs:
        n, mid = unit(np.cross(head, tip)), unit(head + tip)
        dark |= (np.abs(d @ n) < 0.13 * wide) & (d @ mid > head @ mid)
        tips = np.maximum(tips, np.clip(((d @ tip) - 0.968) / 0.006, 0, 1))
    return dark, tips


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    beats, xyz = f.dt / s.span, st["xyz"]
    if f.discontinuity:
        st["knock"] = st["click"] = st["glint"] = st["open"] = 0.0
    st["clock"] += beats
    clock = st["clock"]
    if s.ear.kick or f.pad["knock"].pressed:
        st["knock"], st["kicks"] = 1.0, st["kicks"] + 1
    if s.ear.snap:
        st["click"], st["side"] = 1.0, 1 - st["side"]
    if h.note and h.since == 0 and st["glint"] < 0.6:
        st["n"], st["glint"] = (st["n"] + 1) % 64, 1.0
    st["knock"] *= np.exp(-beats / 0.38)
    st["click"] *= np.exp(-beats / 0.3)
    st["glint"] *= np.exp(-beats / 0.7)
    st["pose"] = unit(st["pose"] + (st["poses"][st["n"]] - st["pose"]) * (1 - np.exp(-beats / 0.22)))

    quiet = s.drive < 0.4
    # A beat coming in at the start isn't the lid's moment. It has to have knocked a while, or been shut
    if f.discontinuity:
        st["since"], st["drops"], st["heard"], st["shut"] = 999.0, 0, 0, 0.0
    st["since"] += beats
    st["heard"] += bool(s.ear.kick)
    if s.drop and (st["heard"] > 48 or st["shut"] > 30):
        st["since"], st["drops"] = 0.0, st["drops"] + 1
    st["shut"] = st["shut"] + beats if quiet and s.ear.rumble < 0.5 and f.energy > 0.1 else 0.0 if s.drop else st["shut"]
    act = st["heard"] // 32 if st["drops"] == 0 else int(st["since"] // 32)
    flung = f.pad["open"].held or st["drops"] > 0 and not quiet and act % 5 in (0, 1, 3)
    burst = flung and st["drops"] > 0 and (st["drops"] % 2 == 0) != (act % 5 == 3)
    st["open"] += (float(flung) - st["open"]) * (1 - np.exp(-beats / (0.25 if flung else 1.0)))
    dark, tips = thing(st, f.knob["shadow"] * (1.25 if flung else 0.9))
    lamp = np.zeros(len(rgb), np.float32)
    y = xyz[:, 1] - SEAM

    if quiet:
        # Shut. A hairline of the seam breathes, one keyhole beam drifts, the fingers feel about
        aim = turned(xyz, clock * 0.05, 1.2 + 0.5 * np.sin(clock * 0.11))
        lamp = 0.75 * inside(cone(aim, 0.42)) * ~dark
        lamp += 0.35 * (np.abs(y) < 0.025) * (g.x * np.sin(clock * 0.2) > 0)
        st["fingers"].move(beats * np.array([0.10, 0.13, 0.08, 0.16, 0.11]))
        feel = st["fingers"].light(0.3).max(axis=1)
    else:
        feel = 0.0
        if burst:
            # The planks fly out: a cold-edged box growing through the frame every two beats
            for k in (0, 1):
                go = (clock / 4 + k / 2) % 1.0
                p = turned(xyz, 0.5 * k + clock * 0.06, 0.35, 0.3 * np.sin(clock * 0.1))
                size = 0.55 + 1.35 * go
                lamp = np.maximum(lamp, skin(box(p, size, size, size), 0.28) * (1.2 - 0.6 * go))
            swing = turned(xyz, clock * np.pi / 8, 1.35 + 0.5 * np.sin(clock * np.pi / 4))
            lamp = np.maximum(lamp, inside(cone(swing, 0.7))) * ~dark
        elif flung:
            # Out of the open mouth: everything above the seam, less a huge shadow
            lid = turned(xyz, 0, 0, 0, (0, SEAM, -1.3))
            a = 1.9 * st["open"] + 0.12 * st["knock"]
            sheet = np.abs(lid[:, 1] * np.cos(a) - lid[:, 2] * np.sin(a))
            mouth = (y > 0)
            lamp = mouth * ~dark * (0.65 + 0.35 * st["knock"])
            rgb += np.outer((sheet < 0.07) & (y > -0.05), c["brass"]) * 0.6
        else:
            kind = act % 6
            if kind in (1, 3):
                # Split planks, two at a time, changing every four beats
                k = st["kicks"] // 4
                for j in range(2 if kind == 1 else 3):
                    lamp = np.maximum(lamp, st["planks"][(k * 2 + j * 4) % 9] < 0.10)
                lamp = lamp * ~dark * (0.55 + 0.45 * st["knock"])
            if kind == 4:
                # The box itself, small and heavy, tips from side to side on every knock
                tip = (0.45 if st["side"] else -0.45) * st["knock"]
                p = turned(xyz, np.pi / 4 + clock * 0.05, 0.6, tip)
                lamp = skin(box(p, 1.12, 1.12, 1.12), 0.16) * ~dark
            if kind == 5:
                # Something leans on the front: light under it, its shadow over the floor
                lamp = (y < 0) * ~dark * (g.z * np.cos(np.floor(clock / 8) * np.pi / 2)
                                          + g.x * np.sin(np.floor(clock / 8) * np.pi / 2) > 0.8) * 0.8
            if kind == 2:
                # The keyhole hunts: it jumps a quarter turn on the bar
                turn = np.floor(clock / 4) + np.clip((clock / 4 % 1) * 6, 0, 1)
                aim = turned(xyz, turn * np.pi / 2 + 0.6, np.pi / 2 - 0.25 * np.sin(turn * 2))
                lamp = inside(cone(aim, 0.55)) * ~dark * 0.9
        if not flung:
            # The lid hops on its hinge, higher the longer the song has worked at it
            lift = f.knob["lid"] * (0.03 + (0.5 + 0.06 * min(act, 8)) * st["knock"]) * st["front"]
            wedge = (y > -0.02) & (y < lift)
            lamp = np.maximum(lamp, wedge * (0.45 + 0.55 * st["knock"]))
            if act >= 2:  # the knock now reaches the underside of the lid and runs back to the hinge
                lamp = np.maximum(lamp, (xyz[:, 1] > 0.95) * ~dark * (st["front"] > 1.05 - 0.9 * st["knock"]) * 0.8)
            rgb += np.outer((np.abs(y - lift) < 0.03) * st["front"], c["brass"]) * 0.7
        latch = st["latch"][st["side"]] < 0.10 + 0.16 * st["click"]
        rgb += np.outer(latch, c["brass"]) * st["click"]

    rgb += np.outer(lamp, c["lamp"])
    # The attic: one edge of moonlight, so the black has a depth to it
    if not flung:
        rgb += np.outer(g.edge == (act * 5) % 12, c["attic"]) * 0.3
    rgb *= s.light
    # The hero: fingertips, only where they poke out of the dark
    show = np.maximum(tips * (0.35 + 0.65 * st["glint"]) * max(h.shine, 0.5), 0.8 * feel)
    rgb *= (1 - np.minimum(show, 1))[:, None]
    rgb += np.outer(show * s.hero_light, c["thing"])
