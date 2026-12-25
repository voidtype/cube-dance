"""The cube is a subwoofer cabinet and the bass is the only thing that can move it.

Hard square rings of chrome sit dead still on the frame. Each bass note shoves the whole stack one
step: out from the middle of the cone, round the lip, down the four long sides of the box, and shut
at the back. They overshoot and spring back like rubber. No bass, no movement.
The intro is one cone and a few cobalt squares. In a breakdown the cone lets go and an empty chrome
cabinet tumbles slowly in the dark, glinting with the voice. Before a drop only the amp's red standby
light is left. The drop is four booms,
each one huge square that leaves the cone, runs down the box and slams shut at the back. Two
more come every eight bars. From the second drop
there are two woofers, side on to each other, and the frame burns white where their rings cross.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, box, inside, turned

API = 1
SONG = {"title": "Addicted to Bass", "artist": "Puretone", "bpm": 164.99, "seconds": 235}
SWATCHES = {"cobalt": "#0030ff", "deep": "#001a9c", "chrome": "#dcecff", "steel": "#5f8cc8", "standby": "#ff1408"}
KNOBS = {"shove": Knob(1.0, 0.3, 1.6), "chrome": Knob(1.0, 0, 1.3)}
PADS = {"blow": Pad("fire", "chrome"), "two woofers": Pad("hold", "cobalt")}
RINGS = 64


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1)
    # How far sound travels to each light: 0 mid-cone, 1 at the lip, 3 at the back rim, 4 closed.
    paths = []
    for axis, sign in ((2, 1), (0, 1), (1, -1), (2, -1), (0, -1), (1, 1)):
        u, v = (np.abs(p[:, i]) for i in range(3) if i != axis)
        face = np.clip(u + v - 1, 0, 1)
        depth = 1 - sign * p[:, axis]
        q = np.where(depth < 0.12, face, np.where(depth > 1.88, 4 - face, 1 + depth))
        paths.append(q.astype(np.float32))
    lamp = np.linalg.norm(cube.xyz - cube.corner_xyz[5], axis=1) < 0.22
    return {"hero": Hero("bass", 40, 170), "score": Score(), "at": at, "paths": paths, "lamp": lamp,
            "size": np.zeros(RINGS, np.float32), "goal": 0.0, "push": 0.0, "speed": 0.0,
            "hit": 0.0, "blast": 9.0, "tumble": 0.0, "gleam": 0.0, "second": 0.0, "gap": 9.0,
            "voice": Hero("voice"), "scene": 0}


def stack(s, q, step, push, duty):
    """Square rings with hard sides. The brightness and which part of the ring each light is in."""
    where = q / step - push
    ring = np.floor(where)
    part = where - ring
    wide = duty * s["size"][ring.astype(int) % RINGS]
    return ((part < wide) & (wide > 0.02)).astype(np.float32), part / np.maximum(wide, 0.02)


def render(f, rgb):
    st, c, h, at = f.state, f.colour, f.state["hero"], f.state["at"]
    s = st["score"].follow(f, h)
    st["voice"].hear(f.audio, s.ear, f.dt, s.span)
    beats = f.dt / s.span
    if f.discontinuity:
        st["size"][:] = 0
        st.update(goal=0.0, push=0.0, speed=0.0, hit=0.0, blast=9.0, second=0.0, gap=9.0)
    way = 0 if f.freeze else -1 if f.reverse else 1
    st["blast"] += beats
    st["gap"] += beats
    st["tumble"] += beats * way
    st["gleam"] += beats * way * 0.11
    rest = float(np.clip((s.calm - 4) / 4, 0, 1))

    # One note, one shove. The new ring is as thick as the note is loud.
    blow = s.drop or f.pad["blow"].pressed
    song = f.track.phrase if f.track else None
    chorus = s.storm > 0.6 or bool(song and song.kind == "chorus" and s.drops and s.calm < 8)
    if s.scene != st["scene"]:  # two more booms every eight bars, while the chorus lasts
        st["scene"] = s.scene
        if chorus and s.since > 20:
            st["blast"] = 2.0
    if blow:
        st["size"][:] = np.where(np.arange(RINGS) % 4 < 3, 1.0, 0.0)
        st["goal"] += 8 * (way or 1)
        st["blast"], st["hit"] = 0.0, 1.0
    elif (h.note or s.ear.beat) and st["gap"] > 0.45 and rest < 1 and st["blast"] > 1.5:
        st["gap"] = 0.0
        st["goal"] += way
        n = int(st["goal"])
        # Every fourth place stays empty, so the stack reads as groups on the move
        st["size"][-n % RINGS] = 0.0 if n % 4 == 0 else 0.45 + 0.55 * h.level
        st["hit"] = 1.0
    # A stiff rubber surround: it overshoots, then settles
    left = min(beats, 0.5)
    while left > 0:
        d = min(left, 0.02)
        st["speed"] += d * (260 * (st["goal"] - st["push"]) - 17 * st["speed"])
        st["push"] += d * st["speed"]
        left -= d
    st["hit"] *= np.exp(-beats / 0.8)

    scene = s.scene if s.drops or s.opened > 8 else 0
    q = st["paths"][scene % 6]
    step = 1.0 if chorus else 1.6
    push = st["push"] + 0.12 * h.level * f.knob["shove"]
    lit, part = stack(st, q, step, push, 0.6 if step == 1.0 else 0.42)
    if s.drops == 0 and not chorus:  # the intro is just the cone and as much box as has been earned
        lit *= q < 1.0 + min(3.0, s.opened / 16)
    # Chrome: a white sky, a black horizon and cobalt ground, sliding over the metal
    shine = np.sin(2 * np.pi * (0.55 * at.x + 0.8 * at.y - 0.4 * at.z + st["gleam"]))
    sky = (shine > 0.25) * f.knob["chrome"]
    lip = part > 0.72  # the leading side of each ring is always polished
    glow = (0.38 + 0.62 * st["hit"]) * (1 - rest) * min(1.0, 3 * f.energy + 0.25)
    white = np.where(lip, 1.0, 0.45 * sky) * (0.35 + 0.65 * s.storm)

    two = s.drops >= 2 and s.scene % 2 == 1 or f.pad["two woofers"].held
    st["second"] += (float(two) - st["second"]) * (1 - np.exp(-beats / 0.5))
    if st["second"] > 0.02:
        other, _ = stack(st, st["paths"][(scene + 1) % 6], step, push, 0.45)
        both = lit * other
        solo = 1 - 0.55 * st["second"]
        rgb += (other * (1 - lit) * st["second"] * glow * 0.6)[:, None] * c["steel"]
        rgb += (both * st["second"] * glow)[:, None] * c["chrome"]
        lit = lit * solo
        white = white * (1 - 0.8 * st["second"])
    rgb += (lit * glow)[:, None] * ((1 - white)[:, None] * c["cobalt"] + white[:, None] * c["chrome"])

    # The drop: four booms, one a beat. Each is the whole mouth of the cone, then the four long
    # sides, then the back, one part at a time with nothing else on. The box turns for each boom.
    if st["blast"] < 4:
        boom = int(st["blast"])
        head = 4.9 * (1 - (1 - st["blast"] % 1) ** 1.7)
        way_in = st["paths"][(scene + (boom if s.drops >= 2 else 3 * (boom % 2))) % 6]
        gone = head - way_in
        rgb[:] = (((gone > 0) & (gone < 1.3)).astype(np.float32))[:, None] * c["cobalt"]
        rgb[(gone > 0) & (gone < 0.5)] = c["chrome"]

    # The empty cabinet, tumbling. The voice polishes it.
    if rest > 0:
        turn = st["tumble"] * 2 * np.pi / 64
        p = turned(f.cube.xyz, turn, 0.6 + 0.4 * np.sin(turn * 0.7), turn * 0.5)
        v = st["voice"].level
        frame = box(p, 1.05, 1.05, 1.05)
        ring = inside(np.abs(frame) - 0.07 - 0.10 * v)
        rgb += (inside(frame) * rest * 0.16)[:, None] * c["deep"]
        rgb += (ring * rest * (0.3 + 0.7 * v))[:, None] * np.where((shine > 0)[:, None], c["chrome"], c["cobalt"])

    rgb *= s.light
    # The amp never goes off: all that's left in the dark
    dark = 1 - s.light
    rgb[st["lamp"]] = rgb[st["lamp"]] * s.light + c["standby"] * max(0.9 * dark, 0.45 * rest, 0.4 * (f.energy < 0.05))
    np.clip(rgb, 0, 1, out=rgb)
