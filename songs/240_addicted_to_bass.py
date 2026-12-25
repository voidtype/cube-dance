"""The cube is a subwoofer cabinet and the bass is the only thing that can move it.

Hard square rings of chrome sit dead still on the frame. Each bass note shoves the whole stack one
step: out from the middle of the cone, round the lip, down the four long sides of the box, and shut
at the back. They overshoot and spring back like rubber. No bass, no movement.
The intro is one thin square, the mouth of the cone, and the first cobalt squares coming off it. In a
verse only two of the four long sides are wired up. In a breakdown the stack lets go: all that's left is
the thin outline of an empty cabinet. One solid chrome post is knocked on round it by the bass, and a
beam as wide as the voice is loud burns white where it cuts the metal.
Before a drop the amp charges: its red standby light creeps out from one corner, a step a beat, as
the squares go out. Then black, then four booms. The first drop is one huge square that jumps off the
cone, runs down the box and slams shut. In the second, two half squares pass each other like a zip.
In the third, two woofers stand side on and the metal goes red where they cross. In the fourth the
amp itself blows, from the red corner. From the third on, the loudest notes clip red.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, tube, turned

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
    # Two of the four long sides, for each way the box can face
    halves = [p[:, k] > 0 for k in (1, 1, 0, 1, 1, 0)]
    lamp = np.linalg.norm(cube.xyz - cube.corner_xyz[5], axis=1) < 0.22
    # The cabinet's outermost line: one unbroken thin box
    outline = np.sort(np.abs(cube.xyz), axis=1)[:, 1] > 1.26
    return {"outline": outline, "hero": Hero("bass", 40, 170), "score": Score(), "at": at, "paths": paths, "halves": halves, "lamp": lamp,
            "size": np.zeros(RINGS, np.float32), "goal": 0.0, "push": 0.0, "speed": 0.0,
            "hit": 0.0, "blast": 9.0, "tumble": 0.0, "gleam": 0.0, "second": 0.0, "gap": 9.0,
            "voice": Hero("voice"), "scene": 0, "knock": 0.0, "adrift": 0.0, "clip": 0.0}


def stack(s, q, step, push, duty):
    """Square rings with hard sides. The brightness and which part of the ring each light is in."""
    where = q / step - push
    ring = np.floor(where)
    part = where - ring
    wide = duty * s["size"][ring.astype(int) % RINGS]
    return ((part < wide) & (wide > 0.02)).astype(np.float32), part / np.maximum(wide, 0.02)


def boom(st, rgb, c, scene, kind, n, t):
    """One boom, t from 0 to 1. The whole mouth is there at once, holds, then tears off down the box."""
    run = 1 - (1 - min(1.0, max(0.0, (t - 0.22) / 0.78))) ** 1.7
    head, white = 1.30 + 3.7 * run, 1.31 - 0.8 * min(1.0, 3 * run)

    def square(q):
        gone = head - q
        return (gone > 0) & (gone < 1.35), (gone > 0) & (gone < white)

    rgb[:] = 0
    if kind == 3:  # the amp blows: a hard shell from the red corner, then from the one facing it
        far = st["at"].gaps[:, 5 if n % 2 == 0 else 2]
        edge = 1.0 + 0.85 * run
        back = edge - 1.0 + 0.45 * min(1.0, 4 * run)  # a full corner of the frame, then a shell
        rgb[(far < edge) & (far > back)] = c["chrome"]
        rgb[(far < edge) & (far > back) & (far < back + 0.28)] = c["standby"]
        return
    path = (scene + (n if kind else 3 * (n % 2))) % 6
    body, front = square(st["paths"][path])
    if kind == 1:  # half a square each way, on different sides, so they pass like a zip
        side = st["halves"][path]
        body2, front2 = square(st["paths"][(path + 3) % 6])
        body, front = np.where(side, body, body2), np.where(side, front, front2)
    rgb[body] = c["cobalt"]
    rgb[front] = c["chrome"]
    if kind == 2:
        body2, front2 = square(st["paths"][(path + 1) % 6])
        rgb[front2 & ~body] = c["cobalt"]
        rgb[front2 & body] = c["standby"]


def render(f, rgb):
    st, c, h, at = f.state, f.colour, f.state["hero"], f.state["at"]
    s = st["score"].follow(f, h)
    st["voice"].hear(f.audio, s.ear, f.dt, s.span)
    beats = f.dt / s.span
    if f.discontinuity:
        st["size"][:] = 0
        st.update(goal=0.0, push=0.0, speed=0.0, hit=0.0, blast=9.0, second=0.0, gap=9.0, adrift=0.0, clip=0.0)
    way = 0 if f.freeze else -1 if f.reverse else 1
    st["blast"] += beats
    st["gap"] += beats
    st["gleam"] += beats * way * 0.11

    song = f.track.phrase if f.track else None
    chorus = s.storm > 0.6 or bool(song and song.kind == "chorus" and s.drops and s.calm < 8)

    # The breakdown, from the deck if it knows, or because the beat has gone
    loose = bool(song and song.kind == "down" and s.since > 4)
    st["adrift"] += float(np.clip(float(loose) - st["adrift"], -beats / 0.5, beats / 2))
    rest = max(st["adrift"], float(np.clip((s.calm - 4) / 4, 0, 1)))
    # The charge before a drop, a step a beat
    charge = float(np.clip((33 - np.ceil(s.togo)) / 32, 0, 1)) if s.togo < 33 and not chorus else 0.0

    # One note, one shove. The new ring is as thick as the note is loud.
    blow = s.drop or f.pad["blow"].pressed
    if s.scene != st["scene"]:  # two more booms every eight bars, while the chorus lasts
        st["scene"] = s.scene
        if chorus and s.since > 20:
            st["blast"] = 2.0
    if blow:
        st["size"][:] = np.where(np.arange(RINGS) % 4 < 3, 1.0, 0.0)
        st["goal"] += 8 * (way or 1)
        st["blast"], st["hit"] = 0.0, 1.0
    elif (h.note or s.ear.beat) and st["gap"] > 0.45 and rest >= 1:
        st["gap"], st["hit"] = 0.0, 1.0
        st["knock"] += way
    elif (h.note or s.ear.beat) and st["gap"] > 0.45 and st["blast"] > 1.5:
        st["gap"] = 0.0
        st["goal"] += way
        n = int(st["goal"])
        # Every fourth place stays empty, so the stack reads as groups on the move
        st["size"][-n % RINGS] = 0.0 if n % 4 == 0 else 0.45 + 0.55 * h.level
        st["hit"] = 1.0
        if s.drops >= 3 and chorus and n % 4 == 1 and h.level > 0.6:
            st["clip"] = 1.0
    # A stiff rubber surround: it overshoots, then settles
    left = min(beats, 0.5)
    while left > 0:
        d = min(left, 0.02)
        st["speed"] += d * (260 * (st["goal"] - st["push"]) - 17 * st["speed"])
        st["push"] += d * st["speed"]
        left -= d
    st["hit"] *= np.exp(-beats / 0.8)
    st["clip"] = max(0.0, st["clip"] - beats / 1.5)
    st["tumble"] += (st["knock"] * 1.6 - st["tumble"]) * (1 - np.exp(-beats / 0.18))

    scene = s.scene if s.drops or s.opened > 8 else 0
    q = st["paths"][scene % 6]
    step = 1.0 if chorus else 1.6
    push = st["push"] + 0.12 * h.level * f.knob["shove"]
    lit, part = stack(st, q, step, push, 0.6 - 0.16 * st["second"] if step == 1.0 else 0.42 if s.drops else 0.5)
    if s.drops == 0 and not chorus:  # the intro is just the cone and as much box as has been earned
        lit *= q < 1.0 + min(3.0, s.opened / 16)
    if not chorus:
        if s.drops:  # a verse has two of its four sides wired up
            lit *= st["halves"][scene % 6] ^ bool(scene // 2 % 2)
        mouth = st["outline"] & (q <= 1.0)  # the mouth of the cone, one thin square that never goes out
        rgb[mouth] = c["cobalt"] * (0.5 + 0.5 * st["hit"]) * (1 - rest) * (1 - 0.6 * charge) * min(1.0, 3 * f.energy + 0.25)
    # Chrome: a white sky, a black horizon and cobalt ground, sliding over the metal
    shine = np.sin(2 * np.pi * (0.55 * at.x + 0.8 * at.y - 0.4 * at.z + st["gleam"]))
    sky = (shine > 0.25) * f.knob["chrome"]
    lip = part > 0.72  # the leading side of each ring is always polished
    held = float(f.pad["two woofers"].held)  # the pad brings the woofers back even in a breakdown
    glow = (0.38 + 0.62 * st["hit"]) * (1 - rest * (1 - held * st["second"])) * min(1.0, 3 * f.energy + 0.25) * (1 - 0.6 * charge)
    white = np.where(lip, 1.0, 0.45 * sky) * (0.35 + 0.65 * s.storm)

    two = s.drops >= 2 and chorus and (s.scene % 2 == 1 or s.drops >= 4) or f.pad["two woofers"].held
    st["second"] += (float(two) - st["second"]) * (1 - np.exp(-beats / 0.5))
    if st["second"] > 0.02:
        other, _ = stack(st, st["paths"][(scene + (3 if s.drops >= 4 and s.scene % 2 == 0 else 1)) % 6], step, push, 0.34)
        both = lit * other
        late = float(s.drops >= 4)  # the last chorus keeps both woofers at full power
        solo = 1 - (0.55 - 0.45 * late) * st["second"]
        rgb += (other * (1 - lit) * st["second"] * glow * (0.6 + 0.3 * late))[:, None] * c["steel"]
        rgb += (both * st["second"] * glow)[:, None] * c["standby" if held else "chrome"]  # the pad burns the crossing red
        lit = lit * solo
        white = white * (1 - (0.8 - 0.4 * late) * st["second"])
    rgb += (lit * glow)[:, None] * ((1 - white)[:, None] * c["cobalt"] + white[:, None] * c["chrome"])
    if st["clip"] > 0:  # too loud: the polished lips clip red
        rgb[(lit > 0) & (part > 0.55)] = c["standby"] * min(1.0, 2 * st["clip"])

    # The drop: four booms, one a beat, with nothing else on. The box turns for each.
    if st["blast"] < 4:
        n = int(st["blast"])
        kind = max(s.drops, 1) - 1 + (s.scene if s.drops >= 3 else 0)  # late on, every return is another kind
        if held:  # both woofers fire, or if they already are, they pass like a zip
            kind = 1 if kind % 4 == 2 else 2
        boom(st, rgb, c, scene, kind % 4, n, st["blast"] - n)

    # The empty cabinet, hanging. The bass knocks it round, the voice is a beam across it.
    if rest > 0 and st["blast"] >= 4:
        turn = st["tumble"] * 2 * np.pi / 64
        v = st["voice"].level
        metal = st["outline"]
        post = at.post & (at.quarter == int(st["knock"] // 2) % 4)
        beam = inside(tube(turned(f.cube.xyz, 0.4 - turn, 1.0, 0.5 * np.sin(turn)), 0.25 + 0.6 * v)) > 0.5
        rgb[metal] += rest * (0.5 + 0.35 * st["hit"]) * (1 - 0.6 * held) * c["cobalt"]
        rgb[beam & metal] = rest * c["chrome"]
        rgb[post] = rest * c["chrome"] + (1 - rest) * rgb[post]

    rgb *= s.light
    # The amp never goes off: all that's left in the dark
    dark = 1 - s.light
    rgb[st["lamp"]] = rgb[st["lamp"]] * s.light + c["standby"] * max(0.9 * dark, 0.45 * rest, 0.4 * (f.energy < 0.05))
    if charge > 0:  # creeping out along the three edges that meet at the amp
        rgb[at.gaps[:, 5] < 0.10 + 0.55 * charge] = c["standby"] * (0.85 if s.togo > 1 else 0.0)
        if s.togo <= 1:
            rgb[st["lamp"]] = c["standby"] * 0.5
    np.clip(rgb, 0, 1, out=rgb)
