"""A stolen van at a drive-in. The front square of the frame is the screen, dim plum, and each lead note is a
bar of picture on it, high notes high up. While the beat plays the reel slips: every kick rolls the picture down a
step and every snare flashes the headlights of the cars parked down both sides. Down on the floor square crimson tail-lights queue: creep, brake,
creep, brake. The drop drives the van straight through the picture. The torn magenta sheet flies at the crowd
with a black van-shaped hole in its foot and two headlamps blazing out of the hole. Then it does laps of the
floor, its beam whitening each post it passes, and bursts out of the front, a side, the front, the other side. By the second drop
there are two of them, coming through opposite walls.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "What So Not Remix", "artist": "Van She", "bpm": 128.0, "seconds": 367}
SWATCHES = {"plum": "#7a1fc0", "crimson": "#ff1020", "magenta": "#ff1c8c", "lamp": "#fff1d0"}
# Which part of the drive comes when: 0 through the picture, 1 laps, 2 every wall, 3 in reverse
FIRST, AGAIN = (0, 1, 2, 3), (2, 1, 0, 3)


def setup(cube):
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    at = Place(cube)
    # The way round the outside, 8 to a lap: 0-2 the front from left to right, 2-4 the right side...
    side = np.abs(x) > np.abs(z)
    lap = np.where(side, np.where(x > 0, 3 - z, 7 + z), np.where(z > 0, 1 + x, 5 - x)).astype(np.float32)
    # Paper tears in strips: every strip of lights is cut into short lengths, each with its own luck
    luck = np.zeros(cube.n, np.float32)
    for run in cube.runs:
        n = run.stop - run.start
        size = 9
        luck[run] = np.repeat(cube.rng.random(n // size + 1), size)[:n]
    walls = []                                       # for each wall: across it, and its depth towards the outside
    for along, out in ((x, z), (-z, x), (-x, -z), (z, -x)):
        walls.append((along, out))
    return {"hero": Hero("lead", 300, 1200), "score": Score(), "x": x, "y": y, "z": z, "lap": lap % 8, "luck": luck,
            "walls": walls, "floor": (y < -0.70), "post": at.post, "top": y > 0.74,
            "van": 0.6, "go": 0.0, "brake": 0.0, "flare": 0.0, "bar": 0.0, "pitch": 0.5, "kick": 0.0, "clock": 0.0,
            "tear": 0, "steer": 0.0, "snap": 0.0, "roll": 0.0, "slip": 0.0}


def ring(a):
    """Shortest way round an 8-long lap."""
    return (a + 4) % 8 - 4


def burst(rgb, st, c, wall, how, vx, keep, sheet, lamps, colour, y):
    """One torn sheet in one wall, with a van-shaped hole and two lamps shining out of it."""
    across, out = st["walls"][wall]
    place = -1.0 + 2.0 * how                          # the sheet flies from the far side to this one
    thick = np.float32(0.30 if how < 0.99 else 0.22)
    near = np.clip((thick - np.abs(out - np.float32(place))) * 30 + 0.5, 0, 1)
    luck = (st["luck"] + st["tear"] * 0.618) % 1.0
    hole = np.maximum(np.abs(across - np.float32(vx)) - 0.70, y - 0.15)   # negative inside the van
    rim = np.clip(1.5 - np.abs(hole - 0.10) * 12, 0, 1)
    paper = near * (hole > 0) * np.maximum((luck < keep) * np.float32(0.75), rim)
    if how < 0.99:                                    # shreds trail behind it
        gone = np.float32(place) - out
        paper = np.maximum(paper, (gone > 0) * (gone < 0.9) * (luck < 0.40) * 0.6)
    rgb += c["magenta"] * (paper * np.float32(sheet))[:, None]
    if lamps > 0.01:
        gap = np.minimum(np.abs(across - np.float32(vx - 0.38)), np.abs(across - np.float32(vx + 0.38)))
        lamp = np.clip((0.19 - np.maximum(gap, np.abs(y + 1.0) - 0.16)) * 25 + 0.5, 0, 1) * (out > 0.80)
        rgb += colour * (lamp * np.float32(lamps))[:, None]


def render(f, rgb):
    st, c, h, y = f.state, f.colour, f.state["hero"], f.state["y"]
    s = st["score"].follow(f, h)
    if f.discontinuity:
        st["flare"] = st["bar"] = 0.0
    b = 0.0 if f.freeze else f.dt / s.span
    way = -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    show = s.storm > 0.4 and s.drops > 0
    st["clock"] += b
    if s.drop:
        st["clock"] = 0.0
    if s.ear.beat:
        st["tear"] += 1
        if s.drive > 0.4:
            st["kick"] = 1.0
            st["roll"] += 0.5
    st["kick"] *= np.exp(-b / 0.35)
    st["snap"] = 1.0 if s.ear.snap and s.drive > 0.4 else st["snap"] * np.exp(-b / 0.3)
    st["slip"] += (st["roll"] - st["slip"]) * (1 - np.exp(-b / 0.12))
    if h.note:
        st["flare"] = st["bar"] = 1.0
        st["pitch"] = h.pitch
    st["flare"] *= np.exp(-b / 0.4)
    st["bar"] *= np.exp(-b / (0.15 if not h.on else 1.5))
    gone = s.light

    # --- the picture and the queue, whenever the van isn't out ---
    if not show:
        screen = np.clip((st["z"] - 0.72) * 20, 0, 1)
        flicker = 0.85 + 0.15 * np.sin(st["clock"] * 9.0) * np.sin(st["clock"] * 3.7)
        # The film cuts every two beats: two opposite quarters of the picture light, the other two go dark
        cut = ((st["x"] > 0) ^ (y > 0)) == (int(st["clock"] // 2) % 2 == 0)
        rgb += c["plum"] * (screen * (0.14 + 0.86 * cut) * np.float32((0.60 if s.drops else 0.52) * flicker * alive * gone))[:, None]
        height = np.float32(-0.9 + 1.8 * np.clip(st["pitch"], 0, 1))
        half = 0.24 if s.drive > 0.4 else 0.34
        bar = screen * np.clip((half - np.abs(y - height)) * 30 + 0.5, 0, 1)
        rgb += c["magenta"] * (bar * np.float32(1.6 * st["bar"] * alive * s.hero_light))[:, None]
        if s.drive > 0.4:
            # Two slabs of picture slide down the screen, half a slab a kick, wrapping at the foot
            slab = np.abs((y + np.float32(st["slip"])) % 1.0 - 0.5) < 0.22
            rgb += c["plum"] * (screen * slab * np.float32((0.55 + 0.6 * st["kick"]) * s.drive * alive * gone))[:, None]
            # The cars parked down both sides flash their headlights on the snare
            for across, out in st["walls"][1::2]:
                row = (out > 0.8) * (np.abs(y + 0.05) < 0.34) * (np.abs(across) > 0.72)
                rgb += c["lamp"] * (row * np.float32(1.1 * st["snap"] * alive * gone))[:, None]
        else:                                          # the projector, at the far end
            across, out = st["walls"][2]
            box = (out > 0.8) & (y > 0.8) & (np.abs(across) < 0.14)
            rgb += c["lamp"] * (box * np.float32((0.35 + 0.65 * st["bar"]) * alive * gone))[:, None]
        # Creep for two beats, brake for two
        bar4 = st["clock"] % 4
        slow = s.drive < 0.4
        moving = bar4 < 2
        st["van"] = (st["van"] + b * way * (0.42 if moving else 0.0) * (0.4 if slow else 1.0)) % 8
        st["brake"] += ((0.0 if moving else 1.0) - st["brake"]) * (1 - np.exp(-b / 0.12))
        cars = 1 if s.opened < 32 and not s.drops else 2 if slow or s.opened < 96 else 3
        for i in range(cars):
            gap = np.abs(np.abs(ring(st["lap"] - np.float32(st["van"] - 8 / cars * i))) - 0.36)
            size = 0.13 + 0.08 * st["brake"]
            light = st["floor"] * np.clip((size - gap) * 30 + 0.5, 0, 1)
            power = (0.55 + 0.95 * st["brake"] + 0.3 * st["kick"] * s.drive) * alive * gone * (0.8 if slow else 1)
            rgb += c["crimson"] * (light * np.float32(power))[:, None]
        return

    # --- the van's out ---
    scene = (FIRST if s.drops % 2 else AGAIN)[int(s.scene) % 4]
    two = s.drops > 1
    blaze = (0.85 + 0.6 * st["flare"] + 0.3 * st["kick"]) * alive
    keep = 0.42 + 0.40 * st["kick"]
    sheet = 1.0 + 0.55 * st["kick"]
    # What's left of the screen hangs on the front all the way through, and tears again on every beat
    rags = (st["z"] > 0.80) * ((st["luck"] + st["tear"] * 0.382) % 1.0 < 0.55)
    new = np.exp(-s.since / 1.5)                       # white-hot magenta as the van hits it
    rgb += (c["plum"] * np.float32((0.55 + 0.45 * st["kick"]) * alive) + c["magenta"] * np.float32(1.2 * new * alive)) * rags[:, None]
    # The snare is a flash of high beam up the side walls
    beams = (np.abs(st["z"]) < 0.62) * (np.abs(y) > 0.8)
    rgb += c["lamp"] * (beams * np.float32(0.8 * st["snap"] * alive))[:, None]
    if s.since < 8:                                    # through the picture, whichever drop it is
        how = min(1.0, 0.40 + 0.6 * (s.since / 1.2) ** 1.3)
        torn = max(keep, 1.0 - 0.07 * s.since)
        burst(rgb, st, c, 0, how, 0.0, torn, 1.7 * alive, blaze * 1.3, c["lamp"], y)
        if two:
            burst(rgb, st, c, 2, how, 0.0, torn, 1.7 * alive, blaze * 1.3, c["lamp"], y)
    elif scene == 1:                                   # laps of the floor, lit by its own beam
        st["van"] = (st["van"] + b * way * (0.75 + 0.9 * st["kick"])) % 8
        luck = (st["luck"] + st["tear"] * 0.618) % 1.0
        rgb += c["magenta"] * (st["top"] * (luck < 0.22 + 0.40 * st["kick"]) * np.float32(0.8 * alive))[:, None]
        for i in range(1 + two):
            ahead = ring(st["lap"] - np.float32(st["van"] + 4 * i)) * way
            nose = st["floor"] * (np.abs(ahead - 0.50) < 0.13)
            beam = (ahead > 0.6) * np.clip(1 - (ahead - 0.6) / 1.9, 0, 1) ** 1.5
            tail = st["floor"] * (np.abs(ahead + 0.55) < 0.14)
            shone = st["post"] * beam * (y < 0.75 * (0.4 + ahead))      # the beam climbs as it spreads
            rgb += c["lamp"] * ((nose * 1.2 + st["floor"] * beam * 0.5 + shone * 1.0) * np.float32(blaze))[:, None]
            rgb += c["crimson"] * (tail * np.float32(1.2 * alive))[:, None]
    elif scene == 2:                                   # out of one wall, then the next
        turn, part = divmod(st["clock"], 4)
        wall = (0, 1, 0, 3)[int(turn * way) % 4]         # the front every other time
        how = min(1.0, 0.25 + part / 0.9)
        fade = np.clip((4 - part) * 2, 0, 1)
        for i in range(1 + two):
            burst(rgb, st, c, (wall + 2 * i) % 4, how, 0.0, keep, sheet * alive * fade, blaze * fade, c["lamp"], y)
    else:                                              # still in the hole: swerving, or backing out on its tail-lights
        back = scene == 3
        goal = 0.34 * np.sin(st["clock"] * np.pi / (4 if back else 2))
        st["steer"] += (goal - st["steer"]) * (1 - np.exp(-b / 0.2))
        colour = c["crimson"] if back else c["lamp"]
        for wall in ((0, 2) if two else (0,)):
            burst(rgb, st, c, wall, 1.0, st["steer"], keep, sheet * alive, blaze, colour, y)
        # The lamps also throw a bar on the roof rails, and it swings with the wheel
        aim = np.float32(1.6 * st["steer"])
        across, out = st["walls"][0]
        spill = (y > 0.74) * (np.abs(out) < 0.85) * (np.abs(out - aim) < 0.16)
        rgb += colour * (spill * np.float32(0.9 * blaze))[:, None]
    rgb *= np.float32(gone)
