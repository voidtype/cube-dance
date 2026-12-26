"""The fixed stars on a turning dome. One pole star sits still in a far top corner and ice-white points wheel round
it, each in its own lane of the sky, so they curve across the frame instead of following it. The shutter is open:
behind them they drag long-exposure arcs of indigo, longer the longer the music rests. Every lead note sets one star
off, and its arc with it. At the drop the pole itself swings over your head to the opposite corner, the stars
with it at once, and the arcs come bending after. Later the shutter opens and shuts every bar, the two halves of the
sky turn against each other, and the axis wobbles like a spinning top."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "Firmament (Extended Mix)", "artist": "Funkin Matt", "bpm": 132.0, "seconds": 401}
SWATCHES = {"ice": "#dcefff", "indigo": "#2410e0", "violet": "#7a1cf0", "deep": "#0560f0"}
LANES = 11
FIRST, STEP = 0.40, 0.235  # radians from the pole to the first lane, and between lanes
START = np.array([1, 1, -1], np.float32) / np.sqrt(3)  # the pole star's corner
OVER = np.array([1, 1, 2], np.float32) / np.sqrt(6)  # it swings this way, by the near corner
AXLE = np.cross(START, OVER).astype(np.float32)


def setup(cube):
    way = cube.xyz / np.linalg.norm(cube.xyz, axis=1, keepdims=True)
    # Each light in terms of the swing: turning the pole only mixes the first two of these
    return {"hero": Hero("lead", 350, 1100), "score": Score(),
            "p": (way @ START).astype(np.float32), "q": (way @ OVER).astype(np.float32), "e": (way @ AXLE).astype(np.float32),
            "home": (cube.rng.permutation(LANES) * 2.399 % (2 * np.pi)).astype(np.float32),
            "twins": np.array([1, 1, 1, 2, 2, 2, 2, 2, 1, 1, 1], np.float32),  # the wide lanes have two stars
            "order": np.array([4, 1, 7, 2, 9, 5, 0, 8, 3, 10, 6]),
            "rot": 0.0, "goal": 0.0, "at": 0.0, "lag": 0.0, "tail": 0.2, "flare": np.zeros(LANES, np.float32),
            "notes": 0, "pole": 0.0, "clock": 0.0, "shown": np.zeros(LANES, np.float32)}


def sky(st, a):
    """For a pole swung by a: how far each light is from it, its lane, how far off the lane's middle, and its bearing."""
    ca, sa = np.float32(np.cos(a)), np.float32(np.sin(a))
    up = ca * st["p"] + sa * st["q"]
    far = np.arccos(np.clip(up, -1, 1))
    lane = np.rint((far - FIRST) / STEP).astype(np.int32)
    off = np.abs(far - FIRST - lane * np.float32(STEP))
    off[(lane < 0) | (lane >= LANES)] = 9.0
    bearing = np.arctan2(ca * st["q"] - sa * st["p"], st["e"])
    return far, np.clip(lane, 0, LANES - 1), off, bearing


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["flare"][:] = 0
        st.update(at=st["goal"], lag=st["goal"], tail=0.2, clock=0.0)
    alive = 0.35 + 0.65 * min(1.0, 3 * f.energy)
    way = -1.0 if f.reverse else 1.0
    if s.drop:
        st["goal"] += np.pi  # to the opposite corner
        st["clock"] = 0.0
        st["pole"] = 1.0
    st["clock"] += beats
    party = s.storm > 0.45
    late = s.drops >= 2
    act = (s.scene + (2 if late else 0)) % 4 if party else -1

    # The stars follow the pole at once. The arcs are heavier.
    st["at"] += (st["goal"] - st["at"]) * (1 - np.exp(-beats / 0.9))
    st["lag"] += (st["goal"] - st["lag"]) * (1 - np.exp(-beats / 3.2))
    wobble = 0.0
    if act == 3:
        k = st["clock"] % 32
        wobble = 0.38 * np.sin(2 * np.pi * k / 8) * min(1.0, k / 4, (32 - k) / 4)

    # How fast it turns: a slow clock drive that each kick nudges on
    pace = {-1: 0.07, 0: 0.36, 1: 0.55, 2: 0.30, 3: 0.24}[act]
    st["rot"] = (st["rot"] + way * beats * pace * (0.7 + 0.9 * ear.thump * s.drive)) % (200 * np.pi)
    # How long the shutter has been open
    if act == 1:
        bar = st["clock"] % 4
        tail = 0.12 + 2.3 * min(1.0, bar / 3.3) ** 1.2
        st["tail"] += (tail - st["tail"]) * (1 - np.exp(-beats / 0.12))
    else:
        tail = {0: 1.75, 2: 1.25, 3: 1.5}.get(act, 0.30 + 2.2 * min(1.0, s.calm / 48) + 0.35 * min(1.0, s.opened / 96))
        st["tail"] += (tail - st["tail"]) * (1 - np.exp(-beats / 2.0))
    # Which stars are out: more each eight bars, only a few in a breakdown
    count = LANES if party else 5 if s.drive < 0.5 else min(LANES, 3 + 2 * (s.opened // 32))
    wanted = np.zeros(LANES, np.float32)
    wanted[st["order"][:count]] = 1
    st["shown"] += (wanted - st["shown"]) * (1 - np.exp(-beats / (0.3 if party else 2.0)))
    st["flare"] *= np.exp(-beats / 0.55)
    st["pole"] *= np.exp(-beats / 0.8)
    if h.note:
        st["notes"] += 1
        st["flare"][st["order"][st["notes"] % count]] = 1.0
        st["pole"] = max(st["pole"], 0.7)

    spin = np.full(LANES, st["rot"], np.float32)
    side = np.ones(LANES, np.float32)
    if act == 2:  # the southern half goes the other way
        side[LANES // 2 + 1:] = -1
    turn = 2 * np.pi / st["twins"]

    def behind(lane, bearing):
        """How far back along its lane each light is from the star ahead of it."""
        gap = side[lane] * (st["home"][lane] - bearing) + spin[lane]
        return gap % turn[lane]

    far, lane, off, bearing = sky(st, st["at"] + wobble)
    gone = behind(lane, bearing)
    if abs(st["at"] - st["lag"]) > 0.02 or wobble:
        _, lane2, off2, bearing2 = sky(st, st["lag"] + 0.55 * wobble)
        gone2 = behind(lane2, bearing2)
    else:
        lane2, off2, gone2 = lane, off, gone

    # --- the arcs ---------------------------------------------------------------------------------
    room = np.minimum(st["tail"], turn * 0.80)
    fade = np.clip(1 - gone2 / room[lane2], 0, 1)
    thick = 0.050 + 0.022 * ear.thump * s.drive * party
    arc = np.clip((thick - off2) * 70, 0, 1) * np.minimum(1, fade * 6) * (0.30 + 0.70 * fade) * st["shown"][lane2]
    strength = alive * ((0.62 + 0.25 * ear.thump) if party else 0.42)
    cool = c["deep"] if late else c["violet"]
    tint = np.where((np.arange(LANES) % 3 == 1)[:, None], cool, c["indigo"]).astype(np.float32)
    hot = (0.75 * st["flare"])[:, None]  # a note runs white down the whole arc
    tint = (tint * (1 - hot) + c["ice"] * hot) * (strength * (1 + 0.5 * hot))
    rgb += tint[lane2] * arc[:, None]
    rgb *= s.light

    # --- the stars, and the one that never moves ---------------------------------------------------
    reach = 0.075 + 0.035 * st["flare"][lane]
    near = np.minimum(gone, turn[lane] - gone) * np.sin(np.clip(FIRST + lane * STEP, 0.2, 2.94))
    star = np.clip((reach - np.maximum(near, off)) * 60, 0, 1) * st["shown"][lane]
    star *= alive * (0.62 + 0.5 * st["flare"][lane]) * s.hero_light
    size = 0.135 + 0.05 * st["pole"]
    pole = np.clip((size - far) * 40, 0, 1) * (0.55 + 0.45 * max(st["pole"], h.level)) * (0.35 + 0.65 * s.hero_light)
    halo = np.clip(1 - np.abs(far - 0.13 - 0.30 * (1 - st["pole"])) * 34, 0, 1) * st["pole"] * 0.6 * s.hero_light
    rgb += c["ice"] * (star + (pole + halo) * alive)[:, None]
