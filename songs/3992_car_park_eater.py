"""The machine that eats a multi-storey car park, and the whole front of the cube is its mouth. Steel teeth
sit along the top and bottom rails and gnash sideways with every note of the riff, and on each kick two jaws
shoot along the front posts and bang shut on a concrete floor. A hazard-yellow spine runs up the back and
over the roof behind it. Every eight bars it has eaten one storey more. In the breakdown it stops to think:
a fan of grey water sweeps the front while rusty bars dangle out of its mouth. At the drop it clamps one
front post and wrenches, and all the ramps unscrew round the frame in a wide orange spiral.
"""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Destructor (Vocal Mix)", "artist": "Mark Dynamix & Jaytech", "bpm": 128.0, "seconds": 285}
SWATCHES = {"hazard": "#ffd000", "steel": "#e4ecff", "concrete": "#7468b0", "ramp": "#ff4a00",
            "rebar": "#c01c00", "water": "#4f86c8"}


def setup(cube):
    at = Place(cube)
    front, back = at.z > 0.7, at.z < -0.7
    side = np.abs(at.x) > 0.7
    wall = np.where(front | back, at.x, at.z)
    return {"hero": Hero("stab", 300, 2000), "score": Score(), "at": at, "front": front.astype(np.float32),
            "face": np.where(front, 1.0, np.where(back, 0.12, 0.2)).astype(np.float32),
            "post": front & side & (np.abs(at.y) < 1.1),
            "rail": front & (np.abs(at.x) < 0.8) & (np.abs(at.y) > 0.72),
            "spine": (side & back & (at.y < 0.8)) | (side & ~front & (at.y > 0.74)),
            "along": np.where(at.y > 0.74, 2 + at.z, at.y).astype(np.float32),  # the way oil runs up the arm
            "wall": wall.astype(np.float32),
            "kick": 0.0, "clap": 0.0, "gnash": 0.0, "shift": 0.0, "eaten": 0, "beats": 0,
            "crumbs": [], "pump": 0.0, "twist": 0.0, "fan": 0.0, "calm": 0.0, "wrench": 0.0, "stripe": 0.0}


def render(f, rgb):
    s_, c, dt = f.state, f.colour, f.dt
    h, g = s_["hero"], s_["at"]
    s = s_["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        s_["crumbs"].clear()
        s_.update(eaten=0, beats=0, calm=0.0, wrench=0.0)
    alive, drive = min(1.0, 3 * f.energy), s.drive
    x, y, front, face = g.x, g.y, s_["front"], s_["face"]

    def ease(name, to, up, down=None):
        s_[name] += (to - s_[name]) * (1 - np.exp(-beats / (up if to > s_[name] else down or up)))

    if ear.beat:
        s_["beats"] += 1
        s_["kick"] = 1.0
        if s_["beats"] % 32 == 0:  # another storey gone, and it falls past in lumps
            s_["eaten"] += 1
            s_["crumbs"] = s_["crumbs"][-1:] + [0.0]
    s_["kick"] *= np.exp(-beats / 0.55)
    s_["clap"] = 1.0 if ear.snap else s_["clap"] * np.exp(-beats / 0.45)
    ease("calm", 1.0 if s.calm > 2 else 0.0, 2.0, 0.4)
    wild = float(np.clip(1 - (s.since - 72) / 8, 0, 1)) * drive if s.drops else 0.0  # after the drop
    ease("wrench", wild, 0.1, 3.0)
    wild, calm = s_["wrench"], s_["calm"]
    act = (s_["beats"] // 32) % 4
    work = drive * (1 - calm) * (1 - 0.85 * wild)

    # --- the car park: concrete floors, one fewer each time
    floors = 5 - s_["eaten"] % 5
    storey = (y + 1) * 2.5
    slab = np.clip(1.5 - np.abs((storey + 0.5) % 1.0 - 0.5) / 0.07, 0, 1) * (storey < floors + 0.2)
    rgb += c["concrete"] * (slab * face * alive * (0.55 + 0.25 * s_["kick"]) * (1 - 0.7 * wild))[:, None]
    for i, age in enumerate(s_["crumbs"]):
        s_["crumbs"][i] = age = age + beats
        if age < 5:
            lump = ((y * 4 + g.lane * 5 + 1.2 * age * age * 0.5) % 1.0 < 0.4) & (np.abs(y - 1.1 + 0.55 * age) < 0.55)
            rgb += c["concrete"] * (lump * front * 1.2)[:, None]

    # --- the yellow spine, with oil pumped up it by the bass
    s_["pump"] += beats * (0.5 + 0.5 * drive)
    oil = ((s_["along"] * 0.8 - s_["pump"]) % 1.0) < 0.15 + 0.35 * ear.rumble
    rgb += c["hazard"] * (s_["spine"] * (0.07 + 0.6 * oil * ear.rumble) * alive * (1 - 0.8 * wild))[:, None]

    # --- the jaws: from both ends of the front posts, shut on the beat
    meet = min(0.55, -0.8 + 0.4 * (floors - 0.5))
    shut = s_["kick"]  # 1 closed, 0 wide open
    if work > 0.02:
        if act == 3:  # a mouthful from the side: the jaws run in along the rails instead
            reach = 0.25 + 0.75 * shut
            jaw = (np.abs(x) > 1.02 - 0.95 * reach) & s_["rail"]
            tip = np.clip(1.5 - np.abs(np.abs(x) - 1.02 + 0.95 * reach) / 0.08, 0, 1) * front
        else:
            gape = 0.08 + 0.75 * (1 - shut)
            jaw = s_["post"] & (np.abs(y - meet) > gape) & (np.abs(y - meet) < gape + 0.5)
            tip = np.clip(1.5 - np.abs(np.abs(y - meet) - gape - 0.04) / 0.08, 0, 1) * s_["post"]
        rgb += c["steel"] * (jaw * work * (0.06 + 0.65 * shut) + tip * work)[:, None]
        # The clap throws hazard stripes over its cab, leaning and always creeping
        s_["stripe"] += beats * 0.25
        lean = ((1.6 * (y + s_["wall"]) - s_["stripe"]) % 1.0) < 0.5
        where = g.corner if act != 1 else (np.abs(y) < 2)
        rgb += c["hazard"] * (lean * where * face * work * s_["clap"] * 0.95)[:, None]

    # --- the breakdown: dust, water and dangling bars
    if calm > 0.02:
        s_["fan"] += beats / 16
        aim = 0.9 * np.sin(TAU * s_["fan"])
        # The hose stands on the ground in the middle, and its fan leans from one post to the other
        turn = np.arctan2(x, y + 1.5) - aim * 0.75
        spray = np.clip((0.36 - np.abs(turn)) * 8, 0, 1) * (0.55 + 0.45 * np.sin(26 * turn + 3 * g.grain - 5 * f.t))
        rgb += c["water"] * (spray * front * calm * alive * 1.1)[:, None]
        sway = 0.12 * np.sin(TAU * s_["fan"] * 2 + 3 * g.lane)
        noodle = np.clip((y - (0.15 - 0.8 * g.lane + sway)) * 9, 0, 1) * (s_["post"] | (front * (y > 0.74) > 0))
        rgb += c["rebar"] * (noodle * calm * alive * (0.35 + 0.65 * h.level))[:, None]

    # --- the drop: it clamps the post and wrenches, and the ramps unscrew
    if wild > 0.02:
        flip = -1 if (s.scene % 2) else 1
        s_["twist"] += flip * beats * (0.25 + 0.25 * s_["kick"])
        around = g.around
        coil = (2 * around + 1.1 * y - s_["twist"]) % 1.0
        ramp = np.clip((0.36 + 0.14 * front - coil) * 14, 0, 1) * np.clip(coil * 14, 0, 1)
        kerb = np.clip(1.5 - np.abs(coil - 0.33 - 0.14 * front) / 0.045, 0, 1)
        rgb += c["ramp"] * (ramp * np.maximum(face, 0.16) * wild * (0.8 + 0.4 * s_["kick"]))[:, None]
        rgb += c["hazard"] * (kerb * np.maximum(face, 0.16) * wild)[:, None]
        # The last stairwell, held up in a front post and shaken
        hand = 1 if s.scene % 4 < 2 else -1
        shake = 0.10 * np.sin(TAU * 2 * s.since) * (0.3 + s_["kick"])
        grip = (x * hand > 0.72) & (front > 0)
        stairs = ((y + shake) * 3.2 % 1.0) < 0.55
        rgb *= (1 - 0.92 * grip * wild)[:, None]
        rgb += c["steel"] * (grip * stairs * wild * (0.45 + 0.6 * s_["kick"]))[:, None]
        rgb += c["hazard"] * (g.corner * front * (x * hand < 0) * s_["clap"] * wild)[:, None]
    if s.togo < 8:  # it holds its breath: the lights shrink to the mouth
        rgb *= np.clip(s.togo / 8 + 0.15 * front, 0.1, 1)[:, None]
    rgb *= s.light

    # --- the teeth: the riff itself, top and bottom sets sliding half a tooth past each other
    if h.note:
        s_["gnash"] = 1.0 - s_["gnash"]
    s_["shift"] += (s_["gnash"] - s_["shift"]) * (1 - np.exp(-beats / 0.06))
    tooth = ((x * 2.5 + np.where(y > 0, 0.5, -0.5) * s_["shift"] + 0.25) % 1.0) < 0.52
    bite = np.exp(-h.since / (0.6 * s.span))
    rgb *= (1 - 0.8 * s_["rail"] * h.shine * (1 - 0.6 * wild))[:, None]
    glow = tooth * s_["rail"] * alive * s.hero_light * (0.06 + 0.22 * h.level + 0.95 * bite) * (1 - 0.65 * calm)
    rgb += c["steel"] * glow[:, None]
