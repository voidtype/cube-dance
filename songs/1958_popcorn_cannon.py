"""The street popcorn cannon. A black iron barrel lies end-on to the crowd and is cranked round a
notch on every beat, its staves catching the red of a bed of ruby coals. Kicks make the coals jump,
snares ring the iron along the top, and an amber needle creeps up the front right post. Then ears
are covered and it goes dark. The drop knocks the lid off: one flat ring of light bursts from the middle of
the front out to the corners and away to the back, and leaves buttery puffs jammed in every corner, hopping on the kick. After that the pan is shaken from
side to side, the barrel spins empty, and puffs climb the posts like a fountain.
Every stab in the tune pops one more kernel, which jumps from the coals and lands on the front."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Shake And Pop - Tommy Trash Remix", "artist": "Various Artists", "bpm": 129, "seconds": 408}
SWATCHES = {"ruby": "#e00820", "ember": "#ff4a08", "iron": "#5c4a78", "toast": "#ff9a20", "butter": "#fff0b8"}
KNOBS = {"coals": Knob(1.0, 0.2, 1.4), "puffs": Knob(1.0, 0.6, 1.4)}
PADS = {"pop": Pad("fire", "butter"), "boom": Pad("fire", "toast")}
# where a kernel lands on the front: corners and the middles of the sides, never next to the last one
LAND = ((-1, 1), (1, -1), (0, 1), (-1, 0), (1, 1), (0, -1), (1, 0), (-1, -1))


def setup(cube):
    g = Place(cube)
    lumps = (np.sin(9 * g.x + 5 * g.z) + np.sin(10 * g.y - 4 * g.x + 1) + np.sin(8 * g.z + 7 * g.y + 2)) / 3
    return {
        "hero": Hero("stab", 300, 2000), "score": Score(), "at": g, "lumps": lumps.astype(np.float32),
        "deep": np.square(np.abs(g.z) - 1).astype(np.float32),   # the back gets what the front gets
        "side": np.where(g.z > 0.8, 1.0, np.where(g.z < -0.8, 0.45, 0.6)).astype(np.float32),
        "turn": (np.arctan2(g.y, g.x) / (2 * np.pi)).astype(np.float32),
        "needle": np.flatnonzero((g.x > 0.8) & (g.z > 0.8) & g.post),
        "lid": np.flatnonzero((g.y > 0.8) & (g.z > 0.2)),
        "crank": 0.0, "goal": 0.0, "kick": 0.0, "snap": 0.0, "hop": np.zeros(2), "tilt": 0.0, "lean": 1.0,
        "pops": [], "n": 0, "boom": 9.0, "press": 0.0, "climb": 0.0,
    }


def render(f, rgb):
    v, c, dt = f.state, f.colour, f.dt
    h, g = v["hero"], v["at"]
    s = v["score"].follow(f, h)
    ear, x, y, turn, lumps = s.ear, g.x, g.y, v["turn"], v["lumps"]
    if f.discontinuity:
        v["pops"], v["boom"], v["press"] = [], 9.0, 0.0
    beats, alive = dt / s.span, min(1.0, 3 * f.energy)
    storm, drive = s.storm, s.drive
    raging = storm > 0.6
    order = (0, 1, 2, 3) if s.drops < 2 else (3, 0, 2, 1)
    scene = order[s.scene % 4] if raging else -1

    if ear.beat:
        v["kick"] = 1.0
        v["goal"] += 1 / 16
        v["hop"][ear.beats % 2] = 1.0
        v["lean"] = -v["lean"]
    v["kick"] *= np.exp(-beats / 0.45)
    v["hop"] *= np.exp(-beats / 0.8)
    v["snap"] = 1.0 if ear.snap and v["snap"] < 0.3 else v["snap"] * np.exp(-beats / 0.35)
    if scene == 2:
        v["goal"] += beats * 0.07
    elif drive < 0.5:
        v["goal"] += beats * 0.02
    v["crank"] += (v["goal"] - v["crank"]) * (1 - np.exp(-beats / 0.16))
    v["tilt"] += (v["lean"] * 0.65 - v["tilt"]) * (1 - np.exp(-beats / 0.25))
    v["climb"] += beats * (0.25 + 0.6 * v["kick"])
    v["boom"] += beats
    if s.drop or f.pad["boom"].pressed:
        v["boom"], v["pops"] = 0.0, []
    kick, snap = v["kick"], v["snap"]
    build = ear.lift if not raging else 0.0
    # The needle: a tick for every beat of the intro, then all the way up in a build
    want = max(build, 0.12 + 0.5 * min(1.0, s.opened % 64 / 64) if drive > 0.4 else 0.1)
    v["press"] += (want - v["press"]) * (1 - np.exp(-beats / 0.7))

    # --- barrel and coals ---------------------------------------------------------
    iron = 1 - storm if scene != 2 else 0.0
    if iron > 0.02:
        wide = (0.11 + 0.035 * min(3, s.opened // 32) if drive > 0.4 else 0.17) * (1 - 0.6 * build)
        gap = np.abs((turn + v["crank"]) * 4 % 1.0 - 0.5)
        stave = np.clip((wide - gap) * 25, 0, 1) * v["side"]
        glow = np.clip(0.55 - 0.45 * y, 0.12, 1)      # red from the coals below, cold iron above
        power = iron * alive * (0.55 + 0.45 * kick * drive) * (1 - 0.45 * build)
        rgb += c["ruby"] * (stave * glow * power)[:, None]
        rgb += c["iron"] * (stave * (1 - glow) * power * 0.8)[:, None]
        grip = np.abs((turn + v["crank"] + 0.5) % 1.0 - 0.5)   # the crank handle, one bright notch
        rgb += c["toast"] * (np.clip((0.035 - grip) * 60, 0, 1) * (g.z > 0.8) * iron * alive * 0.9)[:, None]
        lid = v["lid"]
        rgb[lid] += c["toast"] * (snap * drive * iron * 0.8 * (np.abs(x[lid]) < 0.3 + 0.7 * snap))[:, None]
    # In the drop the coals only show red between the puffs
    high = -0.97 + 0.10 * lumps + (0.04 + 0.30 * kick * drive + 0.2 * ear.rumble) * (1 - 0.6 * build)
    if drive < 0.5:
        high = high + 0.28 + 0.16 * np.sin(2 * np.pi * v["climb"] / 4 + 2 * x)
    bed = np.clip((high - y) * 12, 0, 1)
    fire = np.clip(0.55 + 0.45 * lumps + 0.4 * kick, 0, 1)
    rgb += (c["ruby"] + (c["ember"] - c["ruby"]) * (fire * 0.7)[:, None]) * (
        bed * fire * alive * f.knob["coals"] * (1 - 0.4 * build) * (1 - 0.35 * storm))[:, None]

    # --- after the bang: popcorn ----------------------------------------------------
    far = np.full(g.n, 9.0, np.float32)
    deep, size = v["deep"], f.knob["puffs"]

    def puff(px, py, r, one=None):
        gap = np.sqrt(np.square(x - px) + np.square(y - py) + deep) - r * size
        np.minimum(far, gap, out=far)

    if raging:
        if scene == 0:
            for i, (px, py) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
                hop = v["hop"][i % 2]
                puff(px * (1 - 0.12 * hop), py + 0.28 * hop * (1 if py < 0 else -1), 0.27 + 0.23 * hop)
        elif scene == 1:
            level = -0.25 + 0.22 * kick + v["tilt"] * x + 0.12 * lumps
            below = level - y
            corn = np.clip(below * 14, 0, 1) * (lumps > -0.08)
            crest = np.clip(1.6 - np.abs(below - 0.1) * 12, 0, 1)
            rgb += c["toast"] * (corn * 0.6 * storm * v["side"])[:, None]
            rgb += c["butter"] * (crest * (0.7 + 0.3 * kick) * storm)[:, None]
            puff(-np.sign(v["tilt"]), 0.75, 0.3 + 0.2 * kick)
        elif scene == 2:
            gap = np.abs((turn + v["crank"]) * 4 % 1.0 - 0.5)
            stave = np.clip((0.15 + 0.08 * kick - gap) * 25, 0, 1) * v["side"]
            rgb += c["toast"] * (stave * storm * 0.8)[:, None]
            rgb += c["butter"] * (np.clip((0.07 - gap) * 25, 0, 1) * v["side"] * storm)[:, None]
            hop = v["hop"][ear.beats % 2]
            for px, py in (((-1, 1), (1, -1)) if ear.beats % 2 else ((1, 1), (-1, -1))):
                puff(px, py, 0.55 * hop)
        else:
            for k in range(3):
                for side in (-1, 1):
                    up = (v["climb"] / 2 + k / 3 + (side > 0) / 6) % 1.0
                    puff(side, -1.25 + 2.5 * up, 0.14 + 0.17 * up + 0.08 * kick)
            puff(0, 1, 0.25 + 0.35 * snap)
    rgb *= s.light

    # --- the hero: every stab pops a kernel --------------------------------------------
    if (h.note and alive > 0.3) or f.pad["pop"].pressed:
        v["n"] += 1
        px, py = LAND[v["n"] % 8]
        v["pops"] = v["pops"][-2:] + [[0.0, 0.3 * px, px, py, 0.31 + 0.12 * h.pitch]]
    shown = s.hero_light if not raging else 1.0
    for one in v["pops"]:
        one[0] += beats
        go = min(1.0, one[0] / 0.4)
        r = one[4] * (0.45 + 0.55 * go) * np.clip((1.7 - one[0]) / 0.5, 0, 1) * (0.72 + 0.28 * storm)
        if r > 0.03:
            puff(one[1] + (one[2] - one[1]) * go, -1 + (one[3] + 1) * go + 1.2 * go * (1 - go), r)
    v["pops"] = [p for p in v["pops"] if p[0] < 1.7]
    d = far + 0.07 * lumps
    body = np.clip(0.5 - d * 22, 0, 1) * shown * alive
    core = np.clip(-d * 7, 0, 1) * (0.25 + 0.75 * storm)   # only toasted until the lid is off
    rgb *= (1 - body)[:, None]
    rgb += (c["toast"] + (c["butter"] - c["toast"]) * core[:, None]) * (body * (0.75 + 0.25 * core))[:, None]

    # The needle stays readable, right up to the bang
    post = v["needle"]
    if iron > 0.02:
        tip = -1 + 2 * v["press"] + 0.03 * kick
        mark = np.clip(1.5 - np.abs(y[post] - tip) * 14, 0, 1)
        rgb[post] *= (1 - 0.7 * (y[post] < tip) * iron)[:, None]
        rgb[post] += c["toast"] * ((y[post] < tip) * 0.45 * iron * alive * s.hero_light)[:, None]
        rgb[post] += c["butter"] * (mark * iron * alive * s.hero_light)[:, None]
    # The bang: a flat ring from the middle of the front, black inside it for a moment
    boom = v["boom"]
    if boom < 2.2:
        out = np.sqrt(np.square(x) + np.square(y) + np.square(g.z - 1))
        front = 0.98 + 0.85 * boom
        if s.drops >= 2:   # the second time the back goes off too
            out = np.sqrt(np.square(x) + np.square(y) + deep)
        ring = np.clip((0.16 - np.abs(out - front)) * 14, 0, 1) * np.clip((2.2 - boom) * 2, 0, 1)
        rgb *= (0.12 + 0.88 * np.clip((front - out) * 6, 0, 1))[:, None]
        rgb += (c["butter"] * 0.95) * ring[:, None]
    np.clip(rgb, 0, 1, out=rgb)
