"""A little blue engine goes round the truss with two rust-red coaches, on one track that climbs
two posts and comes back down.

The tune is steam: each note leaves the chimney as a white ball of smoke that swells and drifts,
lit only where the frame cuts its skin. The railway signals for real: the corner ahead of the
engine is green, the one it has just passed is red. The intro is a headlamp and sleepers in the dark.
At the drop the whistle blows, broad white and yellow blades slam round and narrow into spokes: two sides of the cube turn into driving wheels, with a red crank
and a yellow coupling rod going round a quarter turn a chuff. Next is a level crossing: striped
barriers swing down and red lamps wink in turn while two trains pass. Then a tunnel mouth swallows
and returns them, and last the wheels and both trains run together. In a breakdown it waits at a
red signal and breathes. A later drop brings both barriers crashing down as great striped blades.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Thomas Theme", "artist": "Thomas & Friends", "bpm": 98.84, "seconds": 30}
SWATCHES = {"engine": "#0a55ff", "red": "#ff1408", "coach": "#d83a08", "brass": "#ffc020",
            "steam": "#f2f6ff", "go": "#00ff50"}
KNOBS = {"steam": Knob(1.0, 0.2, 1.5), "speed": Knob(1.0, 0.4, 2.0)}
PADS = {"whistle": Pad("fire", "steam"), "crossing": Pad("hold", "red")}
LINE = (0, 1, 5, 4, 6, 7, 3, 2)  # the stations: along the floor, up a post, round the top, down


def setup(cube):
    at = Place(cube)
    legs = [cube.route(a, LINE[(i + 1) % 8]) for i, a in enumerate(LINE)]
    x, y, z = at.x, at.y, at.z
    # Barriers: a front one hinged low on the left, a back one hinged low on the right
    front, back = z > 0.9, z < -0.9
    side = np.where(front, x + 1, 1 - x)
    return {"hero": Hero("lead", 370, 1300), "score": Score(), "at": at, "legs": legs,
            "wheel": np.abs(x) > 0.9, "angle": np.arctan2(y, z) - np.where(x > 0, 0, np.pi / 2),
            "rod": at.post, "right": x > 0, "gate": front | back,
            "side": np.maximum(side, 0), "rise": y + 1,
            "stripe": (np.hypot(side, y + 1) * 3.5).astype(int) % 2 == 0,
            "xyz": np.asarray(cube.xyz, np.float32), "corners": np.asarray(cube.corner_xyz, np.float32),
            "head": 0.3, "other": 4.3, "turn": 0.0, "thump": 0.0, "bar": 1.5, "puffs": [], "move": 0.3}


def where(s, place):
    """A point on the line, in metres."""
    i = int(place) % 8
    a, b = s["corners"][LINE[i]], s["corners"][LINE[(i + 1) % 8]]
    return a + (b - a) * (place % 1.0)


def train(s, c, rgb, head, way, coaches, power, hidden):
    """Engine and coaches with hard ends and gaps between, and a headlamp on the sleepers ahead."""
    for i, (idx, along) in enumerate(s["legs"]):
        back = ((head - i - along) * way + 4) % 8 - 4  # edges behind the lamp
        if back.max() < -0.8 or back.min() > 2.2:
            continue
        body = (back > 0.07) & (back < 0.62)
        tint = np.zeros((len(idx), 3), np.float32)
        tint[body] = c["engine"]
        tint[(back > 0) & (back <= 0.07)] = c["red"]
        tint[(back > 0.46) & (back < 0.52)] = c["brass"]
        for k in range(coaches):
            start = 0.72 + 0.48 * k
            tint[(back > start) & (back < start + 0.38)] = c["coach"] * 0.75
        ahead = (back <= 0) & (back > -0.7)
        sleeper = ahead & ((along * 12) % 1.0 < 0.4)
        tint += c["brass"] * (sleeper * (0.7 + back) * 0.8 + (ahead & (back > -0.06)) * 1.0)[:, None]
        rgb[idx] = np.maximum(rgb[idx], tint * power * (1 - hidden[idx])[:, None])


def render(f, rgb):
    s, c, h, g = f.state, f.colour, f.state["hero"], f.state["at"]
    sc = s["score"].follow(f, h)
    ear, dt = sc.ear, 0.0 if f.freeze else f.dt
    beats = dt / sc.span
    way = -1 if f.reverse else 1
    if f.discontinuity:
        s["puffs"].clear()
        s["thump"] = 0.0
    alive = min(1.0, 0.15 + 3 * f.energy)
    s["thump"] = 1.0 if ear.beat else s["thump"] * np.exp(-beats / 0.35)
    chuff, storm = s["thump"], sc.storm
    running = storm > 0.45
    # Four scenes of two bars: this is a short ride
    part = int(sc.since // 8 if sc.since < 900 else ear.beats // 8) % 4 if running else -1
    if sc.drops > 1 and running:
        part = (part + 1) % 4
    # The first two beats of a drop: 1, then stepping down to nothing
    hit = max(0.0, 1 - np.floor(sc.since * 2) / 4) if running and 0 <= sc.since < 2 else 0.0
    if sc.drop and part == 1:
        s["bar"] = 0.0  # already down: it lands on the beat
    finale = part == 3
    crossing = part == 1 or f.pad["crossing"].held

    # --- moving: a shove with each chuff, coasting between them
    goal = 0.75 if running else 0.4 if sc.drive > 0.4 else 0.03
    s["move"] += (goal - s["move"]) * (1 - np.exp(-beats / 1.0))
    step = beats * way * s["move"] * f.knob["speed"] * (0.45 + 1.6 * chuff)
    s["head"] = (s["head"] + step) % 8
    s["other"] = (s["other"] - step) % 8
    s["turn"] += beats * way * (np.pi / 2) * (0.4 + 1.7 * chuff) * (0.2 + 0.8 * sc.drive) * (0.6 if finale else 1.0)
    hidden = np.zeros(g.n, np.float32)

    # --- the driving wheels
    if part in (0, 3):
        turn = s["turn"]
        if finale:  # the two wheels now fight each other
            turn = np.where(s["right"], turn, -turn)
        gap = np.abs((s["angle"] + turn + np.pi / 4) % (np.pi / 2) - np.pi / 4)
        crank = np.abs((s["angle"] + turn + np.pi) % TAU - np.pi)
        lit = (0.5 + 0.5 * chuff) * storm
        blade = s["wheel"] & (gap < (0.24 if finale else 0.12) + 0.34 * hit)
        rgb += c["engine"] * (blade * lit)[:, None]
        if hit:
            rgb[blade] = np.where(s["right"][blade, None], c["steam"], c["brass"]) * (0.5 + 0.5 * hit)
        thick = s["wheel"] * (crank < 0.24)
        rgb[thick] = c["red"] * (storm * (0.65 + 0.35 * chuff))
        level = np.where(s["right"], np.sin(-turn), np.sin(-turn + np.pi / 2)) * 0.68
        rod = s["rod"] & (np.abs(g.y - level) < 0.07)
        rgb[rod] = c["brass"] * (storm * 0.9)

    # --- the level crossing
    s["bar"] += ((0.0 if crossing else np.pi / 2) - s["bar"]) * (1 - np.exp(-beats / 0.7))
    if s["bar"] < 1.45:
        bar = s["gate"] & (np.abs(s["rise"] * np.cos(s["bar"]) - s["side"] * np.sin(s["bar"]))
                           < 0.20 + 1.1 * hit)
        rgb[bar] = np.where(s["stripe"][bar, None], c["red"], c["steam"] * 0.8) * alive
    if crossing:
        wink = ear.beats % 2
        for corner in ((3, 6) if wink else (7, 2)):
            rgb[f.cube.corner[corner]] += c["red"] * (0.35 + 0.65 * chuff) * alive
        if hit:  # the crash throws yellow up two opposite posts
            post = g.post & (g.x * g.z > 0)
            rgb[post] = c["brass"] * hit

    # --- the tunnel: a dark box slides over the line, with a brick mouth at each end
    if part == 2:
        middle = 1.1 * np.sin(sc.since * TAU / 8)
        far = np.abs(g.x - middle)
        hidden = (far < 0.38).astype(np.float32)
        mouth = (far > 0.38) & (far < 0.50)
        brick = (np.floor(g.y * 6) + np.floor(g.z * 6)) % 2 == 0
        rgb += (c["coach"] * (mouth * (0.25 + 0.75 * brick) * (0.75 + 0.25 * chuff) * storm)[:, None])

    # --- signals: the next corner is clear, the last one is not
    if not crossing:
        i = int(s["head"])
        ahead, behind = LINE[(i + 1) % 8], LINE[i]
        if way < 0:
            ahead, behind = behind, ahead
        waiting = sc.drive < 0.4
        power = alive * (0.55 if running else 0.8) * (0.5 + 0.5 * chuff)
        rgb[f.cube.corner[ahead]] = c["red" if waiting else "go"] * power
        if not waiting:
            rgb[f.cube.corner[behind]] = c["red"] * power * 0.7
    rgb *= (1 - 0.45 * h.shine)

    train(s, c, rgb, s["head"], way, 3 if finale else 2 if running else 1, alive, hidden)
    if part in (1, 2, 3):
        train(s, c, rgb, s["other"], -way, 1, alive * 0.9, hidden)
    rgb *= sc.light

    # --- steam: one ball for each note, and a great one for the whistle
    if h.note:
        lead = s["head"] if len(s["puffs"]) % 2 == 0 or part < 1 else s["other"]
        s["puffs"] = s["puffs"][-5:] + [[0.0, where(s, lead - 0.15 * way), 0.35 + 0.95 * h.pitch, 1.5]]
    if sc.drop or f.pad["whistle"].pressed:
        s["puffs"] = s["puffs"][-5:] + [[0.0, where(s, s["head"]), 3.2, 3.0]]
    white = np.zeros(g.n, np.float32)
    for p in s["puffs"]:
        p[0] += beats
        age = p[0] / p[3]
        if age >= 1:
            continue
        grow = 1 - (1 - age) ** 2
        centre = p[1] + np.array([0, 0.5 * age * (p[1][1] < 0) + 0.1, 0], np.float32)
        off = s["xyz"] - centre
        d = np.sqrt(np.einsum("ij,ij->i", off, off)) - (0.20 + p[2] * grow)
        shell = np.abs(d + 0.07) < 0.10 * f.size
        fresh = (d < 0) * (1.0 if p[0] < 0.4 else 0.0)  # solid as it leaves the chimney, then hollow
        np.maximum(white, np.maximum(shell * (1 - age) ** 0.7, fresh), out=white)
    white *= f.knob["steam"] * alive * sc.hero_light
    rgb *= (1 - np.minimum(white, 1))[:, None]
    rgb += c["steam"] * white[:, None]
    np.clip(rgb, 0, 1, out=rgb)
