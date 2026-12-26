"""A vice. Two dull steel jaws wind in from opposite sides of the front, one notch on every beat, with the screw
threads turning behind them. Red dots are trapped in the gap and rattle faster as the room goes. Then the jaws
bite shut on one thin white line. It screams for a beat, buckles, and springs the walls apart. Each time the jaws
come from another way: corner to corner, side to side, floor to ceiling, and later two pairs at once. When the
bass is there they wind twice as fast. When it leaves they stop, and only the dots and a hairline are left."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Stress", "artist": "Jus\u2020ice", "bpm": 126.98, "seconds": 298}
SWATCHES = {"steel": "#6f8fb0", "edge": "#cfe4ff", "red": "#ff1408", "scream": "#ffffff"}
KNOBS = {"rattle": Knob(1.0, 0.3, 2.0), "steel": Knob(1.0, 0.4, 1.4)}
PADS = {"bite": Pad("fire", "scream")}
DOTS = 5


def setup(cube):
    at = Place(cube)
    ways = [(at.x + at.y) / 2, at.x, (at.y - at.x) / 2, at.y,
            np.where(at.z > 0, at.x + at.y, at.y - at.x) / 2, np.where(at.y > 0, at.x, (at.x + at.y) / 2)]
    ways = [w.astype(np.float32) for w in ways]
    # Threads: slanted grooves along whichever way the edge runs
    groove = (2.6 * (at.x + at.y + at.z) + 0.5 * at.lane).astype(np.float32)
    return {
        "hero": Hero("stab", 400, 2000), "score": Score(fade=False), "ways": ways, "groove": groove,
        "near": np.where(at.z > 0.7, 1.0, 0.55).astype(np.float32), "lane": (at.lane - 0.5).astype(np.float32),
        "ripple": (at.y + at.x).astype(np.float32), "rng": cube.rng,
        "pos": 0.0, "way": 0, "length": 16, "turns": 0, "from": 1.0, "burst": 9.0, "clunk": 0.0, "last": -1,
        "u": np.linspace(-0.9, 0.9, DOTS), "goal": np.linspace(-0.9, 0.9, DOTS), "tick": 0.0, "hot": np.zeros(DOTS),
        "low": 0.0, "slow": 0.0, "ref": 1e-3, "thin": 0.0, "heavy": 0.5, "bit": False, "scream": 0.0,
    }


def weigh(f, s, span):
    """How much bass there is for this song, and True as it slams back in."""
    dt, wave = f.dt, f.audio.wave
    if wave is None or len(wave) < 64:
        low = 0.25 * f.audio.bass
    else:
        total = np.cumsum(np.asarray(wave).mean(axis=1, dtype=np.float64))
        low = float(np.sqrt(np.mean(np.square((total[16:] - total[:-16]) / 16))))
    s["low"] += (low - s["low"]) * (1 - np.exp(-dt / 0.06))
    s["slow"] += (low - s["slow"]) * (1 - np.exp(-dt / (1.5 * span)))
    s["ref"] = max(s["slow"], s["ref"] * np.exp(-dt / 240), 0.02)
    share = s["slow"] / s["ref"]
    back = s["thin"] > 6 and s["low"] > 0.62 * s["ref"] and s["low"] > 1.8 * s["slow"]
    s["thin"] = 0.0 if back else s["thin"] + dt / span if share < 0.50 else max(0.0, s["thin"] - 2 * dt / span)
    s["heavy"] += (np.clip((share - 0.42) / 0.3, 0, 1) - s["heavy"]) * (1 - np.exp(-dt / (0.8 * span)))
    return back


def render(f, rgb):
    s, c, dt = f.state, f.colour, f.dt
    sc = s["score"].follow(f, s["hero"])
    ear, hero, span = sc.ear, s["hero"], sc.span
    if f.discontinuity:
        s.update(pos=0.0, length=16, burst=9.0, last=-1, bit=False, low=0.0, slow=0.0, thin=0.0, scream=0.0)
    back = dt > 0 and weigh(f, s, span)
    alive, heavy = min(1.0, 4 * f.energy), s["heavy"]
    s["pos"] += dt / span
    if ear.beat and abs(s["pos"] - round(s["pos"])) < 0.35:   # stay on the song's own beat
        s["pos"] += (round(s["pos"]) - s["pos"]) * 0.8
    s["burst"] += dt / span
    n = s["length"]
    done = s["pos"] >= n + 0.98
    if done or back or f.pad["bite"].pressed:   # the line has had enough: spring apart, and next time come another way
        s["burst"], s["pos"], s["last"] = 0.0, 0.0 if done else 0.01, 0
        s["turns"] += 1
        s["old"] = s["way"]
        s["way"] = s["turns"] % (4 if s["turns"] < 8 else 6)
        s["length"] = n = 8 if heavy > 0.5 or back else 16
        if back:
            sc.drop, sc.since = True, 0.0
            s["heavy"] = heavy = 1.0
    beat, part = int(s["pos"]), s["pos"] % 1.0
    if beat != s["last"]:
        s["last"], s["clunk"] = beat, 1.0
    s["clunk"] *= np.exp(-dt / (0.30 * span))
    shut = beat >= n
    # A notch a beat: a quick jerk, then it holds. The first two beats after a burst the walls just hang there.
    wound = np.clip((beat - 1 + min(1.0, part * 5)) / (n - 1), 0, 1)
    gap = 0.0 if shut else 1.0 - 0.93 * wound
    p, near = s["ways"][s["way"]], s["near"]
    far = np.abs(p)
    fine = 1.0 if s["way"] in (1, 3) else 0.62   # corner to corner everything looks longer

    if not shut:
        # --- the jaws: a hard slab of steel, brightest on the face that bites
        thick = (0.18 + 0.15 * heavy + 0.06 * hero.level) * fine
        depth = far - gap + thick * (gap > 0.93)          # wound right out they rest on the frame itself
        slab = np.clip(depth * 40 + 0.5, 0, 1) * np.clip((thick - depth) * 40 + 0.5, 0, 1)
        face = np.clip(1.4 - np.abs(depth - 0.03) / 0.045, 0, 1)
        steel = (0.26 + 0.24 * heavy + 0.30 * s["clunk"] + 0.20 * ear.thump) * f.knob["steel"] * alive
        rgb += c["steel"] * (slab * near * steel)[:, None]
        rgb += c["edge"] * (face * near * alive * (0.35 + 0.65 * s["clunk"]) * (0.5 + 0.5 * heavy))[:, None]
        # --- the screws behind them, turning only while the jaws move
        turn = s["pos"] // 1 + min(1.0, part * 5)
        thread = (s["groove"] * np.sign(p) - 1.0 * turn / 2) % 1.0 < 0.17
        rgb += c["steel"] * (thread * (depth > thick) * near * (0.30 + 0.40 * s["clunk"]) * alive * (0.4 + 0.6 * heavy))[:, None]

        # --- the dots: they jump more often, and burn hotter, the less room there is
        s["tick"] += dt / span * (1.0 + 3.2 * wound) * f.knob["rattle"] * (0.6 + 0.4 * heavy)
        if hero.note or ear.snap or s["tick"] > 1:
            s["tick"] = 0.0
            some = s["rng"].random(DOTS) < 0.45 + 0.4 * wound
            s["goal"] = np.where(some, s["rng"].uniform(-1, 1, DOTS), s["goal"])
            s["hot"] = np.where(some, 1.0, s["hot"])
        s["u"] += (s["goal"] - s["u"]) * (1 - np.exp(-dt / 0.045))
        s["hot"] *= np.exp(-dt / (0.5 * span))
        room = max(0.0, gap - 0.05)
        size = (0.040 + 0.030 * hero.level + 0.025 * heavy) * fine
        q = p - s["lane"] * 0.5 * room
        red = np.zeros_like(p)
        for u, hot in zip(s["u"], s["hot"]):
            np.maximum(red, np.clip(1.5 - np.abs(q - 0.9 * u * room) / size, 0, 1) * (0.55 + 0.45 * hot), out=red)
        rgb += c["red"] * (red * (far < gap) * near * alive * (0.75 + 0.35 * wound))[:, None]
        # with no bass there's a hairline waiting in the middle
        rgb += c["scream"] * ((far < 0.02) * (1 - heavy) * near * alive * (0.35 + 0.4 * hero.level))[:, None]
    else:
        # --- shut: one white line, which starts to buckle
        s["scream"] += dt
        bend = 0.30 * part ** 2 * np.sin(11 * s["ripple"] + 40 * s["scream"])
        line = np.clip(1.5 - np.abs(p + bend) / (0.05 + 0.05 * part), 0, 1)
        rgb += c["scream"] * (line * alive)[:, None]
        rgb += c["red"] * (np.clip(1 - far / (0.18 + 0.35 * part), 0, 1) * 0.45 * alive * near)[:, None]

    # --- the burst: white fronts tear out from the line, the steel rings behind them
    if s["burst"] < 3:
        b, old = s["burst"], np.abs(s["ways"][s.get("old", 0)])
        front = 1.25 * (1 - (1 - min(1.0, b / 0.8)) ** 2)
        tear = np.clip(1.5 - np.abs(old - front) / 0.13, 0, 1) if b < 0.8 else 0.0
        ring = (old < front) * np.clip(np.exp(-b / 0.75) * 1.1 - 0.1, 0, 1)
        rgb += c["scream"] * (np.maximum(tear, 0.0) * near * alive)[:, None] if b < 0.8 else 0.0
        rgb += c["red"] * (ring * near * alive * 0.95)[:, None]
    f.light("bite", c["scream"], 0.2 + 0.8 * wound)
