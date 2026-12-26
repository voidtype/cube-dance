"""The first man over the Alps, 1910, in something like a kite. A frail cross of straw-coloured sticks climbs the front of the cube,
banking on the bass and dropping a hand's width on every snare. Ice-blue peaks stand up as solid wedges with one side in the
sun and the other black, sliding past underneath, heaved up by every kick, and the snare blows spindrift off their tips.
The drop is the pass: both walls fly apart, green Italy opens below and the propeller fills the whole front, a great straw
blade that the bass swings and widens. Then the wings bend and beat, then the mountains bite from above and below with him in the gap.
The second drop starts in the jaws, with evening terracotta on the fields. At the end the engine stops and he glides down."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "16 - Simplon (with Posij)", "artist": "", "bpm": 172, "seconds": 223}
SWATCHES = {"straw": "#ffc04a", "linen": "#fff0cc", "ice": "#1f74ff", "snow": "#d8f0ff", "italy": "#17c943",
            "dusk": "#ff4a18"}
WIDE = 8.0  # how far it is round the range before the same peak comes back


def setup(cube):
    at = Place(cube)
    # A range of peaks: height and which side of its summit you're on, along a line that wraps
    u = np.linspace(0, WIDE, 1024, endpoint=False)
    spots = np.array([0.5, 1.7, 2.6, 4.0, 5.1, 6.3, 7.2])
    tall = np.array([1.15, 0.35, 1.5, 0.75, 1.3, 0.2, 1.0])
    far = (u[:, None] - spots + WIDE / 2) % WIDE - WIDE / 2
    each = tall - np.abs(far) * 2.6
    who = each.argmax(axis=1)
    pick = np.arange(1024)
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": at,
            "ridge": each[pick, who].astype(np.float32), "sunny": far[pick, who] < 0,
            "line": (at.x + 0.7 * at.z + 2).astype(np.float32), "angle": np.arctan2(at.y, at.x).astype(np.float32),
            "front": at.z > 0.75, "field": (at.y < -0.72),
            "go": 0.0, "spin": 0.4, "heave": 0.0, "blow": 0.0, "bank": 0.0, "high": -0.6, "sag": 0.0, "up": 0.0,
            "since": 999.0, "passes": 0, "was": False}


def render(f, rgb):
    q, c, dt = f.state, f.colour, f.dt
    h, g, score = q["hero"], q["at"], q["score"]
    s = score.follow(f, h)
    ear, span = s.ear, s.span
    beats = dt / span
    x, y, front = g.x, g.y, q["front"]
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        q.update(heave=0.0, blow=0.0, sag=0.0, bank=0.0, high=-0.6, up=0.0, since=999.0, passes=0, was=False)
    ease = lambda n: 1 - np.exp(-dt / (n * span))

    def lay(mask, colour):
        rgb[:] += np.asarray(mask, np.float32)[:, None] * colour

    if ear.kick:
        q["heave"] = 1.0
    if ear.snap:
        q["blow"] = 1.0
        q["sag"] = min(0.5, q["sag"] + 0.22)
    q["heave"] *= np.exp(-dt / (0.8 * span))
    q["blow"] *= np.exp(-dt / (0.9 * span))
    q["sag"] *= np.exp(-dt / (1.5 * span))
    drive, bass = s.drive, h.level
    # The pass is where the deck says the chorus starts. Without a deck it's the drop that's heard
    song = f.track.phrase if f.track else None
    here = bool(song and song.kind == "chorus")
    q["since"] = min(999.0, q["since"] + beats)
    if q["since"] > 12 and (s.drop and (here or not song) or here and not q["was"]):
        q["since"] = 0.0
        q["passes"] += 1
    q["was"] = here
    since = q["since"]
    if not q["passes"]:
        drive *= min(1.0, 0.35 + s.opened / 48)  # he starts out with one hill in front of him
    chorus = q["passes"] > 0 and (here if song else s.storm > 0.6 or since < 64)
    part = int(since // 32)
    scene = (part + (1 if q["passes"] % 2 == 0 else 0)) % 3 if chorus else -1
    opening = min(1.0, since / 1.5) if q["passes"] else 0.0
    # Cloud closes in over the last bars before the pass, and only the cross is left
    cloud = float(np.clip((s.togo - 1) / 10, 0.1, 1)) if s.togo < 12 else 1.0
    q["go"] = (q["go"] + beats * (0.05 + 0.22 * drive)) % WIDE
    q["up"] += (max(0.25, drive) - q["up"]) * ease(6)

    # --- the mountains, sun on one side and nothing on the other
    if scene in (-1, 1) or opening < 1:
        k = ((q["line"] + q["go"]) * (1024 / WIDE)).astype(int) % 1024
        top = q["ridge"][k] - 1.1 * (1 - q["up"]) + 0.40 * q["heave"] * drive
        sun = q["sunny"][k]
        wedge = (y < top) & sun
        tip = (np.abs(y - top) < 0.45 * q["blow"] * drive) & (q["blow"] > 0.2)
        shown = alive * cloud
        if scene == 1:  # the jaws: a second range hangs from the sky, and they bite on the kick
            shut = 0.30 * q["heave"]
            wedge = ((y < top - 0.95 + shut) | (-y < top - 0.95 + shut)) & sun
            tip = np.abs(np.abs(y) - (0.95 - top - shut)) < 0.3 * q["blow"] * (q["blow"] > 0.2)
        elif scene >= 0:  # the walls jump apart
            side = np.abs(x) > 0.1 + 1.1 * opening
            wedge, tip = wedge & side, tip & side
        lay(wedge, c["ice"] * ((0.35 + 0.35 * drive + 0.35 * q["heave"] * drive) * shown))
        lay(tip & ~wedge, c["snow"] * (0.75 * q["blow"] * drive * shown))

    # --- Italy: fields in strips along the floor, running out from the middle to the crowd
    if chorus:
        land = c["italy"] if q["passes"] % 2 else c["dusk"]
        strips = (np.abs(x) * 1.5 + g.z * 1.5 - q["go"] * 3) % 1 < 0.45
        lay(q["field"] & strips & (np.abs(x) < 0.1 + 1.2 * opening), land * (0.45 + 0.55 * q["heave"]))
    rgb *= s.light

    # --- him
    q["bank"] += ((0.55 * bass * (1 if ear.beats % 4 < 2 else -1) * drive + 0.12 * np.sin(f.t * 0.9)) - q["bank"]) * ease(0.5)
    if chorus:
        goal = 0.0
    elif drive < 0.35 and q["passes"]:
        goal = max(-0.9, 0.9 - s.calm / 40)  # engine off, all the way down
    else:
        goal = -0.6 + 1.4 * (ear.beats % 64) / 64
    q["high"] += (goal - q["high"]) * ease(3)
    high = q["high"] - q["sag"]
    if scene == 0 or scene == 2 and part > 3:
        q["spin"] += beats * TURN * (0.55 + 0.9 * bass)
        blade = np.abs((q["angle"] - q["spin"]) % np.pi - np.pi / 2)
        half = (0.27 + 0.20 * bass) * min(1.0, 0.5 + since) + 0.4 * np.exp(-since / 1.5)
        on = blade < half
        rgb *= 1 - 0.92 * on[:, None]
        lay(on, c["straw"] * ((0.65 + 0.45 * bass) * s.hero_light))
        lay((blade < half + 0.10) & ~on, c["linen"] * (0.8 * q["blow"] * s.hero_light))
        hold = 0.0
    elif scene == 2:  # the wings bend, and each beat sends another pair down after them
        bend = 0.9 * (bass - 0.35) + 0.5 * q["heave"]
        for n, bright in enumerate((1.0, 0.7, 0.45)):
            wing = np.abs(y - (0.45 - 0.55 * n + bend * (np.abs(x) - 0.5) - q["sag"])) < 0.13
            lay(wing, c["straw"] * (bright * s.hero_light))
        hold = 0.7
    else:
        hold = 1.0
    if hold:
        wing = np.abs(y - high - np.tan(q["bank"]) * x) < 0.10 + 0.05 * bass
        body = (np.abs(x - 0.5 * np.sin(f.t * 0.35) - 0.8 * q["bank"]) < 0.07 + 0.04 * bass) & (np.abs(y) > 0.7)
        cross = wing & (scene != 2) | body
        rgb *= 1 - 0.9 * cross[:, None]
        lay(cross * (0.6 + 0.4 * front), (c["straw"] + 0.3 * c["linen"] * bass) * ((0.35 + 0.65 * alive) * hold * s.hero_light))


TURN = 0.75  # radians in a beat, before the bass pushes
