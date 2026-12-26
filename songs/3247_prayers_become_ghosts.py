"""A rack of candles after the church is locked, and what stays behind when they go out.

Honey flames stand along the bottom edges, one to a name. One by one they lean over and die, and
each leaves a lilac thread of smoke, narrow and as tall as the cube. The drop is the draught from
under the door: an icy arc opens from the middle of the front sill, every wick is dead, and the
smoke figures all turn the same way and walk, a step to the beat, lighting a whole post as they
pass through it. Later their ranks come straight out through the front wall, then their heads
turn back while their feet walk on. Each sung note calls one figure, and it blazes white.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "My Prayers Have Become Ghosts", "artist": "Varien", "bpm": 120, "seconds": 264}
SWATCHES = {"honey": "#ff9a1f", "wick": "#ff3a06", "smoke": "#9a7dff", "soul": "#f1eaff", "draught": "#38c8ff"}
SLOTS = 16  # candles round the floor. Every other one leaves a figure.


def setup(cube):
    at = Place(cube)
    x, z = at.x, at.z
    wide = np.abs(z) >= np.abs(x)
    zz, xx = np.where(np.abs(z) < 1e-3, 1e-3, z), np.where(np.abs(x) < 1e-3, 1e-3, x)
    # Along the walls seen from above: 0 is the middle of the front, a quarter for each wall
    u = np.where(wide, np.where(z > 0, 0.0, 0.5) + x / zz / 8, np.where(x > 0, 0.25, 0.75) - z / xx / 8) % 1.0
    door = np.linalg.norm(cube.xyz - np.array([0, -1.3, 1.3], np.float32), axis=1)
    cell = np.round(u * SLOTS).astype(int) % SLOTS
    return {"hero": Hero("voice"), "score": Score(), "u": u.astype(np.float32), "y": at.up.astype(np.float32),
            "z": at.z.astype(np.float32), "door": door.astype(np.float32), "cell": cell,
            "off": ((u * SLOTS + 0.5) % 1.0 - 0.5).astype(np.float32) * 10.4 / SLOTS,  # metres from its candle
            "order": np.array([1, 15, 0, 7, 9, 3, 13, 8, 5, 11, 4, 12, 6, 10, 14, 2]),
            "flame": np.ones(SLOTS), "burning": SLOTS * 1.0, "blaze": np.zeros(8), "called": 0,
            "live": 0.0, "walking": False, "beats": 0.0, "walk": 0.0, "goal": 0.0, "rank": 0.0, "rank_to": 0.0,
            "heads": 0.0, "arc": 99.0, "power": 0.0, "step": 0.0, "since": 99.0, "clap": 0.0, "clock": 0.0,
            "heavy": 0.0, "most": 0.48, "full": 0.0, "slow": 0.0}


def weigh(f, st):
    """How heavy the low end is, against the heaviest heard."""
    wave = f.audio.wave
    if wave is None or len(wave) < 32:
        return st["score"].drive
    total = np.cumsum(np.asarray(wave).mean(axis=1), dtype=np.float64)
    n = len(total) // 16
    now = float(np.sqrt(np.square((total[n:] - total[:-n]) / n).mean()))
    st["heavy"] += (now - st["heavy"]) * (1 - np.exp(-f.dt / (0.3 if now > st["heavy"] else 1.0)))
    st["most"] = max(0.48, st["heavy"], st["most"] * np.exp(-f.dt / 300))
    return st["heavy"] / st["most"]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity:
        st["flame"][:] = 1
        st["blaze"][:] = 0
        st.update(burning=float(SLOTS), live=0.0, walking=False, beats=0.0, arc=99.0, since=99.0, full=0.0)
    alive = min(1.0, 4 * f.energy)
    u, y = st["u"], st["y"]
    weight = weigh(f, st)
    st["clock"] += step

    # The walk starts with a drop. With no deck to name one, sixty-four heavy beats will do.
    st["full"] = st["full"] + step if weight > 0.68 else 0.0
    chorus = bool(f.track and f.track.phrase and f.track.phrase.kind == "chorus")
    if s.drop:
        st["walking"], st["beats"], st["since"], st["arc"], st["power"] = True, 0.0, 0.0, 0.0, 1.0
    elif not st["walking"] and st["full"] > (8 if s.drops else 64):
        st["walking"], st["beats"] = True, 0.0
    elif st["walking"] and st["since"] > 8 and weight < 0.6 and not chorus:
        st["walking"] = False
        st["burning"] = 0.0
        st["slow"] = 0.0
    st["since"] += step
    st["live"] += (st["walking"] - st["live"]) * (1 - np.exp(-step / (0.08 if st["walking"] else 2.0)))
    live = st["live"]

    st["step"] = 1.0 if ear.beat or ear.kick else st["step"] * np.exp(-step / 0.35)
    st["arc"] += step * 3.2
    if ear.snap and live > 0.5 and st["arc"] > 2.6:
        st["arc"], st["power"] = 0.0, 0.75
    st["blaze"] *= np.exp(-step / 0.9)
    if h.note:
        st["called"] = (st["called"] + 3) % 8
        st["blaze"][st["called"]] = 1.0

    # --- the candles ------------------------------------------------------------------
    flame = st["flame"]
    if st["walking"]:
        st["burning"] = 0.0
    else:
        st["slow"] += step
        if s.togo < 34:
            goal = SLOTS * np.clip((s.togo - 4) / 28, 0, 1)
        elif s.togo > 90 and st["slow"] > 48:  # nobody knows what's next, so they burn down slowly
            goal = SLOTS * (0.35 + 0.65 * np.cos(st["slow"] / 40) ** 2)
        else:
            goal = SLOTS
        move = np.clip(goal - st["burning"], -step, step * 1.5)
        st["burning"] += move
    lit = np.zeros(SLOTS)
    lit[st["order"][: int(np.ceil(st["burning"] - 1e-6))]] = 1.0
    flame += (lit - flame) * (1 - np.exp(-step / np.where(lit > flame, 0.5, 1.3)))
    if flame.max() > 0.02:
        k = np.arange(SLOTS)
        flick = 0.82 + 0.18 * np.sin(st["clock"] * (2.1 + 0.37 * k) + 2.4 * k)
        tall = (np.where(k % 4 == 2, 0.72, 0.34) + 0.2 * st["step"] * alive) * flick * (0.25 + 0.75 * flame)  # tall ones on the posts
        lean = (1 - flame) * 0.5 * np.where(k % 2, 1, -1) + 0.05 * np.sin(st["clock"] * 0.9 + k)
        cell = st["cell"]
        reach = y / np.maximum(tall, 0.05)[cell]
        gap = np.abs(st["off"] - lean[cell] * y)
        gap = np.where(cell % 4 == 2, gap * 0.45, gap)
        body = np.clip((0.2 * (1 - reach) - gap) / 0.03 + 0.5, 0, 1) * (reach < 1)
        core = np.clip(1.2 - reach * 1.8, 0, 1)[:, None]
        glow = flame[cell] * alive
        rgb += (c["wick"] * 0.9 * (1 - core) + c["honey"] * core) * (body * glow * (0.85 + 0.35 * st["step"]))[:, None]
        rgb += c["wick"] * (np.clip(1 - y / 0.16, 0, 1) * glow * 0.10)[:, None]

    # --- the smoke ----------------------------------------------------------------------
    scene = (int(st["beats"] // 32) + 2 * max(0, s.drops - 1)) % 4
    if live > 0.5:
        st["beats"] += step
        if ear.beat:
            st["goal"] += 1 / 32 if scene != 3 else 1 / 16
            st["rank_to"] += 0.25
    elif not st["walking"]:
        st["goal"] = np.ceil(st["goal"] * 8 - 1e-6) / 8  # each stands over a candle
    st["walk"] += (st["goal"] - st["walk"]) * (1 - np.exp(-step / 0.22))
    st["rank"] += (st["rank_to"] - st["rank"]) * (1 - np.exp(-step / 0.2))
    st["heads"] += ((scene == 2 and live > 0.5) - st["heads"]) * (1 - np.exp(-step / 1.0))
    surge = np.exp(-st["since"] / 2.0)
    wave = 0.007 * np.sin(8 * y - 0.8 * st["clock"]) * y
    trail = (0.035 * live * y) * (1 - st["heads"])  # the heads come after the feet
    go = st["walk"] * (1 - 2 * st["heads"] * (y > 0.5))
    pos = (u - go + trail + wave) * 8
    who = np.round(pos).astype(int) % 8
    gap = np.abs((pos + 0.5) % 1.0 - 0.5)
    half = 0.10 + 0.06 * live * (1 + 0.9 * surge) + 0.03 * live * st["step"]
    figure = np.clip((half - gap) / 0.02 + 0.5, 0, 1)
    risen = (1 - flame[::2])[(who + int(round(st["walk"] * 8))) % 8] if live < 0.5 else 1.0
    storm = 0.62 + 0.38 * s.storm
    curl = 0.7 + 0.3 * np.sin(14 * y - 2.2 * st["clock"])
    still = ((0.55 + 0.25 * st["step"]) * curl * (1 - live) + live * storm * (0.5 + 0.35 * st["step"] + 0.4 * surge)) * alive
    ranks = scene == 1 and live > 0.5
    rgb += c["smoke"] * (figure * risen * still * (0.55 if ranks else 1.0) * (0.55 + 0.45 * y))[:, None]
    called = st["blaze"][who] * figure * risen
    if ranks:  # whole ranks, coming out through the front wall
        deep = ((1.0 - st["z"]) / 2 * 1.6 + st["rank"]) % 1.0
        sheet = np.clip((0.12 - np.abs(deep - 0.5)) / 0.02 + 0.5, 0, 1)
        rgb += (c["smoke"] * 0.5 + c["soul"] * 0.45) * (sheet * storm * live * (0.6 + 0.4 * st["step"]))[:, None]

    # The draught, from under the door
    if st["arc"] < 4.2 and live > 0.05:
        blow = np.clip(1.4 - np.abs(st["door"] - st["arc"]) / (0.16 + 0.2 * st["power"] * surge), 0, 1)
        rgb += c["draught"] * (blow * st["power"] * live * np.clip(1.3 - st["arc"] / 4.2, 0, 1))[:, None]
    # Dead wicks glow under the feet when the bass breathes
    ember = (np.abs(st["off"]) < 0.10) * (y < 0.12)
    rgb += c["wick"] * (ember * live * ear.rumble * 0.9)[:, None]

    rgb *= s.light
    rgb += c["soul"] * (called * (0.45 + 0.65 * live) * alive * s.hero_light)[:, None]
