"""A barbell as wide as the cube. The bar is white steel; its competition plates, yellow, blue, red and green, are
bands stacked on the posts above and below it, so the crowd sees the whole thing travel up and down the front.

While the song winds up, the bar shudders upward a push at a time, one more plate clanking on every eight bars,
and hangs shaking at the top. When the weight of the tune lands, it's let go: it hits the floor, bounces twice and
throws chalk up the frame. Then come the reps: slammed down on the kick, thrown overhead on the snare. Eight bars
later it's seesawing end to end, then two bars pass through each other. The next set starts with the two.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Workout", "artist": "Andy C", "bpm": 174.0, "seconds": 248}
SWATCHES = {"steel": "#ffffff", "yellow": "#ffc400", "blue": "#0a3cff", "red": "#ff1008", "green": "#00c840",
            "chalk": "#b8a890"}
INKS = ("steel", "yellow", "blue", "red", "green", "chalk")
FLOOR, TOP = -0.93, 0.93


def setup(cube):
    at = Place(cube)
    axis = np.abs(np.stack((at.x, at.y, at.z), 1)).argmin(axis=1)
    # Plates sit at the ends of the bar, so along a rail the bands carry on inwards from its corners
    inward = np.where(axis == 0, 1 - np.abs(at.x), np.where(axis == 2, 1 - np.abs(at.z), 0.0))
    inward = np.where(np.abs(at.y) < 0.78, 0.0, np.maximum(inward - 0.12, 0))
    return {"hero": Hero("bass", 45, 300), "score": Score(), "x": at.x.astype(np.float32), "y": at.y.astype(np.float32),
            "inward": inward.astype(np.float32), "grain": at.grain, "side": axis == 2,
            "near": np.where(at.z > 0.7, 1.0, 0.72).astype(np.float32), "ink": np.zeros((cube.n, 6), np.float32),
            "bar": FLOOR, "goal": FLOOR, "tilt": 0.0, "tilt_goal": 0.0, "plates": 1, "clank": 0.0, "fed": 0,
            "heavy": False, "landed": 999.0, "sets": 0, "fast": 0.0, "slow": 0.0, "top": 0.0, "low_for": 0.0,
            "chalk": 0.0, "rise": 0.0, "pulse": 9.0, "push": 0.0}


def clank(st):
    st["plates"] = min(4, st["plates"] + 1)
    st["clank"] = 1.0


def dust(st, much):
    st["chalk"], st["rise"] = max(st["chalk"], much), 0.0


def render(f, rgb):
    st, h = f.state, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, dt, beats = s.ear, f.dt, f.dt / s.span
    if f.discontinuity:
        st.update(bar=FLOOR, goal=FLOOR, tilt=0.0, tilt_goal=0.0, plates=1, clank=0.0, fed=0, heavy=False, landed=999.0,
                  sets=0, fast=0.0, slow=0.0, top=0.0, low_for=0.0, chalk=0.0, rise=0.0, pulse=9.0, push=0.0)
    alive = min(1.0, 3 * f.energy)

    # --- has the weight landed? This song's heaviest parts aren't its choruses, so listen for the jump ---------
    wave = f.audio.wave
    loud = float(np.sqrt(np.square(np.asarray(wave)).mean())) if wave is not None and len(wave) else 0.3 * f.audio.bass
    st["fast"] += (loud - st["fast"]) * (1 - np.exp(-dt / 0.25))
    st["slow"] += (loud - st["slow"]) * (1 - np.exp(-dt / (1.0 if st["slow"] == 0 or ear.beats < 8 else 5.0)))
    st["top"] = max(st["top"] * np.exp(-dt / 200), st["slow"], 1e-3)
    st["landed"] = min(999.0, st["landed"] + beats)
    song = f.track if f.track and f.track.phrase else None
    left = song.next_phrase_in / s.span if song and song.next_phrase and song.next_phrase_in is not None else 99.0
    letgo = left if song and song.phrase.kind == "chorus" and song.next_phrase and song.next_phrase.kind != "chorus" else 99.0
    kind = song.phrase.kind if song else ""
    if song:  # the deck calls this song's heaviest parts bridges and its wind-ups choruses
        jump = kind == "bridge" and st["fast"] > 0.75 * st["top"]
    else:
        jump = st["fast"] > 1.22 * st["slow"] and st["fast"] > 0.8 * st["top"] and s.since > 24 and ear.beats > 100
    st["low_for"] = st["low_for"] + beats if st["fast"] < (0.95 if kind == "chorus" else 0.70) * st["top"] else 0.0
    if st["heavy"] and st["low_for"] > 3 and st["landed"] > 8:  # rack it, take most of the plates off
        st["heavy"], st["plates"], st["fed"] = False, 2, ear.beats
        st["goal"], st["tilt_goal"] = -0.55, 0.0
    elif not st["heavy"] and jump and (ear.beat or ear.kick):
        st["heavy"], st["landed"], st["plates"] = True, 0.0, 4
        st["sets"] += 1
        st["bar"], st["tilt_goal"], st["clank"] = TOP, 0.0, 1.0
    if s.drop and not st["heavy"]:  # off the floor, to the chest
        st["plates"] = max(2, st["plates"])
        clank(st)
        st["goal"], st["fed"] = -0.25, ear.beats
        dust(st, 0.8)
    heavy, landed = st["heavy"], st["landed"]

    # --- the lift ----------------------------------------------------------------------
    scene = int(landed // 32) % 3 if heavy else 0
    if heavy and st["sets"] % 2 == 0:
        scene = (2, 0, 1)[scene]
    if heavy and landed < 3.4:  # let go: the floor, one bounce, another
        if landed < 0.4:
            bar = TOP + (FLOOR - TOP) * (landed / 0.4) ** 2
        elif landed < 2.0:
            p = (landed - 0.4) / 1.6
            bar = FLOOR + 1.25 * 4 * p * (1 - p)
        else:
            p = (landed - 2.0) / 1.4
            bar = FLOOR + 0.6 * 4 * p * (1 - p)
        if landed >= 0.4 > landed - beats or landed >= 2.0 > landed - beats:
            dust(st, 1.0)
        st["bar"] = st["goal"] = bar
    elif heavy:
        if ear.kick:
            st["goal"], st["tilt_goal"] = (FLOOR, 0.0) if scene != 1 else (0.0, 0.85)
            dust(st, 0.65)
        elif ear.snap:
            st["goal"], st["tilt_goal"] = (TOP, 0.0) if scene != 1 else (0.0, -0.85)
        st["bar"] += (st["goal"] - st["bar"]) * (1 - np.exp(-beats / 0.17))
    else:
        opening = s.drops == 0 and st["sets"] == 0
        if ear.beats - st["fed"] >= 32:
            st["fed"] = ear.beats
            if not opening or st["plates"] < 2:
                clank(st)
        if ear.beat or ear.kick:
            st["push"] = 1.0
            if not opening:
                step = (TOP - st["goal"]) / max(letgo - 3, 1) if letgo < 90 else 0.028
                st["goal"] = float(np.clip(st["goal"] + min(step, 0.4), FLOOR, TOP))
        # A push goes further than it holds, and in the opening it only just leaves the floor
        lift = (0.75 if opening else 0.16) * st["push"]
        st["bar"] += (min(TOP, st["goal"] + lift) - st["bar"]) * (1 - np.exp(-beats / 0.16))
        st["tilt_goal"] = 0.12 * np.sin(2.1 * f.t) * (not opening) * (0.3 + 0.7 * max(0.0, st["bar"]))
    st["push"] *= np.exp(-beats / 0.35)
    st["tilt"] += (st["tilt_goal"] - st["tilt"]) * (1 - np.exp(-beats / 0.17))
    st["clank"] *= np.exp(-beats / 0.6)
    if h.note or ear.snap:
        st["pulse"] = 0.0
    st["pulse"] += beats * 2.2
    strain = 0.0 if heavy else max(0.0, st["bar"]) ** 2
    shake = strain * 0.045 * np.sin(38 * f.t)

    # --- draw it ------------------------------------------------------------------------
    y, x, ink = st["y"], st["x"], st["ink"]
    ink.fill(0)
    line = np.float32(st["bar"] + shake) + np.float32(st["tilt"]) * x
    off = np.abs(y - line)
    if scene == 2 and heavy and landed > 3.4:
        off = np.minimum(off, np.abs(y + line))  # a second bar, always opposite
    core = off < 0.10
    gap = off + st["inward"]
    band = (gap - 0.13) / 0.155
    which = np.floor(band).astype(np.int32)
    count = st["plates"]
    held = float(np.clip(min(s.togo, letgo) / 3, 0.0, 1.0))  # in the last beats only the bar is left
    on = (which >= 0) & (which < count) & (band - which < 0.74) & ~core
    slot = np.flatnonzero(on)
    ring = which[slot]
    punch = max(0.0, 1 - st["landed"] / 6) if heavy else 0.0
    glow = 0.42 + 0.30 * h.level + 0.25 * max(ear.thump, 0.8 * ear.crack) * heavy + 0.2 * punch
    wavefront = np.clip(1 - np.abs(ring - np.float32(st["pulse"] - 0.5)), 0, 1) * 0.45  # each hit rings out through them
    fresh = (ring == count - 1) * np.float32(0.9 * st["clank"])
    ink[slot, 1 + ring] = (glow + wavefront + fresh) * np.float32((0.25 + 0.75 * held) if held < 1 else 1.0)
    ink[slot, 0] = 0.7 * fresh
    ink[:, 0] += core * ~st["side"] * np.float32(0.72 + 0.28 * max(ear.thump, st["clank"]))

    # Chalk: a puff of loose grains climbing from the floor
    st["rise"] += beats * 0.9
    st["chalk"] *= np.exp(-beats / 1.3)
    if st["chalk"] > 0.03:
        high = -1.05 + 1.9 * (1 - np.exp(-st["rise"] * 1.1))
        grain = (st["grain"] * 7 + np.float32(int(st["rise"] * 5)) * 0.37) % 1.0
        ink[:, 5] = (y < high) * (grain < 0.10 + 0.32 * st["chalk"]) * np.float32(st["chalk"]) * (0.35 + 0.65 * (y > high - 0.5)) * ~core
    ink *= (st["near"] * np.float32(alive * s.light))[:, None]
    rgb += ink @ np.stack([f.colour[k] for k in INKS]).astype(np.float32)
