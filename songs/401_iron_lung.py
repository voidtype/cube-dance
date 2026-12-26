"""One iron lung in a cellar.

Two flat iron plates, floor and ceiling, squeeze towards each other and part again. Going in they scrape
rust off the frame. Coming out they pull sick green air in between them. The growling bass is the thing
being breathed: a raw green membrane halfway between the plates that swells and shivers with it. Before
a drop the lung holds its breath for a whole bar in the dark, gasps on the last beat, and the plates clap
shut. In the drops every kick claps them, and every eight bars the machine lies on another side: walls
instead of floor and ceiling, then corner to corner, then a loose pair that wobbles as it pumps.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The Prodigy - The Fat Of The Land 25th Anniversary - Remixes - 01 - Breathe (Mefjus & Camo & Krooked Remix)",
        "artist": "", "bpm": 175.0, "seconds": 224}
SWATCHES = {"rust": "#ff3c08", "scab": "#8a1500", "green": "#63f000", "pale": "#eeffa8"}
KNOBS = {"squeeze": Knob(1.0, 0.4, 1.2), "air": Knob(1.0, 0.2, 1.4)}


def setup(cube):
    return {"hero": Hero("bass", 55, 300), "score": Score(), "at": Place(cube), "xyz": cube.xyz.astype(np.float32),
            "breath": 0.0, "tau": 9.0, "wide": 1.2, "shut_from": 1.2, "flow": 0.0, "growl": 0.0, "lean": np.array([0.0, 1.0, 0.0]),
            "wobble": 0.0, "hiss": 9.0, "blast": 0.0, "last": 99.0, "clap": 0.0}


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(tau=9.0, hiss=9.0, wide=1.2)
    alive = min(1.0, 3 * f.energy)
    storm = s.storm if s.drops else 0.0
    t = s.since
    st["growl"] += (h.level - st["growl"]) * (1 - np.exp(-f.dt / 0.045))
    st["tau"] += beats
    st["hiss"] += beats
    pumping = storm > 0.4

    # --- which way up the machine lies ---
    way = (s.scene + max(0, s.drops - 1)) % 4 if pumping else 0
    st["wobble"] += beats * 0.12
    aim = ((0, 1, 0), (1, 0, 0), (0.72, 0, 0.72), (0.42 * np.sin(6.283 * st["wobble"]), 1, 0.42 * np.cos(6.283 * st["wobble"])))[way]
    if s.drop:
        st["lean"] = np.array(aim, float)
    st["lean"] += (np.array(aim, float) - st["lean"]) * (1 - np.exp(-beats / 0.8))
    lean = st["lean"] / max(0.3, float(np.linalg.norm(st["lean"])))
    q = st["xyz"] @ lean.astype(np.float32)
    off = np.abs(q)
    most = 1.17 if way != 2 else 1.55  # how far apart the plates get

    # --- how far apart they are now ---
    if s.drop or pumping and t > 3.5 and ear.kick and st["tau"] > 0.8:
        st["shut_from"], st["tau"] = (1.3 if s.drop else st["wide"]), 0.0
        st["clap"] = 1.0
    st["clap"] *= np.exp(-beats / 0.5)
    was = st["wide"]
    if pumping:
        slow = 3.2 if t < 3.5 else 1.5  # after the first clap they come apart with a long groan
        shut = min(1.0, st["tau"] / 0.12)
        apart = float(np.clip((st["tau"] - 0.35) / slow, 0, 1))
        apart = apart * (2 - apart)
        wide = st["shut_from"] + (0.09 - st["shut_from"]) * shut if shut < 1 else 0.09 + (most - 0.09) * apart * f.knob["squeeze"]
        inward = float(np.exp(-max(0.0, st["tau"] - 0.35) / 0.45))
    else:  # eight beats in and out, quicker as the drop comes near
        st["breath"] = (st["breath"] + beats * (0.125 + 0.125 * (ear.lift > 0.5))) % 1.0
        turn = 6.283 * st["breath"]
        wide = 0.68 + 0.49 * np.cos(turn)
        inward = float(np.clip(0.5 + 1.4 * np.sin(turn), 0, 1))
    wide = float(wide)
    st["wide"] = wide
    st["flow"] += beats * 0.3 + abs(wide - was) * 0.7
    if ear.snap:
        st["hiss"] = 0.0

    # --- iron: a hard bright plate, and what it scrapes off behind it ---
    push = 0.45 + 0.35 * s.drive
    plate = np.clip((off - wide) * 40, 0, 1) * np.clip((wide + 0.17 - off) * 40, 0, 1)
    glow = (0.65 + 0.55 * st["clap"]) * push * 1.25
    tone = c["green"] + (c["rust"] - c["green"]) * inward
    behind = off - wide - 0.17
    flakes = (g.grain > 0.62) * np.clip(behind * 30, 0, 1) * np.clip(1 - behind / 0.75, 0, 1) * inward
    # --- air: green streaks drawn in between the plates as they part ---
    streak = (g.lane + off * 0.9 - st["flow"]) % 0.5 < 0.13
    air = streak * np.clip((wide - 0.05 - off) * 30, 0, 1) * (1 - inward) * f.knob["air"] * (0.6 + 0.5 * np.exp(-st["hiss"] / 0.5))
    paint = np.stack((plate * (glow * alive), flakes * (0.85 * push * alive), air * (0.75 * push * alive)), 1).astype(np.float32)
    rgb += paint @ np.stack((tone, c["scab"] + 0.35 * c["rust"], c["green"])).astype(np.float32)
    # The hiss of the valve: the ends of the frame spit on the snare
    if pumping and st["hiss"] < 1.0:
        spit = f.cube.corners * (off > 1.0) * (g.grain > 0.35)
        rgb += c["rust"] * (spit * 0.55 * float(np.exp(-st["hiss"] / 0.3)) * storm)[:, None]
    rgb *= s.light

    # --- the growl: a membrane in the middle, torn sideways by the sound ---
    shiver = 0.10 * st["growl"] * np.sin(9.0 * (g.x - g.z) + 40.0 * h.pitch + 12.566 * st["flow"])
    thick = 0.035 + 0.42 * st["growl"] ** 1.5 * (0.55 + 0.45 * storm)
    skin = np.clip((min(thick, max(wide - 0.02, 0.05)) - np.abs(q + shiver)) * 35, 0, 1)
    core = np.clip(1 - np.abs(q + shiver) / max(thick, 0.02), 0, 1)
    lit = np.flatnonzero(skin)
    raw = (0.25 + 0.85 * st["growl"]) * alive * s.hero_light
    rgb[lit] *= (1 - 0.8 * skin[lit])[:, None]
    rgb[lit] += (c["green"] + (c["pale"] - c["green"]) * core[lit][:, None]) * (skin[lit] * raw)[:, None]

    # --- the held breath, the gasp and the clap ---
    if s.togo < 4.2 and t > 20 and not s.drop:
        rgb *= float(np.clip((s.togo - 3.9) / 0.3, 0, 1))
        if s.togo < 0.9:
            gasp = 1.25 * (1 - s.togo / 0.9) ** 0.7
            lips = np.clip((0.07 - np.abs(g.y * 1.35 - gasp)) * 40, 0, 1) + np.clip((0.07 - np.abs(g.y * 1.35 + gasp)) * 40, 0, 1)
            rgb += c["pale"] * (lips * 0.9 * alive)[:, None]
    if t < 6:
        bang = np.clip((0.34 - off) * 25, 0, 1) * float(np.exp(-t / 0.9))
        rgb += c["pale"] * (bang * 1.1)[:, None]
        front = 2.0 * (1 - float(np.exp(-t / 0.7)))  # rust blown off the whole frame
        burst = (g.grain > 0.45) * np.clip((front - off) * 12, 0, 1) * np.clip(1 - (front - off) / 1.3, 0, 1)
        rgb += c["rust"] * (burst * 0.95 * float(np.exp(-t / 2.6)))[:, None]
