"""The iceman's round on the hottest day in the city. One great clear block, pale aqua with hard white
corners, rides on the back of a slow truck. A low apricot sun leans through it and bends where it meets
the ice. Drips run down the posts on the beat and burst on the bottom rail with the snare, a glint walks
round the edges, and every round the block comes back a hand smaller, with more sun over the top of it.

The hook is the pick: one tap, a white crack runs out along the rails, and the halves slide apart with a
whole orange sunset standing in the gap, pulsing with the kick. The bass widens the light the block
stands on. The whining synth is a white-hot slit across the front, high notes high.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "You Know How We Do It", "artist": "Ice Cube", "bpm": 92.86, "seconds": 232}
SWATCHES = {"ice": "#58d6d0", "frost": "#f4ffff", "sun": "#ff8a2a", "dusk": "#ff2f4a", "melt": "#8fe8ff"}
ROUND = 64  # beats: the hook, then a verse
SIZES = (0.98, 0.62, 0.30, 0.0)  # how high the block stands on each round


def setup(cube):
    at = Place(cube)
    post = (np.abs(at.x) > 0.7) & (np.abs(at.z) > 0.7)
    across = (np.abs(at.z) > 0.7) & ~post  # the rails that run left to right
    return {"hero": Hero("lead", 420, 1400), "score": Score(fade=False), "at": at, "post": post,
            "across": across, "front": at.z > 0.7, "low": at.y < -0.7, "high": at.y > 0.7,
            "near": np.where(at.z > 0.7, 1.0, 0.25).astype(np.float32),
            "jag": (0.09 * np.sin(11 * at.y) + 0.07 * np.sign(at.z) * np.sin(23 * at.z)).astype(np.float32),
            "clock": 0.0, "count": 0.0, "going": False, "drips": [], "foot": 1, "burst": 9.0, "tap": 0.0,
            "tall": SIZES[0], "slit": 0.0, "glow": 0.5}


def hard(v, soft=0.05):
    return np.clip(0.5 + v / soft, 0, 1)


def smooth(v):
    v = float(np.clip(v, 0, 1))
    return v * v * (3 - 2 * v)


def render(f, rgb):
    st, col, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, a = s.ear, f.audio
    if f.discontinuity:
        st["drips"].clear()
        st.update(clock=0.0, count=0.0, going=False, burst=9.0, tall=SIZES[0], glow=0.5)
    beats = dt / s.span
    alive = min(1.0, 4 * f.energy)
    st["clock"] += beats
    st["count"] += beats
    if s.drop or (not st["going"] and st["count"] > 48 and ear.beat):
        st["going"], st["count"] = True, 0.0
    lap, now = int(st["count"] // ROUND), st["count"] % ROUND
    hook = st["going"] and now < ROUND / 2
    st["glow"] += ((0.5 if not st["going"] else 1.0) - st["glow"]) * (1 - np.exp(-beats / 0.15))
    glow = alive * st["glow"] * (0.6 + 0.4 * s.drive)
    st["tap"] = 1.0 if ear.snap else st["tap"] * np.exp(-beats / 0.35)
    thump = ear.thump

    ice, frost, sun, dusk, melt = lay = np.zeros((5, g.n), np.float32)
    # The hook always gets a whole block to break. Afterwards it's a hand smaller.
    size = SIZES[0] if hook or not st["going"] else SIZES[1:][lap % 3]
    st["tall"] += (size - st["tall"]) * (1 - np.exp(-beats / 1.5))
    sway = 0.035 * np.sin(2 * np.pi * st["clock"] / 8) * g.x  # the truck
    top = st["tall"] + sway
    block = g.y < top + 0.02

    # --- the block: thin clear edges, and a glint that goes round them ---------------------------
    turn = (g.around - st["clock"] / 16 + 0.12 * g.y) % 0.5
    glint = turn < 0.07
    vein = (g.y * 2.6 + 0.5 * g.quarter + st["clock"] / 16) % 1.0 < 0.27
    edge = block & st["post"]
    ice += edge * (vein * 0.42 + glint * 0.55) * st["near"]
    frost += (block & glint) * 0.22 * st["near"]
    # Hard white corners, top and bottom
    cap = st["post"] & (np.abs(g.y - top + 0.10) < 0.11)
    frost += cap * (0.75 + 0.3 * thump) * st["near"]
    # It stands on the bass
    base = st["low"] & ~st["post"] & (np.maximum(np.abs(g.x) * st["across"], np.abs(g.z) * ~st["across"]) < 0.10 + 0.45 * ear.rumble)
    ice += base * 0.60 * st["near"]

    # --- the sun, leaning in from the right and bent by the ice -----------------------------------
    lean = 0.10 * np.sin(2 * np.pi * st["clock"] / 32)
    beam = np.where(block, g.y - 0.75 * g.x + 0.35 * g.z + 0.15 + lean, g.y - 0.30 * g.x - 0.62 + lean)
    ray = hard(0.10 + 0.05 * thump - np.abs(beam))
    lay *= 1 - ray
    sun += ray * (0.62 + 0.25 * thump)
    over = np.hypot(g.x - 0.35, (g.y - 1.0) * 0.9) < 0.18 + 0.50 * (SIZES[0] - st["tall"])
    disc = over & ~block & (g.z > 0.7)
    sun += disc * (0.75 + 0.35 * thump)
    dusk += disc * 0.12

    # --- the pick ------------------------------------------------------------------------------------
    if hook:
        gap = 0.60 * smooth((now - 0.8) / 5) * smooth((ROUND / 2 - now) / 3) + 0.03 * st["tap"]
        cut = g.x - st["jag"]
        width = np.abs(cut)
        rails = st["across"]
        ice += rails * st["high"] * vein_across(g, st) * 0.45 * st["near"]
        opened = hard(gap - width) * rails * (gap > 0.01)
        lay *= 1 - opened
        heat = np.where(st["high"], 0.25, 0.75) + 0.35 * np.abs(g.x)
        beat = (0.80 + 0.40 * thump) * st["near"]
        sun += opened * (1 - 0.6 * heat) * beat
        dusk += opened * heat * beat
        if gap > 0.01:  # the fresh faces of the cut
            frost += rails * (np.abs(width - gap) < 0.05) * 1.0
        if now < 3:  # one tap and it runs
            run = rails & (width < 1.1 * min(1.0, now / 0.7)) & (np.abs(np.sin(9 * g.x + 3 * st["jag"])) > 0.35)
            frost += run * max(0.0, 1 - now / 3) * 1.1
            frost += st["post"] * (np.abs(now - 0.7) < 0.35) * 0.5

    # --- drips on the beat, bursting on the snare ----------------------------------------------------------
    if ear.beat:
        st["foot"] = -st["foot"]
        st["drips"] = st["drips"][-3:] + [[0.0, st["foot"]]]
    for drip in st["drips"]:
        drip[0] += beats / 1.5
        t = drip[0]
        if t < 1.25:
            head = st["tall"] - (st["tall"] + 1.0) * t * t
            trail = g.y - head
            wet = st["post"] & (g.x * drip[1] * np.sign(g.z) > 0) & (trail > 0) & (trail < 0.12 + 0.5 * t) & block
            lay *= 1 - wet
            melt += wet * (0.95 * st["near"])
    if ear.snap:
        st["burst"] = 0.0
    st["burst"] += beats
    if st["burst"] < 0.9:
        out = 1 - np.abs(g.x)  # from both front corners inwards
        splash = st["low"] & (np.abs(out - 0.15 - 0.85 * st["burst"]) < 0.13) & (np.abs(g.z) > 0.7)
        melt += splash * (1.1 * (1 - st["burst"])) * st["near"]
        frost += splash * (0.5 * (1 - st["burst"])) * st["near"]
    rgb += lay.T @ np.stack([col[k] for k in ("ice", "frost", "sun", "dusk", "melt")])
    rgb *= glow * s.light * (1 - 0.30 * h.shine)

    # --- the synth: a slit of white heat across the front ------------------------------------------------------
    st["slit"] += (1.8 * float(np.clip(h.pitch, 0, 1)) - 0.9 - st["slit"]) * (1 - np.exp(-beats / 0.12))
    if h.shine > 0.05:
        line = st["front"] & (np.abs(g.y - st["slit"]) < 0.10)
        rgb[line] = rgb[line] * (1 - h.shine) + (col["frost"] * 0.8 + col["sun"] * 0.3) * (h.shine * alive * s.hero_light)


def vein_across(g, st):
    return (g.x * 1.6 - st["clock"] / 16) % 1.0 < 0.5
