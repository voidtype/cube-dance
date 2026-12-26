"""Deep shag carpet, tangerine over aubergine. It starts as tufts along the floor edges only, and a heavy cream
roller shoves back and forth over them. Wherever it has been the pile lies the other way, so every light stripe
turns dark and every dark one light, like a fresh-mown lawn. The growling bass does the pushing: each note
heaves the roller on. The kick makes the tufts stand up fat, and the snare is static, blue sparks that snap
from tuft to tuft in the dark stripes.

In the build the pile grows up the posts, then it's rolled flat. The drop throws the roller into reverse and
the shag springs up the walls and over the top until the whole front is carpet, with the roller going round it.
Later there are two rollers that cross, then one long one that goes up and down the walls like a blind. For
the second drop every other stripe is dyed cerise.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Shag", "artist": "Dossa/Locuzzed", "bpm": 175.0, "seconds": 287}
SWATCHES = {"tangerine": "#ff6200", "apricot": "#ffac45", "cerise": "#ff1268", "under": "#4a0f3c",
            "roller": "#fff0d8", "static": "#35dcff"}
CELLS = 96   # how finely the carpet remembers which way it lies


def setup(cube):
    g = Place(cube)
    x, y = g.x, g.y
    # once round the front: 0-1 the floor, 1-2 up the right post, 2-3 back along the top, 3-4 down the left
    loop = np.select([-y >= np.abs(x), x >= np.abs(y), y >= np.abs(x)],
                     [(x + 1) / 2, 1 + (y + 1) / 2, 2 + (1 - x) / 2], 3 + (1 - y) / 2) % 4
    climb = np.maximum(np.where(loop < 2.5, loop - 1, 4 - loop), 0)   # how far the pile has grown to get here
    climb = np.where((loop <= 1), 0, climb)
    face = np.abs(g.z) > .72
    back = g.z < 0
    return {"hero": Hero("bass", 50, 320), "score": Score(), "at": g, "loop": (loop / 4).astype(np.float32),
            "climb": climb.astype(np.float32), "face": face, "back": back, "wall": np.clip((y + 1) / 2, 0, .999).astype(np.float32),
            "jag": (g.lane * 2 - 1).astype(np.float32), "tuft": (g.grain * 7).astype(int),
            "lay": np.zeros((2, CELLS), bool), "where": np.array([.02, .5]), "way": np.array([1.0, -1.0]),
            "shove": np.zeros(2), "tall": .15, "rise": 0.0, "kick": 0.0, "zap": 9.0, "seed": 0, "clock": 0.0, "roll": 0.0,
            "sway": 0.0, "side": 1.0, "mode": 0}


def _gap(a, b):
    """Distance round the loop."""
    return np.abs((a - b + .5) % 1.0 - .5)


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, warm = s.ear, f.dt / s.span, min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(tall=.15, rise=0.0, zap=9.0, kick=0.0, shove=np.zeros(2))
    st["clock"] += beats
    st["zap"] += beats
    st["kick"] = 1.0 if ear.kick or ear.beat else st["kick"] * float(np.exp(-beats / .55))
    full = s.drops > 0 and s.storm > .4 and s.togo > 8
    mode = (0, 1, 2, 1)[(s.scene // 2 + (s.drops > 1)) % 4] if full else 0
    hold = float(np.clip((s.togo - .5) / 7, 0, 1)) if s.togo < 8 else 1.0

    # --- the pile: springs up on the drop with a wobble, or grows slowly -------------------------
    if full:
        want = 2.2
    else:
        want = .16 + .34 * (s.drive < .5) * warm + .55 * s.drive * (s.opened > 32) + 1.0 * ear.lift
        want *= hold
    st["rise"] += ((want - st["tall"]) * 5.0 - st["rise"] * 2.6) * min(beats, .1)
    st["tall"] = float(np.clip(st["tall"] + st["rise"] * beats, .05, 2.4))
    if s.drop:
        st["rise"], st["way"] = 6.0, -st["way"]   # reverse!
        st["shove"][:] = .25
    tall = st["tall"]

    # --- the roller ------------------------------------------------------------------------------
    if h.note:
        st["shove"] += .13 if full else .05
    push = st["shove"] * (1 - np.exp(-beats / .28))
    st["shove"] -= push
    steady = beats * (.085 if full else .045 if s.drive > .4 else .018) * (.3 + .7 * hold) * warm
    for i in range(2):
        was = st["where"][i]
        now = was + st["way"][i] * (steady + push[i])
        if mode == 2 or not full:   # to and fro. On the floor it stops where the pile stops.
            low, high = (0.0, 1.0) if mode == 2 else (-min(tall, 1.4) / 4, .25 + min(tall, 1.4) / 4)
            if not full and now > .75 + .001:
                now -= 1.0
                was -= 1.0
            if now > high:
                now, st["way"][i] = high, -1.0
            elif now < low:
                now, st["way"][i] = low, 1.0
        elif i == 1 and mode == 1 and st["mode"] != 1:
            st["way"][1] = -st["way"][0]
        a, b = sorted((int(np.floor(was * CELLS)), int(np.floor(now * CELLS))))
        layer = 1 if mode == 2 else 0
        if (i == 0 or mode == 1) and 0 < b - a < CELLS:
            st["lay"][layer, np.arange(a + 1, b + 1) % CELLS] ^= True
        st["where"][i] = now if mode == 2 or not full else now % 1.0
    st["mode"] = mode
    if ear.beat:
        st["side"] = -st["side"]
    st["sway"] += (st["side"] - st["sway"]) * (1 - float(np.exp(-beats / .3)))

    # --- stripes and tufts -----------------------------------------------------------------------
    along = st["wall"] if mode == 2 else st["loop"]
    stripes = 7 if mode == 2 else 16
    pos = along * np.float32(stripes) + st["back"] * np.float32(1)
    part = pos % 1.0
    lay = st["lay"][1 if mode == 2 else 0][(along * CELLS).astype(int) % CELLS]
    light = ((pos.astype(int) % 2) == 1) ^ lay
    grown = np.clip((np.float32(tall) * (1 + .18 * st["jag"]) - st["climb"]) * 14, 0, 1) * st["face"]
    fat = np.float32(.32 + .20 * st["kick"] * s.drive * hold)       # the kick stands the tufts up fat
    band = np.clip((fat - np.abs(part - .5)) * 12, 0, 1)
    strand = np.sin(along * np.float32(620 if mode != 2 else 150) + st["jag"] * 9 + np.float32(st["sway"] * 1.5 + 1.1 * h.pitch))
    hair = np.clip(strand * 1.7 + .95, .06, 1)
    pile = grown * light * band * hair * np.float32(warm * (.55 + .30 * st["kick"] + .25 * h.level * s.drive))
    if s.drops > 1:
        tip = np.maximum(np.clip(np.abs(part - .5) * 5 - .8, 0, 1), (pos.astype(int) // 2) % 2)[:, None]
        rgb += pile[:, None] * (c["tangerine"] * (1 - tip) + c["cerise"] * tip)
    else:
        tip = np.clip(1 - np.abs(part - .5) * 4, 0, 1)[:, None] * .7
        rgb += pile[:, None] * (c["tangerine"] * (1 - tip) + c["apricot"] * tip)
    rgb += (grown * ~light * np.float32(.38 * warm * (.4 + .6 * hold)))[:, None] * c["under"]

    # --- static, in the dark stripes --------------------------------------------------------------
    if ear.snap and st["zap"] > .45:
        st["zap"], st["seed"] = 0.0, st["seed"] + 1
    quiet = s.drive < .4 and s.togo > 6
    if quiet and st["zap"] > 2:   # in a breakdown it crackles by itself
        st["zap"], st["seed"] = 0.0, st["seed"] + 1
    if st["zap"] < 1.2:
        jump = int(st["zap"] * 5)   # the spark hops along to the next tuft
        spot = ((along * np.float32(170)).astype(int) * 7 + g.run * 3 + st["seed"] * 5 + jump * 3) % 11
        hot = (spot < (4 if full else 2)) & ~light
        level = (1.0 if full else .65) * float(np.exp(-st["zap"] / .55)) * warm * (.3 + .7 * hold)
        rgb += (hot * grown * np.float32(level))[:, None] * c["static"]
    rgb *= s.light

    # --- the roller on top of it all: a hard bar right through the cube -------------------------------
    wide = np.float32((.034 if mode != 2 else .075) + .016 * h.level)
    bar = np.zeros(f.cube.n, np.float32)
    for i in range(2 if mode == 1 else 1):
        d = np.abs(along - np.float32(st["where"][i])) if mode == 2 else _gap(along, np.float32(st["where"][i]))
        rim = np.clip(1.5 - np.abs(d - wide) * 90, 0, 1)
        np.maximum(bar, np.maximum((d < wide) * np.float32(.30 + .50 * h.level), rim), out=bar)
    bar *= np.float32(warm * s.hero_light * (.35 + .65 * hold))
    rgb *= (1 - np.minimum(bar * 1.4, 1))[:, None]
    rgb += bar[:, None] * c["roller"]
    np.clip(rgb, 0, 1, out=rgb)
