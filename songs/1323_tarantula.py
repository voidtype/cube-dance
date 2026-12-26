"""A burrow with a lid. One front floor corner is a trapdoor of packed brown earth, thin silver trip lines ring out from
it across the frame, and each growl lifts the lid a finger to show ember light underneath. Eight eyes watch from the
front of the roof, wide open on every shout, and each shout twangs the web. The drop blows the lid off and eight
jointed, bristling legs stamp the eight corners, four and four across the diagonals, kick and snare. Later the legs
ripple round one after another, then two fangs stab down the front posts with venom on the tips, then the web spins
over everything. Every second drop brings out another spider, cobalt blue with yellow knees.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Tarantula - Original Mix", "artist": "Pendulum", "bpm": 174, "seconds": 331}
SWATCHES = {"earth": "#6a2c08", "silk": "#b8c8dc", "ember": "#ff2a00", "knee": "#ff8c00", "leg": "#c41808",
            "cobalt": "#0c34d8", "yolk": "#ffc400", "venom": "#b4ff30", "ivory": "#ffe9c4"}
TAU = 2 * np.pi
LID = 5   # front, floor, right
EYES = ((0.13, 0.085), (0.37, 0.060), (0.60, 0.055), (0.86, 0.045))


def setup(cube):
    g = Place(cube)
    signs = np.asarray(cube.corner_xyz) > 0
    odd = signs.sum(axis=1) % 2
    # the order the legs ripple in: round the front face first, then round the back
    order = np.zeros(8)
    for n, k in enumerate((5, 7, 3, 1, 0, 2, 6, 4)):
        order[k] = n / 8
    outer = np.sum(np.abs(np.stack((g.x, g.y, g.z), 1)) > 0.86, axis=1) >= 2   # the outside line of each beam
    bristle = (g.arm * 13 + g.lane * 0.6) % 1.0 < 0.42
    eye = np.flatnonzero((g.y > 0.7) & (g.z > 0.7))
    fang = np.flatnonzero((np.abs(g.x) > 0.7) & (g.z > 0.7))
    share = np.where(g.z > 0.7, 1.0, np.where(g.z < -0.7, 0.45, 0.6)).astype(np.float32)
    return {"hero": Hero("voice", 300, 1250), "score": Score(), "at": g, "odd": odd[g.near], "order": order[g.near],
            "outer": outer, "bristle": bristle, "eye": eye, "fang": fang, "share": share,
            "web": g.gaps[:, LID].astype(np.float32), "planted": np.zeros(2), "stab": 0.0, "open": 0.0, "lid": 0.0,
            "twang": [], "walk": 0.0, "spin": 0.0, "gaze": 0.0, "kick": 0.0}


def leg(arm, reach, bristle, outer):
    """Foot, shin and thigh with dark joints, pulled in towards the middle of the edge by reach."""
    v = (arm - reach) / (1 - reach)
    hair = bristle | outer
    foot = (v >= 0) & (v < 0.27)
    knee = (v > 0.34) & (v < 0.42) | (v > 0.71) & (v < 0.77)
    limb = (v >= 0.42) & (v < 0.66) | (v >= 0.77) & hair
    return foot, knee, limb


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["twang"] = []
        st["planted"][:] = 0
        st.update(open=0.0, lid=0.0, stab=0.0)
    alive = min(1.0, 3 * f.energy)
    out = s.drops > 0 and (s.drive > 0.45 or s.since < 16)   # the spider's out of its hole
    hold = float(np.clip((s.togo - 1) / 11, 0, 1)) if s.togo < 12 else 1.0
    blue = s.drops % 2 == 0 and s.drops > 0
    skin, joint = (c["cobalt"], c["yolk"]) if blue else (c["leg"] * 1.25, c["knee"])
    scene = s.scene % 4 if out and s.since < 900 else 0

    st["planted"] *= np.exp(-beats / 0.75)
    st["kick"] *= np.exp(-beats / 0.45)
    st["stab"] *= np.exp(-beats / 0.6)
    if ear.beat:
        st["planted"][ear.beats % 2] = 1.0
        st["kick"] = 1.0
        if ear.beats % 2:
            st["stab"] = 1.0
    st["open"] += ((1.0 if h.on else 0.25) - st["open"]) * (1 - np.exp(-beats / (0.12 if h.on else 0.9)))
    st["lid"] += (ear.rumble - st["lid"]) * (1 - np.exp(-beats / 0.25))
    st["gaze"] += ((h.pitch - 0.5) * 0.12 - st["gaze"]) * (1 - np.exp(-beats / 0.4))
    st["walk"] += beats / 4
    st["spin"] += beats * (0.03 + 0.22 * (scene == 3))
    if h.note:
        st["twang"] = st["twang"][-2:] + [0.0]
    st["twang"] = [a + beats * 0.55 for a in st["twang"] if a < 1.8]

    # --- the web: thin silver rings out from the lid ---
    web = st["web"]
    thread = ((web * 6.5 - st["spin"] * 4) % 1.0) < (0.17 if scene != 3 else 0.30)
    silk = 0.28 if not out else 0.85 if scene == 3 else 0.0
    if silk:
        pull = np.zeros(g.n, np.float32)
        for a in st["twang"]:
            pull = np.maximum(pull, np.clip(1 - np.abs(web - a) / 0.11, 0, 1) * (1 - a / 2.2))
        rgb += c["silk"] * ((thread * silk * hold + pull * (0.75 if not out else 0.35)) * st["share"] * alive)[:, None]

    if out:
        # --- eight legs ---
        if scene == 1:   # one after another, round and round
            step = (st["walk"] * 1.0 - st["order"]) % 1.0
            down = np.where(step < 0.55, 1.0, 0.0) * np.clip(1.15 - step, 0, 1)
        else:
            down = st["planted"][st["odd"]]
        down = down * hold
        reach = 0.52 * np.clip(1 - 1.5 * down, 0, 1) * (0.6 + 0.4 * s.storm) + 0.25 * (1 - hold)
        foot, knee, limb = leg(g.arm, reach, st["bristle"], st["outer"])
        power = (0.20 + 0.80 * down) * st["share"] * alive * (0.35 + 0.65 * hold)
        fade = 0.45 if scene == 3 else 1.0
        rgb += skin * (limb * power * fade * (0.8 + 0.4 * ear.rumble))[:, None]
        rgb += joint * (knee * power * fade)[:, None]
        rgb += (c["ember"] + 0.35 * c["knee"] if not blue else c["cobalt"] + 0.35 * c["silk"]) * (foot * np.minimum(1.0, 1.5 * down) * st["share"] * alive * 1.1)[:, None]

        # --- the fangs, down the front posts ---
        if scene == 2:
            i = st["fang"]
            tip = 0.62 - 0.55 * st["stab"] * hold
            long_ = np.where(st["outer"][i], tip, tip + 0.16)
            tooth = g.up[i] > long_
            wet = tooth & (g.up[i] < tip + 0.13)
            rgb[i] *= (~tooth * 0.55)[:, None]
            rgb[i] += c["ivory"] * (tooth * ~wet * (0.50 + 0.40 * st["stab"]) * alive)[:, None]
            rgb[i] += c["venom"] * (wet * alive)[:, None]
        # the lid comes off: clods of earth flying out from the corner
        if s.since < 5:
            q = s.since * 0.42
            clod = np.clip(1 - np.abs(web - q) / 0.24, 0, 1) * (g.grain > 0.35)
            rgb *= (1 - 0.8 * clod)[:, None]
            rgb += c["knee"] * (clod * (1.2 - s.since / 5))[:, None]
    else:
        # --- the burrow: a lid of earth, and what's under it ---
        lift = 0.05 + 0.30 * st["lid"] * hold
        lid = (web > lift) & (web < lift + 0.26)
        under = web <= lift
        rgb *= (~(lid | under))[:, None]
        rgb += c["earth"] * (lid * (0.75 + 0.25 * g.grain) * alive)[:, None]
        rgb += c["ember"] * (under * (0.35 + 0.65 * st["lid"]) * alive)[:, None]
        # feelers: the front feet nearest the hole try the ground while the drums play
        if s.drive > 0.45:
            down = st["planted"][st["odd"]] * hold
            foot, knee, limb = leg(g.arm, 0.5 * (1 - down), st["bristle"], st["outer"])
            near = (g.z > 0) & (web > 0.5)
            rgb += c["knee"] * (knee * near * (0.25 + 0.5 * down) * alive)[:, None]
            rgb += c["leg"] * ((limb | foot) * near * (0.35 + 0.65 * down) * alive)[:, None]

    rgb *= 0.12 + 0.88 * s.light

    # --- the eyes, last and brightest ---
    j = st["eye"]
    ax = g.x[j] - st["gaze"]
    look = np.zeros(len(j), np.float32)
    row = g.y[j] > 0.86   # the big ones fill the beam, the small ones sit above
    wide = 0.55 + 0.45 * st["open"] + 0.12 * h.level
    for n, (at, size) in enumerate(EYES):
        if n / 4 < hold + 0.1:   # they shut from the outside in as it gets ready to jump
            look = np.maximum(look, np.clip((size * wide - np.abs(np.abs(ax) - at)) * 40, 0, 1) * (row | (n % 2 == 0)))
    socket = np.abs(g.x[j]) < 0.98
    dim = 1 - (0.85 if out else 0.6) * h.shine * socket   # the brow goes dark round them on a shout
    rgb[j] *= (dim * (1 - look))[:, None]
    hot = c["ember"] + (c["yolk"] - c["ember"]) * (0.75 * st["open"] * h.shine)
    rgb[j] += hot * (look * (0.45 + 0.55 * st["open"]) * max(alive, 0.2) * max(s.hero_light, 0.08))[:, None]
    np.clip(rgb, 0, 1, out=rgb)
