"""A moth keeps crossing the moon, and every time it's bigger.

The moon is one pale, hard-sided ball resting against a side of the cube. The moth is never moonlit:
it's a hole cut in the light, a winged shadow thrown right through the frame, with a thin ultraviolet
fringe where the light catches its scales. The growling bass beats its wings. Each growl snaps them
wide and sends one violet outline of the wings rippling out across the moon.

Intro: a thin crescent, a tiny moth, and one pair of amber eyes hopping along the dark frame. More
eyes gather as the moon fills. Before a drop the moth grows until it has swallowed all the light.
Breakdown: only the moon's rim, a single slice of moonlight sinking through it, and wing dust.
First drop: the whole moon alone, blinding, for one beat, then the moth bites it. The light it takes
falls on the far side as solid uprights, two moonlit or one red, that step to other posts each bar. Later two moths
meet across it, then the moon jumps through its phases. Second drop: eclipse. The moth itself burns,
as big as the cube, then the moon is black inside a red corona with one hot bead running round it.
Third drop: the moon and the eclipse at once. The red one orbits right through the white one, and
where the two balls overlap the light turns violet.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, Walkers, ball, inside, skin

API = 1
SONG = {"title": "Shadowmoon", "artist": "Posij/Former", "bpm": 171.92, "seconds": 149}
SWATCHES = {"moon": "#e6e4c4", "scales": "#6a1cff", "eyes": "#ff8a0a", "eclipse": "#e0200c", "dusk": "#2a2f8c"}


def setup(cube):
    # Four whole uprights with their corner pieces, in order round the cube, for the light the moth throws off
    x, z = cube.xyz[:, 0], cube.xyz[:, 2]
    turn = np.pi / 4 + np.arange(4) * np.pi / 2
    way = np.stack((np.sign(np.sin(turn)), np.sign(np.cos(turn))), 1)
    half = np.array([np.abs(x).max(), np.abs(z).max()])
    posts = np.stack([(half[0] - x * a < 0.36) & (half[1] - z * b < 0.36) for a, b in way], 1).astype(np.float32)
    # The four corners a moon can hide behind: it sits between two, looking along a diagonal
    return {"hero": Hero("bass"), "score": Score(), "at": Place(cube), "xyz": cube.xyz.astype(np.float32),
            "yaw": 0.6, "yaw_to": 0.6, "cross": 0.0, "passes": 0, "wings": 0.4, "growl": 0.0, "eyes": 0.0,
            "fall": 0.0, "full": 0.12, "glow": 0.0, "act": 0, "age": 999.0, "raging": False, "rise": 0.0,
            "hush": 0.0, "rings": np.full(4, 99.0), "next": 0, "watch": Walkers(cube, 4), "hop": 0.0,
            "posts": posts, "ways": turn, "landed": False, "new": True}


def moth(u, v, size, open_):
    """Metres from every light to the moth's outline, negative in its shadow. Wings fold with open_."""
    a, b = np.abs(u) / (size * (0.22 + 0.78 * open_)), v / size - 0.22 * (1 - open_)
    def wing(x, y, long, wide, tilt):
        c, s = np.cos(tilt), np.sin(tilt)
        p, q = (a - x) * c + (b - y) * s, (b - y) * c - (a - x) * s
        return (np.sqrt(np.square(p / long) + np.square(q / wide)) - 1) * wide
    fore = wing(0.58, 0.30, 0.66, 0.31, 0.50)
    hind = wing(0.40, -0.34, 0.46, 0.30, -0.80)
    body = np.maximum(a - 0.09, np.abs(b) - 0.5)
    return np.minimum(np.minimum(fore, hind), body) * size


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity or st["new"]:
        st["new"] = False
        st["rings"][:] = 99
        st.update(cross=0.0, passes=0, growl=0.0, eyes=0.0, act=0, age=999.0, raging=False, rise=0.0, hush=0.0,
                  landed=False)
        now = f.track.phrase if f.track else None
        if now:  # count the choruses up to here, so a later one keeps its own look after a jump
            kinds = [p.kind == "chorus" for p in f.track.phrases if p.time <= now.time]
            st["act"] = sum(k and not (i and kinds[i - 1]) for i, k in enumerate(kinds))
            if kinds and kinds[-1]:
                st.update(age=8.0, landed=True)

    def ease(name, to, slow):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / slow))

    # --- which part of the night ---
    st["age"] += beats
    if s.drop:
        if st["landed"] or st["age"] > 60 or not st["act"]:  # a new chorus, not a fill inside one
            st["act"] += not st["landed"]
            st.update(age=0.0, landed=False)
        st.update(cross=0.38, passes=0, wings=1.0, growl=1.0, hush=0.0, yaw_to=st["yaw_to"] + np.pi / 2)
        st["yaw"] = st["yaw_to"]
    phrase = f.track.phrase if f.track else None
    if phrase:
        st["raging"] = phrase.kind == "chorus"
    elif s.drop or s.opened > 128 and s.drive > 0.8:  # no deck: from the drop until the beat has been gone a while
        st["raging"] = True
    elif s.calm > 12:
        st["raging"] = False
    storm, age = st["raging"], st["age"]
    st["landed"] = st["landed"] and storm
    drive = s.drive if storm or s.since > 20 else max(s.drive, 0.2)
    lost = not storm and s.calm > 3  # a breakdown or the way out
    act = (max(st["act"], 1) - 1) % 3 if storm else -1  # 0 moon, 1 eclipse, 2 both
    scene = s.scene % 3
    hit = storm and age < 1  # the first beat is one shape and nothing else
    ease("hush", float(storm and age > 6 and s.calm > 0.5), 0.25)
    st["rise"] = 0.0 if storm else st["rise"] + beats * (s.drive > 0.4)
    gulp = 0.0 if storm else float(np.clip(1 - s.togo / 8, 0, 1))

    # --- the crossing ---
    st["cross"] += beats / (8 if storm else 16)
    if st["cross"] >= 1:
        st["cross"] -= 1
        st["passes"] += 1
        st["yaw_to"] += np.pi / 2 if storm else np.pi / 4
    step = st["passes"] % 4
    size = (0.85, 1.05, 1.3, 1.6)[step] if storm else (0.45, 0.7, 0.95, 1.25)[step]
    if act == 0 and scene == 2:
        size = 0.7
    elif act == 0:  # big, but there's always moon left round it
        size = min(size, 0.7 if scene == 1 else 1.0)
    elif act == 1:  # on fire it's a giant: here it brings the light instead of taking it
        size = 1.3 + 0.2 * step
    size = size * (1 + 3.5 * gulp * gulp)
    ease("yaw", st["yaw_to"], 0.35 if storm else 5.0)
    if h.note:
        st["growl"] = 1.0
        st["rings"][st["next"]] = 0.0
        st["next"] = (st["next"] + 1) % 4
        st["hop"] += 0.22
    st["rings"] += beats
    st["growl"] *= np.exp(-beats / 0.55)
    # Snap open on a growl, then fold. In the quiet they drift like something asleep.
    asleep = 0.6 + 0.35 * np.sin(0.8 * f.t)
    wings_to = max(gulp, asleep if s.drive < 0.4 else 0.25 + 0.75 * st["growl"])
    ease("wings", wings_to, 0.10 if st["growl"] > 0.6 else 0.3)
    st["eyes"] = 1.0 if ear.snap else st["eyes"] * np.exp(-beats / 0.45)
    ease("glow", h.level, 0.12)

    # Seen from the moon: u across, v up, w towards it
    a, xyz = st["yaw"], st["xyz"]
    w = xyz[:, 0] * np.sin(a) + xyz[:, 2] * np.cos(a)
    u = xyz[:, 0] * np.cos(a) - xyz[:, 2] * np.sin(a)
    v = xyz[:, 1]
    seen = np.stack((u, v, w), 1)

    # --- the moth ---
    way = 1 if st["passes"] % 2 else -1
    reach = 1.9 + 0.8 * size
    where = way * reach * (2 * st["cross"] - 1)
    # It hovers in the middle of the moon and hurries at the sides
    where = where * (0.45 + 0.55 * abs(where) / reach) * (1 - gulp)
    lift = 0.12 + 0.22 * np.sin(2 * np.pi * st["cross"]) - 0.1 * st["wings"]
    if hit and act == 1:
        where, lift, size, st["wings"] = 0.0, 0.0, 1.75, 1.0
    shade = moth(u - where, v - lift, size, st["wings"])
    if storm and scene == 1:  # its twin comes the other way
        shade = np.minimum(shade, moth(u + where, v + lift, size * 0.8, 1.1 - st["wings"]))
    dark = np.zeros_like(shade) if hit and act != 1 else inside(shade)

    # --- the moon ---
    waxing = 0.12 + st["rise"] / 64
    ease("full", 1.0 if storm else max(0.1, 1 - s.calm / 48) if lost else min(1.0, waxing), 0.3 if storm else 2.0)
    full, open_sky = st["full"], 1 - st["hush"]
    r = (1.9 if hit else 1.68) if storm else 1.4
    far = 1.05
    if act == 2:
        r = 1.5
    elif act == 0 and scene == 2:
        r = 1.8
    globe = ball(seen - np.array([0, 0.12, far], np.float32), r)
    lit = inside(globe)
    if act == 0 and scene == 2 and not hit:  # it jumps through its phases, one a bar
        side, bite = ((1, 1.0), (1, 1.9), (-1, 1.9), (-1, 1.0))[int(age / 4) % 4]
        lit = lit * (1 - inside(ball(seen - np.array([side * bite, 0.12 + 0.3 * side, far], np.float32), r)))
    elif not storm and full < 0.97:  # a second ball bites it down to a crescent
        lit = lit * (1 - inside(ball(seen - np.array([0.35 + 2.7 * full, 0.3 + 0.4 * full, 1.05], np.float32), r * 1.02)))
    limb = globe
    if act == 1:
        burn = dark if hit else dark * inside(globe - 0.35)
        # The moth burns: hot at the edge of its wings, dying to coals towards the body
        hot = np.exp(np.minimum(shade, 0) / (0.5 if hit else 0.3))
        fire = burn * (1.35 if hit else 0.6 + 0.8 * st["growl"]) * open_sky
        rgb += (c["eclipse"] * 0.5 + (c["eyes"] - c["eclipse"] * 0.5) * hot[:, None]) * fire[:, None]
        if not hit:
            if scene == 1:  # a second black moon faces the first
                limb = np.minimum(np.abs(globe), np.abs(ball(seen - np.array([0, 0.12, -far], np.float32), r)))
            corona = skin(limb, 0.26 + 0.14 * st["glow"]) * (1 - dark)
            rgb += c["eclipse"] * (corona * (1.3 - 0.8 * st["hush"]))[:, None]
            # One hot bead runs round the rim, once in two bars
            turn = np.pi / 4 * age
            bead = (u * np.sin(turn) + (v - 0.12) * np.cos(turn) > 0.93 * np.hypot(u, v - 0.12)) & (np.abs(limb) < 0.2)
            rgb[bead] = c["moon"]
            if scene == 2:  # the light comes back round one side, further each time
                out = ball(seen - np.array([-way * (0.25 + 0.2 * step), 0, far], np.float32), r)
                rgb += c["moon"] * (lit * (1 - inside(out)) * (1 - dark) * open_sky)[:, None]
    else:
        # Moonlight, with the grey seas that never move
        seas = 0.72 + 0.28 * np.sin(3.1 * u + 1.3) * np.sin(2.7 * v - 0.4)
        if hit:
            seas = 1.0
        if lost:  # one slice of it, sinking
            deep = 1.3 - 2.6 * (s.calm / 16 % 1.0)
            lit = lit * (np.abs(v - deep) < 0.36)
        shine = (0.95 if storm else 0.8 if lost else 0.45) * (0.75 + 0.25 * ear.thump * s.drive) * open_sky
        if hit:
            shine = 1.1
        moonlight = lit * (1 - dark) * seas * shine
        rgb += c["moon"] * (skin(globe, 0.05) * (1 - dark) * ((0.7 if lost else 0.35) * full))[:, None]
        if act == 2:
            # The red moon goes round once in four bars, through the white one and behind the cube
            orbit = 1.3 - 2 * np.pi * age / 16 * (1 if scene % 2 == 0 else -1)
            there = np.array([far * np.sin(orbit), -0.12, far * np.cos(orbit)], np.float32)
            other = inside(ball(seen - there, r))
            both = lit * other
            rgb += c["moon"] * (moonlight * (1 - both))[:, None]
            red = other * (1 - both) * (1 - dark) * open_sky
            rgb += c["eclipse"] * (red * (1.2 if hit else 0.6 + 0.6 * st["glow"]))[:, None]
            rgb += c["scales"] * (both * (1 - dark) * 1.5 * open_sky)[:, None]
        else:
            rgb += c["moon"] * moonlight[:, None]

    # --- what the moth keeps from the moon falls on the far side: whole uprights that step every bar ---
    # Two of them under the white moon or when the beat drops out, one beside the fire
    if storm and not hit and act != 2:
        away = np.cos(st["ways"] - st["yaw_to"])  # the moon's own corner is near 1, the one behind it near -1
        dim = np.argsort(away)[:3]  # the three the moon doesn't own
        bar = int(age / 4) % 3
        pick = dim[[bar, (bar + 1) % 3]] if act == 0 or st["hush"] > 0.3 else dim[[bar]]
        post = st["posts"][:, pick].max(axis=1) * (1 - 0.35 * st["hush"])
        rgb *= (1 - post)[:, None]
        rgb += (c["moon"] * 0.9 if act == 0 else c["eclipse"] * 1.1)[None, :] * post[:, None]

    # --- dust off the wings while it floats ---
    st["fall"] += beats * 0.05
    if lost:
        dust = (g.grain > 0.94) * np.clip(1 - 7 * ((g.up + st["fall"] * (0.6 + g.lane) + g.lane) % 1.0), 0, 1)
        rgb += c["scales"] * (dust * 1.2)[:, None]
    # --- eyes in the dark: each growl they hop on, and more of them gather as the moon fills ---
    st["hop"] += beats * 0.05
    go = st["hop"] * (1 - np.exp(-beats / 0.15))
    st["hop"] -= go
    st["watch"].move(go * np.array([1.0, 0.8, 1.2, 0.9]))
    if not storm or st["hush"] > 0.3:
        near = st["watch"].light(0.3)[:, :1 if lost else min(4, 1 + int(st["rise"] / 20))]
        pair = ((near > 0.15) & (near < 1)).any(axis=1) & (globe > 0)
        rgb[pair] = c["eyes"] * 0.95
    rgb *= alive * s.light

    if hit:  # nothing on top of the first beat
        return
    # --- the growl: the fringe of the wings, clear across the cube ---
    # Only on the moon's side: behind the cube there's no light for the scales to catch
    front = np.clip(6 * (0.25 - globe), 0, 1) if act != 2 else 1.0
    fringe = skin(shade, 0.05 + 0.07 * st["glow"]) * front
    # Each growl also leaves the wings as one outline and crosses the moon
    for old in st["rings"]:
        if old < 1.5:
            fringe = np.maximum(fringe, skin(shade - 0.08 - 0.9 * old, 0.09) * front * (1 - old / 1.5) ** 0.5)
    hero = (0.18 + 0.95 * max(st["glow"], 0.7 * st["growl"] * drive)) * alive * s.hero_light
    rgb *= (1 - 0.95 * fringe * min(1.0, hero))[:, None]
    rgb += c["scales"] * (fringe * hero * 1.3)[:, None]
    # Eyespots, where the wingtips touch the frame
    if st["eyes"] > 0.03:
        tip = np.square(np.abs(u - where) - size * (0.3 + 0.75 * st["wings"])) + np.square(v - lift - 0.55 * size)
        spot = (tip < 0.1) & (w > 0)
        rgb += c["eyes"] * (spot * st["eyes"] * alive * s.hero_light * 1.2)[:, None]
