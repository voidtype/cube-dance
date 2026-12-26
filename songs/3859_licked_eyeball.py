"""A gecko washing its own eyeball. One enormous amber globe sits on the front corner of the cube, marbled with rust, and
the upright corner post is its pupil. At rest the pupil is wide and black and only slivers of amber show. Each bass hit
squeezes it shut: amber slams in along the rails and over the post until just four black pinholes are left in a row.
Dust settles on the globe, and since it has no lids, every few bars a broad pink tongue slaps up from the floor and wipes
it clean and glossy.

At the drop the lights go out. The pupil bursts, swallows the globe and drives what's left of the iris out through the
whole cube as one thin burning ring, and small pale moths tear about in the black until the tongue takes them. Later the
eye comes back, then two of them stare from the side posts, and after the second drop the eye darts from post to post.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, Walkers

API = 1
SONG = {"title": "Gecko", "artist": "En:vy/Klinical", "bpm": 140, "seconds": 226}
SWATCHES = {"amber": "#ff9a00", "rust": "#a82400", "gloss": "#fff0b0", "tongue": "#ff3c78", "moth": "#dfe6d2", "ring": "#ffc030"}
POSTS = np.array([[1.3, 1.3], [-1.3, 1.3], [-1.3, -1.3], [1.3, -1.3]])     # front corner first, then round
GLOBE = 2.02                                                              # metres, from the middle of the post
MOTHS = 7


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    eyes = []
    for px, pz in POSTS:
        dx, dz = np.abs(x - px), np.abs(z - pz)
        far = np.sqrt(dx ** 2 + dz ** 2 + y ** 2)
        on = np.flatnonzero(far < GLOBE)
        u = np.maximum(dx, dz)[on]
        a = np.arctan2(y[on], (dx - dz)[on] + 0.01)
        holes = np.abs(np.abs(np.abs(y[on]) - 0.54) - 0.27) < 0.085          # four in a row down the post
        eyes.append({"on": on, "u": u, "y": y[on], "a": a, "far": far[on], "post": u < 0.36, "holes": holes & (u < 0.36),
                     "rim": far[on] > GLOBE - 0.09, "side": (dx - dz)[on]})
    return {
        "hero": Hero("bass", 40, 210), "score": Score(), "eyes": eyes, "moths": Walkers(cube, MOTHS),
        "grain": cube.rng.random(cube.n).astype(np.float32),
        "ball": np.sqrt((x - 1.3) ** 2 + y ** 2 + (z - 1.3) ** 2).astype(np.float32),
        "shut": 0.0, "roll": 0.0, "dust": 0.0, "lick": 9.0, "waited": 0.0, "look": 0, "dart": 0.0,
        "gulp": np.full(MOTHS, 9.0), "gone": np.zeros(MOTHS), "blur": 0.0, "wide": 1.0,
    }


def eye(rgb, f, st, which, shut, light, tongue):
    """The globe on one post. ``shut`` 0 is a wide black pupil, 1 is four pinholes."""
    e, c, on = st["eyes"][which], f.colour, st["eyes"][which]["on"]
    u, y = e["u"], e["y"]
    pupil = 1.05 * (1 - shut) - 0.02
    iris = u > pupil * (0.9 + 0.1 * np.cos(y * 2))
    iris &= ~(e["holes"] & (shut > 0.45))
    roll = st["roll"]
    vein = np.sin(3.4 * u + 2.0 * e["a"] + roll) + np.sin(5.3 * y - 1.7 * e["side"] - 0.7 * roll) + 0.6 * np.sin(9 * u - 2 * y)
    rusty = vein > 0.55
    crack = np.abs(vein - 0.55) < 0.17
    dusty = st["grain"][on] < 0.55 * st["dust"]
    glow = iris * light * np.where(crack, 0.0, 1.0) * np.where(dusty, 0.12, 1.0)
    col = np.where(rusty[:, None], c["rust"] * 0.75, c["amber"])
    out = col * glow[:, None]
    lip = np.clip(1.5 - np.abs(u - max(pupil, 0)) / 0.05, 0, 1) * (pupil > 0.05) * light       # the pupil's hot edge
    out += c["gloss"] * (0.85 * lip + 0.6 * e["rim"] * light * (0.4 + 0.6 * shut))[:, None]
    if tongue < 3.4:
        up = np.interp(tongue, [0, 0.55, 1.2, 2.2], [-1.5, 1.5, 1.5, -1.6])
        fat = 0.95 - 0.25 * np.clip(up - y, 0, 0.5) + 0.10 * np.sin(6 * y + 4 * tongue)
        cover = (y < up) & (u < fat)
        shine = np.clip(1.4 - np.abs(y - up) / 0.09, 0, 1) * (u < 1.5)
        wet = np.exp(-np.maximum(tongue - 1.2, 0)) * (y > up) * (tongue > 1.2) * iris * 0.35
        out += c["gloss"] * wet[:, None]
        pores = 0.72 + 0.28 * (np.sin(y * 24) > -0.3)
        out = np.where(cover[:, None], c["tongue"] * pores[:, None], out)
        out += c["gloss"] * (0.8 * shine)[:, None]
    rgb[on] = out


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(shut=0.0, dust=0.0, lick=9.0, waited=0.0)
        st["gulp"][:], st["gone"][:] = 9.0, 0.0
    alive = min(1.0, 5 * f.energy)
    storm = s.drops > 0 and s.storm > 0.6
    st["roll"] += beats * 0.10
    st["waited"] += beats
    st["lick"] += beats
    st["dust"] = min(1.0, st["dust"] + beats / 40)

    # Every bass note is a squeeze, held a little by a long one
    if h.note or (ear.kick and s.drive < 0.5):
        st["blur"] = 1.0 if h.note else 0.75
    st["blur"] *= np.exp(-beats / (0.75 + 0.5 * h.level))
    want = min(1.0, 1.5 * st["blur"])
    st["shut"] += (want - st["shut"]) * (1 - np.exp(-beats / (0.07 if want > st["shut"] else 0.25)))
    if (ear.snap or ear.kick) and st["waited"] > 15.5 and s.since > 6 and s.togo > 5:
        st["waited"], st["lick"] = 0.0, 0.0
    if st["lick"] > 0.5 and st["lick"] < 2:
        st["dust"] = 0.0

    act = (s.scene + 2 * (s.drops > 1)) % 4 if storm else 1
    hunt = storm and (act == 0 or act == 3 or s.since < 24)
    if s.since < 0.7:                                          # the pupil goes off like a bomb
        eye(rgb, f, st, 0, -1.6 * s.since, 1.0, 9.0)
    if storm:
        # --- what is left of the iris, one thin ring round the dark --------------------------
        burst = 3.7 * (1 - np.exp(-s.since / 0.55))
        tight = 2.55 + 0.85 * np.cos(s.since * np.pi / 16)
        ring = burst if s.since < 2.5 else tight - 0.75 * st["shut"]
        gap = np.abs(st["ball"] - ring)
        thick = 0.17 + 0.16 * np.exp(-s.since / 1.2) + 0.05 * st["shut"]
        lit = np.clip(1.6 - 1.5 * gap / thick, 0, 1)
        if hunt:
            rgb += (c["ring"] * (0.75 + 0.25 * st["shut"]) * lit[:, None]
                    + c["rust"] * (((st["ball"] < ring) & (st["ball"] > ring - 0.75) & (np.sin(st["ball"] * 30) > 0.1))
                                   * (0.45 + 0.55 * max(st["shut"], np.exp(-s.since / 3))))[:, None])
    if not hunt:
        light = (0.35 + 0.65 * max(s.drive, st["shut"])) * alive
        if storm and act == 2:                                  # two eyes stare from the side posts, squeezing in turn
            other = 0.55 * st["shut"]
            left = ear.beats // 4 % 2
            eye(rgb, f, st, 1, st["shut"] if left else other, light, st["lick"])
            eye(rgb, f, st, 3, other if left else st["shut"], light, st["lick"])
        else:
            if storm and s.drops > 1 and ear.snap and st["dart"] <= 0:
                st["look"], st["dart"] = (st["look"] + 1) % 4, 3.5
            st["dart"] -= beats
            eye(rgb, f, st, st["look"] if storm and s.drops > 1 else 0, st["shut"], light, st["lick"])
    rgb *= s.light

    # --- moths --------------------------------------------------------------------------------
    m = st["moths"]
    count = MOTHS if hunt else 3 if storm else 1 if s.calm > 8 else 0
    m.move((0.10 + 0.55 * max(ear.crack, 0.6 * ear.air) + 0.25 * storm) * beats * (0.75 + 0.5 * np.arange(MOTHS) / MOTHS))
    st["gulp"] += beats
    st["gone"] -= beats
    if hunt and ear.snap and st["gulp"].min() > 1.5:                 # the tongue takes the one nearest the eye
        gap = np.linalg.norm(m.at - np.array([1.3, 0, 1.3]), axis=1) + 9 * (st["gone"] > 0)
        i = int(gap.argmin())
        st["gulp"][i], st["gone"][i] = 0.0, 2.5
    if count:
        flap = 0.21 + 0.08 * np.sin(s.since * np.pi * 2 + np.arange(MOTHS)) if storm else np.full(MOTHS, 0.13)
        size = np.where(st["gulp"] < 0.6, 0.55 * np.exp(-st["gulp"] / 0.35), flap)
        spots = m.light(size.astype(np.float32))
        spots[:, count:] = 0
        eaten = st["gulp"] < 0.6
        pale = spots[:, ~eaten & (st["gone"] <= 0)].max(axis=1, initial=0)
        glow = s.hero_light * alive * (1.0 if storm else 0.6)
        rgb *= (1 - pale)[:, None]
        rgb += c["moth"] * (pale * glow)[:, None]
        if eaten.any():
            rgb += c["tongue"] * (spots[:, eaten].max(axis=1) * glow)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
