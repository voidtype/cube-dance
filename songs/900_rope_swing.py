"""A rope swing over a muddy creek, for a tomboy. The rope hangs from the middle of the front top
edge and swings across the front of the cube: a fat grass-green dot runs along the bottom rail and
up the posts, higher on every go, with a leafy tail behind it. Each pass scuffs brown dust off the
floor. Brown water ripples along the bottom, jumping with the bass, and the canopy along the top
rustles with the voice. At the drop she lets go: the dot flies clear off the top, and the landing
is a ragged splat of mud and green that climbs all four posts, again with every kick, and drips
back down. Later drops splash from both sides, then swing two ropes that cross."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Tomboy (20syl Remix)", "artist": "Inüit, 20syl", "bpm": 192.0, "seconds": 192}
SWATCHES = {"grass": "#39ff14", "leaf": "#0b7a2a", "mud": "#a8480c", "dust": "#ffab52", "sun": "#f4ffb0"}


def setup(cube):
    g = Place(cube)
    # Where a line from the branch through each light points: the rope's angle, 0 straight down
    angle = np.arctan2(g.x, 1.12 - g.y)
    rng = cube.rng
    lump = rng.random(48)
    turn = (g.around * 48) % 48
    a = turn.astype(int) % 48
    ragged = lump[a]  # blunt steps, so the splat has hard torn fingers
    return {"hero": Hero("voice"), "score": Score(), "at": g, "angle": angle,
            "below": g.y < 0.75, "ragged": ragged.astype(np.float32),
            "clump": rng.random(60)[np.clip(((g.x + g.z * 0.37 + 1.4) * 21).astype(int), 0, 59)],
            "shade": np.where(g.z > 0.6, 1.0, 0.55).astype(np.float32),
            "phase": 0.0, "wide": 0.35, "side": 1, "dust": [], "splats": [], "water": 0.0, "fly": 99.0,
            "work": 0.0, "slap": 0.0, "side_hit": 1}


def render(f, rgb):
    st, c = f.state, f.colour
    g, h = st["at"], st["hero"]
    s = st["score"].follow(f, h)
    span = s.span * (2 if s.span < 0.42 else 1)  # it's counted fast but it swings at half that
    ear, beats = s.ear, f.dt / span
    if f.discontinuity:
        st["dust"].clear(), st["splats"].clear()
        st.update(work=0.0, wide=0.35, fly=99.0, slap=0.0)
    alive = min(1.0, 3 * f.energy)
    st["work"] += (float(s.drive > 0.45) - st["work"]) * (1 - np.exp(-beats / 0.8))
    work = st["work"]
    storm = s.since < 200 and s.storm > 0.5
    twice, thrice = s.drops > 1, s.drops > 2
    build = float(np.clip(1 - s.togo / 16, 0, 1))
    st["slap"] *= np.exp(-beats / 0.35)
    st["fly"] += beats
    if s.drop:
        st["fly"] = 0.0
        st["splats"].clear()
        st["wide"] = 1.18
    if ear.snap:
        st["slap"] = 1.0

    # --- the creek: brown ripples along the floor, higher with the bass
    st["water"] += beats * (0.35 + 0.5 * work)
    level = 0.02 + 0.20 * ear.rumble * (0.4 + 0.6 * work)
    wave = np.sin(TAU * (1.7 * g.x + 0.9 * g.z - st["water"]))
    wet = (g.y < -1.0 + level + 0.07 * wave) & (wave > 0.1) & (g.z > -0.7)
    rgb += (wet * (0.30 + 0.30 * ear.rumble) * st["shade"] * alive * (1 - 0.8 * build))[:, None].astype(np.float32) * c["mud"]

    # --- the canopy: clumps of leaves on the top rails that open with the voice and the snare
    open_ = 0.08 + 0.40 * h.level + 0.30 * st["slap"] * work
    leaves = (g.y > 0.74) & (st["clump"] < open_)
    rgb += (leaves * (0.32 + 0.45 * st["slap"] * work + 0.25 * h.level) * st["shade"] * alive * (1 - 0.85 * build))[:, None].astype(np.float32) * c["leaf"]

    # --- the splat: torn fingers of mud climbing the posts on every kick
    heavy = s.drop or ear.kick and s.drive > 0.4
    if heavy and (not st["splats"] or st["splats"][-1][0] > 0.3):
        st["side_hit"] = -st["side_hit"]
        size = 1.95 if s.drop else 1.45 if storm else 0.62
        st["splats"].append([0.0, size, 0 if not twice or s.drop else st["side_hit"], int(ear.beats)])
        del st["splats"][:-3]
    mud, wetgreen = 0.0, 0.0
    for sp in st["splats"]:
        sp[0] += beats
        age, size, way, seed = sp
        if age > 2.6:
            continue
        torn = (st["ragged"] * 7.3 + seed * 0.37) % 1.0
        torn = np.where(torn < 0.22, 0.0, 0.45 + 0.75 * torn)  # some fingers miss
        rise = min(1.0, age / 0.22) ** 0.6 - 0.42 * max(0.0, age - 0.35)
        reach = size * rise * torn - 1.0
        if way:
            reach = reach - 0.75 * (g.x * way < 0)
        fade = max(0.0, 1 - age / (2.4 if s.since < 3 else 1.25))
        body = (g.y < reach) * (g.y > reach - 0.95) * fade
        lip = (np.abs(g.y - reach) < 0.13) * fade * (reach > -0.95)
        mud, wetgreen = np.maximum(mud, body), np.maximum(wetgreen, lip)
    if st["splats"]:
        k = st["shade"] * alive * (1 - 0.7 * build) * (0.95 if storm else 0.6)
        rgb += (mud * k * 0.95)[:, None].astype(np.float32) * c["mud"]
        rgb += (wetgreen * k)[:, None].astype(np.float32) * (c["grass"] if storm else c["dust"])

    # --- the dust she scuffs up as she passes the floor
    for d in st["dust"]:
        d[0] += beats
    st["dust"][:] = [d for d in st["dust"] if d[0] < 1.6][-4:]
    for age, way, seed in st["dust"]:
        where = way * (0.15 + 0.8 * age)
        puff = np.abs(g.x - where) < 0.16 + 0.30 * age
        puff = puff & (g.y < -0.95 + 0.6 * age) & ((g.grain * 5 + seed) % 1.0 < 0.75 - 0.35 * age)
        rgb += (puff * st["shade"] * alive * (0.75 * (1 - age / 1.6)))[:, None].astype(np.float32) * c["dust"]
    rgb *= s.light

    # --- the swing: one way over in two beats, higher every go
    was = st["phase"]
    st["phase"] = was + beats / 4
    goal = 1.18 if storm else min(1.15, 0.50 + 0.35 * work + 0.3 * build + 0.1 * h.level)
    st["wide"] += (goal - st["wide"]) * (1 - np.exp(-beats / 6))
    ropes = (1, -1) if thrice and storm else (1,)
    for way in ropes:
        angle = way * st["wide"] * np.sin(TAU * st["phase"])
        speed = abs(np.cos(TAU * st["phase"]))
        if int(was * 2) != int(st["phase"] * 2):  # through the bottom
            st["dust"].append([0.0, way * (1 if int(st["phase"] * 2) % 2 == 0 else -1), float(ear.beats % 7) * 0.31])
        heading = way * np.sign(np.cos(TAU * st["phase"]))
        off = (angle - st["angle"]) * heading  # how far behind her each light is
        dot = st["below"] & (np.abs(off) < 0.17 + 0.05 * h.level)
        tail = st["below"] * np.clip(1 - off / (0.25 + 0.55 * speed), 0, 1) * (off > 0) ** 1.0 * 0.55
        knot = (g.y > 0.74) & (np.abs(g.x) < 0.13)
        shown = s.hero_light * alive * st["shade"] * float(np.clip((st["fly"] - 1.5) / 1.0, 0, 1))
        rgb *= (1 - (dot | knot) * shown)[:, None].astype(np.float32)
        rgb += (tail * shown)[:, None].astype(np.float32) * c["grass"]
        rgb += (dot * shown)[:, None].astype(np.float32) * (c["grass"] * 0.55 + c["sun"] * 0.45)
        rgb += (knot * shown * 0.6)[:, None].astype(np.float32) * c["dust"]
    # Letting go: a ring of green bursts out along the top and is gone
    if st["fly"] < 1.6:
        gap = np.abs(np.abs(g.x) - 1.4 * st["fly"] / 0.9) < 0.16
        k = gap * (g.y > 0.0) * st["shade"] * alive * max(0.0, 1 - st["fly"] / 1.6)
        np.maximum(rgb, k[:, None].astype(np.float32) * c["sun"], out=rgb)
