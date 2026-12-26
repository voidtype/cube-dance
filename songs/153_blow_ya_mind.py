"""A cartoon mind explosion. The cube is a head, sawn through at the forehead.

The riff: in the dark intro each note is one spark that runs along one edge, high notes along the
top, low ones along the floor, while one googly eye and then a big pair peer out. A breakdown blows
one slow bubblegum bubble. The drop throws the lid wide open on its hinge, a hard pink wedge with a
cyan rim, and one giant star bursts from the hinge. From then on every note is a three-spiked star.
Then the eyes go mad and jump on every note over stars on the floor, a bubble swells, bursts and drips, and the two halves
of the brain fly out, pink and cyan, yellow where they collide. The second drop takes the chin off
too: two jaws on opposite hinges, lime at first, then violet with a lime rim.
The face looks at the crowd: the lid claps open to front left and front right, the eyes sit on the front
corners, gum is blown forwards and each star lands on the front with a small echo behind.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "2-19. Lock 'N Load - Blow Ya Mind (Club Caviar Remix)", "artist": "", "bpm": 137.97, "seconds": 187}
SWATCHES = {"gum": "#ff1f86", "star": "#ffd000", "eye": "#fff4e6", "rim": "#00d8ff", "violet": "#6a14ff", "lime": "#9dff00"}
KNOBS = {"stars": Knob(1.0, 0, 1.5), "lid": Knob(1.0, 0.2, 1.4)}
PADS = {"star": Pad("fire", "star"), "bubble": Pad("fire", "gum")}

TOPS = (3, 7, 6, 2)  # the top corners in order round the cube, the front two first


def setup(cube):
    at = Place(cube)
    low, high = cube.xyz[:, 1].min(), cube.xyz[:, 1].max()
    posts = [np.flatnonzero(at.post & (at.quarter == q)) for q in range(4)]
    ends = np.asarray(cube.corner_xyz)
    beside = np.abs(cube.xyz[:, None] - ends[None]) < 0.5  # lights, corners, axes
    edges = [[beside[:, k, (a + 1) % 3] & beside[:, k, (a + 2) % 3] for a in range(3)] for k in range(8)]
    return {
        "edges": edges, "middle": 0.5, "dart": 0.0,
        "posts": [(i, cube.xyz[i, 1]) for i in posts],
        "hero": Hero("lead", 440, 1250), "score": Score(), "at": at, "xyz": cube.xyz.astype(np.float32),
        "corner": np.asarray(cube.corner_xyz), "gaps": at.gaps.astype(np.float32), "floor": low, "roof": high,
        "drip": cube.rng.random((4, 3)), "stars": [], "hop": 0, "beats": 0.0, "open": 0.0, "speed": 0.0,
        "hinge": 0.0, "look": 0.0, "lids": 0.0, "blink": 1.0, "blow": 0.0, "burst": 99.0, "push": 99.0, "mouth": 0, "count": 0,
    }


def eye(xyz, centre, sideways, look, lids, size):
    """A googly eye on a corner: how white, and how much iris, at every light."""
    p = xyz - centre
    white = (p[:, 0] ** 2 + p[:, 2] ** 2 + (p[:, 1] / max(lids, 0.06)) ** 2) < size * size
    q = p - np.asarray(sideways) * look * size * 0.55
    gap = np.sqrt(np.square(q).sum(axis=1))
    iris, pupil = gap < 0.58 * size, gap < 0.30 * size
    return (white & ~iris).astype(np.float32), (white & iris & ~pupil).astype(np.float32)


def wedge(at, open_, hinge, flip, cut):
    """The gap under a lid that hinges on one side, and the lid's rim."""
    side = (np.cos(hinge) * at.x + np.sin(hinge) * at.z + 1) / 2
    up = at.y * flip - cut
    lid = at.y * flip - 0.06 - open_ * 1.5 * np.clip(side, 0, 1.2)
    return ((up > 0) & (lid < 0)).astype(np.float32), ((np.abs(lid) < 0.06) | (cut < 0) & (np.abs(up) < 0.06)).astype(np.float32)


def render(f, rgb):
    st, c = f.state, f.colour
    h, at, xyz = st["hero"], st["at"], st["xyz"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity:
        st["stars"].clear()
        st.update(burst=99.0, blow=0.0, open=0.0, speed=0.0)
    st["beats"] += step
    beats, wild = st["beats"], s.storm > 0.5 and (s.togo > 90 or s.since < 4)
    second = s.drops >= 2 or s.drops == 1 and s.scene >= 4 and wild
    scene = s.scene % 4 if wild else -1
    hit = s.since < 3 and s.drops > 0  # the first beats of a drop belong to the open head
    if hit:
        scene = 0
    calm = s.calm > 3 and not hit
    if ear.beat:
        st["count"] += 1

    # --- the lid: a springy thing thrown by the kick -------------------------
    if s.drop:
        st["speed"], st["open"], st["count"] = 0.0, 1.0, 0
        st["hinge"] = np.pi / 4
    elif ear.beat and not calm:
        st["speed"] += 1.1 if scene == 0 else 0.20
    st["speed"] += (-3.2 * st["open"] - 1.7 * st["speed"]) * min(step, 0.2)
    st["open"] = float(np.clip(st["open"] + st["speed"] * min(step, 0.2) * 2.2, 0, 1))
    if hit:
        st["open"] = max(st["open"], 1 - 0.12 * s.since)  # held open before it starts to clap
    goal = np.pi / 4 + (st["count"] // 4 % 2) * np.pi / 2  # front right, front left
    st["hinge"] += (goal - st["hinge"]) * (1 - np.exp(-step / 0.12))

    world = np.zeros_like(rgb)
    if not calm and f.energy > 0.05:
        power = f.knob["lid"] * (1.0 if wild else 0.65)
        fill, rim = c["violet"] if second else c["gum"], c["lime"] if second else c["rim"]
        if second and s.since < 2:
            fill, rim = rim, fill
        jaws = ((1, st["hinge"]), (-1, np.pi - st["hinge"])) if second and scene == 0 else ((1, st["hinge"]),)
        if scene == 0 or scene == -1 and s.opened >= 32 and s.togo > 16:
            # the first bang saws deeper, then the cut closes up to the forehead
            cut = min(0.06, 0.28 * s.since - 0.48) if hit and not second else 0.06
            wide = st["open"] * (0.74 + 0.26 * min(1.0, s.since / 3) if second else 1.0)  # two jaws need less each
            for flip, hinge in jaws:
                gap, edge = wedge(at, wide, hinge, flip, cut)
                world += (gap * (1 - edge) * power * (1.0 if hit else 0.8))[:, None] * fill
                world += (edge * power)[:, None] * rim

    # --- the eyes: in the dark at first, mad in the storm, sleepy when it floats
    if h.note:
        st["look"] = float(np.clip(2.4 * h.pitch - 1.2, -1, 1)) if abs(2.4 * h.pitch - 1.2 - st["look"]) > 0.15 else -st["look"] or 1.0
        st["dart"] += 2.4  # the mad eyes jump
        st["middle"] += (h.pitch - st["middle"]) * 0.12
    st["blink"] = min(1.0, st["blink"] + step * 3)
    if ear.beat and st["count"] % 8 == 0:
        st["blink"] = 0.0
    lids = (0.62 + 0.14 * np.sin(beats * np.pi / 8)) if calm else 1.0
    lids *= abs(2 * st["blink"] - 1)
    if scene in (-1, 1):
        size = (0.84 if second else 0.98) if scene == 1 else 0.94
        first = 0  # always the front pair
        lone = scene == -1 and s.opened < 6 and not s.drops
        pairs = (0, 2) if scene == 1 and second else (0,)
        for pair in pairs:
            a, b = (st["corner"][TOPS[(first + pair + i) % 4]] for i in (0, 1))
            along = (b - a) / 2.6
            for j, corner in enumerate((a, b)):
                if lone and j:
                    continue
                if scene == 1:  # rolling, each its own way
                    turn = (st["dart"] + beats * np.pi / 8) * (1 if j else -1)
                    toward, look = along * np.cos(turn) + np.array([0, -1, 0]) * abs(np.sin(turn)), 1.0
                else:
                    toward, look = along + np.array([0, -0.4, 0]), st["look"] + 0.25 * np.sin(beats * np.pi / 8)
                white, iris = eye(xyz, corner, toward, look, lids, size * (1 + 0.10 * ear.thump))
                bright = 0.95 if scene == 1 else 0.75
                world *= (1 - np.maximum(white, iris))[:, None]
                world += (white * bright)[:, None] * c["eye"] + (iris * bright)[:, None] * (c["lime"] if second else c["rim"])

    # --- bubblegum: swells, bursts on the beat and drips -----------------------
    blowing = calm or scene == 2 or s.togo < 16 and not wild
    if f.pad["bubble"].pressed:
        st["blow"], st["push"] = 0.9, 0.0
    if blowing or st["blow"] > 0:
        st["blow"] += step / (16 if calm else 7.5)
        if s.drop:
            st["mouth"] += 1
        pop = st["blow"] > 1 and (ear.beat or calm or st["blow"] > 1.2)
        if s.drop:
            st["blow"], st["burst"] = 0.0, 99.0  # the bang is the lid, not the gum
        elif pop:
            st["blow"], st["burst"] = 0.0, 0.0
            st["mouth"] += 1
        else:
            m = st["mouth"] % 4
            lean = np.pi / 2 + (0.0, 0.6, -0.6, 0.3)[m]  # blown at the crowd
            way = np.array([np.cos(lean), 0, np.sin(lean)])
            r = 0.35 + 1.45 * st["blow"] + 0.05 * np.sin(beats * np.pi * 2) * st["blow"]
            gap = np.sqrt(np.square(xyz - way * 1.25 - np.array([0, -1.0 + 0.8 * st["blow"], 0])).sum(axis=1)) - r
            film = (np.abs(gap) < (0.12 if calm else 0.15 + 0.12 * ear.thump)).astype(np.float32)
            world += (film * (0.65 if calm else 0.95))[:, None] * (c["lime"] if second and wild else c["gum"])
    # --- the brain: two halves that fly out, circle and collide -----------------
    if scene == 3:
        turn = beats * np.pi / (4 if second else 8)
        apart = 0.35 + 0.85 * abs(np.sin(beats * np.pi / 8))
        way = np.array([np.cos(turn), 0.9 * np.sin(turn) if second else 0.35, 0.45 * np.sin(turn)], np.float32) * apart
        size = 1.38 + 0.12 * ear.thump
        one, two = (np.square(xyz - k * way).sum(axis=1) < size * size for k in (1, -1))
        world[one & ~two] = c["violet"] if second else c["gum"]
        world[two & ~one] = c["lime"] if second else c["rim"]
        world[one & two] = c["star"]
        world *= 0.85
    st["burst"] += step
    if st["burst"] < 6:
        age, fade = st["burst"], min(1, (6 - st["burst"]) / 2)
        for q, (where, high) in enumerate(st["posts"]):
            for start in st["drip"][q]:
                head = st["roof"] - 1.1 * start - 0.30 * age ** 1.5 * (0.5 + start)
                world[where[(high > head) & (high < head + 0.14 + 0.09 * age)]] = (c["lime"] if second and wild else c["gum"]) * fade

    if s.togo < 5:
        world *= max(0.0, (s.togo - 2) / 3)  # the head goes dark first, the riff last
    rgb += world * (1 - (0.0 if hit else 0.25 if wild else 0.45) * h.shine)
    rgb *= s.light

    if st["push"] < 1.5:  # the DJ's bubble shows even while the head is dark
        gap = np.sqrt(np.square(xyz - np.array([0, -0.25, 0])).sum(axis=1)) - (1.25 + 0.75 * st["push"])
        on = np.abs(gap) < 0.12
        rgb[on] = c["gum"] * min(1.0, (1.5 - st["push"]) / 0.5)
        st["push"] += step

    # --- the stars, last and brightest ----------------------------------------
    if f.pad["star"].pressed:  # the DJ's star is big, and shows in every section, even in the dark
        st["hop"] += 1
        st["stars"].append([(3, 5, 7, 1)[st["hop"] % 4], 0.0, 1.05, -1, True])
    if h.note:
        st["hop"] += 1
        # front left, front right, in turn. High notes on top, low ones on the floor
        where = 1 + 4 * (st["hop"] % 2) + 2 * int(h.pitch > st["middle"])
        if scene == 1:  # the eyes have the top, so the riff stamps on the floor
            here = (1, 5)[st["hop"] % 2]
            st["stars"].append([5 - here, 0.0, 0.34, -1, False])
            st["stars"].append([here, 0.0, 0.66, -1, False])
            if second:
                st["stars"].append([6 - here, 0.0, 0.40, -1, False])
        elif scene == -1:  # one spark along one edge
            st["stars"].append([where, 0.0, 0.95, (0, 1, 0, 0, 1)[st["hop"] % 5], False])
        elif not hit:
            st["stars"].append([where ^ 5, 0.0, 0.26, -1, False])
            st["stars"].append([where, 0.0, 0.48, -1, False])
            if second and scene == 2:
                st["stars"].append([where ^ 6, 0.0, 0.34, -1, False])
    if s.drop:  # one giant star from the hinge, then one from each
        st["stars"] = [[k, 0.0, 0.68 if second else 0.85, -1, False] for k in ((3, 5) if second else (3,))]
    keep = []
    for star in st["stars"][-6 if wild else -3:]:
        corner, age, reach, axis, pushed = star
        gap = st["gaps"][:, corner]
        tip = 0.10 + reach * (1 - np.exp(-3.2 * age))
        tail = max(0.0, tip - 0.14 - 0.30 * np.exp(-1.6 * age)) if age > 0.35 else -1.0
        if axis >= 0:
            tip = 0.05 + reach * min(1.0, age / 1.3)
            tail = tip - 0.26
        on = (gap < tip) & (gap > tail)
        if axis >= 0:
            on &= st["edges"][corner][axis]
        fade = min(1.0, (1.6 - age) / 0.6)
        hot = on & (gap > tip - 0.07)
        power = min(1.0, f.knob["stars"] * fade) * (1.0 if pushed else s.hero_light)
        rgb[on] = rgb[on] * (1 - fade) + c["star"] * power
        rgb[hot] = rgb[hot] * (1 - fade) + c["eye"] * power
        star[1] += step
        if star[1] < 1.6:
            keep.append(star)
    st["stars"] = keep
