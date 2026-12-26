"""A salmon's nest. A silver tail sweeps along one bottom edge and flings grey gravel off either end, digging a
hollow of darkness. Fat orange eggs fall down the posts and land in the corners of the cube, one after another,
and each has a black eye. The bassline moves the eyes: they all look somewhere new at every note, together.

At the drop the pupils swallow the eggs, the shells burst away along the edges, and a hundred little
orange-bellied fish with silver heads do the dance their mother taught them: two steps this way, two steps
back, all in time. Later they run upstream up the posts, and then the tail comes back as big as the cube and
they scatter from it. After the second drop they've grown: a few long fish that dance in mirrored pairs.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The Salmon Dance - Crookers 'Wow' Mix", "artist": "The Chemical Brothers", "bpm": 129.98, "seconds": 316}
SWATCHES = {"egg": "#ff4a08", "belly": "#ff7a20", "silver": "#cfe4ff", "gravel": "#5a6675", "river": "#06344a"}
KNOBS = {"fish": Knob(1.0, 0.2, 1.5), "gravel": Knob(1.0, 0.0, 1.5)}
PADS = {"hatch": Pad("fire", "egg"), "tail": Pad("hold", "silver")}
LOOKS = np.array([[1, 0, 0.2], [0.5, 0.6, 0.8], [0, -0.3, 1], [-0.7, 0.3, 0.7], [-1, 0, -0.2], [0, 0.7, -0.7],
                  [0.7, -0.5, -0.6]], np.float32)     # where the eyes can look
STEPS = np.array([0, 1, 2, 1, 0, -1, -2, -1], float)  # the dance
ORDER = np.array([0, 3, 1, 2, 7, 4, 6, 5])            # which nest fills next, floor first


def setup(cube):
    at, r = Place(cube), cube.rng
    spots = np.array([[x, y, z] for y in (-1, 1) for x in (-1, 1) for z in (-1, 1)], np.float32) * 1.12
    gaps = np.linalg.norm(cube.xyz[:, None] - spots[None], axis=2)
    nest = gaps.argmin(axis=1)
    bank = np.flatnonzero((np.abs(at.x) > 0.74) & ((at.z > 0.74) | (at.y < -0.74)))
    flat = np.abs(np.stack((at.x, at.y, at.z), 1))
    axis = np.where(np.abs(cube.xyz).min(axis=1) < 0.95, flat.argmin(axis=1), 3)
    way = np.select([axis == 0, axis == 1, axis == 2], [at.x, at.y, at.z], 9.0).astype(np.float32)
    front = np.flatnonzero((at.y < -0.74) & (at.z > 0.74))
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": at, "nest": nest, "off": gaps.min(axis=1).astype(np.float32),
            "rel": (cube.xyz - spots[nest]).astype(np.float32), "way": way, "axis": axis, "front": front, "bank": bank, "bank_floor": at.y[bank] < -0.74,
            "shell": np.flatnonzero(gaps.min(axis=1) < 0.6),
            "strip": r.random(len(cube.runs)).astype(np.float32)[at.run], "floor": at.y < -0.74,
            "post": np.flatnonzero((np.abs(at.x) > 0.74) & (np.abs(at.z) > 0.74)),
            "look": LOOKS[0] / np.linalg.norm(LOOKS[0]), "to": 0, "blink": 0.0, "eggs": 0, "fell": np.full(8, 99.0), "sweep": 0.0,
            "hatch": 99.0, "step": 0, "stepped": 9.0, "run": 0.0, "stones": np.zeros((24, 4)), "next": 0, "thump": 0.0}


def render(f, rgb):
    v, c, h, g = f.state, f.colour, f.state["hero"], f.state["at"]
    s = v["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        v.update(eggs=0, fell=np.full(8, 99.0), hatch=99.0)
        v["stones"][:] = 0
    storm, scene = s.storm, s.scene % 3 if s.drops else 0
    grown = s.drops > 0 and s.drops % 2 == 0
    v["thump"] = max(ear.thump, v["thump"] * np.exp(-f.dt / 0.12))
    v["hatch"] = min(99.0, v["hatch"] + beats)
    v["fell"] += beats
    v["stepped"] += beats
    if ear.beat:
        v["step"] += 1
        v["stepped"] = 0.0
    if s.drop or f.pad["hatch"].pressed:
        v.update(hatch=0.0, eggs=0, step=0)
    calm = storm < 0.45 or not s.drops
    # One more egg every eight beats, down a post into the next nest
    if calm and v["hatch"] > 24 and ear.beat and v["step"] % 8 == 0 and v["eggs"] < 8:
        v["fell"][ORDER[v["eggs"]]] = 0.0
        v["eggs"] += 1

    # The mother's tail on the front floor edge: there and back in four beats, a kick of gravel at each end
    before = np.sin(v["sweep"])
    v["sweep"] = (v["sweep"] + beats * np.pi / 2) % (2 * np.pi)
    tail, pace = np.sin(v["sweep"]), np.cos(v["sweep"])
    if calm:
        idx = v["front"]
        behind = (tail - g.x[idx]) * np.sign(pace)
        blade = np.clip(1.5 - np.abs(g.x[idx] - tail) / 0.13, 0, 1)
        fan = (behind > 0) * np.clip(1 - behind / (0.15 + 0.7 * abs(pace)), 0, 1) ** 2
        ribs = 0.3 + 0.7 * (np.sin(g.x[idx] * 60) > 0)
        rgb[idx] += c["silver"] * (np.maximum(blade, 0.5 * fan * ribs) * (0.9 - 0.5 * h.shine))[:, None]
        if (before * tail < 0 or ear.kick) and abs(pace) > 0.4:
            for _ in range(2):  # x, height, how fast it goes back, how fast it rises
                v["stones"][v["next"] % 24] = (np.sign(pace), -1.0, f.cube.rng.uniform(0.25, 0.9), f.cube.rng.uniform(0.5, 1.3))
                v["next"] += 1
    st = v["stones"]
    flying = np.flatnonzero(st[:, 0] != 0)
    if len(flying):
        st[flying, 3] -= beats * 0.45
        st[flying, 1] = np.maximum(-1, st[flying, 1] + st[flying, 3] * beats)
        gone = (st[:, 1] <= -1) & (st[:, 3] < 0)
        idx = v["bank"]                                 # up the post at that end, and back along the floor
        now = st[flying].astype(np.float32)
        reach = 1 - 2 * now[:, 2] * np.clip((1.3 - now[:, 3]) / 1.6, 0, 1)
        d = np.where(v["bank_floor"][:, None], np.abs(g.z[idx][:, None] - reach), np.abs(g.y[idx][:, None] - now[:, 1]))
        hit = ((d < 0.035) & (g.x[idx][:, None] * now[:, 0] > 0)).any(axis=1)
        rgb[idx] += c["gravel"] * (hit * (0.6 * f.knob["gravel"]))[:, None]
        st[gone] = 0

    # The dance, or the run upstream, or scattering from a tail as big as the cube
    if s.drops and storm > 0.2 and v["hatch"] > 0.5:
        ease = min(1.0, v["stepped"] / 0.35)
        ease = ease * ease * (3 - 2 * ease)
        here, last = STEPS[v["step"] % 8], STEPS[(v["step"] - 1) % 8]
        shift = (last + (here - last) * ease) * 0.13
        many, long = (1.6, 0.44) if grown else (4.0, 0.34)
        along = v["way"].copy()
        if grown:
            along *= np.where(g.x + g.z > 0, 1, -1)  # mirrored pairs
        on = v["axis"] < 3
        facing = 1.0 if here >= last else -1.0
        if scene == 1:
            v["run"] += beats * (0.10 + 0.45 * v["thump"])
            shift, facing = v["run"], 1.0
            on = (v["axis"] == 1) | (v["axis"] < 3) & (g.y > 0.74)
        wag = 0.10 * np.sin(2 * np.pi * (v["strip"] + v["stepped"])) * (1 - ease * 0.5)
        u = ((along - shift) * many / 2 + wag + 50) % 1.0
        nose = 1 - u if facing > 0 else u              # 0 at the front of a fish
        body = on * (nose < long) * (0.45 + 0.55 * (np.sin((nose * 9 - v["stepped"] * 2) * np.pi) > -0.3))
        head = on * (nose < 0.09 if not grown else nose < 0.07)
        rush = np.clip((v["hatch"] - 0.5) * 1.6 - g.arm, 0, 1)  # out of the corners
        glow = storm * rush * f.knob["fish"]
        if scene == 2:
            sheet = g.x * np.cos(0.9 * tail) + g.z * np.sin(0.9 * tail) - 0.9 * tail
            clear = np.clip(np.abs(sheet) * 2.2 - 0.5, 0, 1)
            glow = glow * clear
            rgb += c["silver"] * (np.clip(1.5 - np.abs(sheet) / 0.10, 0, 1) * storm * 0.9)[:, None]
        rgb += c["belly"] * (body * glow * (0.75 + 0.35 * v["thump"]))[:, None]
        rgb += c["silver"] * (head * glow * 0.9)[:, None]
    if f.pad["tail"].held:
        rgb += c["silver"] * np.clip(1.5 - np.abs(g.x - tail) / 0.12, 0, 1)[:, None]

    rgb *= s.light
    # The eggs, and the bass in their eyes
    if h.note:
        v["to"] = (v["to"] + 1 + int(h.pitch * 3)) % len(LOOKS)
        v["blink"] = 1.0
    v["blink"] *= np.exp(-f.dt / 0.18)
    want = LOOKS[v["to"]] / np.linalg.norm(LOOKS[v["to"]])
    v["look"] += (want - v["look"]) * (1 - np.exp(-f.dt / 0.05))
    if v["eggs"]:
        near = v["shell"]
        nest, off = v["nest"][near], v["off"][near]
        pupil = np.sqrt(np.square(v["rel"][near] - 0.24 * v["look"]).sum(axis=1))
        landed = np.zeros(8)
        landed[ORDER[:v["eggs"]]] = 1
        size = np.where(ORDER.argsort() < 4, v["fell"] > 1, np.clip(v["fell"], 0, 1)) * landed
        squash = 0.36 + 0.10 * np.exp(-np.maximum(v["fell"] - 1, 0) * 2.5) * (v["fell"] > 1)
        big = (size * squash)[nest] + 0.05 * v["blink"]
        egg = np.clip((big - off) / 0.05, 0, 1) * (size[nest] > 0)
        eye = np.clip((pupil - 0.20 - 0.04 * h.level) / 0.03, 0, 1)
        rgb[near] *= (1 - egg)[:, None]
        rgb[near] += c["egg"] * (egg * eye * (0.50 + 0.55 * v["blink"]) * s.hero_light)[:, None]
        rgb[near] += c["silver"] * (egg * np.clip(1 - np.abs(pupil - 0.27) / 0.03, 0, 1) * v["blink"] * 0.8 * s.hero_light)[:, None]
        idx = v["post"]                                 # one on its way down
        for n in ORDER[:4]:
            if v["fell"][n] < 1 and landed[n]:
                y = 1 - 2 * v["fell"][n] ** 2
                rgb[idx] += c["egg"] * (np.clip((0.20 - np.abs(g.y[idx] - y)) / 0.04, 0, 1) * (v["nest"][idx] % 4 == n % 4)
                                        * s.hero_light)[:, None]
    elif storm > 0.45 and v["hatch"] > 3:              # empty shells still blink with the bass
        shell = np.clip(1.5 - np.abs(v["off"] - 0.34) / 0.05, 0, 1)
        rgb += c["egg"] * (shell * v["blink"] * 0.9 * s.hero_light)[:, None]
    # Hatching: the pupil swallows the egg and the shell flies off down the edges
    k = v["hatch"]
    if k < 3:
        egg = (v["off"] < 0.46) * (v["off"] > 0.55 * k)
        shell = np.clip(1.6 - np.abs(v["off"] - 0.25 - 1.1 * k) / (0.10 + 0.05 * k), 0, 1) * np.clip(1.4 - k / 1.4, 0, 1)
        rgb += c["egg"] * egg[:, None] + c["silver"] * (shell * 0.9)[:, None]
