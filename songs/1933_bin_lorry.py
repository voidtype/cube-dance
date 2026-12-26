"""The bin lorry's last round before dawn, and somebody has thrown out a piano.

Two orange beacons turn on the front top corners, ticking round and throwing their beams along
the roof. A filthy steel blade as wide as the cube curls over the top, comes down the front posts
and bites the bags heaped along the floor, on the beat, then drags them in underneath. Each synth
note lights up one bag. In a breakdown the blade hangs half way, shuddering on its brakes. The
drop feeds it the piano: the front edges turn into ivory keys, steel jaws snap shut up and down
the posts on every kick, and splinters of ivory and hot orange fly off round the frame. When the
song is over the beacons click off and it rolls home dark.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "I Go Hard, I Go Home", "artist": "The Presets", "bpm": 130.98, "seconds": 304}
SWATCHES = {"beacon": "#ff7a00", "steel": "#9fc4b4", "bag": "#2436b8", "glint": "#8fb4ff", "ivory": "#fff3d6",
            "spark": "#ff4a12"}
BAGS, KEYS, SHARDS = 9, 15, 16


def setup(cube):
    g, rng = Place(cube), cube.rng
    front = g.z > 0.6
    top, floor = g.y > 0.6, g.y < -0.6
    # The blade's way: over the roof to the front (0-1), down the posts (1-2), back along the floor (2-3)
    path = np.where(top & ~front, (1 + g.z) / 2 * 1.0, np.where(floor & ~front, 2.2 + (0.6 - g.z) / 2,
                    np.where(front, 1 + (1 - g.y) / 2, 9.0)))
    # Round the front face from its middle top: splinters fly along this
    ring = (np.arctan2(g.x, g.y) / (2 * np.pi)) % 1.0
    x = (g.x + 1) / 2
    bag = np.clip((x * BAGS).astype(int), 0, BAGS - 1)
    round_ = 1 - np.square((x * BAGS) % 1.0 * 2 - 1)
    key = np.clip((x * KEYS).astype(int), 0, KEYS - 1)
    in_key = (x * KEYS) % 1.0
    rim = np.maximum(np.abs(g.y), 0) > 0.86                       # the outer half of the keyboards
    black = rim & (np.abs((x * KEYS + 0.5) % 1.0 - 0.5) < 0.30) & np.isin(np.round(x * KEYS).astype(int) % 7, (1, 2, 4, 5, 6))
    white = (np.abs(in_key - 0.5) < 0.35) & ~black
    beam = []                                                     # which way each light lies from each beacon
    for sx in (-1, 1):
        dx, dz = g.x - sx, g.z - 1.0
        gap = np.sqrt(dx**2 + dz**2 + (0.8 * (g.y - 1)) ** 2)
        beam.append((np.arctan2(dz, dx * -sx).astype(np.float32), gap.astype(np.float32)))
    return {"hero": Hero("stab", 320, 1500), "score": Score(), "at": g, "front": front, "top": top, "floor": floor,
            "path": path.astype(np.float32), "front_at": np.flatnonzero(front), "ring_front": ring[front].astype(np.float32), "bag": bag,
            "heap": (-1 + 0.22 + 0.42 * round_ * rng.uniform(0.6, 1.0, BAGS)[bag]).astype(np.float32),
            "key": key, "white": white, "beam": beam, "lit": np.zeros(BAGS), "press": np.zeros(KEYS),
            "clock": 0.0, "bite": 9.0, "kick": 9.0, "turn": 0.0, "power": 1.0, "full": 1.0, "blade": 1.0,
            "pos": np.zeros(SHARDS), "way": np.zeros(SHARDS), "age": np.full(SHARDS, 9.0), "next": 0, "slide": 0.0}


def render(f, rgb):
    st, c, g, h, dt = f.state, f.colour, f.state["at"], f.state["hero"], f.dt
    s = st["score"].follow(f, h)
    ear, beats, rng = s.ear, dt / s.span, f.cube.rng
    if f.discontinuity:
        st["lit"][:], st["press"][:], st["age"][:] = 0, 0, 9
    st["clock"] += beats
    st["clock"] += ((f.audio.beat - st["clock"] + 0.5) % 1.0 - 0.5) * min(1.0, 8 * dt)
    clock = st["clock"]
    drive, storm, front = s.drive, s.storm, st["front"]
    alive = min(1.0, 3 * f.energy)
    lift = ear.lift * (1 - min(1.0, storm))
    kind = getattr(f.track.phrase, "kind", "") if f.track and f.track.phrase else ""
    party = storm > 0.35
    scene = ((3, 0, 2, 1) if s.drops >= 3 else (0, 1, 2, 3))[s.scene % 4]
    for name in ("kick", "bite"):
        st[name] += beats
    hit = ear.kick or ear.beat and drive > 0.5
    if hit:
        st["kick"] = 0.0
    thump = np.exp(-st["kick"] / 0.4)
    st["lit"] *= np.exp(-beats / 0.7)
    st["press"] *= np.exp(-beats / 0.6)
    if h.note:
        spot = float(np.clip(h.pitch * 1.1, 0, 0.999))
        n = st["next"] = st["next"] + 1
        st["lit"][(int(spot * BAGS) + 4 * n) % BAGS] = 1.0
        for j in (0, 2, 4):                                       # a chord
            st["press"][(int(spot * KEYS) + 7 * n + j) % KEYS] = 1.0

    # --- the bags and the blade -----------------------------------------------------
    keys_out = party and scene != 2
    show = alive * (0.25 if keys_out else 1.0)
    if drive > 0.4 or party:                                       # two beats: down on the first, in on the second
        p = (clock / (2.0 if party or ear.beats % 64 >= 32 else 4.0)) % 1.0
        goal = 2.05 + 1.0 * (p / 0.35) ** 0.7 if p < 0.35 else 1.0 * (p - 0.35) / 0.3 if p < 0.65 else 1 + 1.05 * ((p - 0.65) / 0.35) ** 2
        if st["blade"] < 1.95 and goal >= 2.05 and p < 0.35:
            st["bite"], st["full"] = 0.0, 0.0
        st["blade"] = goal
    else:                                                          # hanging there, shuddering
        goal = 1.45 + 0.28 * np.sin(clock * 0.39) + 0.03 * np.sin(clock * 12.6) * h.level - 0.35 * lift
        st["blade"] += (goal - st["blade"]) * (1 - np.exp(-beats / 0.8))
    st["full"] = min(1.0, st["full"] + beats * 0.8)
    crunch = np.exp(-st["bite"] / 0.5)
    if not keys_out:
        tall = -1 + (st["heap"] + 1) * (0.35 + 0.65 * st["full"]) * (1 + 0.25 * thump * drive)
        heap = front & (g.y < tall)
        glow = (0.30 + 0.25 * ear.rumble + 0.35 * thump * drive) * (1 - 0.6 * lift)
        rgb += c["bag"] * (heap * show * glow)[:, None]
        sheen = heap & (g.y > tall - 0.13)
        rgb += c["glint"] * (sheen * show * (0.25 + 0.4 * thump * drive) * (1 - 0.6 * lift))[:, None]
        rgb += c["glint"] * (heap * st["lit"][st["bag"]] * show * 1.0 * (1 - 0.5 * lift))[:, None]
        off = st["path"] - st["blade"]
        edge = np.abs(off) < 0.09
        plate = (off < 0) & (off > -0.42)
        rgb *= (1 - 0.9 * edge)[:, None]
        grime = 0.55 + 0.45 * (g.grain > 0.35)
        rgb += c["steel"] * ((edge * 0.95 + plate * 0.26 * grime) * show * (1 - 0.5 * lift) * (0.75 + 0.4 * crunch))[:, None]
        burst = np.abs(np.abs(g.x) - 1.1 * min(1.0, st["bite"] * 1.6)) < 0.16
        rgb += c["spark"] * (burst * front * st["floor"] * crunch * (st["bite"] < 1.5) * show)[:, None]

    # --- the piano in the jaws --------------------------------------------------------
    if keys_out:
        on = alive * min(1.0, storm * 1.3)
        ends = front & (st["top"] | st["floor"])
        if ear.beat and scene == 1:
            st["slide"] = 0.0
        st["slide"] += beats
        held = st["press"][st["key"]]
        level = 0.20 + 0.75 * held + 0.18 * thump
        if scene == 1:                                             # a hand dragged down the keyboard, back and forth
            where = st["slide"] * 1.15 * 2 - 1.1
            going = 1 if ear.beats % 2 else -1
            behind = where - g.x * going * np.where(st["top"], 1, -1)
            level = 0.14 + 0.35 * held + 1.0 * (behind > 0) * np.exp(-np.maximum(behind, 0) / 0.55)
        rgb += c["ivory"] * (ends * st["white"] * level * on)[:, None]
        # Jaws: toothed steel that shuts on the kick and is dragged open again
        gape = 0.04 + 0.66 * min(1.0, st["kick"] / 0.8) ** 0.7
        if scene == 3:                                             # from the sides, along the keyboards
            tooth = 0.10 * np.abs((g.z * 6 + g.y * 6) % 1.0 * 2 - 1)
            jaw = ends & (np.abs(g.x) > gape + tooth)
            rgb *= (1 - 0.85 * jaw)[:, None]
            jaw = jaw | front & g.post
        else:
            tooth = 0.13 * np.abs((g.x * 7) % 1.0 * 2 - 1)
            jaw = front & (np.abs(g.y) < 0.72) & (np.abs(g.y) > gape + tooth)
        lip = jaw & ((np.abs(g.x) if scene == 3 else np.abs(g.y)) < gape + 0.22)
        rgb += c["steel"] * (jaw * on * (0.26 + 0.35 * thump) + lip * on * 0.55)[:, None]
        rgb += c["spark"] * (lip * on * thump)[:, None]

    # --- splinters ---------------------------------------------------------------------
    st["age"] += beats
    if (hit or ear.snap) and party:
        new = np.argsort(-st["age"])[:4 if hit else 2]
        start = np.array([0.25, 0.75, 0.25, 0.75])[:len(new)] if scene != 3 else np.array([0.0, 0.5, 0.0, 0.5])[:len(new)]
        st["pos"][new] = start
        st["way"][new] = np.array([1, 1, -1, -1])[:len(new)] * rng.uniform(0.16, 0.34, len(new))
        st["age"][new] = 0.0
    live = np.flatnonzero(st["age"] < 1.5)
    st["pos"] = st["pos"] + st["way"] * beats * np.exp(-st["age"] * 0.7)
    for j in live:
        gap = np.abs((st["ring_front"] - st["pos"][j] + 0.5) % 1.0 - 0.5)
        chip = st["front_at"][gap < 0.012 + 0.008 * (j % 3)]
        rgb[chip] = c["ivory" if j % 3 == 0 else "spark"] * (alive * min(1.0, 2 - 1.33 * st["age"][j]))

    # --- the beacons --------------------------------------------------------------------
    off_duty = kind == "outro"
    st["power"] += ((0.0 if off_duty else 1.0) - st["power"]) * (1 - np.exp(-beats / 0.1))
    st["turn"] = (np.floor(clock * 4) + min(1.0, clock * 4 % 1.0 * 2.5)) / (8 if drive > 0.4 or party else 16)  # ticking
    glare = 0.85 * alive * st["power"] * (0.6 if party else 1.0)
    for k, (yaw, gap) in enumerate(st["beam"]):
        aim = 2 * np.pi * (st["turn"] + 0.5 * k)
        near = np.cos(yaw - aim)
        ray = (near > 0.90) * np.clip(1.5 - gap, 0, 1) * st["top"]
        lamp = np.clip((0.42 - gap) * 12, 0, 1)
        rgb += c["beacon"] * (ray * glare + lamp * glare * (0.45 + 0.75 * max(0.0, np.cos(aim + np.pi / 2)) ** 2))[:, None]
    rgb *= s.light
