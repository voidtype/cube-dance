"""A weather balloon. A small pale ball leaves the floor up one post, and as the air thins it drifts to the middle and
swells, so its skin cuts the frame in wider and wider curves and squeezes the dark blue sky out to the edges. Every
note is a breath of gas: the skin flares and one of its seams lights. In the last bars its skin is stretched so
thin that it hardly shows. At the drop it bursts from the corner outwards, blue air and cloud rush up past the posts,
the scraps scatter along the frame, and a red parachute comes swinging down. From then on each note blows up a small
balloon of its own that pops at full size. The second big drop has the parachute caught in the jet stream."""
import numpy as np
from cube_dance.songkit import Hero, Score, Walkers, turned

API = 1
SONG = {"title": "FISHER - Atmosphere (Ablaze Edit)", "artist": "", "bpm": 172.0, "seconds": 184}
SWATCHES = {"sky": "#0c22b8", "skin": "#e4f0ff", "red": "#ff1220", "scrap": "#9fb4e6"}


def setup(cube):
    xyz = np.ascontiguousarray(cube.xyz, np.float32)
    mids = [xyz[p].mean(0) for p in cube.paths]  # twelve places for small balloons
    return {"hero": Hero("stab", 300, 1600), "score": Score(), "xyz": xyz, "mids": np.array(mids),
            "walk": Walkers(cube, 8), "gas": 0.0, "puff": 0.0, "seam": 0, "kids": [], "next": 0, "fall": 0.0, "swing": 0.0,
            "wind": 0.0, "rush": 0.0,
            "post": (np.abs(xyz[:, 0]) > 0.95) & (np.abs(xyz[:, 2]) > 0.95), "burst": np.zeros(3, np.float32), "way": np.arctan2(xyz[:, 2], xyz[:, 0]) / (2 * np.pi),
            "torn": np.sin(9 * xyz[:, 0] + 7 * xyz[:, 1] - 8 * xyz[:, 2]) > -0.35}


def gap(xyz, at):
    d = xyz - np.asarray(at, np.float32)
    return np.sqrt(np.einsum("ij,ij->i", d, d))


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, xyz = st["hero"], st["xyz"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    alive = min(1.0, 3 * f.energy)
    song = f.track
    late = bool(song and song.duration and song.elapsed > 0.55 * song.duration)
    second = s.drops > 2 or late and s.drops
    raging = s.storm > 0.4 and s.drops > 0
    act = (("jet", "small", "swell", "chute") if second else ("chute", "small", "jet", "swell"))[s.scene % 4] if raging else "rise"
    n = f.cube.n
    blue, pale, red, bits = (np.zeros(n, np.float32) for _ in range(4))
    if f.discontinuity:
        st["kids"].clear()
        st["gas"] = 0.0
    if s.drop:
        st["burst"] = np.array([1.17, 1.17, 1.17] if second else [0.0, 0.2, 0.0], np.float32)
        st["fall"], st["gas"] = 0.0, 0.0
        st["kids"].clear()
    if h.note:
        st["puff"] = 1.0
        st["seam"] += 1
    st["puff"] *= np.exp(-beats / 0.8)

    # --- the balloon itself: it rises, then swells --------------------------------------
    if act in ("rise", "swell"):
        taut = 1.0
        if act == "swell":  # four times in the scene, a breath of eight beats
            gas = 0.30 + 0.70 * (s.since % 8) / 8
        else:
            up = 0.009 if s.drive > 0.5 else 0.014
            st["gas"] = max(st["gas"], min(0.80, st["gas"] + beats * up))
            if s.togo < 32:  # full just as the drop comes
                st["gas"] = max(st["gas"], 1 - s.togo / 32)
            gas = st["gas"]
            # stretched thinner and thinner over the last bars, until it hardly shows when it goes
            taut = 0.16 + 0.84 * float(np.clip((s.togo - 7) / 10, 0, 1))
        lift = min(1.0, gas / 0.55)
        inward = np.clip((gas - 0.35) / 0.45, 0, 1) ** 1.5
        at = np.array([1.17, -1.15 + 1.9 * lift, 1.17]) * (1 - inward) + np.array([0, 0.12, 0]) * inward
        at[0] += 0.05 * np.sin(2 * np.pi * s.opened / 8) * lift
        size = 0.24 + 0.16 * lift + 1.42 * inward
        size += 0.07 * st["puff"] + 0.03 * ear.thump * s.drive
        d = gap(xyz, at) - size
        wide = 0.05 + 0.05 * inward
        skin = np.clip((wide - np.abs(d)) * 40, 0, 1)
        body = d < 0
        around = np.arctan2(xyz[:, 2] - at[2], xyz[:, 0] - at[0]) / (2 * np.pi)
        seam = np.abs((around * 6 - st["seam"] * 0.5) % 3 - 1.5) < 0.5
        flare = max(st["puff"], h.level * h.on)
        pale += taut * skin * (0.50 + 0.30 * flare) + body * (0.10 * (1 - inward)) + body * seam * flare * 0.75 * taut
        # What is left of the sky is pressed against the outside of the skin
        press = np.clip(1 - d / (0.9 - 0.45 * inward), 0, 1) * (d > wide)
        blue += taut * press * press * (0.25 + 0.75 * inward + 0.25 * ear.rumble * s.drive)

    # --- the burst: a hole opens in the skin and runs outwards ----------------------------
    if s.since < 3 and s.drops:
        d = gap(xyz, st["burst"])
        front = (0.45 if second else 0.95) + 1.9 * s.since
        pale += (np.abs(d - front) < (0.42 if second else 0.26) * (1 - s.since / 4)) * st["torn"] * 1.1

    # --- falling: the air it held back rushes up past the posts, fast at first --------------
    if act in ("chute", "jet") and s.since < 64 or act == "small":  # the wind never drops while the drums play
        st["rush"] += beats * (0.22 + 0.45 * np.exp(-s.since / 6))
        hard = 0.45 + 0.55 * np.exp(-s.since / 14)
        up = (xyz[:, 1] * 0.55 - st["rush"]) % 1.0
        blue += st["post"] * (up < 0.52) * hard
        bits += st["post"] * (up > 0.40) * (up < 0.52) * hard

    # --- scraps, wandering off along the frame ---------------------------------------------
    if act in ("chute", "jet") and s.since < 64:
        st["walk"].move(beats * (0.10 + 0.75 * np.exp(-s.since / 2)))
        if act == "chute":
            glow = st["walk"].light(0.15).max(axis=1)
            bits += glow * (0.75 * np.clip(1.3 - s.since / 32, 0.3, 1))

    # --- the parachute: a red dome cut by the posts, swinging as it sinks --------------------
    if act in ("chute", "jet"):
        st["swing"] += beats / 8
        st["fall"] = (st["fall"] + beats / 32) if act == "chute" else 0.32 + 0.10 * np.sin(np.pi * s.since / 8)
        tilt = 0.38 * np.sin(2 * np.pi * st["swing"])
        drop_ = st["fall"] % 1.0
        hang = np.array([0.25 * np.sin(2 * np.pi * st["swing"]), 1.75 - 2.9 * drop_, 0.0])
        p = turned(xyz, yaw=0.6 + (0.3 * s.since if act == "jet" else 0), roll=tilt if act == "chute" else 0.42, at=hang)
        r2 = p[:, 0] ** 2 + p[:, 2] ** 2
        dome = p[:, 1] + 0.16 * r2
        cloth = np.abs(dome) < 0.17 + 0.09 * np.exp(-s.since / 16)
        hem = np.abs(dome + 0.22) < 0.03
        ribs = 0.7 + 0.3 * (np.sin(8 * np.arctan2(p[:, 2], p[:, 0])) > 0)
        red += cloth * ribs * (0.80 + 0.20 * ear.thump)
        pale += hem * 0.45

    # --- the jet stream: hard blue gusts round the top and the floor --------------------------
    if act == "jet":
        st["wind"] += beats * 0.20
        around = st["way"]
        gust = (around * 3 - st["wind"]) % 1.0
        low = (around * 3 + st["wind"] + 0.5) % 1.0
        blue += (xyz[:, 1] > 0.95) * (gust < 0.45) * (0.35 + 0.65 * gust / 0.45)
        blue += (xyz[:, 1] < -0.95) * (low < 0.45) * (1 - 0.65 * low / 0.45)

    # --- a note, a small balloon ---------------------------------------------------------------
    if raging and act != "swell" and h.note and s.since > 0.5:
        st["next"] = (st["next"] + 5) % 12
        st["kids"] = st["kids"][-3:] + [[0.0, st["mids"][st["next"]]]]
    both = xyz * np.where(xyz[:, :1] < 0, np.array([-1, 1, 1], np.float32), 1) if st["kids"] else xyz
    for kid in st["kids"]:
        kid[0] += beats
        if kid[0] > 2.6:
            continue
        d = gap(both, np.abs(kid[1]) * (1, np.sign(kid[1][1]), np.sign(kid[1][2])))  # one on each side
        if kid[0] < 1.6:
            size = 0.20 + 0.42 * min(1.0, kid[0] / 1.4) ** 0.6
            pale += (np.abs(d - size) < 0.07) * 1.0 + (d < size) * (0.16 + 0.6 * np.exp(-kid[0] / 0.35))
            blue *= d > size
        else:  # pop: two rings of light fly apart
            size = 0.62 + 0.9 * (kid[0] - 1.6)
            bits += (np.abs(d - size) < 0.045) * (2.6 - kid[0])
    if act == "small":  # a blue horizon under the balloons and another over them, both kicked wider
        wide = 0.12 + 0.30 * ear.thump
        blue += (np.abs(xyz[:, 1]) > 1.28 - wide) * (0.65 + 0.35 * ear.thump)
        gust = (st["way"] * 4 - st["rush"]) % 1.0
        bits += (np.abs(xyz[:, 1]) > 0.95) * (gust < 0.22) * (0.45 + 0.4 * ear.crack)

    np.minimum(pale, 1.1, out=pale)
    red *= pale < 0.6
    dim = alive * s.light
    lead = alive * s.hero_light
    paints = np.array([c["sky"] * dim * (1 - 0.3 * h.shine), c["skin"] * lead, c["red"] * dim, c["scrap"] * dim], np.float32)
    rgb += np.stack((blue, pale, red, bits), 1).astype(np.float32) @ paints
