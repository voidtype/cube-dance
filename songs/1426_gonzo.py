"""A human cannonball. A fat red barrel with brass bands tilts up out of one bottom corner, swelling with
every bass note, while a yellow spark eats along the fuse and a small blue daredevil wriggles down inside.
The drop fires him up a post, over the top and down again in a smoky arc, through a sheet of paper that
rips into white shreds, into a green net that sags to the floor and throws him back up. Then he runs round
to the barrel to go again, every sixteen beats and from another corner every eight bars. From the second
drop there are two cannons, and two daredevils cross.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, box, inside, turned

API = 1
SONG = {"title": "Gonzo", "artist": "Apex", "bpm": 172.0, "seconds": 366}
SWATCHES = {"barrel": "#ff1408", "brass": "#ffb01e", "spark": "#ffe838", "man": "#0a6cff", "paper": "#ffffff",
            "net": "#00d060", "smoke": "#8a5a78"}
E = 1.15  # metres from the middle to the centre line of an edge


def setup(cube):
    at, views = Place(cube), []
    for quarter in (0, 3, 2, 1):
        c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][quarter]
        x, y, z = cube.xyz.T.astype(np.float32)
        p = np.stack((c * x + s * z, y, c * z - s * x), 1)
        x, y, z = p.T
        front = z > 0.96
        # how far along the flight: 0-1 up the left post, 1-2 across the top, 2-3 down the right post
        arc = np.full(cube.n, -9.0, np.float32)
        left, top, right = front & (x < -0.96), front & (y > 0.96), front & (x > 0.96)
        arc[left] = (y[left] + E) / (2 * E)
        arc[right] = 2 + (E - y[right]) / (2 * E)
        arc[top & ~left & ~right] = 1 + (x[top & ~left & ~right] + E) / (2 * E)
        run = np.where(front & (y < -0.96), (x + E) / (2 * E), -9)  # the floor he runs back along
        fuse = np.where((x < -0.96) & (y < -0.96), (E - z) / (2 * E), -9)  # 0 at the barrel, 1 at the far end
        rows = (np.abs(y) > 0.96) & (np.abs(z) > 0.96)
        views.append(dict(p=p, x=x, y=y, z=z, arc=arc, run=run, fuse=fuse, rows=rows, net=x > 0.96,
                          back=(z < -0.96) & (y > 0.96)))
    return {"hero": Hero("bass", 60, 420), "score": Score(), "at": at, "views": views, "clock": 0.0, "t": 99.0,
            "band": 0.0, "swell": 0.0, "wait": 0.0, "tilt": 0.2, "bulbs": cube.rng.random(cube.n) > 0.985,
            "torn": cube.rng.random((400, 64)).astype(np.float32)}


def height(t):
    """Where he is on the arc after t beats: quick off the mark, hanging at the top."""
    return np.interp(t, [0, 0.9, 2.0, 3.0, 3.8], [0.1, 1.0, 1.5, 2.0, 2.72])


def paint(rgb, colour, light, solid=0.0):
    on = np.flatnonzero(light)
    light = np.asarray(light[on], np.float32)[:, None]
    under = rgb[on]
    if solid:
        under *= 1 - solid * np.clip(light, 0, 1)
    rgb[on] = under + colour * light


def cannon(rgb, st, v, c, tilt, swell, heat, crouch):
    """The barrel, with a man at ``crouch`` of the way down it (over 1 is none)."""
    base = np.array([-E - 0.05, -E - 0.05, E], np.float32)
    d = v["p"] - base
    along = d[:, 0] * np.cos(tilt) + d[:, 1] * np.sin(tilt)
    off = np.hypot(d[:, 1] * np.cos(tilt) - d[:, 0] * np.sin(tilt), d[:, 2])
    r = 0.40 + 0.20 * swell * np.exp(-np.square((along - 0.9) / 0.6))
    solid = inside(np.maximum(off - r, np.abs(along - 0.72) - 0.92), 0.02)
    hoop = np.abs((along * 2.6 - st["band"]) % 1 - 0.5) < 0.13
    rgb *= (1 - solid)[:, None]
    paint(rgb, c["barrel"], solid * ~hoop * (0.55 + 0.65 * heat))
    paint(rgb, c["brass"], solid * hoop * (0.35 + 0.85 * heat))
    if crouch <= 1:
        man = solid * (np.abs(along - 1.5 + 1.3 * crouch) < 0.15)
        paint(rgb, c["man"], man * 1.3, 1.0)


def flight(rgb, st, v, c, t, clap):
    """One shot, t beats after the bang."""
    arc, x, y = v["arc"], v["x"], v["y"]
    u = float(height(t))
    if t < 9:  # the smoke he leaves, in puffs with hard sides that thin out
        age = np.clip(t - np.interp(arc, [0.1, 1.0, 1.5, 2.0, 2.72], [0, 0.9, 2.0, 3.0, 3.8]), 0, 99)
        puff = np.sin(arc * 23 + 0.5 * np.sin(arc * 57)) * 0.5 + 0.5 > 0.10 + 0.11 * age
        smoke = (arc > 0) & (arc < u) & puff
        hot = np.exp(-age * 1.5)
        paint(rgb, c["smoke"], smoke * (1 - hot) * 0.75 * np.clip(1.4 - age / 7, 0, 1))
        paint(rgb, c["brass"], smoke * hot * 1.0)
    if t < 1.2:  # the muzzle flash, a hard ball of fire
        gap = np.sqrt(np.square(v["p"] - np.array([-0.9, -0.2, E], np.float32)).sum(axis=1))
        paint(rgb, c["spark"], (np.abs(gap - 0.25 - 1.3 * t) < 0.22) * (1.2 - t))
    # the paper: whole until he's through it
    if t < 2.0 or t > 12:
        sheet = v["rows"] & (np.abs(x) < 0.13)
        paint(rgb, c["paper"], sheet * (0.75 + 0.25 * clap) * (1.0 if t < 2 else (t - 12) / 4))
    elif t < 7:
        w = t - 2
        spread = 1.25 * (1 - np.exp(-w * 1.1))
        piece = np.clip(((x + 1.4) * 7).astype(int), 0, 19) + 20 * (y > 0) + 40 * (v["z"] > 0)
        torn = st["torn"][piece, int(t * 2) % 64] > 0.45 + 0.09 * w
        paint(rgb, c["paper"], v["rows"] * (np.abs(x) < spread) * (np.abs(x) > spread - 0.75) * torn * np.clip(1.3 - w / 5, 0, 1))
        fall = (y + 1.4 + 0.75 * w) * 5
        flakes = st["torn"][np.clip(fall.astype(int), 0, 60) + 80 + 70 * (v["z"] > 0), 3] > 0.80
        paint(rgb, c["paper"], (np.abs(x) > 0.96) * (np.abs(y) < 0.96) * flakes * np.clip(1 - w / 5, 0, 1) * 0.8)
    # the net: a taut green line on two posts until he hits it
    if t > 1:
        w = t - 3.8
        sag = np.exp(-max(w, 0) / 2.6) * np.cos(max(w, 0) * np.pi / 2) if w > 0 else 0.0
        level = -0.52 - 0.66 * np.sin(min(1.0, max(w, 0) * 2.5) * np.pi / 2) * sag if w > 0 else -0.52
        fade = np.clip((12 - t) / 3, 0, 1) * min(1, t - 1)
        line = v["net"] & (np.abs(y - level) < 0.075)
        cords = v["net"] & (y < level) & ((y * 6.5 + v["z"] * 6.5) % 1 < 0.35)
        paint(rgb, c["net"], (line * 1.1 + cords * (0.35 + 0.5 * max(sag, 0))) * fade)
        if 0 < w < 2:
            paint(rgb, c["net"], (v["net"] & (y < -0.96)) * np.exp(-w * 1.6))
    # the man himself, last and brightest
    if t < 3.8:
        man = np.abs(arc - u) < 0.085
    elif t < 8:
        w = t - 3.8
        leap = -1.0 + 0.95 * np.abs(np.sin(w * np.pi / 2)) * np.exp(-w / 3)
        man = (arc > 2) & (np.abs(y - leap) < 0.17)
    elif t < 14:
        man = np.abs(v["run"] - (1 - (t - 8) / 6 * 0.75)) < 0.055
    else:
        return
    paint(rgb, c["man"], man * 1.5, 1.0)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["t"], st["clock"] = 99.0, 0.0
    alive = min(1.0, 4 * f.energy)
    show = s.storm > 0.42 and s.togo > 90 and s.drive > 0.4
    st["clock"] += beats
    st["swell"] += (h.level * h.on - st["swell"]) * (1 - np.exp(-beats / 0.12))
    st["band"] += beats * 0.12
    if h.note:
        st["band"] += 0.34

    v = st["views"][s.scene % 4 if show else 0]
    # --- the marquee: a dotted row of bulbs along the back, stepping on the beat
    if s.drive > 0.4:
        bulb = v["back"] & ((v["x"] * 4 + 0.5 * (ear.beats % 2)) % 1 < 0.22)
        paint(rgb, c["brass"], bulb * (0.25 + 0.6 * ear.thump) * s.drive * alive)
    if ear.crack > 0.3:  # flashbulbs in the crowd on the snare
        paint(rgb, c["paper"], (st["bulbs"] & (v["z"] < -0.9)) * ear.crack * 0.8 * alive)

    if s.drop:
        st["t"] = 0.0
    elif show:
        st["t"] += beats
        if ear.beat and (st["t"] > 15.6):
            st["t"] = 0.0
    elif st["t"] < 14:
        st["t"] += beats
    t = st["t"]
    if show or t < 14:
        aim = float(np.interp(t, [0, 7, 11, 15], [1.0, 1.0, 0.12, 1.0]))
        kick = 0.35 * np.exp(-t * 2.5)
        for k in range(2 if s.drops >= 2 else 1):
            w = st["views"][(s.scene + 2 * k) % 4]
            flight(rgb, st, w, c, t, ear.crack)
            if t > 11:
                spark = np.abs(w["fuse"] - (16 - t) / 5) < 0.04 + 0.05 * ear.air
                paint(rgb, c["spark"], spark * 1.2)
        rgb *= s.light
        for k in range(2 if s.drops >= 2 else 1):
            w = st["views"][(s.scene + 2 * k) % 4]
            cannon(rgb, st, w, c, aim - kick, st["swell"], max(h.level, np.exp(-t)), (t - 14) / 2 if t > 14 else 9)
    else:
        # --- waiting: the barrel comes up as the fuse burns down
        near = np.clip(1 - s.togo / 32, 0, 1) if s.togo < 90 else 0.0
        calm = 1 - s.drive
        goal = 0.10 + 0.35 * (0.5 - 0.5 * np.cos(st["clock"] * np.pi / 32)) + 0.6 * near
        st["tilt"] += (goal - st["tilt"]) * (1 - np.exp(-beats / 2))
        left = 1 - 0.95 * near if near else 1 - (st["clock"] / 64) % 1 * 0.5
        cord = (v["fuse"] > 0.1) & (v["fuse"] < left) & ((v["fuse"] * 30) % 1 < 0.4)
        paint(rgb, c["smoke"], cord * 0.45 * alive)
        spit = 0.04 + 0.07 * ear.air + 0.05 * h.level
        paint(rgb, c["spark"], (np.abs(v["fuse"] - left) < spit) * 1.1 * alive, 1.0)
        specks = st["torn"][(np.abs(v["fuse"] * 60).astype(int)) % 400, int(st["clock"] * 2) % 64] > 0.86
        paint(rgb, c["spark"], (specks & (np.abs(v["fuse"] - left) < 0.28)) * ear.air * alive)
        # a followspot looks for him, two hard-sided bars of light on the frame
        look = turned(v["p"], 0.0, 0.0, 0.9 * np.sin(st["clock"] * np.pi / 16), at=(0.4, 0, 0))
        beam = inside(np.abs(look[:, 0]) - 0.13, 0.015) * (v["y"] > -0.9)
        paint(rgb, c["paper"], beam * (0.18 + 0.4 * calm) * alive * (0.5 + 0.5 * h.level))
        rgb *= s.light
        sway = 0.06 * np.sin(st["clock"] * np.pi)
        crouch = 0.05 + 0.9 * (st["clock"] / 16 % 1) + sway
        keep = max(s.hero_light, 0.1) * alive
        before = rgb.copy()
        cannon(rgb, st, v, c, st["tilt"], st["swell"], 0.25 + 0.75 * h.level, crouch)
        if keep < 1:
            rgb[:] = before * (1 - keep) + rgb * keep
