"""The diva sings under a banana leaf in a downpour. One broad emerald leaf with a pale rib lies tilted across
the top of the front of the frame; heavy silver beads drum on it, roll to its low side and pour off the tip
down that post, while the other post stays dry. Under it, on the floor rail, a hot fuchsia light swells and
sways with her voice, and each big note tips the leaf the other way. At the drop she flings it off, spinning,
and stands in the rain: silver comes down everywhere, she fills the front of the floor and leans from post to
post, and every bead that touches her flies up again fuchsia. Kicks throw a crown of fuchsia drops out of her,
snares are a sheet of rain hitting the top. The second time she has a leaf in each hand and fans them.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Jungle Diva", "artist": "Lens/Sarah Ikumu/Pola & Bryson/goddard.", "bpm": 170, "seconds": 189}
SWATCHES = {"leaf": "#00b03c", "rib": "#b8ff70", "diva": "#ff0a8c", "bead": "#bcd2f0", "shade": "#003a24"}


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    rng = cube.rng
    # every light belongs to a gutter for the rain to run down: about four side by side on each post
    lane = (np.floor((x + 1.1) * 14) * 5 + np.floor((z + 1.1) * 14) * 11).astype(int) % 128
    drop_lane = np.where(np.abs(y) > 0.86, (np.floor((x + 1.1) * 12) * 3 + np.floor((z + 1.1) * 12) * 7).astype(int) % 128, lane)
    return {"hero": Hero("voice", 300, 1200), "score": Score(), "at": at, "lane": lane, "spots": drop_lane,
            "shift": rng.random(128).astype(np.float32), "pace": (0.8 + 0.4 * rng.random(128)).astype(np.float32),
            "front": np.where(z > 0.8, 1.0, 0.55).astype(np.float32), "roof": y > 0.86, "floor": y < -0.86,
            "rain": 0.0, "roll": 0.0, "tilt": 0.0, "speed": 0.0, "way": 1, "since_tip": 9.0, "away": 99.0,
            "crowns": [], "lean": 0.0, "pat": 0.0, "patter": 0, "body": 0.3, "fan": 0.0}


def leaf(p, q, wide, thick):
    """A leaf from its middle along p: 0-1 mask, and where its rib and veins are."""
    edge = thick * np.sqrt(np.clip(1 - np.square(p / wide), 0, 1))
    on = np.abs(q) < edge
    rib = on & (np.abs(q) < 0.055)
    vein = on & (((np.abs(q) * 1.3 - p) * 4.5) % 1 < 0.24)
    return on, rib, vein


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    beats = min(1.0, f.dt / s.span)
    if f.discontinuity:
        st["crowns"], st["away"] = [], 99.0
    x, y, z, front = g.x, g.y, g.z, st["front"]
    drive, storm = s.drive, float(np.clip((s.storm - 0.6) / 0.35, 0, 1))
    if s.drop:
        st["away"] = 0.0
    st["away"] += beats
    out = storm > 0.4                                   # she's out in the rain
    open_ = np.clip(storm, 0, 1)

    # --- what tips the leaf: a big note after a gap, or the snare while the drums play
    st["since_tip"] += beats
    big = h.note and h.level > 0.5 and st["since_tip"] > 3 or s.ear.snap and drive > 0.5 and st["since_tip"] > 3.6
    if big:
        st["way"], st["since_tip"] = -st["way"], 0.0
    st["speed"] += ((st["way"] * (0.26 + 0.12 * drive) - st["tilt"]) * 9 - st["speed"] * 2.4) * beats
    st["tilt"] = float(np.clip(st["tilt"] + st["speed"] * beats, -0.8, 0.8))
    tilt = st["tilt"]
    st["rain"] += beats * (0.35 + 0.25 * drive)
    st["roll"] += beats * np.sign(tilt) * (0.5 + abs(tilt))
    if s.ear.snap:
        st["patter"] += 37
    st["pat"] = 1.0 if s.ear.snap else st["pat"] * np.exp(-beats / 0.5)
    st["lean"] += (0.62 * st["way"] - st["lean"]) * (1 - np.exp(-beats * 1.3))
    st["body"] += (0.24 + 0.24 * h.level + 0.46 * open_ + 0.12 * s.ear.thump * drive - st["body"]) * (1 - np.exp(-beats * 5))

    # --- the rain: beads that fall down every post, each gutter at its own pace
    lane = st["lane"]
    fall = (y * 0.8 + st["rain"] * st["pace"][lane] * 2 + st["shift"][lane] * 5) % 1.0
    long = 0.13 + 0.10 * drive + 0.13 * open_
    bead = g.post | (np.abs(y) < 0.86)
    drip = np.where(fall < long, 1.0 - 0.6 * fall / long, 0.0) * bead
    low = np.sign(tilt) * -1.0                          # the side the leaf pours off
    pour = (x * low > 0.8) & (z > 0)
    stream = pour & (((y * 1.3 + st["rain"] * 3.2 + 0.25 * st["shift"][lane]) % 1.0) < 0.55 + 0.25 * drive)
    thin = st["shift"][(lane * 7 + 3) % 128] < 0.18 + 0.32 * drive + 0.5 * open_ - 0.25 * (z < -0.3)
    dry = (x * -low > 0.8) & (z > 0) & (y < 0.8)        # sheltered
    rain = drip * thin * (0.32 + 0.12 * drive + 0.48 * open_)
    rain = np.where(dry & (not out), 0.0, rain)
    if not out:
        rain = np.maximum(rain, stream * (0.42 + 0.2 * drive))
    # beads landing on the rails, a new handful each time the hats and snare come
    land = st["shift"][(st["spots"] * 5 + st["patter"] + 13 * int(st["rain"] * 2)) % 128]
    splash = (st["roof"] | st["floor"]) & (land < 0.08 + 0.2 * st["pat"] * drive + 0.16 * open_)
    rain = np.maximum(rain, splash * (0.3 + 0.3 * drive + 0.35 * open_))
    rgb += c["bead"] * (rain * front)[:, None]
    rgb *= s.light if out else max(s.light, 0.25)

    # --- the leaf
    veins = 0.6 + 0.12 * drive
    leaves = []
    if st["away"] < 3.2:                                # flung: up, over and away to one side
        p = st["away"]
        leaves.append((0.9 * p * st["way"] * 0.6, 0.55 + 0.35 * p - 0.25 * p * p, tilt + 2.1 * p, 1.35, 0.5, 1.0))
    elif not out:
        leaves.append((0.0, 0.84 + 0.04 * s.ear.thump, tilt, 1.5, 0.46, veins))
    elif s.drops > 1 or s.scene % 2:                    # a leaf in each hand
        st["fan"] += beats * 0.25
        wave = np.sin(TAU * st["fan"])
        leaves.append((-0.95, 0.35, 1.25 + 0.55 * wave, 0.95, 0.42, 0.85))
        leaves.append((0.95, 0.35, -1.25 + 0.55 * wave, 0.95, 0.42, 0.85))
    for a, b, turn, wide, thick, light in leaves:
        co, si = np.cos(turn), np.sin(turn)
        dx, dy = x - a, y - b + 0.10 * (1 - z)
        along, over = dx * co + dy * si, -dx * si + dy * co
        on, rib, vein = leaf(along, over, wide, thick)
        on, rib = on & (z > -0.3), rib & (z > -0.3)
        shade = np.where(vein, 0.42, 1.0) * light * front * (0.8 + 0.2 * h.level)
        rgb[on] = (c["leaf"] * shade[:, None])[on]
        rgb[rib] = (c["rib"] * (0.75 * light * front)[:, None])[rib]
        if not out:                                     # beads rolling to the low end
            ball = on & (((along * 1.6 + st["roll"]) % 1) < 0.22) & (over > -0.05)
            rgb[ball] = c["bead"] * (0.6 + 0.4 * drive)
    if not out:
        rgb *= min(1.0, 0.4 + 0.6 * s.light)

    # --- the diva: on the floor under the leaf, then filling the front of it
    who = 0.35 * st["lean"] * (1 + 0.75 * open_)
    r = st["body"]
    gap = np.hypot((x - who) * 1.0, (y + 1.0) * (0.95 - 0.25 * open_)) + 0.58 * (1 - z)
    her = gap < r
    core = gap < r * 0.45
    voice = (0.5 + 0.5 * h.level) * max(s.hero_light, 0.12)
    voice = voice + (1 - voice) * 0.5 * open_
    touched = her & (rain > 0.25)
    rgb[her] = c["diva"] * voice
    rgb[core] = (c["diva"] * 0.8 + 0.2 * h.level) * voice
    rgb[touched] = np.minimum(1, c["diva"] * voice + 0.45 * open_)
    # her voice climbs the two front posts from the floor, as high as the note is
    climb = (np.abs(x) > 0.84) & (z > 0.8) & (y < -0.95 + (0.35 + 0.9 * h.pitch) * h.level * (0.7 + 0.5 * open_))
    comb = ((y * 5 - st["rain"] * 2) % 1) < 0.62
    rgb[climb & comb] = c["diva"] * voice
    # crowns: what bounces off her
    if (s.ear.kick or s.ear.beat and drive > 0.7) and drive > 0.35 and (not st["crowns"] or st["crowns"][-1][0] > 0.35):
        st["crowns"].append([0.0, who])
    fan = (np.arctan2(x - who, y + 1.05) * 5) % 1 < 0.6 if st["crowns"] else None
    st["crowns"] = [[p + beats * 1.0, a] for p, a in st["crowns"] if p < 1.7]
    for p, a in st["crowns"]:
        ring = np.hypot(x - a, y + 1.0) + 0.5 * (1 - z)
        near = np.abs(ring - r - 1.5 * p) < 0.10 + 0.08 * open_
        beads = near & (fan | (np.abs(x) > 0.84))
        rgb[beads] = np.maximum(rgb[beads], c["diva"] * ((1 - p / 1.75) * (0.55 + 0.45 * open_)))
    rgb *= min(1.0, 4 * f.energy)
