"""A door knocker. A heavy bronze ring rides up a front post between blows and falls on every kick, and each blow
lights the grain of a huge black oak door for an instant: long splinters of ember orange, different every time, that
run away from the strike and die. When the beat goes the ring
hangs still, light leaks round the door and somebody's feet pass behind it. Then the drop knocks from the
other side: the splinters bulge out from the middle of the front, the bolts jump off the edges on the clap, and the
lion's two eyes open in the top corners and look about. After the second drop its jaw is there as well.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The Door (Original Mix)", "artist": "Space 92", "bpm": 131.0, "seconds": 378}
SWATCHES = {"ember": "#ff4708", "coal": "#8a1200", "bronze": "#ff9a1e", "gold": "#ffd34a", "iron": "#ffe9c8"}


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    flat = np.stack((x, y, z), 1)
    along = np.take_along_axis(flat, np.abs(flat).argmin(axis=1)[:, None], 1)[:, 0]
    rng = cube.rng
    # Oak: every strip has its own long splinters, in eight different cuts
    runs = len(cube.runs)
    grain = np.zeros((8, cube.n), np.float32)
    for k in range(8):
        slide, size, edge = rng.random(runs) * 9, 0.45 + 0.6 * rng.random(runs), 0.35 + 0.4 * rng.random(runs)
        saw = (along * size[at.run] + slide[at.run]) % 1.0
        grain[k] = np.clip((edge[at.run] - saw) * 12, 0, 1) * (0.45 + 0.55 * (1 - saw / edge[at.run]))
    grain = np.clip(grain, 0, 1)
    front = z > 0.72
    eyes = []
    for sx in (-1, 1):
        ex, ey = (x - sx * 0.86), (y - 0.86)
        idx = np.flatnonzero(front & (np.abs(ex) < 0.45) & (np.abs(ey) < 0.45))
        eyes.append((idx, ex[idx], ey[idx]))
    return {"hero": Hero("stab", 300, 1600), "score": Score(), "at": at, "grain": grain, "front": front,
            "depth": np.where(z > 0.72, 1.0, np.where(z < -0.72, 0.12, 0.38)).astype(np.float32),
            "bolt": np.abs((along + 1) % 1.0 - 0.5).astype(np.float32) * 2,
            "tooth": np.abs((along + 1) * 3 % 1.0 - 0.5).astype(np.float32) * 2, 
            "out": np.maximum(np.abs(along), at.corner * 1.0).astype(np.float32),
            "eyes": eyes, "ring": 0.0, "since": 9.0, "blow": 0.0, "cut": 0, "post": 1, "jump": 9.0, "eye": 0.0,
            "look": 0.0, "blink": 0.0, "growl": 0.0, "bulge": 9.0, "walk": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    at, h = st["at"], st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = float(min(1.0, 3 * f.energy))
    loud = float(h.level)
    busy = float(np.clip(s.drive * 1.2, 0, 1))
    if f.discontinuity:
        st["since"], st["blow"], st["jump"], st["bulge"], st["eye"] = 9.0, 0.0, 9.0, 9.0, 0.0
    storm, depth = s.storm, st["depth"]
    scene = s.scene % 4
    x, y = at.x, at.y

    # --- the blow ---
    st["since"] += beats
    st["walk"] = (st["walk"] + beats / 32) % 1.0
    st["jump"] += beats
    st["bulge"] += beats
    if s.drop or ear.kick and (busy > 0.25 or st["since"] > 3):
        st["since"], st["blow"], st["bulge"] = 0.0, 1.0, 0.0
        st["cut"] += 1
        if st["cut"] % 16 == 0 or storm > 0.4 and scene == 1:
            st["post"] = -st["post"]
    st["blow"] *= np.exp(-beats / 0.42)
    since, blow = st["since"], st["blow"]
    # The ring climbs between blows, and is down on the plate the moment one lands
    goal = 1 - np.exp(-max(0.0, since - 0.12) / 0.5) if busy > 0.25 else 0.45
    st["ring"] += (goal - st["ring"]) * (1 - np.exp(-beats / (0.03 if goal < st["ring"] and busy > 0.25 else 0.15)))
    height = -0.55 + 1.05 * st["ring"]

    # --- the oak, lit by the blow ---
    wood = st["grain"][st["cut"] % 8]
    strike = np.sqrt(np.square(x - st["post"]) + np.square(y + 0.6) + 0.5 * np.square(at.z - 1))
    knock = np.clip((since * 5.5 + 0.25 - strike) * 6, 0, 1) * np.clip(1.9 - 0.6 * strike, 0, 1)         # runs away from the strike
    inner = 1 - storm
    if inner > 0.02:
        rgb += (wood * knock * depth * (blow * 0.95 + 0.10 * busy) * inner * alive)[:, None] * c["ember"]
        # and the bass keeps the edges of the boards warm
        rgb += (st["grain"][(st["cut"] + 3) % 8] * depth * ear.rumble * 0.36 * busy * inner * alive)[:, None] * c["coal"]
        if busy < 0.6:      # with nobody knocking, light leaks round the door, and somebody walks about behind it
            here = 0.75 * np.sin(2 * np.pi * st["walk"])
            stride = 0.10 * np.sin(2 * np.pi * st["walk"] * 9)
            feet = (np.abs(x - here - 0.15 - stride) < 0.09) | (np.abs(x - here + 0.15 + stride) < 0.09)
            under = (y < -0.72) * ~feet * (0.55 + 0.45 * loud)
            jamb = (np.abs(x) > 0.72) * np.clip((-0.72 + 1.75 * loud - y) * 6, 0, 1) * 0.7     # the riff climbs the sides
            rgb += ((under + jamb * (y >= -0.72)) * st["front"] * float((1 - busy) * inner * alive * 0.8))[:, None] * c["ember"]
    if storm > 0.02:
        # From the other side: a bulge that starts in the middle of every edge and bursts at the corners
        far = st["bulge"] * 1.9
        swell = np.clip((far - st["out"]) * 7, 0, 1) * np.clip(1.25 - (far - st["out"]) / 1.3, 0, 1)
        lip = np.clip(1 - np.abs(far - st["out"]) * 7, 0, 1)
        only = 1.0
        if scene == 2:      # the boards go one side at a time
            only = np.where(x * (1 if st["cut"] % 2 else -1) > -0.1, 1.0, 0.12)
        rgb += (wood * swell * depth * only * storm * alive * 1.25)[:, None] * c["ember"]
        rgb += (lip * depth * only * storm * alive * 0.45)[:, None] * c["gold"]
        rgb += (st["grain"][(st["cut"] + 3) % 8] * depth * ear.rumble * 0.5 * storm * alive)[:, None] * c["coal"]

    # --- the bolts jump on the clap ---
    if ear.snap and busy > 0.25:
        st["jump"] = 0.0
    if st["jump"] < 1.5 and busy > 0.25:
        hop = np.sin(np.pi * min(1.0, st["jump"] / 0.8)) * 0.6
        bolt = np.clip((0.11 - np.abs(st["bolt"] - hop)) * 20, 0, 1)
        where = 1.0 if storm > 0.4 else (np.abs(x) > 0.72) | (y > 0.72)
        rgb += (bolt * where * st["front"] * np.exp(-st["jump"] / 0.5) * (0.5 + 0.5 * storm) * alive * 0.9)[:, None] * c["iron"]

    rgb *= s.light

    # --- the ring in its jaw: on one front post, or both once they answer ---
    both = storm > 0.4 or busy < 0.25 and s.drops > 0
    reach = np.abs(y - height)
    ring = np.clip((0.33 - reach) * 16, 0, 1) * (reach > 0.07)
    plate = np.clip((0.09 - np.abs(y + 0.86)) * 20, 0, 1) * blow
    here = st["front"] * (np.abs(x) > 0.72) * (1.0 if both else x * st["post"] > 0)
    rgb *= (1 - 0.85 * here * (reach < 0.40))[:, None]
    warm = c["bronze"] + (c["iron"] - c["bronze"]) * blow
    rgb += ((ring + plate) * here * alive * s.hero_light * (0.85 + 0.5 * blow))[:, None] * warm

    # --- the lion's eyes: shut until the drop, then they follow the riff ---
    want = 1.0 if storm > 0.4 else 0.0
    st["eye"] += (want - st["eye"]) * (1 - np.exp(-beats / (0.25 if want else 1.0)))
    st["blink"] = 1.0 if h.note else st["blink"] * np.exp(-beats / 0.35)
    st["look"] += ((h.pitch - 0.5) * 0.30 * (-1 if ear.beats // 4 % 2 else 1) - st["look"]) * (1 - np.exp(-beats / 0.25))
    if st["eye"] > 0.03:
        lids = 0.05 + 0.27 * st["eye"] * (0.45 + 0.55 * max(h.level, st["blink"]))
        for idx, ex, ey in st["eyes"]:
            lens = np.sqrt(np.square(ex) + np.square(ey * 0.30 / lids))
            iris = np.clip((0.32 - lens) * 16, 0, 1)
            slit = np.clip((np.abs(ex - st["look"]) - 0.035) * 40, 0, 1)
            shine = iris * slit * float(st["eye"] * (0.8 + 0.6 * st["blink"]) * alive * s.hero_light)
            rgb[idx] = rgb[idx] * (1 - iris * st["eye"])[:, None] + shine[:, None] * c["gold"]
    if s.drops >= 2 and storm > 0.4:      # its jaw: teeth along the bottom edge that snap on the kick
        teeth = np.clip((0.35 + 0.55 * blow - st["tooth"]) * 9, 0, 1) * st["front"] * (y < -0.72)
        rgb += (teeth * storm * (0.35 + 0.65 * blow) * alive)[:, None] * c["iron"]
