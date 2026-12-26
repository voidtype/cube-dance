"""A daguerreotype that takes the whole evening. A shutter opens on a polished plate and a portrait comes up out of the
silver: a lamp, two shoulders and two heads close together along the top of the front, in pewter and faint tea-rose.
Such a plate is a negative or a positive depending on how you hold it, so the beat tilts it: a hard slanting line
swings over the cube, and everything it passes turns inside out, dark to bright and bright to dark, with a rim of blue
and gold tarnish running along the line. Each word he sings makes the heads glow and lean closer, and anyone who moves
leaves a smear. The drop tips the whole plate over at once. By the second drop the two heads all but touch."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Tonight", "artist": "RÜFÜS DU SOL", "bpm": 124.0, "seconds": 227}
SWATCHES = {"silver": "#dfe9f5", "pewter": "#5b7096", "rose": "#ff8a92", "gold": "#ffa21a", "tarnish": "#1f4dff",
            "plum": "#8a1f8f"}
TAU = 2 * np.pi


def setup(cube):
    p = np.asarray(cube.xyz, np.float32)
    x, y, z = p.T
    grain = cube.rng.random(cube.n).astype(np.float32)
    axis = np.abs(p).argmin(axis=1)
    # what stays still in the picture: the shoulders, sloping down both posts, and a table edge
    shoulders = np.where(axis == 1, (y < 0.1 - 0.5 * (np.abs(x) - 1.15)) & (y > -0.75), False)
    table = (y < -0.9) & (np.abs(x) < 0.62)
    return {"hero": Hero("voice", 260, 1100), "score": Score(), "at": Place(cube), "x": x, "y": y, "z": z,
            "still": (shoulders | table).astype(np.float32), "grain": grain, "front": np.where(z > 0.9, 1.0, 0.75).astype(np.float32),
            "head": np.array([-0.8, 0.8]), "smear": np.zeros(cube.n, np.float32), "tilt": 0.35, "goal": 0.35,
            "place": 0.0, "to": 0.0, "step": 0, "open": 0.0, "rim": 0.0, "flip": 0.0, "flipped": 0.0, "lean": 0.0,
            "glint": 0.0, "nod": 0.0}


PLACES = (-0.55, 0.45, -0.15, 0.8, 0.1, -0.75, 0.6, -0.35)
TILTS = (0.35, 0.8, -0.5, 1.25, -0.9, 0.15, 1.9, -0.25)


def render(f, rgb):
    q, c = f.state, f.colour
    h = q["hero"]
    s = q["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    x, y, z = q["x"], q["y"], q["z"]
    if f.discontinuity:
        q["smear"][:] = 0
        q["open"] = 0.0
    alive = min(1.0, 5 * f.energy)
    # --- the plate is tilted a little further on each beat, and by a lot on every eighth
    if ear.beat and s.drive > 0.35:
        q["step"] += 1
        i = q["step"]
        q["to"] = PLACES[i % 8] * (0.7 + 0.5 * s.storm)
        q["goal"] = TILTS[(i // 8 + s.drops) % 8] + 0.16 * (1 if i % 2 else -1)
        q["rim"] = 1.0
    if s.drop:
        q["flip"], q["rim"] = 1.0, 1.0
        q["flipped"] = 1.0 - q["flipped"]
        q["smear"][:] = 0
    ease = 1 - np.exp(-beats / 0.22)
    q["place"] += (q["to"] - q["place"]) * ease
    q["tilt"] += (q["goal"] - q["tilt"]) * ease
    q["rim"] *= np.exp(-beats / 0.7)
    q["flip"] *= np.exp(-beats / 2.0)
    q["open"] = min(1.0, q["open"] + beats / 14) if alive > 0.2 else q["open"]
    if ear.snap:
        q["glint"] = 1.0
    q["glint"] *= np.exp(-beats / 0.45)
    if h.note:
        q["nod"] = 1.0
    q["nod"] *= np.exp(-beats / 0.8)

    # --- the two heads. They start far apart, and each chorus brings them closer
    apart = (0.8, 0.52, 0.3)[min(2, s.drops)] - 0.08 * q["nod"] - 0.05 * h.held
    for k, side in enumerate((-1, 1)):
        q["head"][k] += (side * apart - q["head"][k]) * (1 - np.exp(-beats / 1.5))
    size = 0.29 + 0.05 * h.level + 0.05 * s.storm
    drop = 0.10 * q["nod"]
    high = 1.18 - drop
    d0 = np.sqrt(np.square(x - q["head"][0]) + np.square(1.1 * (y - high)))
    d1 = np.sqrt(np.square(x - q["head"][1]) + np.square(1.1 * (y - high)))
    heads = np.clip((size - np.minimum(d0, d1)) / 0.03, 0, 1)
    # whoever moves is a smear
    q["smear"] = np.maximum(q["smear"] * np.exp(-beats / 3.5), 0.55 * heads * (0.3 + 0.7 * q["grain"]))
    picture = np.maximum(heads, 0.6 * q["still"])

    # --- the tilt: past a hard slanting line the plate shows its negative
    ca, sa = np.cos(q["tilt"]), np.sin(q["tilt"])
    line = x * ca + y * sa + 0.35 * z * np.cos(q["tilt"] * 2) - q["place"]
    if q["flipped"]:
        line = -line
    turned = np.clip(line / 0.03, 0, 1) * min(1.0, 0.25 + s.drive)
    # the negative is polished silver ruled by the buffing stroke, so it is bright in broad bands, not solid
    stroke = np.clip(6 * np.sin(TAU * (0.8 * (x * sa - y * ca) + 0.5 * z + 0.15 * q["step"])) + 1.0 - 2.0 * (1 - s.storm), 0, 1)
    silver = (1 - np.clip(1.5 * picture, 0, 1)) * (0.09 + 0.91 * stroke)
    thump = 0.55 + 0.45 * q["rim"]

    # --- the shutter: a square hole opening from the middle of the front
    hole = np.maximum(np.abs(x), np.abs(y))
    opened = 1.0 if q["open"] >= 1 else np.clip((1.4 * q["open"] - np.minimum(np.abs(x), np.abs(y))) / 0.05, 0, 1)

    calm = 1 - s.drive
    positive = (1 - turned) * opened * alive * q["front"]
    voice = 0.35 + 0.65 * h.level
    rgb += (positive * heads * voice)[:, None] * (c["rose"] * 0.85 + c["silver"] * 0.15)
    rgb += (positive * q["still"] * (0.45 + 0.4 * q["glint"]))[:, None] * c["pewter"]
    rgb += (positive * q["smear"] * (1 - heads) * (0.5 + 0.5 * calm))[:, None] * c["rose"]
    negative = turned * opened * alive * q["front"]
    rgb += (negative * silver * thump * (0.55 + 0.45 * s.storm))[:, None] * (c["silver"] * (0.6 + 0.4 * q["glint"]) + c["pewter"] * 0.3)
    rgb += (negative * heads * 0.5 * h.level)[:, None] * c["plum"]

    # --- tarnish: the bass eats in from the line, blue then plum then gold, as it does round the edge of a plate
    far = np.abs(line)
    reach = 0.10 + 0.22 * ear.rumble * s.drive + 0.35 * q["flip"]
    a = np.clip(1 - far / reach, 0, 1) * opened * alive * (0.35 + 0.65 * s.drive)
    ring = far / reach
    rgb *= (1 - 0.9 * np.clip(3 * a, 0, 1))[:, None]
    rgb += ((ring < 0.34) * opened * alive * (0.6 + 0.4 * q["rim"]))[:, None] * c["gold"]
    rgb += (((ring >= 0.34) & (ring < 0.62)) * opened * alive * (0.45 + 0.3 * q["rim"]))[:, None] * c["plum"]
    rgb += (((ring >= 0.62) & (ring < 1)) * opened * alive * (0.5 + 0.4 * q["rim"]))[:, None] * c["tarnish"]
    # without the drums the lamp in the room is what there is to look at, breathing with the voice
    if calm > 0.05:
        bulb = np.clip((0.42 + 0.12 * h.level - np.hypot(x - 1.17, y + 0.1)) / 0.03, 0, 1) * (z > 0)
        flare = bulb * calm * opened * alive * (0.4 + 0.6 * h.level)
        rgb += flare[:, None] * (c["gold"] * 0.7 + c["rose"] * 0.3)
        edge = np.clip(1.5 - np.abs(hole - 1.02) / 0.03, 0, 1) * (z > 0.9)
        rgb += (edge * calm * opened * alive * 0.3)[:, None] * c["pewter"]
    rgb *= s.light
    # the two heads are the last thing to go
    if s.light < 0.6:
        rgb += (heads * (0.6 - s.light) * s.hero_light * alive)[:, None] * c["rose"]
    np.clip(rgb, 0, 1, out=rgb)
