"""A daguerreotype that takes the whole evening. What comes up out of the dark is two heads: two solid blocks of rose, each
filling a top front corner and the top of its post, with black all round. Each word he sings makes them glow and lean
closer, sliding along the top edge towards each other. Such a plate is a negative or a positive depending on how you
hold it, so the beat tilts it: one thick band of tarnish, blue, plum and gold, swings over the cube, with dim pewter
behind it and nothing in front.

The drop is one black beat, and then the plate tips right over: the whole front solid silver, and the two heads cut out
of it in black. After the second drop they touch. After the last one they're one."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Tonight", "artist": "RÜFÜS DU SOL", "bpm": 124.0, "seconds": 227}
SWATCHES = {"silver": "#dfe9f5", "pewter": "#5b7096", "rose": "#ff5c74", "gold": "#ffa21a", "tarnish": "#1f4dff",
            "plum": "#9a1f9f"}
PLACES = (-0.55, 0.45, -0.15, 0.7, 0.1, -0.75, 0.6, -0.35)
TILTS = (0.35, 0.8, -0.5, 1.25, -0.9, 0.15, 1.9, -0.25)
WIDE = 0.34  # half the band


def setup(cube):
    x, y, z = np.asarray(cube.xyz, np.float32).T
    front = z > 0.93
    return {"hero": Hero("voice", 260, 1100), "score": Score(), "x": x, "y": y, "z": z, "front": front,
            "see": np.where(front, 1.0, np.where(z < -0.93, 0.0, 0.55)).astype(np.float32),
            "head": np.array([-1.0, 1.0]), "tilt": 0.35, "goal": 0.35, "place": 0.0, "to": 0.0, "step": 0, "nth": 0,
            "rim": 0.0, "nod": 0.0, "plate": 99.0, "side": 1.0, "come": 0.0}


def render(f, rgb):
    q, c = f.state, f.colour
    h = q["hero"]
    s = q["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    x, y, z = q["x"], q["y"], q["z"]
    if f.discontinuity:
        q["come"], q["plate"] = 0.0, 99.0
    alive = min(1.0, 5 * f.energy)
    # --- the plate is tilted a little further on each beat, and by a lot on every eighth
    if ear.beat and s.drive > 0.35:
        q["step"] += 1
        i = q["step"]
        q["to"] = PLACES[i % 8]
        q["goal"] = TILTS[(i // 8 + q["nth"]) % 8] + 0.16 * (1 if i % 2 else -1)
        q["rim"] = 1.0
        if i % 32 == 0:
            q["side"] = -q["side"]  # which side of the band has the pewter
    before = q["plate"]
    q["plate"] += beats
    if s.drop:
        q["nth"] += 1
        q["plate"], q["side"] = 0.0, -q["side"]
    elif before < 64 <= q["plate"] and s.storm > 0.6:  # a glimpse of it again, eight bars on
        q["plate"] = -2.0
    ease = 1 - np.exp(-beats / 0.22)
    q["place"] += (q["to"] - q["place"]) * ease
    q["tilt"] += (q["goal"] - q["tilt"]) * ease
    q["rim"] *= np.exp(-beats / 0.7)
    q["come"] = min(1.0, q["come"] + beats / 10) if alive > 0.2 else q["come"]
    if h.note:
        q["nod"] = 1.0
    q["nod"] *= np.exp(-beats / 0.8)

    # --- the two heads: apart, nearer, touching, one
    apart = (1.0, 0.85, 0.43, 0.24)[min(3, q["nth"])]
    if q["nth"] < 2:  # leaning in while he sings, and back again
        apart -= 0.22 * h.held + 0.10 * q["nod"]
    elif q["nth"] == 2:
        apart += 0.10 * (1 - h.held)
    for k, side in enumerate((-1, 1)):
        q["head"][k] += (side * apart - q["head"][k]) * (1 - np.exp(-beats / 1.2))
    half = 0.40 + 0.04 * q["nod"]
    chin = 0.45 - 0.10 * q["nod"]
    off = np.minimum(np.abs(x - q["head"][0]), np.abs(x - q["head"][1]))
    heads = q["front"] & (off < half) & (y > chin)
    around = q["front"] & (off < half + 0.16) & (y > chin - 0.16)

    age = q["plate"]
    if 0 <= age < 1:  # the black beat
        return
    if age < 9 and age >= -2:  # the negative, held up to the light
        if age < 0:
            span = 1.0
        else:
            span = min(1.0, (age - 1) / 0.25)
        lit = np.where(q["front"], 1.0, 0.28 * (q["see"] > 0)) * (np.abs(y) < 1.4 * span)
        cut = q["front"] & (off < half + 0.04) & (y > chin)
        level = 0.80 + 0.20 * q["rim"]
        rgb += (lit * ~cut * level * alive)[:, None] * c["silver"]
        if age > 8 or age < 0:
            return
        # the band crosses it once a bar, so the light slides over the metal
        glide = np.abs(x + 0.5 * y - (-2.0 + 4.0 * ((age / 4) % 1))) < 0.22
        rgb *= np.where(glide & ~cut, 0.0, 1.0)[:, None]
        rgb += (glide & ~cut & q["front"])[:, None] * c["tarnish"] * alive
        return

    # --- the tilt: dim pewter on one side of the band, in a few broad strokes, and black on the other
    ca, sa = np.cos(q["tilt"]), np.sin(q["tilt"])
    line = x * ca + y * sa + 0.35 * z * np.cos(q["tilt"] * 2) - q["place"]
    behind = line * q["side"] > WIDE + 0.08
    stroke = (0.9 * (x * sa - y * ca) + 0.4 * z + 0.12 * q["step"]) % 1.0 < 0.55
    dim = 0.38 + 0.25 * q["rim"] * s.drive + 0.12 * s.storm
    rgb += (behind * stroke * q["see"] * dim * q["come"] * alive)[:, None] * c["pewter"]
    # --- the tarnish: one thick band, three colours, swelling with the bass
    wide = WIDE * (0.8 + 0.35 * ear.rumble * s.drive)
    ring = (line * q["side"] / wide + 1) * 1.5
    glow = q["see"] * alive * q["come"] * (0.35 + 0.65 * s.drive) * (0.75 + 0.25 * q["rim"])
    for k, name in enumerate(("gold", "plum", "tarnish")):
        rgb += (((ring >= k) & (ring < k + 1)) * glow)[:, None] * c[name]
    # with the drums away, a lamp burns at the foot of one post
    calm = 1 - s.drive
    if calm > 0.05:
        lamp = q["front"] & (np.hypot(x - 1.2, y + 1.1) < 0.65 + 0.15 * h.level)
        rgb *= np.where(lamp, 1 - calm, 1.0)[:, None]
        rgb += (lamp * calm * alive * (0.35 + 0.45 * h.level))[:, None] * c["gold"]

    # --- and the heads on top of it all, the last thing to go
    rgb *= s.light
    rgb *= (~around)[:, None]
    voice = 0.62 + 0.38 * max(h.level, 0.5 * q["nod"])
    rgb += (heads * voice * alive * min(1.0, 0.3 + q["come"]) * s.hero_light)[:, None] * c["rose"]
    np.clip(rgb, 0, 1, out=rgb)
