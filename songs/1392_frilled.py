"""A frilled lizard on a dead branch. A thin dust-brown line lies along the floor and up one front post, and
a yellow eye with a black slit slides on it; every bass note tilts its head. At the drop a huge ribbed collar
snaps open right round the front face, orange with blood-red spokes, opening from the throat upwards, and folds flat
the moment the bass lets go. Each snare is a bite: bone jaws slam together on the front posts with a pink mouth
between them. Each kick is a foot, left then right, running up behind in olive scales. Later the collar is thrown at
you from the back of the cube, ring after ring, and then its spokes wheel round."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Reptilians (Original Mix)", "artist": "Noisia; Mefjus; Hybris", "bpm": 172.0, "seconds": 213}
SWATCHES = {"dust": "#8a4a1c", "eye": "#ffe600", "frill": "#ff6a00", "blood": "#d10016", "gum": "#ff3d74",
            "bone": "#fff1d6", "scale": "#7d9a12"}
RIBS = 22


def setup(cube):
    g = Place(cube)
    front = g.z > 0.7
    # The branch: along the floor from the left, then up the right-hand front post
    low, right = front & (g.y < -0.7), front & (g.x > 0.7)
    along = np.where(right & (g.y > -0.7), 1 + (g.y + 1) / 2, (g.x + 1) / 2)
    branch = low | right
    bark = branch & (np.maximum(np.abs(g.x), np.abs(g.y)) > 0.93) & (g.z > 0.9)
    throat = np.arctan2(g.x, -g.y) / np.pi               # 0 at the throat, +-1 at the crown
    plates = (np.floor((g.x + g.y) * 6) + np.floor((g.z - g.y) * 6)) % 2
    return {"hero": Hero("bass", 45, 420), "score": Score(fade=False), "at": g, "front": front,
            "branch": branch, "bark": bark, "along": along.astype(np.float32),
            "throat": throat.astype(np.float32), "reach": np.abs(throat).astype(np.float32),
            "deep": ((1 - g.z) / 2).astype(np.float32), "plates": plates.astype(np.float32),
            "patch": (np.sin(5.1 * g.x + 2 * g.z) + np.sin(4.3 * g.y - 3 * g.z) + np.sin(3.7 * g.z + 2.2 * g.x)).astype(np.float32),
            "eye": 0.5, "look": 0.5, "blink": 9.0, "open": 0.0, "wide": 0.3, "wheel": 0.0, "rage": 0.0, "bite": 9.0,
            "foot": [9.0, 9.0], "step": 0, "rings": [], "rattle": 0.0, "side": 1, "crawl": 0.0, "heard": 0.0, "quick": 0.0, "while": 0.0, "long": 0.0,
            "most": 0.0, "since": 99.0, "drops": 0, "mad": False, "idle": 0.0}


def render(f, rgb):
    q, c = f.state, f.colour
    h, g = q["hero"], q["at"]
    s = q["score"].follow(f, h)
    ear, b = s.ear, f.dt / s.span
    if f.discontinuity:
        q["rings"].clear()
        q.update(open=0.0, rage=0.0, bite=9.0, foot=[9.0, 9.0], mad=False, quick=0.0, long=0.0, since=99.0)
        q["while"] = 0.0
    alive = min(1.0, 3 * f.energy)
    front, deep = q["front"], q["deep"]
    # The drop here is a wall of loudness after a long half-loud wait, so listen for exactly that
    wave = f.audio.wave
    loud = float(np.sqrt(np.square(np.asarray(wave).mean(axis=1)).mean())) if wave is not None and len(wave) else 0.8 * f.energy
    q["heard"] += b
    q["quick"] += (loud - q["quick"]) * (1 - np.exp(-f.dt / 0.12))
    q["while"] += (loud - q["while"]) * (1 - np.exp(-f.dt / 0.45))
    q["long"] += (loud - q["long"]) * (1 - np.exp(-f.dt / 1.6))
    q["most"] = max(q["long"], q["most"] * np.exp(-f.dt / 400))
    full = max(q["most"], 0.62 if q["heard"] < 200 else 1e-3)
    q["since"] += b
    drop = not q["mad"] and q["quick"] > 0.78 * full and q["while"] > 0.60 * full
    if drop:
        q["mad"], q["since"], q["drops"] = True, 0.0, q["drops"] + 1
    elif q["mad"] and q["since"] > 16 and q["long"] < 0.48 * full:
        q["mad"] = False
    want = float(q["mad"])
    twitch = float(np.clip((q["quick"] / full - 0.36) * 4, 0, 1))
    q["rage"] += (want - q["rage"]) * (1 - np.exp(-f.dt / (0.03 if want > q["rage"] else 0.5)))
    rage = q["rage"]
    scene = (int(q["since"] // 32) + q["drops"] - 1) % 4 if q["drops"] else 0
    if h.note:
        q["side"] = -q["side"]
        q["rattle"] = 1.0
        q["look"] = float(np.clip(0.95 + q["side"] * (0.25 + 0.55 * h.pitch), 0.12, 1.85))
        if rage > 0.4:
            q["rings"] = q["rings"][-3:] + [0.0]
    q["rattle"] *= np.exp(-b / 0.5)

    # --- waiting: camouflage that creeps over the front, the branch, and hardly anything else
    q["crawl"] += b * (0.06 + 0.10 * s.drive)
    hide = np.clip(np.sin(q["patch"] * 2.2 + q["crawl"]) * 4 - 1.6, 0, 1)
    calm = 1 - rage
    skin = hide * np.where(front, 1.0, 0.45) * (0.20 + 0.16 * ear.rumble + 0.18 * ear.thump * s.drive)
    rgb += (c["dust"] + (c["scale"] - c["dust"]) * q["plates"][:, None]) * (skin * alive * calm)[:, None]
    rgb += c["dust"] * (q["branch"] * (0.16 + 0.55 * q["bark"]) * alive * calm)[:, None]

    # --- feet: a kick each, left then right, on the frame behind the face
    for i in (0, 1):
        q["foot"][i] += b
    if ear.kick:
        q["step"] ^= 1
        q["foot"][q["step"]] = 0.0
    for i, sign in ((0, -1), (1, 1)):
        hit = np.exp(-q["foot"][i] / 0.45) * alive * (0.35 + 0.65 * s.drive)
        if hit > 0.03:
            limb = (g.x * sign > 0.7) & ~front
            # The weight runs forward along the body to the toes, on the front corner
            run = np.clip(1.4 - np.abs(1 - deep - 1.4 * q["foot"][i]) * 2.0, 0, 1)
            toes = front & (g.x * sign > 0.5) & (g.y < -0.72)
            rgb += c["scale"] * (limb * run * (0.25 + 0.75 * q["plates"]) * hit * (0.4 + 0.6 * rage))[:, None]
            rgb += c["scale"] * (toes * hit * (1.0 - 0.5 * rage))[:, None]

    # --- the collar: snaps open with the bass, folds flat without it
    if drop:
        q["open"], q["wide"] = 0.0, 0.9
    hold = h.on or q["since"] < 3
    goal = (0.62 + 0.45 * h.level) if hold else 0.30
    q["open"] += (goal - q["open"]) * (1 - np.exp(-f.dt / (0.045 if goal > q["open"] else 0.11)))
    q["wide"] += (0.12 + 0.55 * h.pitch + 0.25 * q["rattle"] - q["wide"]) * (1 - np.exp(-f.dt / 0.09))
    if rage < 0.9 and twitch > 0.02:     # still waiting, but a loud note makes the collar flinch half open
        rib = (q["throat"] / 2 * RIBS) % 1.0
        half = front & (q["reach"] < 0.25 + 0.6 * twitch * (0.5 + 0.5 * h.level)) & (rib < 0.72)
        rgb += np.where((rib < 0.30)[:, None], c["blood"], c["frill"]) * (half * (0.55 * twitch * calm * alive))[:, None]
    if rage > 0.01:
        q["wheel"] += b * (0.0 if scene < 2 else 0.055 * (1 if q["drops"] % 2 else -1) * (1 + 2 * q["rattle"]))
        shake = 0.012 * q["rattle"] * np.sin(40 * q["since"])
        rib = ((q["throat"] / 2 + q["wheel"] + shake) * RIBS) % 1.0
        spoke = rib < 0.30
        gap = rib > 0.90
        out = np.clip((q["open"] * 1.05 - q["reach"]) * 16, 0, 1)
        if scene == 3:      # half a collar at a time, thrown left and right
            out = out * np.where(g.x * q["side"] > -0.15, 1.0, 0.12)
        back = 0.17 + q["wide"] * 0.55 * (1 - 0.45 * q["reach"])
        cloth = out * np.clip((back - deep) * 18, 0, 1) * ~gap
        # A folded collar still shows its bones
        bones = front * spoke * 0.30
        lum = np.maximum(cloth * (0.58 + 0.42 * q["rattle"]) * np.where(front, 1.0, 0.62), bones)
        hue = np.where(spoke[:, None], c["blood"], c["frill"])
        rgb += hue * (lum * rage * alive)[:, None]
        hem = out * np.clip(1 - np.abs(deep - back) / 0.045, 0, 1) * ~front
        rgb += c["eye"] * (hem * rage * alive * 0.7)[:, None]
        # Collars thrown from the back to the front
        q["rings"] = [a + b * 0.95 for a in q["rings"] if a < 1.25]
        if scene in (1, 3):
            for a in q["rings"]:
                ring = np.clip(1.5 - np.abs(1.05 - a - deep) / 0.075, 0, 1) * ~front
                rgb += np.where(spoke[:, None], c["blood"], c["eye"]) * (ring * rage * alive * 0.85)[:, None]

    # --- the bite: jaws come together on the front posts, pink between them
    q["bite"] += b
    if ear.snap and q["bite"] > 0.7:
        q["bite"] = 0.0
    a = q["bite"]
    if a < 1.1 and s.drive > 0.3:
        shut = float(np.clip(a / 0.28, 0, 1))**2 if a < 0.45 else 1 - float(np.clip((a - 0.45) / 0.5, 0, 1))
        jaw = 0.95 - 0.83 * shut
        post = front & (np.abs(g.x) > 0.7)
        fade = np.clip((1.1 - a) * 3, 0, 1) * alive * (0.35 + 0.65 * rage)
        mouth = post & (np.abs(g.y) < jaw)
        tooth = post & (np.abs(np.abs(g.y) - jaw) < 0.10)
        rgb *= (1 - 0.92 * (mouth | tooth) * fade)[:, None]
        rgb += c["gum"] * (mouth * fade * 0.70)[:, None]
        rgb += c["bone"] * (tooth * fade * 1.0)[:, None]

    # --- the eye
    q["blink"] += b
    if q["blink"] > 23 and ear.beat:
        q["blink"] = 0.0
    q["idle"] += b
    q["eye"] += (q["look"] + 0.05 * np.sin(q["idle"] * 0.4) - q["eye"]) * (1 - np.exp(-b / 0.28))
    lid = 1.0 if q["blink"] > 0.5 else 0.15
    if rage < 0.98:
        d = np.where(q["branch"], np.abs(q["along"] - q["eye"]), 9.0)
        size = 0.135 + 0.05 * q["rattle"]
        ball = np.clip((size - d) * 40, 0, 1) * lid
        slit = d < 0.020 + 0.012 * h.level
        rgb *= (1 - np.clip((size + 0.06 - d) * 40, 0, 1) * calm)[:, None]
        rgb += c["eye"] * (ball * ~slit * calm * alive * 1.1)[:, None]
    if rage > 0.02:         # in the open collar both eyes stare from the top rail, and dart with the bass
        dart = 0.13 * (q["eye"] - 0.95)
        top = front & (g.y > 0.72)
        d = np.abs(np.abs(g.x - dart) - 0.42)
        lidded = np.clip((0.17 - d) * 40, 0, 1) * top
        rgb *= (1 - np.clip((0.23 - d) * 40, 0, 1) * top * rage)[:, None]
        rgb += c["eye"] * (lidded * (d > 0.030) * rage * alive * 1.1 * lid)[:, None]
