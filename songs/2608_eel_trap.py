"""An eel trap on the river bed. Hoops of withy stand round the front frame in bottle-brown water, and a silver glimmer noses
through them, one after another; each ring it passes shuts behind it in bottle green and kicks tight on the bass. No way back.
At the drop the rope is snatched: hoops shoot up the posts, one a kick, and the thing in the last chamber fills it, a fat
acid-green body with a silver head that thrashes round the frame and shivers its scales on the snare. Later the jaws of the
trap clap in from both sides, and then the eel winds itself round the whole cube."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Deep Down (with Phace)", "artist": "Noisia", "bpm": 172.0, "seconds": 292}
SWATCHES = {"bottle": "#3f8a1c", "withy": "#8a5312", "glint": "#dff5ee", "eel": "#a6f01e", "belly": "#0f7f62"}
HOOPS = 12


def setup(cube):
    g = Place(cube)
    x, y, z = (np.asarray(v, np.float32) for v in (g.x, g.y, g.z))
    ax, ay, az = np.abs(x), np.abs(y), np.abs(z)
    # Once round the front frame from the bottom left: along the floor, up, back over the top, down
    loop = np.where(ay > ax, np.where(y < 0, (x + 1) / 2, 2 + (1 - x) / 2), np.where(x > 0, 1 + (y + 1) / 2, 3 + (1 - y) / 2)) % 4
    f32 = lambda v: np.asarray(v, np.float32)
    ring = np.floor(loop * HOOPS / 4).astype(int) % HOOPS
    inner = (1 - np.maximum(ax, ay)) / 0.28  # 0 on the outer rails, 1 on the inner ones
    return {"hero": Hero("bass", 60, 320), "score": Score(), "loop": f32(loop), "ring": ring,
            "off": f32(np.abs((loop * HOOPS / 4) % 1 - 0.5)), "inner": f32(np.clip(inner, 0, 1)), "x": x, "y": y, "z": z, "ax": ax, "ay": ay,
            "front": f32(np.where(z > 0.68, 1.0, np.where(z > -0.68, 0.5, 0.0))), "around": f32(g.around), "nose": 0.0, "shut": np.zeros(HOOPS),
            "flare": np.zeros(HOOPS), "last": -1, "kick": 0.0, "snare": 0.0, "k_gap": 9.0, "s_gap": 9.0, "rise": [], "swim": 0.0, "clap": 9.0}


def render(f, rgb):
    q, c = f.state, f.colour
    h = q["hero"]
    s = q["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        q.update(nose=0.0, last=-1, rise=[], swim=0.0, clap=9.0)
        q["shut"][:] = q["flare"][:] = 0
    alive = min(1.0, 4 * f.energy)
    hits = {}
    for name, gap, hit in (("kick", "k_gap", ear.kick or ear.beat and s.drive > 0.3), ("snare", "s_gap", ear.snap)):
        q[gap] += beats
        hits[name] = bool(hit and q[gap] > 1.6)
        if hits[name]:
            q[name], q[gap] = 1.0, 0.0
        else:
            q[name] *= np.exp(-beats / 0.5)
    kick, snare = q["kick"], q["snare"]
    storm = float(np.clip((s.storm - 0.42) / 0.1, 0, 1))
    build = float(np.clip(s.togo / 8, 0, 1)) if s.togo < 8 else 1.0
    glint = np.zeros_like(q["y"])

    # --- the trap: a glimmer noses in, and every ring it passes shuts
    q["nose"] += beats * (0.06 + 0.12 * s.drive) + 0.10 * h.note
    at = int(q["nose"] * HOOPS / 4)
    if at != q["last"]:
        q["last"] = at
        if at % HOOPS == 0:
            q["shut"][:] = 0  # it's round again: the next trap stands open
        q["shut"][(at - 1) % HOOPS] = 1.0
        q["flare"][(at - 1) % HOOPS] = 1.0
    q["flare"] *= np.exp(-beats / 0.9)
    if storm < 0.99:
        dark = (1 - storm) * alive
        shut, flare = q["shut"][q["ring"]], q["flare"][q["ring"]]
        tight = (0.14 + 0.12 * kick * s.drive + 0.12 * flare) * (0.4 + 0.6 * build)
        bars = (q["off"] < tight) & (shut > 0)
        rgb += c["bottle"] * (bars * q["front"] * (0.55 + 0.45 * np.maximum(kick, flare)) * dark)[:, None]
        # rings still ahead of it: brown withy, only their inner rods until the snare shakes them
        ahead = (q["off"] < 0.09 + 0.12 * snare * s.drive) & (shut == 0) & (q["inner"] > 0.5 - 0.6 * snare)
        rgb += c["withy"] * (ahead * q["front"] * (0.5 + 0.5 * snare) * build * dark)[:, None]
        back = (q["nose"] - q["loop"]) % 4
        long = 0.30 + 0.35 * s.drive * h.level
        side = 0.5 + 0.5 * np.sin(14 * back - 5 * q["nose"] * 4)  # it sways from rail to rail
        body = np.where(back < 0.10, 1.0, (back < long) * (np.abs(q["inner"] - side) < 0.55) * 0.7)
        glint = body * (q["z"] > 0.68) * dark

    # --- the drop: hoops shoot up the posts and the eel fills the chamber
    if storm > 0.01:
        on, kind = storm * alive, (s.scene + max(0, s.drops - 1)) % 3
        if hits["kick"] or s.drop:
            q["rise"] = q["rise"][-2:] + [0.0]
            q["clap"] = 0.0
        q["rise"] = [r + beats / 1.5 for r in q["rise"] if r < 1.4]
        q["clap"] += beats
        q["swim"] += beats * (0.22 + 0.30 * h.level)
        swim = q["swim"]
        if kind == 1:  # the jaws clap in from both sides and creep open again
            gape = np.clip(0.12 + 0.55 * q["clap"], 0, 1.0)
            jaw = np.abs(q["ax"] - gape) < 0.16
            jaw &= q["ay"] > 0.68
            posts = (q["ax"] > 0.68) & (np.abs(q["ay"] - gape) < 0.16)
            hoop = (jaw | posts) * 1.0
        else:
            hoop = np.zeros_like(q["y"])
            for r in q["rise"]:
                hoop = np.maximum(hoop, np.abs(q["y"] + 1.05 - 2.3 * r) < 0.17)
        rgb += c["withy"] * (hoop * on)[:, None] * 1.1
        rgb += c["bottle"] * (hoop * on * 0.5)[:, None]
        if kind == 2:  # it winds itself round the whole cube, two coils deep
            back = (2 * q["around"] + 0.75 * q["y"] - swim * 0.5) % 1 * 4
            size = 1.1
        else:  # head to tail round the front frame, and slanting back along the sides
            back = (swim * 1.5 * (-1 if kind == 1 else 1) - q["loop"] * (-1 if kind == 1 else 1) - 0.35 * (1 - q["z"])) % 2
            size = 0.50
        size = size * (1 + 0.35 * h.level)
        flesh = back < size
        head = back < (0.34 if kind == 2 else 0.15)
        scale = np.floor(back * 14 + 2 * q["inner"]).astype(int) % 2 == 0
        glow = np.where(scale, 0.95 - 0.55 * snare, 0.60 + 0.40 * snare)
        fade = np.clip(1.15 - back / size, 0, 1)[:, None]
        rgb *= (1 - flesh * on)[:, None]
        rgb += (c["belly"] + (c["eel"] - c["belly"]) * fade) * (flesh * glow * on)[:, None]
        glint = np.maximum(glint, head * on)
        shiver = flesh & scale & (q["inner"] < 0.4)
        glint = np.maximum(glint, shiver * snare * 0.6 * on)
    rgb *= s.light
    glint = np.clip(glint * s.hero_light, 0, 1)
    rgb *= (1 - glint)[:, None]
    rgb += c["glint"] * glint[:, None]
