"""A kilt with attitude. The front top beam is a leather belt with one fat silver buckle, and box pleats in
bottle green, navy and thin mustard stripes hang from it down the front posts to the hem on the floor beam.

The bass is the hips: every growl knocks them to the other side and yanks the buckle open, and the cloth
follows half a beat late. The intro puts the kilt on, belt first, then hem, then pleats. In a breakdown only
the mustard threads are left, swaying. The drop is the full spin: the hem flies up off the floor and the
pleats turn as a flat wavy wheel round the top, then the apron slaps back down across the front and struts,
with one warp and one weft line crossing. Later drops spin the other way, tilted like a thrown plate.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Mcfunk", "artist": "Culprate", "bpm": 125, "seconds": 283}
SWATCHES = {"bottle": "#00a84c", "navy": "#1c38e0", "mustard": "#ffb010", "silver": "#eaf2ff", "leather": "#8a3210"}
SETT = 1.2  # one repeat of the tartan, in half-beams


def setup(cube):
    at = Place(cube)
    at.x, at.y, at.z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    x, y, z = at.x, at.y, at.z
    # Unroll the four sides: the front is -1 to 1, and it goes on round the cube to 8
    wide = np.where(z >= np.abs(x), x, np.where(x > np.abs(z), 2 - z, np.where(-x > np.abs(z), z - 2, 4 - x)))
    return {
        "hero": Hero("bass"), "score": Score(), "at": at, "wide": wide.astype(np.float32),
        "front": z > 0.7, "belt": (y > 0.7) & ~at.post, "leg": at.post,
        "low": (1 - y) / 2, "side_on": np.where(z > 0.7, 0, 1).astype(np.float32),
        "beam": (~at.post).astype(np.float32),
        "hip": 0.0, "hipv": 0.0, "hem": 0.0, "hemv": 0.0, "side": 1.0, "open": 0.0, "beat": 0.0,
        "flare": 0.0, "spin": 0.0, "slap": 9.0, "thump": 0.0, "calm": 0.0, "up": False,
    }


def sett(c, blocks):
    """The tartan as a strip of colours: a green pleat, a thread, a navy pleat, a thread."""
    v = np.arange(240) / 240 * SETT
    strip = np.zeros((240, 3), np.float32)
    strip[v < 0.42] = c["bottle"] * blocks
    strip[(v >= 0.60) & (v < 1.02)] = c["navy"] * blocks
    strip[(v >= 0.48) & (v < 0.54) | (v >= 1.08) & (v < 1.14)] = c["mustard"]
    return strip


def render(f, rgb):
    s, c, at = f.state, f.colour, f.state["at"]
    h = s["hero"]
    sc = s["score"].follow(f, h)
    ear = sc.ear
    if f.discontinuity:
        s.update(hip=0.0, hipv=0.0, hem=0.0, hemv=0.0, flare=0.0, slap=9.0, up=False)
    step = f.dt / sc.span
    alive = min(1.0, 4 * f.energy)
    x, y, wide, front = at.x, at.y, s["wide"], s["front"]
    storm = sc.storm

    # --- the hips, and the cloth half a beat behind them
    if h.note:
        s["side"] = -s["side"]
        s["hipv"] = 0.4 * s["hipv"] + s["side"] * (2.2 + 1.2 * storm)
    s["beat"] += step
    rest = 0.3 * np.sin(np.pi * s["beat"] * (0.25 + 0.25 * (sc.drive > 0.5))) * alive
    parts = max(1, int(np.ceil(step / 0.04)))
    for _ in range(parts):
        d = step / parts
        s["hipv"] += d * (10 * (rest - s["hip"]) - 2.4 * s["hipv"])
        s["hip"] += d * s["hipv"]
        s["hemv"] += d * (12 * (s["hip"] - s["hem"]) - 4.5 * s["hemv"])
        s["hem"] += d * s["hemv"]
    for name in ("hip", "hipv", "hem", "hemv"):
        s[name] = float(s[name])
    hip, hem = float(np.clip(s["hip"], -1, 1)), float(np.clip(s["hem"], -1, 1))
    s["thump"] = 1.0 if ear.beat else float(s["thump"] * np.exp(-step / 0.35))
    s["calm"] += ((sc.drive < 0.5) - s["calm"]) * (1 - np.exp(-step / 1.5))
    calm = s["calm"] = float(s["calm"])

    # --- the spin: up for four bars, then it slaps down and struts for four
    up = storm > 0.5 and sc.since < 900 and sc.since % 32 < 16
    if s["up"] and not up:
        s["slap"] = -0.35
    s["up"] = up
    s["slap"] = min(9.0, s["slap"] + step)
    s["flare"] += (up - s["flare"]) * (1 - np.exp(-step / (0.3 if up else 0.12)))
    flare = s["flare"] = float(s["flare"])
    other = sc.drops > 1 and sc.drops % 2 == 0
    s["spin"] += step * flare * (-0.8 if other else 0.8)
    turn = s["spin"]

    # The bottom edge of the cloth. It lies on the floor, or flies as a wave round the cube.
    if other:
        a = np.pi * s["beat"] / 4
        ca, sa = float(np.cos(a)), float(np.sin(a))
        wave = 0.1 + 0.55 * (x * ca + at.z * sa) + 0.12 * np.sin(2.35619 * (wide - 2 * turn))
    else:
        wave = 0.36 + 0.36 * np.sin(2.35619 * (wide - turn))
    edge = -1.4 + (wave + 1.4) * flare
    cloth = np.clip((y - edge) * 14, 0, 1)

    # --- the tartan: pleats along the beams, bands down the posts
    drift = 0.06 * s["beat"] * calm
    swing = 0.55 * hem * s["low"]
    across = wide - swing - turn + drift
    down = y + 0.4 * swing - edge * flare - drift
    strip = sett(c, 1 - 0.93 * calm)
    v = np.where(s["leg"], down, across) * (1 / SETT)
    look = strip.take(((v - np.floor(v)) * 240).astype(np.int32), axis=0, mode="clip")
    dressed = 3 if sc.drops or calm > 0.5 else min(3, sc.opened // 16)  # belt, then hem, then pleats
    legs = 1.0 if dressed >= 2 else 0.0
    hemline = 1.0 if dressed >= 1 else 0.0
    show = legs + (hemline - legs) * s["beam"]
    show[s["belt"]] = min(1.0, max(0.0, 1.6 * flare - 0.2))
    show *= (1 - (1 - 0.75 * flare) * s["side_on"]) * cloth
    pulse = 0.55 + 0.2 * storm + 0.25 * s["thump"] * (1 - calm)
    rgb += look * (show * (pulse * alive))[:, None]
    if flare > 0.05:  # a bright trim runs along the flying hem
        trim = s["leg"] * (np.abs(y - edge - 0.04) < 0.05)
        rgb += c["mustard"] * (trim * flare * alive * 1.1)[:, None]

    # --- the belt, with its holes
    holes = np.abs((x - 0.25 * hip) % 0.25 - 0.125) > 0.035
    leather = s["belt"] * front * 0.55 * holes * (1 - 0.9 * flare)
    rgb += c["leather"] * (leather * alive * (0.7 + 0.3 * s["thump"]))[:, None]

    # --- strutting: a warp and a weft thread, one led by the hem and one by the hips
    strut = storm * (1 - flare) * (1 - calm)
    if strut > 0.02:
        warp = (np.abs(x - 0.85 * hem) < 0.055) * ~s["leg"] * (y < 0)
        weft = (np.abs(y - 0.85 * hip) < 0.055) * s["leg"]
        rgb += c["silver"] * ((warp | weft) * front * strut * 0.9)[:, None]

    # --- the apron slaps the floor and its light runs out to the corners
    gone = s["slap"]
    if 0 <= gone < 1.5:
        hit = front * (y < -0.7) * (np.abs(x) < 0.25 + 2.5 * gone) * np.exp(-gone / 0.45)
        rgb += c["mustard"] * (hit * 1.2)[:, None]

    rgb *= sc.light * (1 - 0.35 * h.level * (1 - 0.5 * storm))

    # --- the buckle. Each growl yanks it open, wider the more open it sounds.
    goal = h.level * (0.4 + 0.6 * h.pitch) * alive
    s["open"] += (goal - s["open"]) * (1 - np.exp(-f.dt / (0.03 if goal > s["open"] else 0.12)))
    half = 0.14 + 0.40 * s["open"]
    off = np.abs(x - 0.22 * hip)
    buckle = s["belt"] & front & (off < half + 0.12)
    rgb[buckle] *= 0.05  # nothing shows through it
    frame = buckle & ~((off > 0.05) & (off < 0.12))  # one solid block, with a slit each side of the prong
    rgb[frame] = c["silver"] * float(alive * sc.hero_light * (0.45 + 0.75 * h.level))
