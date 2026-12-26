"""A helicopter seen through a shutter. In the intro a sodium-yellow ceiling hangs overhead and four long
shadows chop it, lapping onto the front posts, faster as the noise grows. When the bass lands the picture turns inside out:
the blades become the light, the shutter has caught them, and they hang there and creep backwards, twisted down
the posts by their own wind. Each kick throws a sheet of downdraught from ceiling to floor, each snare catches
the blades in the opposite gaps, cold white, and the bass makes them wider. Then the tail rotor turns to face the crowd,
two rotors turn against each other, and a searchlight hunts over the front while the blades cut it."""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Chopper (Shy FX Remix)", "artist": "The Terrorist", "bpm": 169.83, "seconds": 364}
SWATCHES = {"sodium": "#ffa800", "flare": "#ff2a00", "strobe": "#dff2ff", "wind": "#0a7a5c"}
KNOBS = {"creep": Knob(1.0, 0.2, 3.0), "blade": Knob(1.0, 0.6, 1.5)}
PADS = {"shutter": Pad("fire", "strobe")}


def setup(cube):
    at = Place(cube)
    return {
        "hero": Hero("bass", 45, 260), "score": Score(fade=False), "at": at,
        "over": (np.arctan2(at.x, at.z) / TAU * 4).astype(np.float32),    # quarter turns about the mast, 0 faces the crowd
        "tail": (np.arctan2(at.y, at.x) / TAU * 4).astype(np.float32),    # and about the axis the crowd looks along
        "h": at.up.astype(np.float32), "front": np.clip(0.5 + 0.9 * at.z, 0.35, 1).astype(np.float32),
        "ceiling": ((at.up > 0.90) * 1.0).astype(np.float32), "floor": at.up < 0.10,
        "reach": np.hypot(at.x, at.z).astype(np.float32) / 1.42,
        "turn": 0.0, "speed": 0.1, "low": 0.0, "slow": 0.0, "ref": 1e-3, "share": 0.5, "on": False, "mix": 0.0,
        "beats": 0.0, "lands": 0, "gust": [], "snap": 0.0, "kick": 0.0, "wide": 0.5, "slam": 0.0,
        "loud": 0.0, "full": 1e-3, "going": False,
    }


def blades(turn, duty):
    """Four hard-sided blades, one to each whole number."""
    return np.clip((duty - 2 * np.abs(turn - np.rint(turn))) * 9 + 0.5, 0, 1)


def weigh(f, s, span):
    """This song has no marked chorus, so listen for the low end arriving and leaving."""
    dt, wave = f.dt, f.audio.wave
    if wave is None or len(wave) < 64:
        low, loud = 0.3 * f.audio.bass, 0.36
    else:
        mono = np.asarray(wave).mean(axis=1, dtype=np.float64)
        total = np.cumsum(mono)
        low = float(np.sqrt(np.mean(np.square((total[16:] - total[:-16]) / 16))))
        loud = float(np.sqrt(np.square(mono).mean()))
    ease = lambda now, to, secs: now + (to - now) * (1 - np.exp(-dt / secs))
    s["low"] = ease(s["low"], low, 0.05)
    s["share"] = ease(s["share"], low / (loud + 1e-3), 0.35)
    first = s["lands"] == 0
    landed = s["low"] > (3.0 if first else 1.75) * s["slow"] and s["low"] > 0.72 * s["ref"] and s["low"] > 0.7 * loud and (loud > 0.2 or not first) and s["beats"] > 14
    s["slow"] = ease(s["slow"], low, 2.5 * span)
    s["ref"] = max(s["slow"], s["ref"] * np.exp(-dt / 200), 1e-3)
    # Once it's going, only a real gap stops it: the bass may thin out while the break runs on
    s["loud"] = ease(s["loud"], loud, 2.0 * span)
    s["full"] = max(s["loud"], s["full"] * np.exp(-dt / 200), 1e-3)
    if s["on"]:
        s["on"] = s["loud"] > 0.60 * s["full"]
    else:
        s["on"] = s["loud"] > 0.74 * s["full"] and (s["going"] or s["loud"] > 0.26 or s["beats"] > 240 and s["share"] > 0.74)
    s["on"] = bool(s["on"] or landed)
    s["going"] = s["going"] or s["on"] and s["beats"] > 8
    return bool(landed)


def render(f, rgb):
    s, c, dt = f.state, f.colour, f.dt
    sc = s["score"].follow(f, s["hero"])
    ear, hero, span = sc.ear, s["hero"], sc.span
    if f.discontinuity:
        s["gust"].clear()
        s.update(low=0.0, slow=0.0, share=0.5, on=False, beats=20.0, lands=0, slam=0.0, mix=0.0, loud=0.0, going=False)
    s["beats"] += dt / span
    if dt > 0 and weigh(f, s, span):
        s["beats"], s["mix"], s["slam"] = 0.0, 1.0, 1.0
        s["lands"] += 1
        s["turn"] = np.rint(s["turn"])   # the shutter catches a blade dead ahead
        s["gust"].append([0.0, 1.0])
        sc.drop, sc.since, sc.storm = True, 0.0, 1.0
    s["mix"] += (float(s["on"]) - s["mix"]) * (1 - np.exp(-dt / (0.25 if s["on"] else 0.35)))
    mix, alive = s["mix"], min(1.0, 4 * f.energy)
    s["snap"] = 1.0 if ear.snap or f.pad["shutter"].pressed else s["snap"] * np.exp(-dt / (0.42 * span))
    s["kick"] = 1.0 if ear.kick else s["kick"] * np.exp(-dt / (0.5 * span))
    s["slam"] *= np.exp(-dt / (2.5 * span))
    # Flying it goes forwards. Caught by the shutter it hangs for two bars, then creeps back.
    held = float(np.clip((s["beats"] - 6) / 4, 0, 1))
    flying = 0.32 + 0.34 * ear.voice + 0.20 * ear.air
    goal = flying * (1 - mix) - 0.085 * f.knob["creep"] * held * mix * (1 + min(2, s["lands"]) * 0.35)
    s["speed"] += (goal - s["speed"]) * (1 - np.exp(-dt / ((0.9 if mix < 0.5 else 0.12) * span)))
    way = 0 if f.freeze else -1 if f.reverse else 1
    s["turn"] += way * s["speed"] * dt / span
    if ear.kick and mix > 0.5 and held > 0.5:
        s["turn"] -= 0.035 * way
    s["wide"] += ((0.20 + 0.13 * hero.level) * f.knob["blade"] - s["wide"]) * (1 - np.exp(-dt / 0.06))
    turn, h = s["turn"], s["h"]

    if mix < 0.98:   # the ceiling, chopped by shadows
        dark = blades(s["over"] - turn, 0.40)
        lap = blades(s["over"] - turn - 0.35 * (1 - h) - 0.5, 0.34) * np.clip(1.6 * h - 0.25, 0, 1)   # light let through between them
        lamp = (0.42 + 0.20 * ear.voice + 0.18 * s["snap"]) * alive * (1 - mix)
        rgb += c["sodium"] * (s["ceiling"] * (1 - dark) * lamp)[:, None]
        rgb += c["flare"] * ((1 - s["ceiling"]) * lap * s["front"] * lamp * 0.85)[:, None]

    if mix > 0.02:   # the blades themselves
        scene = int(s["beats"]) // 32 % 4 if s["lands"] < 2 else (int(s["beats"]) // 32 + s["lands"]) % 4
        w, bend = s["wide"], 0.55 + 0.25 * s["kick"]
        if scene == 1:      # the tail rotor, face on
            at = s["tail"] - 1.5 * turn + 0.22 * (1 - s["at"].z)
            lit = blades(at, w)
        elif scene == 2:    # two rotors, one over the other, turning apart
            upper = h > 0.5
            at = s["over"] + np.where(upper, -2.2 * turn, 2.2 * turn) + np.where(upper, 0.6, -0.6) * (h - 0.5)
            lit = blades(at, w * 1.1)
        else:
            at = s["over"] + bend * (1 - h) - turn
            lit = blades(at, w if scene == 0 else w * 0.85)
        gaps = blades(at + 0.5, 0.20) * np.clip(1.35 * s["snap"] - 0.35, 0, 1)
        body = (0.58 + 0.24 * hero.level + 0.22 * s["kick"] + 0.25 * s["slam"]) * s["front"]
        hot = np.clip(1 - h * 1.1, 0, 1) if scene != 1 else np.clip(s["reach"] - 0.55, 0, 1)
        tone = c["sodium"] + (c["flare"] - c["sodium"]) * hot[:, None]
        rgb += tone * (lit * body * mix)[:, None]
        if scene == 3:      # a searchlight hunting over the front, with the blades cutting through it
            b, at_ = s["beats"] / 16 * TAU, s["at"]
            far = np.sqrt((at_.x - 0.85 * np.sin(b)) ** 2 + (at_.y - 0.75 * np.sin(1.5 * b + 0.6)) ** 2 + (0.6 * (at_.z - 1)) ** 2)
            spot = np.clip((0.72 + 0.10 * s["kick"] - far) * 9, 0, 1) * (1 - lit)
            rgb += c["strobe"] * (spot * 0.75 * mix)[:, None]
        rgb += c["strobe"] * (gaps * s["front"] * 0.95 * mix)[:, None]

    # Downdraught: a sheet of air from ceiling to floor, then out across the boards
    if ear.kick and mix > 0.4 and s["beats"] > 0.3:
        s["gust"] = s["gust"][-2:] + [[0.0, 0.8]]
    for g in s["gust"]:
        g[0] += dt / span
        fall = 1.06 - 1.25 * g[0] ** 1.4
        sheet = np.clip(1.5 - np.abs(h + 0.10 * s["reach"] - 0.1 - fall) / 0.055, 0, 1)
        wash = s["floor"] * np.clip((g[0] - 0.75) * 6, 0, 1) * np.clip(3 * (1.3 - g[0]), 0, 1)
        rgb += (c["wind"] * 1.3 + c["strobe"] * 0.25) * (np.maximum(sheet, 0.6 * wash) * g[1] * s["front"])[:, None]
    s["gust"] = [g for g in s["gust"] if g[0] < 1.6]
    f.light("shutter", c["strobe"], 0.2 + 0.8 * s["snap"])
