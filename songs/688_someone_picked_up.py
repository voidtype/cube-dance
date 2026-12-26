"""A picture coming down a phone line. Grey-green rows fill the front from the top, left to right, in fat blocks;
each bass note is a packet that shoves the line on, and between packets it stalls. Every pass is finer than the last.

At the drop someone picks up the phone. The picture loses its hold: magenta bars roll through the frame, and every
note yanks them to a new slant, so the two front posts never agree. Then the two modems shriek at each other,
one post in wide bars and the other in narrow; the picture tears into rows that jump sideways; and green and magenta
ghosts slide across each other, white where they meet. The kick is a full row dropping through, the snare is static.
The second time everything rolls upwards.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Dialup Days - Original Mix", "artist": "Feed Me", "bpm": 128.0, "seconds": 210}
SWATCHES = {"phosphor": "#62b878", "cursor": "#c8ffbc", "shriek": "#ff10a0", "ghost": "#18d060"}
KNOBS = {"slant": Knob(1.0, 0, 1.8), "static": Knob(0.6, 0, 1)}
PADS = {"pick up": Pad("hold", "shriek"), "reload": Pad("fire", "phosphor")}
LEANS = (0.55, -0.8, 0.2, 1.1, -0.35, 0.8, -1.1, -0.15)
SIZES = (0.5, 0.29, 0.16)  # of the blocks, pass by pass
ROWS = 9


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.y, at.z))
    down = np.clip((1 - y) / 2, 0, 0.9999)              # 0 at the top, 1 at the bottom
    row = np.floor(down * ROWS)
    order = ((row + np.clip((x + 1) / 2, 0, 1)) / ROWS).astype(np.float32)  # as a picture is sent
    blocks = []
    for size in SIZES:
        a, b, d = (np.floor((v + 1.01) / size).astype(int) for v in (x, y, z))
        blocks.append((a * 7 + b * 31 + d * 57) % 256)
    tones = cube.rng.permutation(256)
    return {"hero": Hero("bass", 50, 420), "score": Score(), "x": x, "y": y, "down": down.astype(np.float32),
            "order": order, "row": row.astype(int), "blocks": blocks, "tones": tones, "left": x < 0,
            "front": np.where(z > 0.6, 1.0, 0.6).astype(np.float32),
            "load": 0.0, "go": 0.0, "pass": 0, "roll": 0.0, "lean": 0.4, "to": 0.4, "hits": 0, "fall": 9.0,
            "hiss": 0.0, "seed": 0, "wait": 9.0, "loud": 0.0, "peak": 0.25}


def picture(st, size, deal):
    """Which blocks are lit, 0 to 1, for this deal of the tones."""
    v = st["tones"][(st["blocks"][size] + deal * 37) % 256]
    return np.where(v > 200, 1.0, np.where(v > 135, 0.5, 0.0)).astype(np.float32)


def bars(phase, share):
    """Hard-sided stripes, one to each whole number."""
    return np.clip((share * 0.5 - np.abs(phase % 1.0 - 0.5)) * 16 + 0.5, 0, 1)


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["load"] = st["go"] = 0.0
    way = 0 if f.freeze else -1 if f.reverse else 1
    wave = f.audio.wave
    now = float(np.sqrt(np.square(wave).mean())) if wave is not None and len(wave) else 0.25 * f.energy
    st["loud"] += (now - st["loud"]) * (1 - float(np.exp(-beats / 3)))
    st["peak"] = max(st["peak"] * float(np.exp(-f.dt / 300)), st["loud"])
    storm = 1.0 if f.pad["pick up"].held else float(np.clip((s.storm - 0.45) * 2.5, 0, 1))  # no magenta until the call
    busy = max(storm, float(np.clip((st["loud"] / st["peak"] - 0.5) * 3, 0, 1)) * min(1.0, 0.2 + s.drive))
    alive = min(1.0, 3 * f.energy)
    again = s.drops > 1 and s.drops % 2 == 0
    scene = (s.scene + 3 * again) % 4

    # --- packets: a note shoves the line on and yanks the picture
    st["wait"] += beats
    if s.drop or f.pad["reload"].pressed:
        st["load"], st["go"] = 0.0, 0.0
        st["pass"] += 1
    if s.drop or h.note and st["wait"] > 0.22:
        st["wait"] = 0.0
        st["hits"] += 1
        st["go"] = min(0.4, st["go"] + 0.05 + 0.10 * busy)
        st["to"] = LEANS[st["hits"] % 8]
    step = st["go"] * (1 - float(np.exp(-beats / 0.25)))
    st["go"] -= step
    st["load"] += way * (step + beats * (0.012 + 0.03 * busy))
    if not 0 <= st["load"] < 1.12:
        st["load"] = 0.0 if way >= 0 else 1.0
        st["pass"] += 1
    st["lean"] += (st["to"] - st["lean"]) * (1 - float(np.exp(-beats / 0.12)))
    lean = st["lean"] * f.knob["slant"]
    st["roll"] += (-1 if again else 1) * way * beats * (0.35 + 0.65 * h.level)
    if ear.kick and busy > 0.4:
        st["fall"] = 0.0
    st["fall"] += beats
    if ear.snap and busy > 0.4:
        st["hiss"], st["seed"] = 1.0, st["seed"] + 1
    st["hiss"] *= float(np.exp(-beats / 0.35))

    # --- the picture as it loads
    calm = 1 - storm
    if calm > 0.03:
        order, load = st["order"], st["load"]
        if busy > 0.3:  # the line is bad: rows slip sideways as the notes pull
            order = order + (st["row"] % 3 - 1) * (0.05 * busy * lean)
        size = st["pass"] % 3
        done = order < load
        tone = picture(st, size, st["pass"]) * done
        old = picture(st, (size - 1) % 3, st["pass"] - 1) * ~done
        head = np.clip((1.0 / ROWS - np.abs(load - 0.5 / ROWS - order) * 2) * 40, 0, 1) * (load < 1.05)
        rgb += c["phosphor"] * ((tone * (0.62 + 0.1 * busy) + old * 0.10) * alive * calm)[:, None]
        rgb += c["cursor"] * (head * (0.6 + 0.4 * h.level) * alive * calm)[:, None]

    # --- the phone off the hook
    if storm > 0.03:
        y, x, roll = st["y"], st["x"], st["roll"]
        early = max(0.0, 1 - s.since / 4) if s.drops else 0.0   # wide open as it lands
        share = 0.31 + 0.12 * ear.thump + 0.24 * early
        power = storm * alive * (0.72 + 0.28 * h.level)
        if scene == 0:      # no hold: slanted bars roll through
            bar = bars(y * 1.1 + x * lean + roll, share)
            edge = bar * bars(y * 1.1 + x * lean + roll + share * 0.5 - 0.04, 0.10)
            rgb += c["shriek"] * (bar * power)[:, None] + c["cursor"] * (edge * power * 0.8)[:, None]
        elif scene == 1:    # two modems: whoever is talking is narrow and bright
            talk = st["left"] if st["hits"] % 2 else ~st["left"]
            tight = 2.0 + 2.5 * h.pitch
            shape = bars(np.where(talk, (y + x) * tight + 2 * roll, (y - x) * 0.8 - roll), share + 0.06)
            rgb += c["shriek"] * (shape * np.where(talk, 1.0, 0.35) * power)[:, None]
            rgb += c["cursor"] * (shape * talk * 0.35 * power)[:, None]
        elif scene == 2:    # torn into rows: a new deal with every note, and each row slides its own way
            slide = x + (st["row"] % 2 * 2 - 1) * (roll * 1.5 + lean)
            tear = bars(slide * 0.75 + st["row"] * 0.37, share + 0.10)
            hot = picture(st, 0, st["hits"])
            rgb += c["shriek"] * (tear * (0.6 + 0.4 * hot) * power)[:, None]
            rgb += c["phosphor"] * ((1 - tear) * (hot > 0.9) * 0.6 * power)[:, None]
        else:               # two ghosts of the same picture
            one, two = bars(y * 0.9 + x * lean + roll, share), bars(y * 0.9 - x * lean - roll, share * 0.8)
            rgb += c["shriek"] * (one * power)[:, None] + c["ghost"] * (two * 0.75 * power)[:, None]
            rgb += c["cursor"] * (one * two * 0.7 * power)[:, None]

    # --- the kick drops one full row through the frame
    if st["fall"] < 1 and busy > 0.4:
        where = st["fall"] ** 0.7 * 1.15
        where = 1 - where if again and storm > 0.5 else where
        line = np.clip((0.075 - np.abs(st["down"] - where)) * 40, 0, 1)
        rgb += c["cursor"] * (line * busy * (0.5 + 0.35 * storm))[:, None]

    # --- static on the snare
    if st["hiss"] > 0.04:
        v = st["tones"][(st["blocks"][2] + st["seed"] * 91) % 256]
        rgb += c["cursor"] * ((v < 45 * f.knob["static"] / 0.6) * (0.75 * st["hiss"] * busy))[:, None]
    rgb *= (st["front"] * s.light)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
