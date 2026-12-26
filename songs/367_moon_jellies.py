"""Moon jellies. Three milk-white bells hang in pale grey-blue water, the big one always across the front.
Each opens and closes like breathing, and passes through the others without a mark. Fine threads trail from
every hem down the posts to the floor. The four pink horseshoes that every moon jelly wears sit in the four
corners of the front, and each note of the tune lights the next one.

Before the drop the big bell draws in to a small dim knot at the top. The drop is one deep pulse: the bell
bursts open past the frame, and light runs down the threads from the hem to the stinging tips. Then they swim:
every kick is a stroke that squeezes a bell and throws it upwards, every snare a sting down the threads.
After the second drop it's night in the water: the bells go glassy, lit only at their edges, the threads hot.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU, skin

API = 1
SONG = {"title": "Porcelain - Pola & Bryson Remix", "artist": "Moby/Pola & Bryson", "bpm": 176.08, "seconds": 327}
SWATCHES = {"milk": "#dfe9ff", "water": "#4f7fa8", "shoe": "#ff5fae", "sting": "#8a5cff", "night": "#1238c8",
            "glass": "#38f0e0"}


def setup(cube):
    x, y, z = cube.xyz.astype(np.float32).T
    at = Place(cube)
    # the horseshoes: a bent band round each front corner, open towards it
    shoes = []
    for a, b in ((-1, 1), (1, 1), (1, -1), (-1, -1)):
        d = np.sqrt((x - a * 1.3) ** 2 + (y - b * 1.3) ** 2 + (0.8 * np.minimum(z - 1.0, 0)) ** 2)
        shoes.append((np.clip((0.15 - np.abs(d - 0.52)) / 0.03, 0, 1), np.clip(1 - d / 0.8, 0, 1)))
    # threads: each strip of a post is one, with its own lag, and the floor rails catch their tips
    post = (np.abs(x) > 0.95) & (np.abs(z) > 0.95)
    tips = (y < -0.95) & (np.abs(((x + z) / 0.43) % 1 - 0.5) < 0.25)
    return {"hero": Hero("lead", 330, 1100), "score": Score(), "x": x, "y": y, "z": z, "shoes": shoes,
            "post": post.astype(np.float32), "tips": tips.astype(np.float32), "lag": at.lane.astype(np.float32),
            "glow": np.zeros(4), "next": 0, "breath": 0.0, "stroke": np.zeros(3), "rise": np.array([0.35, -0.6, 0.0]),
            "drift": 0.0, "sting": [], "count": 0, "blast": 99.0, "turn": 0, "big": 0}


def render(f, rgb):
    s, c = f.state, f.colour
    h = s["hero"]
    q = s["score"].follow(f, h)
    ear, x, y, z = q.ear, s["x"], s["y"], s["z"]
    beats = f.dt / q.span
    if f.discontinuity:
        s["sting"].clear()
        s["count"], s["blast"], s["big"] = 0, 99.0, 0
    busy = float(np.clip(q.drive * 1.6 - 0.3, 0, 1))
    if q.since < 8:
        busy = 1.0
    song = f.track if f.track and f.track.phrase else None
    if q.drop and (not song or song.phrase.kind == "chorus"):
        s["big"] += 1
        s["count"], s["blast"] = 0, 0.0
        s["stroke"][:] = 1
        s["sting"].clear()
    elif ear.beat:
        s["count"] += 1
    s["blast"] += beats
    n = s["count"]
    night = s["big"] >= 2 or s["big"] == 1 and (n // 32) % 4 == 3
    gather = float(np.clip((8 - q.togo) / 8, 0, 1)) if q.since > 20 else 0.0

    # --- how they swim
    s["breath"] += beats / 16
    s["drift"] += beats / 64
    if ear.kick:
        s["turn"] = (s["turn"] + 1) % 2
        s["stroke"][0] = 1.0
        s["stroke"][1 + s["turn"]] = 1.0
    s["stroke"] *= np.exp(-beats / 0.9)
    s["rise"] += beats * np.array([0.02, 0.05, 0.065]) * (0.35 + busy * (0.6 + 2.6 * s["stroke"]))
    water = np.zeros(len(x), np.float32)
    milk, edge, veil, pale = water.copy(), water.copy(), water.copy(), water.copy()
    for i in range(3):
        slow = float(0.5 - 0.5 * np.cos(TAU * (s["breath"] + i / 3)))
        close = (1 - busy) * slow + busy * float(s["stroke"][i])  # 1 is squeezed shut
        if i == 0:  # the big one, front and centre
            across, tall = 1.55 - 0.50 * close, 1.10 + 0.32 * close
            cx, cz = 0.25 * np.sin(TAU * s["drift"]), 0.75
            hem = 0.05 + 0.30 * np.sin(TAU * s["rise"][0] / 2)
            if gather:
                across, tall, hem = across * (1 - 0.72 * gather), tall * (1 - 0.45 * gather), hem * (1 - gather) + 0.65 * gather
        else:  # two smaller ones, up through the sides and out of the top, for ever
            side = -1 if i == 1 else 1
            across, tall = 0.95 - 0.30 * close, 0.70 + 0.25 * close
            cx, cz = side * (1.15 - 0.5 * np.sin(TAU * s["drift"] * 1.5) ** 2), 0.45 - 1.1 * (i == 2) * (0.5 + 0.5 * np.sin(TAU * s["drift"]))
            hem = -2.2 + 4.0 * (s["rise"][i] % 1)
        close, across, tall, cx, cz, hem = (float(v) for v in (close, across, tall, cx, cz, hem))
        dx, dy, dz = (x - cx) / across, (y - hem) / tall, (z - cz) / (across * 1.15)
        r = np.sqrt(dx * dx + dy * dy + dz * dz)
        above = np.clip((y - hem) / 0.03 + 1, 0, 1)
        shell = np.clip((0.15 - np.abs(r - 1.0)) / 0.03, 0, 1) * above
        lip = skin(y - hem - 0.03, 0.13) * (r < 1.14)
        fade = 1 - 0.8 * gather
        if i:  # the small ones are only a blue shape in the water, so the big one stays the white one
            pale = np.maximum(pale, shell * (0.35 + 0.4 * close) * (1 - gather))
            continue
        milk = np.maximum(milk, shell * (0.40 + 0.30 * close + 0.15 * busy) * fade)
        edge = np.maximum(edge, np.maximum(lip, skin(r - 1.13, 0.06) * above) * fade)
        # what hangs under it
        under = np.clip((hem - y) / 0.05, 0, 1) * (np.abs(dx) < 1.45) * (np.abs(dz) < 1.6)
        veil = np.maximum(veil, under * fade)

    # --- threads and stings
    wave = 0.5 + 0.5 * np.sin(5.5 * y + 9 * s["lag"] + float(TAU * s["breath"] * 4))
    thread = s["post"] * veil * (0.03 + 0.45 * wave * wave * wave)
    if ear.snap and busy > 0.5 and s["blast"] > 3.5 and (not s["sting"] or s["sting"][0] > 0.7):
        s["sting"].insert(0, 0.0)
        del s["sting"][3:]
    hot = np.zeros(len(x), np.float32)
    for i, age in enumerate(s["sting"]):
        s["sting"][i] = age + beats
        head = 1.3 - 2.9 * age / 0.9  # floor to hem in under a beat
        run = y - head - 0.12 * s["lag"]
        hot = np.maximum(hot, s["post"] * np.where(run > 0, np.exp(-run / 0.45), 0) * float(np.exp(-age / 1.6)))
        if head < -1.1:
            hot = np.maximum(hot, s["tips"] * np.exp(-(age - 0.8) / 0.5))
    b = s["blast"]
    if b < 9:  # the deep pulse, then the threads light from the hem to their tips and stay lit for a bar
        ball = np.sqrt(x * x + (y - 0.6) ** 2 + (z - 0.9) ** 2)
        wide = 0.3 + 1.7 * b
        burst = np.clip((0.38 - np.abs(ball - wide)) / 0.05, 0, 1) * float(np.exp(-b / 2.5))
        head = 1.2 - 2.5 * np.clip((b - 0.5) / 2.5, 0, 1)
        fall = s["post"] * np.where(y > head, np.exp((head - y) / 0.9), 0) * float(np.exp(-max(0.0, b - 3.5) / 1.2))
        hot = np.maximum(hot, np.maximum(fall * 0.85, s["tips"] * (b > 3) * np.exp(-max(0.0, b - 4) / 1.5)))
        milk = np.maximum(milk, burst)

    deep = 0.10 * ear.rumble * busy * (veil > 0)
    if night:
        rgb += (milk * 0.55 + pale * 0.8 + deep * 2)[:, None] * c["night"]
        rgb += (edge * (0.55 + 0.45 * s["stroke"][0]))[:, None] * c["glass"]
        rgb += (thread * 0.7)[:, None] * c["glass"]
        rgb += hot[:, None] * c["shoe"]
    else:
        rgb += milk[:, None] * c["milk"]
        rgb += (edge * 0.2)[:, None] * c["milk"]
        rgb += (thread + deep + pale * 1.1 + 0.05 * (1 - gather))[:, None] * c["water"]
        hot = np.minimum(hot, 1)
        rgb *= (1 - 0.75 * hot)[:, None]
        rgb += hot[:, None] * c["sting"]
    rgb *= q.light

    # --- the tune: the four horseshoes, one after another
    if h.note:
        s["glow"][s["next"]] = 1.0
        s["next"] = (s["next"] + 1) % 4
    last = (s["next"] - 1) % 4
    fall = np.full(4, np.exp(-beats / (1.1 if busy < 0.5 else 0.7)))
    if h.on:
        fall[last] = np.exp(-beats / 4)
    s["glow"] *= fall
    for k, (bend, heart) in enumerate(s["shoes"]):
        g = float(s["glow"][k]) * q.hero_light
        if g > 0.03:
            lit = bend * g
            rgb *= (1 - 0.9 * np.maximum(lit, 0.5 * g * (heart > 0)))[:, None]
            rgb += (lit + 0.12 * heart * g)[:, None] * (c["glass"] if night else c["shoe"])
