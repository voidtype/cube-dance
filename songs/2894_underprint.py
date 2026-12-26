"""A reduction linocut, printed one colour deeper each time from the same block. On each kick a press
drops through the frame and lifts, leaving wet ink: straw, then burnt sienna, then bottle green, with the earlier
colours left as slivers in the cuts. On the snare a gouge ploughs a white curl round the front. The drop is the
black pull: a heavy dark plate slams over all three colours and peels up from one corner with a wet white edge,
and the dog that was under there from the first colour looks out: two eyes in the top corners, a row of teeth,
and a lower jaw on the front posts that opens with the growl of the bass.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "09. Noisia & Alix Perez - Underprint (DLR Remix)", "artist": "", "bpm": 170.0, "seconds": 319}
SWATCHES = {"straw": "#ffcf5a", "sienna": "#ff4a0a", "bottle": "#00a050", "bone": "#fff4e0", "eye": "#ffb400",
            "gum": "#e0062a"}
CUTS = 4


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    face = z > 0.75
    tall = np.abs(y) > np.abs(x)
    loop = np.where(tall, np.where(y > 0, (x + 1) / 2, 2 + (1 - x) / 2), np.where(x > 0, 1 + (1 - y) / 2, 3 + (1 + y) / 2)) % 4
    wobble = 0.10 * np.sin(5 * y + 3 * x) + 0.08 * np.sin(6 * z + 1)  # cut by hand
    st = {
        "hero": Hero("bass"), "score": Score(), "x": x, "y": y, "loop": loop,
        "cut": np.stack([0.8 * x + 1.1 * y + 0.5 * z + wobble, -0.9 * x + 1.0 * y - 0.6 * z + wobble,
                         1.2 * x + 0.35 * y + 0.9 * z + wobble, 1.5 * y + 0.4 * x * z + 1.5 * wobble]) * 1.35 + 8,
        "peel": 0.62 * y - 0.50 * x + 0.25 * z, "face": np.where(face, 1.0, 0.0),
        "front": np.where(face, 1.0, np.where(z > -0.75, 0.6, 0.4)),
        "post": np.where(face & (np.abs(x) > 0.75), 1.0, 0.0),
        "eyes": np.where(face & (np.abs(x) > 0.74) & (y > 0.74), 1.0, 0.0),
        "tooth": np.where(face & (y > 0.86) & (np.abs(x) <= 0.74) & ((x * 4.7 + 0.5) % 1 < 0.6), 1.0, 0.0),
        "chin": np.where(face & (y < -0.86) & (np.abs(x) <= 0.74) & ((x * 4.7 + 1.0) % 1 < 0.6), 1.0, 0.0),
        "near": np.flatnonzero(face), "press": 9.0, "wet": 0.0, "snap": 0.0, "plate": 9.0, "gape": 0.0, "slide": 0.0,
        "tip": np.full(CUTS, 9.0), "from": np.zeros(CUTS), "way": np.ones(CUTS), "next": 0,
    }
    small = ("tip", "from", "way", "near")
    return {k: v.astype(np.float32) if isinstance(v, np.ndarray) and k not in small else v for k, v in st.items()}


def render(f, rgb):
    st, c, a, dt = f.state, f.colour, f.audio, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, x, y, face, front = s.ear, st["x"], st["y"], st["face"], st["front"]
    beats = dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["tip"][:], st["press"], st["plate"] = 9.0, 9.0, 9.0
    storm = s.storm > 0.6
    hold = float(np.clip(s.togo / 8, 0, 1))
    busy = 0.3 + 0.7 * s.drive

    st["press"] += beats
    st["plate"] += beats
    st["snap"] = 1.0 if ear.snap else st["snap"] * np.exp(-beats / 0.45)
    st["wet"] *= np.exp(-beats / 1.1)
    if ear.kick and st["press"] > 0.9:
        st["press"], st["wet"] = 0.0, 1.0
    if s.drop:
        st["plate"] = 9.0  # the first look is wide open
    elif ear.kick and st["plate"] > 1.8 and s.since > 1.5:
        st["plate"] = 0.0
    growl = h.level * (0.5 + 0.5 * h.pitch)
    st["gape"] += (min(1.0, 1.25 * growl) - st["gape"]) * (1 - np.exp(-dt / 0.045))

    # A gouge sets off on the snare, or slowly by itself when it's quiet
    slow = s.drive < 0.5
    st["tip"] += beats * (0.45 if slow else 1.5)
    if (ear.snap or slow and st["tip"].min() > 1.6) and st["tip"].min() > 0.4:
        for turn in range(1 if slow else 2):  # in pairs, one each way
            k = st["next"]
            st["tip"][k], st["way"][k] = 0.0, 1 if k % 2 else -1
            st["from"][k] = (0.5, 2.5, 3.5, 1.5)[(k // 2 + s.ear.beats // 8) % 4]
            st["next"] = (k + 1) % CUTS

    # --- the block: bands cut deeper each time ---
    act = s.scene % 4 if storm else (s.opened // 32) % 3
    grain = st["cut"][act if storm else 0]
    if storm:
        st["slide"] += beats * (0.05 + 0.25 * h.level)
        grain = grain + float(st["slide"] % 1)
    v = grain - np.floor(grain)
    if not storm:
        # A press falls in a quarter of a beat and lifts for one more
        p = st["press"]
        level = 1.15 - 2.3 * min(1.0, p / 0.22) if p < 0.4 else -1.15 + 2.3 * min(1.0, (p - 0.4) / 1.1)
        ink = (c["straw"], c["sienna"], c["bottle"])[act]
        body = v > (0.52, 0.56, 0.60)[act]  # the rest of the block has been cut away
        fresh = st["wet"] * ((y > level) if p < 0.4 else 1.0)
        dry = 0.17 * face
        rgb += (body * np.maximum(dry, fresh * front * busy) * alive * (0.15 + 0.85 * hold))[:, None] * ink
        for k, old in enumerate((c["straw"], c["sienna"])[:act]):  # slivers of the colours before
            sliver = (v > 0.10 + 0.24 * k) & (v < 0.24 + 0.24 * k)
            rgb += (sliver * front * alive * (0.34 + 0.30 * st["snap"]) * (0.1 + 0.9 * hold))[:, None] * old
        if p < 1.5:
            plate = np.clip((0.09 - np.abs(y - level)) / 0.03, 0, 1) * front * busy * alive * (0.4 + 0.6 * hold)
            rgb *= (1 - 0.8 * plate)[:, None]
            rgb += plate[:, None] * (0.5 * c["bone"] + 0.5 * ink)
    else:
        # All three colours, bright, with real black cut between them
        bright = alive * (0.72 + 0.28 * st["snap"]) * front
        if act == 1:  # the dog alone in the dark, the print only a rind on the floor and the roof
            bright = bright * (np.abs(y) > 1.25 - 0.55 * st["wet"])
        rgb += (((v > 0.10) & (v < 0.23)) * bright)[:, None] * c["straw"]
        rgb += (((v > 0.38) & (v < 0.53)) * bright)[:, None] * c["sienna"]
        rgb += (((v > 0.67) & (v < 0.84)) * bright)[:, None] * c["bottle"]
        # The black plate: slams, sticks, then peels away from the bottom corner
        q = st["plate"]
        if q < 1.8 and act != 1:
            way = st["peel"] if act != 2 else -st["peel"]
            edge = -0.15 if q < 0.35 else -0.15 + 1.5 * ((q - 0.35) / 1.45) ** 1.5
            under = np.clip((way - edge) / 0.02, 0, 1)
            rgb *= (1 - under)[:, None]
            lip = np.clip((0.06 - np.abs(way - edge)) / 0.02, 0, 1) * front
            rgb += (lip * alive)[:, None] * c["bone"]

    # --- gouges: a white tip with a curl of lino coming off behind it ---
    loud = alive * (0.35 + 0.65 * hold)
    near = st["near"]  # only on the front
    path, chips = st["loop"][near], np.zeros(len(near), np.float32)
    for tip, start, way in zip(st["tip"], st["from"], st["way"]):
        if tip > 2.2:
            continue
        behind = (float(way * start + tip) - way * path + 1.0) % 4 - 1.0
        reach = min(tip, 0.75)
        curl = (behind > 0) * (behind < reach) * (np.sin(behind * (26 - 14 * behind)) > -0.1)
        nose = np.abs(behind - 0.03) < 0.05
        chips += (nose + 0.75 * curl * (1 - behind)) * float(loud * max(0.0, 1 - tip / 2.2) ** 0.4)
    rgb[near] += chips[:, None] * c["bone"]
    rgb *= s.light

    # --- the dog, on top of everything ---
    if storm:
        gape = st["gape"]
        jaw = 0.25 - 1.05 * gape
        mouth = st["post"] * (y < 0.66) * (y > jaw)
        teeth = st["post"] * np.clip((0.10 - np.abs(y - jaw)) / 0.02, 0, 1) + st["tooth"] + st["chin"] * (gape > 0.35)
        rgb *= (1 - np.minimum(1, 0.95 * (st["eyes"] + mouth + teeth) + 0.8 * face * (np.abs(y) > 0.86)))[:, None]
        rgb += (mouth * alive * (0.18 + 0.6 * gape))[:, None] * c["gum"]
        rgb += (np.minimum(1, teeth) * alive * (0.75 + 0.25 * gape))[:, None] * c["bone"]
        lid = y < 1.02 - 0.16 * (1 - gape)
        rgb += (st["eyes"] * lid * alive * (0.75 + 0.25 * st["snap"]))[:, None] * c["eye"]
    np.minimum(rgb, 1, out=rgb)
