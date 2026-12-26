"""A cut onion stands at the crowd's feet, its rings arching up the frame one inside another.

Every beat the outermost skin splits: the left half slides off, then the right, up the front posts and away
over the back. The skins go from papery copper to violet to wet white as the song asks its question again. The
voice is a wet line climbing both front posts that closes over the top on the high notes. In a breakdown the
rings blur like stinging eyes and layer after layer goes, until only a small heart glows at the bottom. The drop
takes that off too, and what comes out is clean white light. Later drops cut two onions, then hang one from the top.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Tell Me Why - MEDUZA Extended Remix", "artist": "Supermode/MEDUZA", "bpm": 126.0, "seconds": 508}
SWATCHES = {"copper": "#ff6a14", "paper": "#a83206", "violet": "#a312ff", "plum": "#4a0890", "wet": "#eaf4ff",
            "sap": "#c8ff70"}
FAR = 4.6  # metres from the root to the last skin
FINE = 100  # steps in a metre. An onion is only depth and side, so it's drawn once for each step


def setup(cube):
    x, y, z = np.asarray(cube.xyz, np.float32).T
    def rings(px, py, pz):
        return np.sqrt((x - px) ** 2 + (y - py) ** 2 + (z - pz) ** 2)
    def steps(d):
        return np.clip((d + 1) * FINE, 0, 6 * FINE - 1).astype(int) + (x < 0) * 6 * FINE
    one = rings(0, -1.3, 1.3)
    left, right = rings(-1.3, -1.3, 1.3), rings(1.3, -1.3, 1.3)
    hung = rings(0, 1.3, 1.3)
    return {"hero": Hero("voice", 300, 1200), "score": Score(), "at": Place(cube),
            "roots": [steps(v) for v in (one, np.minimum(left, right), hung, np.maximum(left, right) - 0.6)],
            "d": np.tile(np.arange(6 * FINE, dtype=np.float32) / FINE - 1, 2), "side": np.arange(12 * FINE) >= 6 * FINE,
            "x": x, "y": y, "z": z, "wide": np.abs(x),
            "posts": (z > 1.0) & (np.abs(x) > 1.05), "lid": (z > 1.0) & (y > 1.1), "skins": [], "count": 0, "cap": FAR, "heart": 0.0,
            "climb": 0.3, "cut": 9.0, "lean": 1.0, "breath": 0.0, "clock": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["skins"].clear()
        st["cap"] = FAR
    alive = min(1.0, 3 * f.energy)
    live = max(s.drive, 0.6 * min(1.0, 1.4 * ear.rumble))
    calm = 1 - live
    st["breath"] += beats
    st["clock"] += beats

    # Which onion is on the board
    if s.drops == 0:
        cut = 0
    elif s.storm > 0.6:
        cut = (s.scene + s.drops - 1) % 4
    else:
        cut = (0, 1, 2)[(s.drops + s.ear.beats // 64) % 3]
    where = st["roots"][cut]
    d, side = st["d"], st["side"]
    onion = np.zeros((len(d), 3), np.float32)

    # How far down it's been peeled: layers go as the drop gets close
    goal = FAR
    if s.togo < 16 and s.since > 8:
        goal = 0.55 + (FAR - 0.55) * (s.togo / 16) ** 1.3
    elif s.calm > 8:
        goal = 3.3 + 0.5 * np.cos(st["breath"] / 8 * np.pi)
    st["cap"] += (goal - st["cap"]) * (1 - np.exp(-beats / (0.15 if s.since < 2 else 0.8)))
    cap = st["cap"]
    kept = np.clip((cap - d) / 0.05, 0, 1)

    # Layer by layer: copper, violet, wet white
    if s.storm > 0.6:
        outer, inner, deep = c["wet"], c["violet"], c["plum"]
        if s.scene % 2:
            outer, inner, deep = c["wet"], c["copper"], c["plum"]
    elif s.drops % 2:
        outer, inner, deep = c["violet"], c["copper"], c["plum"]
    else:
        outer, inner, deep = c["copper"], c["violet"], c["paper"]

    # The rings of the onion itself, still and dim. Tears blur them when it's calm
    ring = np.abs((d / 0.95 + 0.05 * np.sin(st["breath"] * 0.8)) % 1.0 - 0.5) * 2
    soft = 0.05 + 0.25 * calm
    ring = np.clip((ring - 0.72) / soft, 0, 1)
    glow = 0.75 * calm * alive  # while the beat is on, only the moving skins show
    onion += (ring * kept * glow)[:, None] * deep

    # A skin comes off: the left half, then the right
    busy = live > 0.4
    if ear.beat and (busy or ear.beats % 2 == 0) or s.drop or st["clock"] > 2.5:
        st["clock"] = 0.0
        st["count"] += 1
        st["skins"] = st["skins"][-3:] + [[0.0, st["count"]]]
    pace = (1.0 + .08 * ear.thump) if busy else 0.6
    for skin in st["skins"]:
        skin[0] += beats * pace
        age, n = skin
        first = side if (n + ear.beats // 8) % 2 else ~side
        r = 0.35 + 1.15 * np.where(first, age, np.maximum(0.0, age - (.52 - .26 * ear.air)))
        thick = 0.28 + 0.08 * s.storm + .045 * ear.air
        gap = r - d
        body = np.clip(gap / 0.04, 0, 1) * np.clip((thick - gap) / (0.05 + 0.3 * calm), 0, 1)
        lip = np.clip(1 - np.abs(gap - 0.05) / 0.05, 0, 1)
        fade = np.clip(1.2 - age / 4, 0, 1) * alive * (0.45 + 0.55 * live) * kept
        onion += (body * fade * 0.95)[:, None] * (outer if n % 2 else inner)
        onion += (lip * fade * 0.25)[:, None] * c["wet"]
    st["skins"] = [k for k in st["skins"] if k[0] < 5.5]

    # The heart beats with the kick and swells with the bass
    st["heart"] = 0.25 + 0.40 * ear.thump * live + 0.25 * ear.rumble
    heart = np.clip((st["heart"] - d) / 0.04, 0, 1)
    onion += (heart * alive * (0.5 + 0.5 * live))[:, None] * (c["wet"] if s.storm > 0.6 else c["sap"])

    # The last layer comes off and there's only light in it
    if s.since < 4:
        r = 1.1 + 2.6 * s.since
        # Break the white shell into two coloured skins with a dark cut between them.
        back = max(0.0, r - 1.04 - .24 * ear.thump)
        flood = np.clip((r - d) / 0.05, 0, 1) * np.clip((d - back) / 0.05, 0, 1)
        onion *= 1 - 0.8 * flood[:, None]
        onion += (flood * (.91 - .05 * s.since))[:, None] * c["wet"]
        onion += ((d < back - .21) & (d > back - .63))[:, None] * c["violet"] * .78
    rgb += onion.take(where, axis=0)

    # The snare is the knife: a slanted cut across the front, leaning the other way each time
    st["cut"] += beats
    if ear.snap and live > 0.5 and st["cut"] > 0.9:
        st["cut"], st["lean"] = 0.0, -st["lean"]
    if st["cut"] < 0.7 and s.togo > 4:
        line = np.abs(st["y"] - st["lean"] * 0.75 * st["x"] + 0.2 * st["lean"])
        blade = np.clip((0.17 - line) / 0.04, 0, 1) * (1 - st["cut"] / 0.7) * live
        rgb += (blade * 0.9)[:, None] * c["sap"]

    rgb *= s.light

    # The question: a wet line climbs both front posts and closes over the top
    st["climb"] += (0.15 + 1.0 * h.pitch - st["climb"]) * (1 - np.exp(-beats / 0.25))
    reach = -1.3 + 2.6 * min(1.0, st["climb"] + 0.15)
    rise = np.clip(1.3 - np.abs(st["y"] - reach) / 0.32, 0, 1) * st["posts"]
    lid = st["lid"] & (st["wide"] > 1.3 * (1 - np.clip((st["climb"] - 0.45) * 2, 0, 1)))
    voice = np.maximum(rise, lid) * h.level * h.shine * min(1.0, 0.25 + s.togo / 8) * s.hero_light * alive
    rgb *= 1 - 0.7 * voice[:, None]
    rgb += voice[:, None] * (0.35 * c["violet"] + 0.75 * c["wet"] if s.storm < 0.6 else c["sap"])
