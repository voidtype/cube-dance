"""Finger waves. The cube is a head of hair: parted in the middle of the top rail, combed out to both
sides, down the posts and curling in along the floor. It starts as thin straight chestnut strands, and a
cool silver clamp works its way down, leaving an S that snakes from one side of each post to the other.
The drop pulls every clip: the lot falls at once, overshoots and bounces. Then a copper gloss runs from
the parting to the tips on each kick, the snare snaps silver clips on and flips every S to its mirror image,
and the scenes restyle it: loose waves, tight pin curls, a two-strand plait. Vocal notes shine on the crests.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Her Waves VIP ", "artist": "Halogenix", "bpm": 172.0, "seconds": 206}
SWATCHES = {"chestnut": "#a03008", "copper": "#ff5a10", "honey": "#ffc478", "silver": "#c4dcff"}


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1)
    axis = np.abs(p).argmin(axis=1)                  # which way this edge runs: 0 across, 1 a post, 2 back
    lat = np.zeros(cube.n, np.float32)               # -1 to 1 from one side of the edge to the other
    for e in range(12):
        m = at.edge == e
        v = np.where(axis[m] == 1, p[m, 0], p[m, 1])
        lo, hi = v.min(), v.max()
        lat[m] = (v - lo) / (hi - lo + 1e-6) * 2 - 1
    lat = np.where(at.x > 0, lat, np.where(axis == 1, -lat, lat))   # the two sides are combed as mirror images
    side = np.where(axis == 0, np.abs(at.x), np.abs(at.z))
    # How far along the hair: 0 the parting, 1 the top of a post, 3 its foot, 4 the tips on the floor
    d = np.where(axis == 1, 2 - at.y, np.where(at.y > 0, side, 4 - side))
    return {"hero": Hero("voice", 400, 900), "score": Score(), "at": at, "lat": lat.astype(np.float32),
            "d": d.astype(np.float32), "near": (0.68 + 0.32 * at.z).astype(np.float32),
            "run": 0.0, "set": 0.0, "press": 0.0, "flip": 1.0, "way": 1.0, "k": 4.6, "gloss": [], "snap": 0.0,
            "shine": 0.0, "ring": 0.5, "bars": 0.0, "curl": 0.0, "plait": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt, d, lat = s.ear, f.dt, st["d"], st["lat"]
    beats = dt / s.span
    if f.discontinuity:
        st["gloss"].clear()
        st["set"] = st["bars"] = 0.0
    alive = min(1.0, 5 * f.energy)
    busy = float(np.clip(1.6 * s.drive - 0.4, 0, 1)) * (1.0 if s.drops else 0.35)
    soft = 1 - np.exp(-dt / 0.12)

    # --- setting: every two beats the clamp presses the next half wave in
    if busy < 0.5:
        st["bars"] += beats
        if st["bars"] >= 2:
            st["bars"] -= 2
            st["set"] = st["set"] + 0.34 if st["set"] < 4 else 0.0
            st["press"] = 1.0
    if s.drop:
        st["set"] = 9.0
        st["gloss"].clear()
        st["way"] = 1.0
    elif busy > 0.5:
        st["set"] = 9.0
    elif st["set"] > 5:
        st["set"] = 0.34                            # washed out, start again
    st["press"] *= np.exp(-beats / 0.9)

    # --- what the drums do
    if ear.kick and busy > 0.3:
        st["gloss"] = st["gloss"][-2:] + [0.0]
    if ear.snap and busy > 0.3 and st["snap"] < 0.3:
        st["snap"] = 1.0
        st["way"] = -st["way"]
    st["snap"] *= np.exp(-beats / 0.45)
    st["flip"] += (st["way"] - st["flip"]) * (1 - np.exp(-beats / 0.12))
    st["run"] += beats * (0.25 + 2.0 * busy + 0.8 * busy * ear.rumble)

    # --- the style. Long songs get restyled every eight bars
    style = (s.scene + max(0, s.drops - 1)) % 3 if busy > 0.5 else 0
    st["curl"] += ((style == 1) - st["curl"]) * soft
    st["plait"] += ((style == 2) - st["plait"]) * soft
    k = 4.6 + 4.4 * st["curl"]
    bounce = 1 + 0.9 * np.exp(-s.since / 3) * np.cos(np.pi * s.since) if s.since < 16 else 1.0
    crimped = np.clip((st["set"] - d) * 12, 0, 1)
    wave = np.sin(k * d - st["run"]).astype(np.float32)
    bend = wave * crimped * (0.85 * bounce * (st["flip"] * (1 - st["plait"]) + st["plait"]))
    thick = 0.22 + busy * (0.20 + 0.22 * ear.rumble)
    strand = np.clip((thick + 0.5 * (1 - crimped) - np.abs(lat - bend)) * 6 + 0.5, 0, 1)
    other = np.clip((thick - np.abs(lat + bend)) * 6 + 0.5, 0, 1) * crimped

    fall = np.clip((4.6 * s.since - d) * 5, 0, 1) if s.since < 2 else 1.0     # the drop reaches the tips in a beat
    crest = np.abs(wave) ** 2
    dip = 0.25 + 0.75 * crest * crimped + (1 - crimped) * (0.2 + 0.25 * np.sin(2.2 * d - 2.5 * st["run"]) ** 2)
    chestnut = strand * dip * (0.55 + 0.25 * busy) * fall + other * (busy * (0.3 + 0.5 * st["plait"]))
    copper = strand * crest * crimped * (0.25 + 0.65 * busy) * fall
    # the gloss, a wide sheen from the parting to the tips
    for i, g in enumerate(st["gloss"]):
        st["gloss"][i] = g = g + 2.6 * beats
        sheen = np.clip(1 - np.abs(d - g) / 0.55, 0, 1)
        copper += sheen * (0.35 + 0.65 * strand) * busy
    st["gloss"] = [g for g in st["gloss"] if g < 4.6]
    if s.since < 1.5:                               # the clips go: everything falls behind one bright edge
        copper += np.clip(1 - np.abs(d - 4.6 * s.since) / 0.7, 0, 1)

    # --- the clamps: hard silver jaws, one while setting, a row of them on each snare
    silver = np.zeros_like(d)
    if st["set"] < 5:
        jaw = np.abs(d - st["set"]) < 0.13
        silver += jaw * (0.25 + 0.75 * st["press"])
    row = np.abs((d + 0.5) % 1 - 0.5) < 0.12
    silver += row * st["snap"] * busy
    quiet = s.since > 16 and s.togo < 12
    if quiet:                                       # all the clips are in, waiting to be pulled
        silver += row * 0.35
    near = st["near"] * alive
    hold = 0.4 + 0.6 * float(np.clip((s.togo - 1) / 10, 0, 1))
    layers = np.stack((chestnut * near, copper * near, silver * near), 1) * (s.light * hold)
    # --- the voice: honey light sitting on the crests, each syllable a new shine
    if h.note:
        st["shine"] = 1.0
        st["ring"] = 1.0 + 2.0 * (1 - float(np.clip(h.pitch, 0, 1)))
    st["shine"] *= np.exp(-beats / 1.2)
    place = np.clip(1.3 - np.abs(d - st["ring"]) / 0.75, 0, 1)
    shine = place * strand * (0.35 + 0.65 * crest) * (0.75 * st["shine"] + 0.4 * h.level * h.shine) * near
    layers *= (1 - 0.6 * np.clip(shine, 0, 1))[:, None]
    layers = np.concatenate((layers, (shine * s.hero_light * hold)[:, None]), 1)
    rgb += (layers @ np.stack([c[n] for n in ("chestnut", "copper", "silver", "honey")])).astype(np.float32)
