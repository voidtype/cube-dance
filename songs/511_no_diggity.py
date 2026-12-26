"""A gold chain, link by link. It's hung from the two top corners at the front, down one post, along the floor and
up the other, and the whole length slides as it swings with the beat. A heavy medallion rides the lowest point,
turning over. Each piano note sends a glint from the medallion up both sides to the hooks. The singer lights a
plum velvet bar across the top, from the middle out, and the snare makes the hooks sparkle. Every eight bars the
chain is hung another way. On the hook the medallions flip to diamond white, there's one on every side, and the
brightest hops from corner pair to corner pair."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "No Diggity", "artist": "Blackstreet, Dr. Dre, Queen Pen", "bpm": 177.3, "seconds": 304}
SWATCHES = {"gold": "#ffa812", "bronze": "#b03c00", "plum": "#8a10d0", "diamond": "#e4f4ff"}
# Corner numbers: 4 is right, 2 is top, 1 is front. Front, right, back, left: each chain hangs hook, floor, floor, hook.
CHAINS = ((3, 1, 5, 7), (7, 5, 4, 6), (6, 4, 0, 2), (2, 0, 1, 3))


def setup(cube):
    place = Place(cube)
    # Where each light is along its chain, in edges from the lowest point: -1.5 at one hook, 1.5 at the other
    pos, face = np.zeros(cube.n, np.float32), np.full(cube.n, -1)
    for k in (1, 3, 2, 0):  # the front goes last, so it owns its posts
        for leg in (0, 2, 1):
            if k in (1, 3) and leg != 1:
                continue
            idx, gone = cube.route(CHAINS[k][leg], CHAINS[k][leg + 1])
            if leg == 1:  # corner pieces stay with the posts, so the links run on round the bend
                keep = ~cube.corners[idx]
                idx, gone = idx[keep], gone[keep]
            pos[idx], face[idx] = leg + gone - 1.5, k
    top = (place.y > 0.75) & ~place.post & ~place.corner
    hook = np.where(place.corner & (place.y > 0), np.where(place.z > 0, 1.0, 0.3), 0.0).astype(np.float32)
    return {"hero": Hero("stab", 150, 900), "voice": Hero("voice", 350, 1400), "score": Score(), "at": place,
            "pos": pos, "face": face, "on": (face >= 0).astype(np.float32), "hook": hook,
            "velvet": (top & (place.z > 0.75)).astype(np.float32), "cornice": top.astype(np.float32),
            "paint": np.zeros((4, 3), np.float32), "swing": 0.0, "turn": 0.0, "glints": [], "thud": 0.0,
            "spark": 0.0, "lit": np.array([1.0, 0.0, 0.5, 0.0, 0.0], np.float32), "count": 0, "diamond": 0.0}


def render(f, rgb):
    st, c, at = f.state, f.colour, f.state["at"]
    h, voice = st["hero"], st["voice"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span * 0.5  # the deck counts this song at double time
    voice.hear(f.audio, ear, f.dt, s.span)
    if f.discontinuity:
        st["glints"].clear()
        st.update(count=0, thud=0.0, spark=0.0, diamond=0.0)
    alive, drive, storm = min(1.0, 3 * f.energy), s.drive, s.storm
    hush = float(np.clip(s.togo / 16, 0, 1)) if s.togo < 90 else 1.0  # the lights go down before the hook

    # --- what moves ------------------------------------------------------------------------
    st["swing"] += beats * np.pi / 2
    if ear.beat:
        st["count"] += 1
        quarter = np.pi / 4  # keep the ends of the swing on the beat
        st["swing"] += 0.25 * (round(st["swing"] / quarter) * quarter - st["swing"])
    st["thud"] = 1.0 if ear.kick else st["thud"] * float(np.exp(-beats / 0.3))
    st["spark"] = 1.0 if ear.snap and st["spark"] < 0.3 else st["spark"] * float(np.exp(-beats / 0.28))
    st["turn"] += beats * np.pi * (0.35 + 0.65 * storm) + 0.9 * h.note
    st["diamond"] += (storm - st["diamond"]) * (1 - np.exp(-beats / 0.3))
    ice = float(st["diamond"])
    if h.note and (not st["glints"] or st["glints"][-1] > 0.3):
        st["glints"] = st["glints"][-2:] + [0.0]
    st["glints"] = [g + beats / 0.8 for g in st["glints"] if g < 2.0]  # up to the hooks in under two beats

    # Which chains are out: front, right, back, left. The front one never leaves.
    look = st["count"] // 64 % 3
    want = np.array([(1.0, 0.0, 0.55, 0.0, 0.0), (1.0, 0.75, 0.0, 0.75, 0.0), (1.0, 0.0, 0.0, 0.0, 0.0)][look])
    if storm > 0.4:
        hop = st["count"] // 4 % 4
        want = np.array([0.85, 0.5, 0.5, 0.5, 0.0])
        want[hop] = 1.25
    st["lit"] += ((want * (0.4 + 0.6 * hush)) - st["lit"]) * (1 - np.exp(-beats / 0.12))
    chain = st["lit"].astype(np.float32)[st["face"]] * st["on"]

    # --- the chain -------------------------------------------------------------------------
    gold, bronze, plum, white = (np.zeros(at.n, np.float32) for _ in range(4))
    sway = float(np.sin(st["swing"]) * (0.14 + 0.16 * drive + 0.05 * storm))
    along = st["pos"] - sway
    link = (along * 5.0) % 1.0  # one link seen flat, the next one edge on
    flat, thin = np.clip(9 * (0.17 - np.abs(link - 0.27)), 0, 1), np.clip(14 * (0.06 - np.abs(link - 0.77)), 0, 1)
    glow = alive * (0.42 + 0.3 * drive + 0.15 * ear.rumble)
    gold += chain * flat * glow
    bronze += chain * thin * (glow + 0.3)
    away = np.abs(along)
    for g in st["glints"]:
        ray = np.clip(1.8 - np.abs(away - g) * 22, 0, 1) * (1 - 0.35 * g)
        white += chain * ray * alive * (0.75 + 0.35 * ice)

    # --- the medallion: a coin turning over, so it narrows to its rim and opens again ----------------
    face = float(np.cos(st["turn"]))
    size = (0.19 + 0.10 * st["thud"] + 0.09 * ice) * (0.35 + 0.65 * abs(face))
    coin = np.clip((size - away) * 25, 0, 1) * chain
    rim = np.clip(1.6 - np.abs(away - size) * 30, 0, 1) * chain
    front_up = face > 0
    gold += coin * alive * (1.0 if front_up else 0.35) * (1 - 0.8 * ice)
    bronze += coin * alive * (0.2 if front_up else 0.9) * (1 - ice)
    white += (rim * (0.7 + 0.5 * h.level) + coin * ice * (1.1 if front_up else 0.55)) * alive

    # --- the singer's velvet, and the hooks -------------------------------------------------------------
    span = 0.05 + 0.85 * voice.level
    bar = np.clip((span - np.abs(at.x)) * 12, 0, 1) * st["velvet"]
    plum += bar * alive * (0.35 + 0.65 * voice.level) * (0.45 + 0.55 * hush)
    if ice > 0.02:  # on the hook the velvet goes right round
        dash = np.sin(np.pi * 3 * (at.x + at.z) - 2 * st["swing"]) > 0
        plum += st["cornice"] * (1 - bar) * dash * ice * 0.9
    white += st["hook"] * st["spark"] * alive * 1.2 * (0.35 + 0.65 * hush)
    gold += st["hook"] * 0.22 * alive

    st["paint"][:] = c["gold"], c["bronze"], c["plum"], c["diamond"]
    rgb += np.stack((gold, bronze, plum, white), 1) @ st["paint"]
    rgb *= float(max(s.light, 0.25 * s.hero_light)) * (0.6 + 0.4 * hush)
