"""The last runner in the marathon. The front face is the stadium seen from above, and its lamps are being
switched off a bank at a time, the top going black first, when one tired tangerine dot wobbles in and starts
her laps, leaving warm footprints on the dark track. At the drop someone sees her: every lamp runs back on from
where she is, and from then on banks of floodlight clunk on just ahead of her feet and go out behind her, while
the stands down the sides answer the snare. Later she gets pacers, then whole sides of the ground light up to
meet her, then a wave goes round the crowd. With every drop the cold lamps turn warmer, until they're gold and she's home."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Hope", "artist": "Alex Metric/Oliver", "bpm": 125.0, "seconds": 278}
SWATCHES = {"flood": "#cfe4ff", "tangerine": "#ff6a08", "brick": "#a81c10", "gold": "#ffb63a", "dusk": "#16246e"}
SIDE = 4            # lamp banks along one side
RING = 4 * SIDE     # and round the whole track


def setup(cube):
    at = Place(cube)
    m = np.maximum(np.maximum(np.abs(at.x), np.abs(at.y)), 1e-3)
    a, b = np.clip((at.x / m + 1) / 2, 0, 1), np.clip((at.y / m + 1) / 2, 0, 1)
    # once round the square: along the bottom to the right, up, back along the top, down
    u = np.select([at.y <= -m + 1e-4, at.x >= m - 1e-4, at.y >= m - 1e-4], [a, 1 + b, 3 - a], 4 - b) / 4 % 1.0
    front, back = at.z > 0.6, at.z < -0.6
    ring = (u * RING).astype(int) % RING
    deep = np.clip((0.6 - at.z) / 1.2 * SIDE, 0, SIDE - 0.01)
    bend = np.round(u * 4).astype(int) % 4
    cell = np.where(front, ring, np.where(back, 2 * RING + ring, RING + bend * SIDE + deep.astype(int)))
    part = np.where(front | back, u * RING % 1.0, deep % 1.0)
    lamp = (np.abs(part - 0.5) < 0.41).astype(np.float32)
    # the order the caretaker switches them off in: top first, then the stands, the floor last
    where = np.array([[at.x[cell == c].mean(), at.y[cell == c].mean(), at.z[cell == c].mean()] if (cell == c).any()
                      else [0, 0, 0] for c in range(3 * RING)])
    rank = np.argsort(np.argsort(-where[:, 1] * 10 + where[:, 2] * 2 + where[:, 0] - 99 * (np.arange(3 * RING) >= 2 * RING)))
    return {"hero": Hero("stab", 300, 2000), "score": Score(), "at": at, "u": u.astype(np.float32), "cell": cell,
            "lamp": lamp, "front": front, "reach": np.where(front, 1.0, np.where(back, 0.0, 0.7)).astype(np.float32),
            "rank": rank, "print": (u * 48).astype(int) % 48, "heat": np.zeros(48), "bank": np.zeros(3 * RING),
            "run": 0.02, "laps": 0.0, "lunge": 0.0, "step": 0, "wave": 0.0, "stands": 0, "burst": 9.0, "from": 0.0}


def gap(a, b):
    """How far apart two places on the track are, the short way round."""
    return np.abs((a - b + 0.5) % 1.0 - 0.5)


def render(f, rgb):
    st, c = f.state, f.colour
    h, at, u, bank = st["hero"], st["at"], st["u"], st["bank"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        bank[:] = 0
        st["heat"][:] = 0
        st.update(laps=0.0, burst=9.0, lunge=0.0)
    alive = min(1.0, 3 * f.energy)
    busy = max(s.drive, s.storm)
    scene = s.scene % 4 if s.drops else 0
    warm = min(1.0, max(0, s.drops - 1) / 2)    # every drop is nearer home
    home = warm > 0.6
    lamps = c["flood"] + (c["gold"] - c["flood"]) * warm

    # --- she runs: slow laps in the dark, twice as fast with the lights on. Every chord is a lunge
    if h.note:
        st["lunge"] = 1.0
    st["lunge"] *= np.exp(-beats / 0.4)
    go = beats * ((0.045 + 0.065 * busy) + 0.10 * st["lunge"] * (0.4 + 0.6 * busy))
    st["run"] = (st["run"] + go) % 1.0
    st["laps"] = 0.0 if busy > 0.6 else st["laps"] + go
    tired = (1 - busy) * np.exp(-st["laps"] / 1.5)
    head = (st["run"] + 0.022 * tired * np.sin(2.6 * st["laps"] * 48)) % 1.0
    many = 3 if busy > 0.5 and scene == 1 else 2 if busy > 0.5 and home and scene in (0, 2) else 1
    heads = (head + np.arange(many) / many) % 1.0

    # --- the lamps
    if s.drop:
        st["burst"], st["from"] = 0.0, head
    st["burst"] = min(99.0, st["burst"] + beats)
    np.maximum(bank - beats, 0, out=bank)   # beats each bank still has to burn
    hold = (2.0, 0.8, 0.3, 1.4)[scene]
    if busy > 0.5:
        if scene == 2:      # the whole side she's coming to, and the one across the ground
            for one in heads:
                side = int((one + 0.10) * 4) % 4
                bank[side * SIDE:(side + 1) * SIDE] = hold
                far = 2 * RING + (side + 2) % 4 * SIDE
                bank[far:far + SIDE] = hold
        else:
            for one in heads:
                k = int(one * RING)
                bank[(k + 1) % RING] = bank[(k + 2) % RING] = hold
        if ear.snap:        # the stands down each side, two corners at a time
            st["stands"] += 1
            for q in (st["stands"] % 2, st["stands"] % 2 + 2):
                bank[RING + q * SIDE:RING + (q + 1) * SIDE] = 0.8
        if ear.beat:        # and somebody at the far end
            k = 2 * RING + (st["stands"] * 5 + ear.beats * 3) % RING
            bank[k:k + 2] = 0.9
    lit = np.minimum(bank * 2.5, 1)
    if busy < 0.6:          # the caretaker: four banks every two beats, and the last few stay on a while
        left = st["rank"] >= RING + 9 + 3 * int(s.calm / 2)
        lit = np.maximum(lit, 0.42 * left * (1 - busy))
    glow = lit[st["cell"]] * st["lamp"]
    if st["burst"] < 10:    # someone's seen her: the lamps run back on both ways from her feet
        reach = np.clip((st["burst"] * 0.42 - gap(u, st["from"]) - 0.25 * (1 - at.z) / 2) * 40, 0, 1)
        glow = np.maximum(glow, reach * st["lamp"] * (at.z > -0.6) * np.clip((5.5 - st["burst"]) / 2, 0, 1) * (0.9 if home else 0.75))
    if busy > 0.3 and scene == 3:   # the crowd's wave, side to side across the ground
        st["wave"] += beats / 4
        crest = np.abs((at.x * 0.5 + 0.25 * at.z - st["wave"] + 0.5) % 1.0 - 0.5)
        glow = np.maximum(glow, (crest < 0.15) * (at.y > -0.8) * st["lamp"] * 0.8 * busy)
    punch = 1 - busy * 0.45 * (1 - ear.thump)
    rgb += lamps * (glow * alive * punch)[:, None]
    # the track itself, brick red, heaves with the bass
    ground = (at.y < -0.8) * (0.1 + 0.5 * ear.rumble) * busy * (1 - np.minimum(glow * 3, 1))
    rgb += c["brick"] * (ground * alive)[:, None]
    rgb += c["dusk"] * (st["front"] * (1 - busy) * 0.11 * alive)[:, None]

    rgb *= s.light * (1 - 0.25 * h.shine * busy)
    # --- her footprints, and her
    st["heat"] *= np.exp(-beats / (2.6 if busy < 0.5 else 0.7))
    for one in heads:
        st["heat"][int(one * 48) % 48] = 1.0
    tread = st["heat"][st["print"]] * (0.35 + 0.65 * (st["print"] % 2 == 0)) * st["reach"]
    near = np.min([gap(u, one) for one in heads], axis=0)
    body = np.clip((0.032 + 0.012 * st["lunge"] - near) * 120, 0, 1) * st["reach"]
    halo = np.clip(1 - near / (0.07 + 0.05 * st["lunge"]), 0, 1) * st["reach"]
    show = s.hero_light * max(0.25, alive)
    clear = near < 0.075    # a gap of dark round her, so she's never lost among the lamps
    rgb *= (1 - np.maximum(clear * st["reach"], 0.5 * tread) * min(1.0, 2 * show))[:, None]
    rgb += c["tangerine"] * (np.maximum(np.maximum(0.45 * tread, 0.30 * halo), body) * show)[:, None]
    rgb += c["flood"] * (body * 0.15 * st["lunge"] * show)[:, None]
