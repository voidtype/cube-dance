"""A gold chain, link by link: a few big links hung in a slack curve from the two top corners at the front, down one
post, along the floor and up the other, and the whole curve swings from side to side with the bass. Each piano note
sends a glint from its lowest point up both sides. Every eight bars the scene changes: the chain alone; the singer
alone, a plum velvet bar that opens along the top from the middle and hangs lower on every kick; or one large gold
medallion turning in the front, so wide that it touches the posts only when it faces you. On the hook the chain
snaps. The links fall down the posts and leave black, then a diamond-white medallion opens from the bottom centre
until it fills the front, and from there to the end it's all cut stone, turning, never gold."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "No Diggity", "artist": "Blackstreet, Dr. Dre, Queen Pen", "bpm": 177.3, "seconds": 304}
SWATCHES = {"gold": "#ffa812", "bronze": "#b03c00", "plum": "#8a10d0", "diamond": "#e4f4ff", "ice": "#3f8cff"}
INKS = ("gold", "bronze", "plum", "diamond", "ice")
# Corner numbers: 4 is right, 2 is top, 1 is front. Each chain hangs hook, floor, floor, hook.
CHAINS = ((3, 1, 5, 7), (6, 4, 0, 2))  # front and back


def setup(cube):
    place = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (place.x, place.y, place.z))
    # Where each light is along its chain, in edges from the lowest point: -1.5 at one hook, 1.5 at the other
    pos, hung = np.full(cube.n, 9.0, np.float32), np.zeros(cube.n, np.float32)
    for k in (1, 0):
        for leg in (0, 2, 1):
            idx, gone = cube.route(CHAINS[k][leg], CHAINS[k][leg + 1])
            if leg == 1:  # corner pieces stay with the posts, so the links run on round the bend
                keep = ~cube.corners[idx]
                idx, gone = idx[keep], gone[keep]
            pos[idx], hung[idx] = leg + gone - 1.5, (1.0, 0.5)[k]
    front, back = z > 0.74, z < -0.74
    big = np.sort(np.abs(np.stack((x, y, z), 1)), axis=1)
    hook = np.where(place.corner & (y > 0), np.where(front, 1.0, 0.3), 0.0).astype(np.float32)
    return {"hero": Hero("stab", 150, 900), "voice": Hero("voice", 350, 1400), "score": Score(), "x": x, "y": y,
            "pos": pos, "hung": hung, "hook": hook, "core": ((big[:, 1] > 0.9) | place.corner).astype(np.float32),
            "front": front.astype(np.float32), "back": back.astype(np.float32),
            # the velvet runs out from the middle of the front, round the corners and along the sides
            "velvet": np.where(y > 0.74, np.abs(x) + np.clip(0.97 - z, 0, 2), 9.0).astype(np.float32),
            "post": place.post.astype(np.float32), "angle": (np.arctan2(x, y) / TAU).astype(np.float32),
            "open": np.hypot(x, y + 1.0).astype(np.float32), "swing": 0.0, "turn": 0.0, "glints": [], "thud": 0.0,
            "spark": 0.0, "bass": 0.0, "count": 0, "cut": False, "gone": 99.0, "look": np.array([1.0, 0.0, 0.0])}


def render(f, rgb):
    st, c = f.state, f.colour
    h, voice = st["hero"], st["voice"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span * 0.5  # the deck counts this song at double time
    voice.hear(f.audio, ear, f.dt, s.span)
    if f.discontinuity:
        st["glints"].clear()
        st.update(count=0, thud=0.0, spark=0.0, bass=0.0, cut=False, gone=99.0)
    alive, drive = float(min(1.0, 3 * f.energy)), s.drive
    hush = float(np.clip(s.togo / 16, 0, 1)) if s.togo < 90 else 1.0  # the lights go down before the hook
    x, y = st["x"], st["y"]
    ink = np.zeros((len(INKS), len(x)), np.float32)
    gold, bronze, plum, white, ice = ink

    # --- what moves ------------------------------------------------------------------------
    st["swing"] += beats * np.pi / 2
    if ear.beat:
        st["count"] += 1
        quarter = np.pi / 4  # keep the ends of the swing on the beat
        st["swing"] += 0.25 * (round(st["swing"] / quarter) * quarter - st["swing"])
    st["thud"] = 1.0 if ear.kick else st["thud"] * float(np.exp(-beats / 0.3))
    st["spark"] = 1.0 if ear.snap and st["spark"] < 0.3 else st["spark"] * float(np.exp(-beats / 0.28))
    st["bass"] += (max(ear.rumble, 0.6 * st["thud"]) - st["bass"]) * (1 - float(np.exp(-beats / 0.5)))
    st["turn"] += beats * np.pi * 0.35 + 0.5 * h.note
    if h.note and (not st["glints"] or st["glints"][-1] > 0.3):
        st["glints"] = st["glints"][-2:] + [0.0]
    st["glints"] = [g + beats / 0.8 for g in st["glints"] if g < 2.0]  # up to the hooks in under two beats
    thud, sparkle, face = st["thud"], st["spark"], float(np.cos(st["turn"]))

    # The chain can only snap once. If the deck says the hook has been and gone, it's stone already.
    song = f.track
    if not st["cut"]:
        if s.drop:
            st["cut"], st["gone"] = True, 0.0
        elif song and song.phrases and song.elapsed is not None:
            st["cut"] = any(p.kind == "chorus" and p.time < song.elapsed - 1.5 for p in song.phrases)
    st["gone"] += beats

    if not st["cut"]:
        # --- before the hook: one thing at a time, eight bars each
        want = np.eye(3)[st["count"] // 64 % 3]
        st["look"] += (want - st["look"]) * (1 - np.exp(-beats / 0.25))
        chain, singer, coin = (float(v) for v in st["look"])
        if chain > 0.02:  # fixed at both hooks, so only the slack swings
            pos = st["pos"]
            sway = float(np.sin(st["swing"]) * (0.10 + 0.55 * st["bass"]))
            along = pos - sway * np.clip(1 - np.square(pos / 1.5), 0, 1)
            link = (along + 0.225) / 0.45
            odd = np.floor(link) % 2
            off = np.abs(link % 1.0 - 0.5)
            on = np.clip((0.43 - off) * 22, 0, 1) * st["hung"] * (pos < 2)
            glow = chain * alive * (0.45 + 0.25 * drive + 0.45 * thud)
            gold += on * (1 - odd) * glow                        # a link seen flat, on every strip
            gold += on * odd * st["core"] * glow * 0.35           # the next edge on, on the outer strips alone
            bronze += on * odd * st["core"] * glow * 1.2
            for g in st["glints"]:
                ray = np.clip(1.6 - np.abs(np.abs(along) - g) * 11, 0, 1) * (1 - 0.35 * g)
                white += on * ray * chain * alive * 0.9
            white += st["hook"] * sparkle * chain * alive * 1.1
        if singer > 0.02:  # nothing but velvet: wide as the voice, hanging lower with each kick
            wide = 0.70 + 2.2 * voice.level
            swag = 0.74 - 1.2 * thud
            bar = np.clip((wide - st["velvet"]) * 10, 0, 1)
            hang = (y > swag) * st["post"] * st["front"] * (wide > 1.0)
            plum += np.maximum(bar, hang) * singer * alive * (0.55 + 0.55 * voice.level)
            hem = np.clip(1.5 - np.abs(st["velvet"] - wide) * 11, 0, 1) + hang * np.clip(1.5 - np.abs(y - swag) * 14, 0, 1)
            white += hem * singer * alive * (0.35 + 0.65 * sparkle)
        if coin > 0.02:  # one large medallion, and its fainter back on the far side a quarter turn later
            for side, width, much in ((st["front"], abs(face), 1.0), (st["back"], abs(float(np.sin(st["turn"]))), 0.5)):
                size = 1.20 + 0.22 * thud
                d = np.hypot(x / max(width, 0.10), y) / size
                disc = np.clip((1 - d) * 16, 0, 1) * side
                rim = np.clip(1.5 - np.abs(d - 0.97) * 16, 0, 1) * side
                gold += disc * coin * alive * much * (0.95 if face > 0 else 0.45)
                bronze += disc * coin * alive * much * (0.15 if face > 0 else 0.8)
                white += rim * coin * alive * much * (0.35 + 0.65 * max(h.level, sparkle))
    else:
        # --- the chain snaps: links drop off both posts, a black beat, then the stone opens from the floor
        gone = st["gone"]
        opened = float(np.clip((gone - 0.9) / 1.4, 0, 1))
        if gone < 1.3:
            fall = 3.2 * gone * gone
            link = (y + fall) / 0.42
            on = (np.abs(link % 1.0 - 0.5) < 0.36) & (y + fall < 1.05)
            gold += on * st["post"] * (st["front"] + 0.4) * alive
            white += np.clip(1.5 - np.abs(gone - 0.1) * 8, 0, 1) * st["hook"]  # the snap itself, at the hooks
        reach = 2.45 * opened
        stone = np.clip((reach - st["open"]) * 9, 0, 1) * st["front"]
        lip = np.clip(1.5 - np.abs(reach - st["open"]) * 7, 0, 1) * st["front"] * (0 < opened < 1)
        look = s.scene % 3
        spin = st["turn"] / TAU
        if look == 0 or gone < 16:    # cut faces wheeling round, hard light and shade
            cut = (st["angle"] * 6 + spin * 2) % 1.0
            bright = np.where(cut < 0.5, 1.0, 0.10 + 0.22 * thud)
        elif look == 1:               # the stone turns over like the coin did
            d = np.hypot(x / max(abs(face), 0.10), y) / (1.22 + 0.25 * thud)
            bright = np.where(d < 1, 1.0, 0.16) + 0.6 * np.clip(1.5 - np.abs(d - 1) * 12, 0, 1)
        else:                         # a lozenge that springs open on each kick
            d = np.abs(x) + np.abs(y)
            edge = 1.15 + 0.85 * thud
            bright = np.where(d < edge, 1.0, 0.16) + 0.6 * np.clip(1.5 - np.abs(d - edge) * 10, 0, 1)
        white += stone * np.clip(bright - 0.2, 0, 1.1) * alive * (0.80 + 0.30 * max(voice.level, thud))
        ice += stone * np.clip(1.0 - bright, 0, 1) * alive * (0.55 + 0.4 * h.level)
        white += lip * alive
        for g in st["glints"]:        # the piano still runs up both sides, as light inside the stone
            white += stone * np.clip(1.5 - np.abs(st["open"] - 1.15 * g) * 7, 0, 1) * 0.7 * alive
        white += st["hook"] * sparkle * opened * alive

    rgb += ink.T @ np.stack([c[k] for k in INKS]).astype(np.float32)
    rgb *= float(max(s.light, 0.25 * s.hero_light)) * (0.6 + 0.4 * hush)
