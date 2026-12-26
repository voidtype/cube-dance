"""A speakeasy behind a bookcase. The front face is one tall wall hung on a centre pin. This side of it is
books: oxblood, tan and olive spines with dark gaps, shuffling on the kick. The other side is the bar: absinthe
green bottles with brass necks. As the wall turns, its two brass edges leave the posts and slide in along the
top and bottom rails, meet in the middle and open out again with the other side showing.

In the verses it only peeps: a snare nudges it ajar and green light leaks out down the sides, and every two bars
it dares a half turn and thinks better of it, twice as often once the secret is out. The singer is the brass lamp over the door. At the drop it spins
right round and flings the whole bar out down the depth of the cube; later it splits into saloon doors, then
twists so the top and bottom of the wall turn against each other.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "3836553_Swing_Break_feat__Kate_Mullins_Original_Mix", "artist": "", "bpm": 110.0, "seconds": 300}
SWATCHES = {"oxblood": "#a81c10", "tan": "#b0581a", "olive": "#5c4a10", "absinthe": "#3cff4a",
            "brass": "#ffb02e", "lamp": "#ffe2a0"}


class Side:
    """Some of the lights, with their places, so each part is only worked out where it shows."""

    def __init__(self, g, idx):
        self.idx = idx
        for name in ("x", "y", "z", "lane"):
            setattr(self, name, getattr(g, name)[idx].astype(np.float32))


def setup(cube):
    at, rng = Place(cube), cube.rng
    F, B = Side(at, np.flatnonzero(at.z > 0.76)), Side(at, np.flatnonzero(at.z <= 0.76))
    # Books of uneven width along the rails, and lying in piles up the posts
    along = np.where(np.abs(F.x) < np.abs(F.y), F.x, F.y + 5)
    marks = np.concatenate((np.cumsum(rng.uniform(0.10, 0.24, 14)) - 1.05, np.cumsum(rng.uniform(0.10, 0.24, 14)) + 3.95))
    F.book = np.searchsorted(marks, along)
    tone = np.array([(0, 1, 3, 2, 0, 3)[i % 6] for i in range(len(marks) + 1)])   # 3 is a gap on the shelf
    F.tone = tone[F.book]
    F.odd = (F.book % 2).astype(np.float32)
    cell = (along * 3.5) % 1.0
    F.bottle = (cell < 0.52).astype(np.float32)
    F.neck = ((cell >= 0.52) & (cell < 0.68)).astype(np.float32)
    return {"hero": Hero("voice"), "score": Score(), "at": at, "front": F, "back": B,
            "pos": 0.0, "thump": 0.0, "snap": 0.0, "turn": 0.0, "goal": 0.0, "peep": 0.0, "nod": 1.0,
            "full": 0.0, "fast": 0.0, "slow": 0.0, "peak": 0.05, "heard": 0.0, "found": 0, "since": 999.0, "fling": 0.0, "lamp": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    F, B, h = st["front"], st["back"], st["hero"]
    s = st["score"].follow(f, h)
    ear, span, drive = s.ear, s.span, s.drive
    if f.discontinuity:
        st.update(turn=0.0, goal=0.0, peep=0.0, full=0.0, found=0, since=999.0, fast=0.0, slow=0.0, heard=0.0)
    step = 0.0 if f.freeze else dt / span * (-1 if f.reverse else 1)
    was = int(np.floor(st["pos"]))
    st["pos"] += step
    st["pos"] += (((f.audio.beat - st["pos"]) + 0.5) % 1.0 - 0.5) * min(1.0, 8 * dt)
    pos = st["pos"]
    count = int(np.floor(pos))
    tick = count != was
    st["since"] = min(999.0, st["since"] + dt / span)
    # The band can also come in with no breakdown before it
    wave = f.audio.wave                      # true loudness: the usual level is evened out
    loud = float(np.sqrt(np.square(wave).mean())) if wave is not None and len(wave) else 0.2 * f.audio.level
    st["fast"] += (loud - st["fast"]) * (1 - np.exp(-dt / 1.0))
    st["slow"] += (loud - st["slow"]) * (1 - np.exp(-dt / 7.0))
    st["heard"] += dt
    usual = st["slow"] / (1 - np.exp(-st["heard"] / 7.0) + 1e-3)          # fair from the first second
    st["peak"] = max(st["fast"], st["peak"] * np.exp(-dt / 200), 0.05)
    roar = float(np.clip((st["fast"] / st["peak"] - 0.55) * 5, 0, 1))     # loud with a light kick is still loud
    push = max(drive, roar * (s.opened > 16))
    leap = ear.beat and s.opened > 16 and push > 0.6 and st["fast"] > 1.3 * usual and st["since"] > 32
    drop = s.drop or leap
    if drop:
        st["found"] += 1
        st["since"] = 0.0
    since = st["since"]
    alive = 1.0 if since < 4 else min(1.0, 3 * f.energy)
    st["full"] += ((1.0 if since < 4 else push) - st["full"]) * (1 - np.exp(-dt / (0.03 if since < 2 else 0.6)))
    full = st["full"]
    st["thump"] = 1.0 if ear.beat or drop else st["thump"] * np.exp(-dt / (0.35 * span))
    st["snap"] = 1.0 if ear.snap else st["snap"] * np.exp(-dt / (0.45 * span))
    out = st["found"] > 0 and full > 0.4 and since < 128      # the bar is out
    scene = int(since // 32) % 4 if out else -1
    known = 0.62 if st["found"] == 0 else 1.0                 # before the first drop the lights are low

    # --- the pin the wall turns on
    if out:
        kick = 0.55 + 0.9 * st["thump"]                       # each kick gives it another shove
        if scene == 0:
            st["goal"] += step * kick * np.pi / 2
        elif scene == 2:
            st["goal"] -= step * kick * np.pi / 2
        elif scene == 3 and tick:
            st["goal"] += np.pi / 2                           # a quarter turn a beat, with a swagger
        ease = 0.12 * span
    else:
        # half turns, and back again before anyone sees
        home = 2 * np.pi * np.floor(st["goal"] / (2 * np.pi) + 0.25)
        st["goal"] = home + np.pi * (full > 0.4 and (count % 4 in (2, 3) if st["found"] else count % 8 in (4, 5, 6)))
        ease = 0.30 * span
    st["turn"] += (st["goal"] - st["turn"]) * (1 - np.exp(-dt / ease))
    if ear.snap and full > 0.4:
        st["nod"] *= -1
        st["peep"] = 0.75
    st["peep"] *= np.exp(-dt / (0.5 * span))
    slow_peep = 0.55 * (1 - full) * (0.5 - 0.5 * np.cos(pos * np.pi / 8))   # drifting ajar in a breakdown
    turn = st["turn"] + (st["nod"] * st["peep"] if scene != 1 else 0.0) + slow_peep

    fr = np.zeros((len(F.idx), 3), np.float32)
    bk = np.zeros((len(B.idx), 3), np.float32)

    # --- how much of the front the wall covers, and which side of it shows
    if scene == 1:                                            # saloon doors, pushed on every kick
        w = 1.0 - 0.95 * abs(np.sin(pos * np.pi / 2))
        gap = np.abs(F.x) - (1.0 - w)
        shown = 1.0 if count % 4 < 2 else 0.0
        bar, ajar, swing = np.full(len(F.idx), shown, np.float32), 1 - w, 1 - w
        cover = np.clip(gap * 14 + 0.5, 0, 1)
        lip = np.clip(1.5 - np.abs(gap) * 14, 0, 1) * (w < 0.96)
    else:
        angle = turn + (np.where(F.y > 0, 0.0, np.pi / 2) if scene == 2 else 0.0)
        cos = np.cos(angle)
        w = np.abs(cos)
        gap = w * 1.06 - np.abs(F.x)
        bar = np.broadcast_to(np.asarray(cos < 0, np.float32), F.x.shape)
        ajar = abs(np.sin(turn))
        cover = np.clip(gap * 14 + 0.5, 0, 1)
        lip = np.clip(1.5 - np.abs(gap) * 14, 0, 1) * np.clip((0.985 - w) * 30, 0, 1)   # hidden while it's shut
    # books: every other one steps forward on each kick
    pick = F.odd if count % 2 else 1 - F.odd
    page = (0.30 + full * (0.12 + 0.75 * st["thump"] * pick)) * alive * known
    spines = cover * (1 - bar) * page
    for k, name in enumerate(("oxblood", "tan", "olive")):
        fr += np.asarray(c[name], np.float32) * (spines * (F.tone == k))[:, None]
    # the bar on the other side
    pour = (0.45 + 0.40 * st["thump"] * full + 0.15 * out) * alive
    fr += np.asarray(c["absinthe"], np.float32) * (cover * bar * F.bottle * pour)[:, None]
    fr += np.asarray(c["brass"], np.float32) * (cover * bar * F.neck * pour * 1.2)[:, None]

    # --- green light leaking round it, and bottles flung out down the depth
    st["fling"] = (st["fling"] + step * (0.25 + 0.75 * out)) % 1000.0
    trail = (B.z * 0.75 + st["fling"] + np.round(B.lane * 3) / 3 + 0.25 * np.abs(B.y)) % 1.0
    thrown = (trail < 0.34).astype(np.float32)
    necks = ((trail >= 0.34) & (trail < 0.46)).astype(np.float32)
    near = 0.45 + 0.55 * np.clip(B.z, -1, 1) * 0.5 + 0.25
    leak = (ajar * (0.25 + 0.5 * full) * known + out * (0.35 + 0.35 * st["thump"])) * alive
    bk += np.asarray(c["absinthe"], np.float32) * (thrown * near * leak)[:, None]
    bk += np.asarray(c["brass"], np.float32) * (necks * near * leak * 1.2)[:, None]
    # the bass rolls barrels: the back floor and roof rails, only while the band plays
    roll = np.clip((0.22 - np.abs(np.abs(B.x) - abs(pos % 2 - 1))) * 12, 0, 1) * (B.z < -0.76)
    bk += np.asarray(c["tan"], np.float32) * (roll * ear.rumble * full * alive * 0.8 * known)[:, None]
    fr *= s.light
    bk *= s.light

    # --- brass edges of the wall, brighter as she sings
    glow = s.hero_light * alive
    fr *= (1 - 0.8 * lip)[:, None]
    fr += np.asarray(c["brass"], np.float32) * (lip * (0.35 + 0.35 * h.level + 0.45 * max(st["snap"] * full, out)) * glow)[:, None]
    # --- the lamp over the door is the singer
    st["lamp"] += (h.level * (0.4 + 0.6 * h.shine) - st["lamp"]) * (1 - np.exp(-dt / 0.06))
    reach = 0.10 + 0.62 * st["lamp"]
    lamp = np.clip((reach - np.abs(F.x)) * 10, 0, 1) * (F.y > 0.76) * np.clip(st["lamp"] * 2.2 - 0.25, 0, 1) * glow
    fr *= (1 - 0.9 * lamp)[:, None]
    fr += np.asarray(c["lamp"], np.float32) * lamp[:, None]
    rgb[F.idx] = fr
    rgb[B.idx] = bk
