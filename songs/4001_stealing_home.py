"""Stealing home. A runner in cobalt leans off his base, a step for every bass note, always ready to dive back,
and the only white bag lit is the one he's running for. A cream ball flies along the top from post to post and
smacks into a mitt on each snare. Bases fill, he rounds them, the pitcher winds up. In the breakdown there's
only the lead-off, the ball and held breath. When the kick comes back he tries it: a short blue skid and dust
to half height. Then everything goes out but a sliver of him. The drop is the slide: a long blue streak skids
along the front of the floor, a sheet of orange dust climbs the posts and curls in over the top, and as it
thins two cream arms sweep out level from the middle, safe, safe, safe. Then he goes again, the other way.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Slide (Electro Funk Lovers Remix)", "artist": "Tommy Trade", "bpm": 127.37, "seconds": 241}
SWATCHES = {"brick": "#ff4a12", "amber": "#ff9a2e", "cobalt": "#0b46ff", "cream": "#ffe9bd", "bag": "#ffffff"}
KNOBS = {"dust": Knob(1.0, 0.2, 1.3), "runner": Knob(1.0, 0.3, 1.2)}
PADS = {"slide": Pad("fire", "cobalt"), "safe": Pad("hold", "cream")}
LEADS = (0, 1, 2, 1, 2, 3, 1, 0)  # steps off the bag, one for each bass note
MOUND = (0, 1, 2, 3)              # lead-off, two at once, rounding the bases, the wind-up


def setup(cube):
    at = Place(cube)
    ax, az = np.abs(at.x), np.abs(at.z)
    chunk = (np.floor((at.x + 1) * 5) * 121 + np.floor((at.y + 1) * 7) * 11 + np.floor((at.z + 1) * 5)).astype(int)
    column = (ax > 0.74) & (az > 0.74)
    front = at.z > 0.7
    # How far the dust has to climb: 0-1 up a post, then on along the top towards the middle of each side
    climb = np.where(column, at.up, np.where(at.y > 0, 2 - np.maximum(np.minimum(ax, az), 0), 9.0))
    return {"hero": Hero("bass"), "score": Score(fade=False), "at": at, "front": front, "column": column,
            "floor": at.y < -0.74, "top": at.y > 0.74, "bag": column & (at.y < -0.70), "climb": climb,
            "chunk": cube.rng.random(chunk.max() + 1)[chunk].astype(np.float32),
            "ph": 0.0, "pulse": 0.0, "lead": 0.0, "note": 0, "up": 0.0, "slide": 999.0, "slides": 0, "big": False,
            "mitt": 0.0, "side": 1, "lap": 0.0, "owed": False, "try": 999.0, "dry": 0.0, "low": 0.0, "deep": 1e-3,
            "loud": 0.0, "full": 1e-3}


def put(rgb, much, tone):
    """Lay a colour over what's there, so shapes keep hard sides."""
    much = np.clip(much, 0, 1).astype(np.float32)[:, None]
    rgb *= 1 - much
    rgb += much * tone


def runner(rgb, st, c, x, where, much, wide=0.22):
    """A tall sheet of cobalt that leans the way he's thinking of going."""
    at = st["at"]
    middle = -0.88 + 0.30 * st["lead"]
    off = x - middle - 0.10 * st["lead"] * at.y
    put(rgb, where * (np.abs(off) < wide) * much, c["cobalt"])


def bag(rgb, st, c, side, much):
    """The one he's running for, on the front."""
    put(rgb, (st["bag"] & st["front"] & (st["at"].x * side > 0)) * much, c["bag"])


def skid(rgb, st, c, t, much):
    """The first try, 7 beats: halfway along the floor and back, with dust to half height."""
    at = st["at"]
    head = -1.1 + 1.5 * min(1.0, t / 0.7) ** 0.6
    tail = -1.1 + 1.5 * np.clip((t - 3) / 4, 0, 1)
    reach = 0.58 * min(1.0, t / 0.5) ** 0.6
    thin = np.clip((t - 2.5) / 4.5, 0, 1)
    near = np.where(st["front"], 1.0, 0.8)
    put(rgb, st["column"] * (at.up < reach) * (st["chunk"] > thin) * near * much, c["brick"])
    put(rgb, st["floor"] * ~st["front"] * (st["chunk"] > thin) * 0.8 * much, c["brick"])
    put(rgb, st["front"] * (at.y < -0.70) * ((at.x < head) & (at.x > tail)) * much, c["cobalt"])


def slide(rgb, st, c, t, way, big, dust, kick):
    """One steal of home, 16 beats: the skid, the dust, the call. The big one throws dust up every post at once."""
    at, front = st["at"], st["front"]
    x = at.x * way
    if big:
        late = np.where(front, 0.0, 0.25)
        reach = 0.9 + 1.05 * np.clip((t - late) / 1.6, 0, 1) ** 0.7
        thin = np.clip((t - 7) / 6, 0, 1)
    else:   # up the near post first, the far one as he gets there, and round the back a beat later
        late = np.where(x < 0, 0.10, 0.8) + np.where(front, 0.0, 0.8)
        reach = 1.95 * np.clip((t - late) / 2.2, 0, 1) ** 0.8
        thin = np.clip((t - 5) / 6, 0, 1)
    there = (st["climb"] < reach) & (st["chunk"] > thin)
    roll = 0.72 + 0.28 * (np.sin(7 * st["climb"] - 2.4 * t) > -0.3)   # it keeps boiling upwards
    shade = roll * (0.60 + 0.40 * st["chunk"]) * (0.75 + 0.25 * kick) * np.where(front, 1.0, 0.7)
    put(rgb, there * shade * dust, c["brick"])
    put(rgb, (there & (st["climb"] > reach - 0.16) & (t < 4)) * dust, c["amber"])
    # The runner, low, feet first
    head = -1.1 + 2.4 * min(1.0, t / (0.8 if big else 1.4)) ** 0.6
    tail = -1.1 + 2.4 * np.clip((t - 5) / 4, 0, 1)
    low = front & (at.y < -0.70)
    put(rgb, low * (x < head) * (x > tail) * 1.0, c["cobalt"])
    if t < 2:
        put(rgb, low * (np.abs(x - head) < 0.12), c["bag"])
    if t < 8:
        bag(rgb, st, c, way, float(t > 0.7))
    if 8 <= t < 14:
        safe(rgb, st, c, (t - 8) % 2)


def safe(rgb, st, c, u):
    """Two level arms from the middle to the posts, then the hands."""
    at = st["at"]
    reach = min(1.05, u / 0.5)
    much = np.clip((2.0 - u) / 0.5, 0, 1)
    arms = st["front"] & (st["top"] | st["floor"]) & (np.abs(at.x) < reach)
    hands = st["front"] & st["column"] & (np.abs(at.y) < 0.42) & (reach > 1)
    put(rgb, (arms | hands) * much, c["cream"])


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(lead=0.0, note=0, up=0.0, slide=999.0, slides=0, mitt=0.0, owed=False, dry=0.0, low=0.0)
        st["try"] = 999.0
    alive = min(1.0, 5 * f.energy)

    # The bass drum's weight and how loud it all is, each against the most so far
    wave = f.audio.wave
    if wave is not None and len(wave) >= 64:
        mono = np.asarray(wave).mean(axis=1)
        low = 2 * float(np.sqrt(np.square(np.abs(np.fft.rfft(mono * np.hanning(len(mono))))[1:6]).sum())) / len(mono)
        now = float(np.sqrt(np.square(mono).mean()))
    else:
        low, now = 0.5 * ear.thump, 0.3 * f.audio.level
    st["low"] += (low - st["low"]) * (1 - np.exp(-step / 0.12))
    st["deep"] = max(st["low"], st["deep"] * np.exp(-f.dt / 300))
    st["loud"] += (now - st["loud"]) * (1 - np.exp(-step / 0.5))
    st["full"] = max(st["loud"], st["full"] * np.exp(-f.dt / 300))
    share = st["loud"] / st["full"]

    # No kick for eight beats: everybody holds their breath. When it's back he tries it once, not all the way.
    # Then he waits for the whole band, and goes.
    fresh = st["dry"] > 8 and low > 0.3 * st["deep"] and f.energy > 0.05
    st["dry"] = st["dry"] + step if st["low"] < 0.22 * st["deep"] else 0.0
    calm = st["dry"] > 3
    if fresh and st["full"] > 0.05:
        st["owed"], st["try"] = True, 0.0
    elif st["owed"]:
        st["try"] += step
    tried = st["try"]
    steal = st["owed"] and (tried >= 24 and share > 0.71 or tried >= 36 or 1.5 < tried < 20 and share > 0.85)
    if steal:
        st["owed"], st["try"] = False, 999.0
    tight = st["owed"] and tried >= 24
    st["up"] += ((0.45 if st["owed"] else s.drive * (not calm)) - st["up"]) * (1 - np.exp(-step / 0.5))
    if steal:
        st["up"] = 1.0
    up = st["up"]
    st["ph"] += step
    if ear.beat:
        st["ph"], st["side"] = 0.0, -st["side"]
    st["pulse"] = 1.0 if ear.beat else st["pulse"] * np.exp(-step / 0.35)
    kick = st["pulse"] * up
    st["mitt"] = 1.0 if ear.snap else st["mitt"] * np.exp(-step / 0.40)
    if h.note or calm and ear.beat:   # no bass to step to, so he creeps on the count
        st["note"] += 1
    st["lead"] += (LEADS[st["note"] % 8] - st["lead"]) * (1 - np.exp(-step / 0.12))
    st["lap"] = (st["lap"] + step / 8) % 1

    # The next steal: on the drop, then every 16 beats while the band's going
    st["slide"] += step
    if steal or f.pad["slide"].pressed:
        st["slide"], st["slides"], st["big"] = 0.0, 0, True
    elif st["slide"] < 900 and st["slide"] >= 16 and up > 0.6 and ear.beat:
        st["slide"], st["slides"] = 0.0, st["slides"] + 1
        st["big"] = st["slides"] % 4 == 0
    going = st["slide"] < 14

    much = alive * k["runner"] * s.hero_light
    scene = 0 if calm or up < 0.4 or st["owed"] and tried < 12 else 1 if st["owed"] else MOUND[(ear.beats // 32) % 4]
    base = 1 if (ear.beats // 16) % 2 else -1   # which end he leads off from
    if going:
        slide(rgb, st, c, st["slide"], 1 if st["slides"] % 2 == 0 else -1, st["big"], k["dust"] * alive, kick)
    elif tight:   # the last bars before he goes: a sliver of him, and it narrows
        st["lead"] = 0.3
        runner(rgb, st, c, at.x, st["front"], much * 0.8, 0.10 - 0.005 * min(8, tried - 24))
    elif st["owed"] and tried < 6.5:
        skid(rgb, st, c, tried, alive)
    else:
        # What each kick throws up: dust round his feet, and up the post he's leaving
        if up > 0.05 and scene != 2:
            height = (0.14 + 0.40 * kick + 0.12 * ear.rumble) * min(1.0, 1.6 * up)
            feet = st["column"] & (at.up < height) & (st["chunk"] > 0.15) & (st["front"] | (scene != 0))
            put(rgb, feet * (alive * k["dust"] * (0.35 + 0.35 * st["chunk"] + 0.3 * kick)), c["brick"])
        if scene == 0:
            runner(rgb, st, c, at.x * -base, np.where(st["front"], 1.0, 0.0 if calm else 0.45), much)
            bag(rgb, st, c, base if st["lead"] > 1.5 else -base, alive * (0.6 + 0.4 * st["pulse"]))
        elif scene == 1:      # bases loaded: one off each end
            runner(rgb, st, c, -np.abs(at.x), st["front"], much)
            bag(rgb, st, c, st["side"], alive)
        elif scene == 2:      # two of them rounding the bases, so there's always one going past
            gone = (st["lap"] - at.around) % 0.5
            put(rgb, (gone < 0.24) * st["floor"] * much, c["cobalt"])
            put(rgb, (gone < 0.085) * much, c["cobalt"])
            put(rgb, st["floor"] * (gone > 0.24) * (gone < 0.24 + 0.16 * kick) * much, c["brick"])
            put(rgb, st["bag"] * (gone > 0.42) * alive, c["bag"])
        else:                 # the wind-up: an arm goes over, a quarter turn a beat, and hangs
            snap = 1 - (1 - min(1.0, st["ph"])) ** 3
            turn = -(ear.beats + snap) * np.pi / 2 + np.pi / 4
            along = at.x * np.cos(turn) + at.y * np.sin(turn)
            wide = np.abs(at.x * np.sin(turn) - at.y * np.cos(turn)) < 0.36
            arm = np.where(st["front"], 1.0, 0.45) * wide * much
            put(rgb, arm * (along > 0), c["cream"])
            put(rgb, arm * (along < 0), c["cobalt"])
        # --- The ball: over the top from post to post, and the mitt it lands in
        fly = min(1.0, st["ph"] / 0.75)
        where = st["side"] * (2 * fly - 1)
        behind = (where - at.x) * st["side"]
        track = st["front"] & st["top"]
        put(rgb, track * (behind > 0) * np.clip(1 - behind / 0.9, 0, 1) * (0.55 * alive), c["amber"])
        put(rgb, track * (np.abs(at.x - where) < 0.15) * (alive * s.hero_light), c["cream"])
        mitt = st["column"] & st["front"] & (at.y > 0.1) & (at.x * st["side"] < 0)
        put(rgb, mitt * (st["mitt"] * up * 0.8), c["cream"])
    if f.pad["safe"].held:
        safe(rgb, st, c, 0.9)
    rgb *= s.light
    np.clip(rgb, 0, 1, out=rgb)
