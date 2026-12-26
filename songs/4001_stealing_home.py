"""Stealing home. The floor is a brick-orange diamond with four white bags on it, and a runner in cobalt leans
off the front one, a step for every bass note, always ready to dive back. A cream ball flies along the top from
post to post and smacks into a mitt on each snare. Bases fill, he rounds them, the pitcher winds up. In the
breakdown there's only the lead-off, the ball and held breath. The drop is the slide: a long blue streak
skids along the front of the floor, a sheet of orange dust climbs both posts and curls in over the top, and as
it thins two cream arms sweep out level from the middle, safe, safe, safe. Then he goes again, the other way.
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
    return {"hero": Hero("bass"), "score": Score(), "at": at, "front": front, "column": column,
            "floor": at.y < -0.74, "top": at.y > 0.74, "bag": column & (at.y < -0.70), "climb": climb,
            "chunk": cube.rng.random(chunk.max() + 1)[chunk].astype(np.float32),
            "ph": 0.0, "pulse": 0.0, "lead": 0.0, "note": 0, "up": 0.0, "hush": 0.0, "slide": 999.0,
            "slides": 0, "mitt": 0.0, "side": 1, "lap": 0.0, "owed": False, "loud": 0.0, "full": 1e-3}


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


def slide(rgb, st, c, t, way, both, dust, kick):
    """One steal of home, 16 beats: the skid, the dust, the call."""
    at, front = st["at"], st["front"]
    x = -np.abs(at.x) if both else at.x * way
    far = 1.0 if both else 2.0
    # Dust goes up the near post first, the far one as he gets there, and round the back a beat later
    late = np.where(x < -0.5 * far + 0.5, 0.15, 1.2) + np.where(front, 0.0, 0.8)
    reach = 1.95 * np.clip((t - late) / 3.0, 0, 1) ** 0.8
    thin = np.clip((t - 4.5) / 5.5, 0, 1)
    there = (st["climb"] < reach) & (st["chunk"] > thin)
    shade = (0.45 + 0.55 * st["chunk"]) * (0.65 + 0.35 * kick) * np.where(front, 1.0, 0.6)
    put(rgb, there * shade * dust, c["brick"])
    crest = there & (st["climb"] > reach - 0.16) & (t < 4)
    put(rgb, crest * dust, c["amber"])
    # The runner, low, feet first
    head = -1.1 + (1.15 * far + 0.1) * min(1.0, t / 1.6) ** 0.7
    tail = -1.1 + (1.15 * far + 0.1) * np.clip((t - 4) / 4, 0, 1)
    low = front & (at.y < -0.70)
    put(rgb, low * (x < head) * (x > tail), c["cobalt"])
    if t < 2:
        put(rgb, low * (np.abs(x - head) < 0.12), c["bag"])
    if 8 <= t < 14:
        safe(rgb, st, c, (t - 8) % 2)


def safe(rgb, st, c, u):
    """Two level arms from the middle to the posts, then the hands."""
    at = st["at"]
    reach = min(1.05, u / 0.7)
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
        st.update(lead=0.0, note=0, up=0.0, hush=0.0, slide=999.0, slides=0, mitt=0.0, owed=False)
    alive = min(1.0, 5 * f.energy)

    # How loud it is against the loudest so far. The kick may be back long before the whole band is.
    wave = f.audio.wave
    now = float(np.sqrt(np.square(wave).mean())) if wave is not None and len(wave) else 0.3 * f.audio.level
    st["loud"] += (now - st["loud"]) * (1 - np.exp(-step / 1.5))
    st["full"] = max(st["loud"], st["full"] * np.exp(-f.dt / 300))

    # Out of a breakdown everybody holds their breath until the band's all there, and then he goes
    if s.calm > 10:
        st["owed"], st["hush"] = True, 40.0
    elif st["owed"] and s.drive > 0.6:
        st["hush"] -= step
    steal = st["owed"] and ear.beat and s.drops > 0 and (
        s.since >= 28 and st["loud"] > 0.88 * st["full"] or s.since >= 32 or st["hush"] <= 0)
    if steal:
        st["owed"] = False
    want = s.drive * ((0.15 if s.since > 20 else 0.55) if st["owed"] else 1.0)
    st["up"] += (want - st["up"]) * (1 - np.exp(-step / 0.5))
    up = st["up"]
    st["ph"] += step
    if ear.beat:
        st["ph"], st["side"] = 0.0, -st["side"]
    st["pulse"] = 1.0 if ear.beat else st["pulse"] * np.exp(-step / 0.35)
    kick = st["pulse"] * up
    st["mitt"] = 1.0 if ear.snap else st["mitt"] * np.exp(-step / 0.40)
    if h.note:
        st["note"] += 1
    st["lead"] += (LEADS[st["note"] % 8] - st["lead"]) * (1 - np.exp(-step / 0.12))
    st["lap"] = (st["lap"] + step / 8) % 1

    # The next steal: on the drop, then every 16 beats while the band's going
    st["slide"] += step
    if steal or f.pad["slide"].pressed:
        st["slide"], st["slides"] = 0.0, 0
    elif st["slide"] < 900 and st["slide"] >= 16 and up > 0.6 and ear.beat:
        st["slide"], st["slides"] = 0.0, st["slides"] + 1
    going = st["slide"] < 14

    # --- The diamond, and the dust the bass keeps kicking up
    put(rgb, st["floor"] * (alive * np.where(st["front"], 0.24 + 0.22 * up + 0.34 * kick, 0.65 * kick)), c["brick"])
    if up > 0.05:
        height = 0.14 + (0.30 + 0.32 * ear.rumble) * up
        cloud = st["column"] & (at.up < height) & (st["chunk"] > 0.22)
        put(rgb, cloud * (alive * up * k["dust"] * (0.45 + 0.40 * st["chunk"])), c["brick"])

    scene = 1 if st["owed"] and s.drive > 0.5 else MOUND[(ear.beats // 32) % 4] if up > 0.4 else 0
    much = alive * k["runner"] * s.hero_light
    tight = st["owed"] and 20 < s.since < 900   # the last bars before he goes: he makes himself small
    if not going:
        if tight:
            st["lead"] = max(0.0, s.since - 28) * 1.45   # and then he breaks for it
            runner(rgb, st, c, at.x, st["front"], much, 0.10 if s.since < 28 else 0.24)
        elif scene == 0:
            runner(rgb, st, c, at.x, np.where(st["front"], 1.0, 0.45), much)
        elif scene == 1:      # bases loaded: one off each end
            runner(rgb, st, c, -np.abs(at.x), st["front"], much)
        elif scene == 2:      # two of them rounding the bases, so there's always one going past
            gone = (st["lap"] - at.around) % 0.5
            put(rgb, (st["floor"] & (gone < 0.24)) * much, c["cobalt"])
            put(rgb, (gone < 0.075) * much, c["cobalt"])
        else:                 # the wind-up: an arm goes over, a quarter turn a beat, and hangs
            snap = 1 - (1 - min(1.0, st["ph"])) ** 3
            turn = -(ear.beats + snap) * np.pi / 2 + np.pi / 4
            along = at.x * np.cos(turn) + at.y * np.sin(turn)
            wide = np.abs(at.x * np.sin(turn) - at.y * np.cos(turn)) < 0.36
            arm = np.where(st["front"], 1.0, 0.45) * wide * much
            put(rgb, arm * (along > 0), c["cream"])
            put(rgb, arm * (along < 0), c["cobalt"])

    # --- The ball: over the top from post to post, and the mitt it lands in
    if tight:
        pass
    elif not going:
        fly = min(1.0, st["ph"] / 0.75)
        where = st["side"] * (2 * fly - 1)
        behind = (where - at.x) * st["side"]
        track = st["front"] & st["top"]
        put(rgb, track * (behind > 0) * np.clip(1 - behind / 0.9, 0, 1) * (0.7 * alive), c["amber"])
        put(rgb, track * (np.abs(at.x - where) < 0.15) * (alive * s.hero_light), c["cream"])
        mitt = st["column"] & (at.y > -0.05) & (at.x * st["side"] < 0)
        put(rgb, mitt * np.where(st["front"], 1.0, 0.5) * (st["mitt"] * up * 0.9), c["cream"])
    else:
        slide(rgb, st, c, st["slide"], 1 if st["slides"] % 2 == 0 else -1, st["slides"] % 4 == 3 or s.drops % 2 == 0,
              k["dust"] * alive, kick)
    if f.pad["safe"].held:
        safe(rgb, st, c, 0.9)

    # --- The bags, always there to run to
    put(rgb, st["bag"] * (alive * (0.70 + 0.30 * st["pulse"])), c["bag"])
    rgb *= s.light
    np.clip(rgb, 0, 1, out=rgb)
