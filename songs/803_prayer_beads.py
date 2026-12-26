"""A string of prayer beads. One closed loop of dark amber beads hangs on the frame, over the front like a
necklace, and on every beat it clicks on by exactly one. The bead under the thumb, in the middle of the front's top
rail, catches fire and carries its heat away down the post. As the song gets heavier more thumbs join in, kicks
swell the beads, snares pull the red silk between them tight, and each clear note turns every third bead to bone.
The drop snaps the thread. Beads run out along the top, fall down the posts faster and faster, hit the floor on
the beat, bounce and roll away. Later somebody threads two strings that click against each other, or a few huge
beads, and in the second drop they first fly back up from the floor onto the thread.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Mantra", "artist": "Noisia", "bpm": 172.0, "seconds": 228}
SWATCHES = {"amber": "#d85a00", "honey": "#ffa21a", "bone": "#fff0cc", "silk": "#c8002c", "resin": "#6a1c00"}
LOOP = (1, 3, 7, 5, 4, 6, 2, 0)  # up the front left post, over, down the right, and the same round the back
THUMB = 1.5  # the middle of the front's top rail, in edges along the loop
BEADS = 32


def setup(cube):
    at = Place(cube)
    u = np.full(cube.n, -1.0, np.float32)
    for k, a in enumerate(LOOP):
        idx, along = cube.route(a, LOOP[(k + 1) % 8])
        u[idx] = k + along
    on = u >= 0
    twin = u.copy()  # the same string seen in a mirror
    twin[on] = (3.0 - u[on]) % 8
    # When a spilt bead gets here, in beats: out along the top, down a post, away over the floor
    flat = np.abs(np.stack((at.x, at.z)))
    along = flat.min(axis=0)  # 0 in the middle of a rail, 1 at its end
    fall = np.sqrt(np.clip((1 - at.y) / 2, 0, 1))
    top, floor = ~at.post & (at.y > 0.8), ~at.post & (at.y < -0.8)
    when = np.where(top, np.clip(along, 0, 1) ** 0.6, np.where(floor, 2 + 1.3 * (1 - along), 1 + fall))
    foot = np.sqrt((1 - along) ** 2 + (at.y + 1) ** 2)
    return {"hero": Hero("lead", 380, 900), "score": Score(), "at": at, "u": u, "twin": twin, "on": on,
            "when": when.astype(np.float32), "top": top, "floor": floor, "foot": foot.astype(np.float32),
            "heat": np.zeros(BEADS), "count": 0, "phase": 0.0, "clock": 0.0, "bone": 0.0, "third": 0,
            "knock": 0.0, "tug": 0.0}


def beads(u, phase, per, radius):
    """Round beads on the string: which one each light belongs to, and how it's lit."""
    v = u * per + 0.5 - phase
    which = np.floor(v)
    off = (v - which - 0.5) / radius
    return which.astype(int), np.sqrt(np.clip(1 - off * off, 0, 1))


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, dt / s.span
    if f.discontinuity:
        st["heat"][:] = 0
    alive = min(1.0, 4 * f.energy)
    song = f.track
    far = bool(song and getattr(song, "duration", 0) and (getattr(song, "elapsed", 0) or 0) > 0.09 * song.duration)
    # The intro is one thumb and one bead. Mixed in later on, it's in full swing at once.
    drive = s.drive * alive * (1.0 if s.drops or far else np.clip((s.opened - 16) / 40, 0.3, 1))
    st["clock"] += step
    if ear.beat:
        st["count"] += 1
        st["clock"] += 0.35 * (round(st["clock"]) - st["clock"])
        spots = (6,) if drive < 0.5 else (2, 6, 10, 18, 22, 26)
        for spot in spots:
            st["heat"][(spot - st["count"]) % BEADS] = 1.0
        st["knock"] = 1.0
    st["phase"] += (st["count"] - st["phase"]) * (1 - np.exp(-step / 0.10))
    if abs(st["count"] - st["phase"]) > 3:
        st["phase"] = float(st["count"])
    st["heat"] *= np.exp(-step / (3.6 if drive < 0.5 else 1.25))
    st["knock"] *= np.exp(-step / 0.35)
    st["tug"] = 1.0 if ear.snap else st["tug"] * np.exp(-step / 0.35)
    if h.note:
        st["bone"], st["third"] = 1.0, (st["third"] + 1) % 3
    st["bone"] *= np.exp(-step / 0.5)
    knock, tug, u, on = st["knock"], st["tug"], st["u"], st["on"]
    spilt = s.storm > 0.7 and s.drops > 0
    act = ((0, 1, 3, 2), (2, 3, 0, 1))[(s.drops + 1) % 2][s.scene % 4] if spilt else -1
    light = np.zeros(g.n, np.float32)
    rgb_add = np.zeros_like(rgb)

    if act in (0, 2):  # the thread is gone: down they pour, or back up they fly
        way = 1 if act == 0 else -1
        v = st["when"] - way * st["clock"]
        off = ((v % 1.0) - 0.5) / 0.20
        body = np.sqrt(np.clip(1 - off * off, 0, 1))
        kind = np.floor(v).astype(int) % 3 == 0
        rgb_add += c["honey"] * (body * (0.75 + 0.45 * ear.rumble))[:, None]
        rgb_add += c["bone"] * (body ** 3 * kind * (0.35 + 0.65 * st["bone"]))[:, None]
        # the ones that already landed bounce on the beat
        p = st["clock"] % 1.0
        for high, late, size in ((0.75, 0.0, 0.20),):
            q = (p + late) % 1.0
            gap = (g.y - (-0.9 + 4 * high * q * (1 - q))) / size
            rgb_add += c["bone"] * (g.post * np.sqrt(np.clip(1 - gap * gap, 0, 1)) * 0.9)[:, None]
        # and the floor feels each one
        wave = np.clip(1 - np.abs(st["foot"] - 1.1 * (1 - knock)) / 0.22, 0, 1)
        rgb_add += c["silk"] * (wave * (0.5 + 0.8 * knock))[:, None]
        rgb_add += c["silk"] * (st["floor"] * tug * 0.35)[:, None]
    else:
        per = 2 if act == 3 else 4
        half = 0.5 if act == 3 else 1.0
        strings = ((u, 1.0),) if act != 1 else ((u, 1.0), (st["twin"], -1.0))
        loud = 0.25 + 0.75 * drive
        for line, _ in strings:
            which, body = beads(line, st["phase"] * half, per, 0.30 + 0.12 * knock * drive)
            hot = st["heat"][which % BEADS] if per == 4 else np.where((which + st["count"]) % 2 == 0, knock, 0.25)
            glow = body * on * (0.05 + 0.07 * drive * ear.rumble + 1.0 * hot)
            tone = c["amber"] + (c["honey"] - c["amber"]) * np.clip(hot, 0, 1)[:, None]
            rgb_add += tone * glow[:, None]
            rgb_add += c["bone"] * (body ** 4 * on * np.clip(hot - 0.55, 0, 1) * 1.4)[:, None]
            pick = (which % 3 == st["third"]) & on
            rgb_add += c["bone"] * (body ** 2 * pick * st["bone"] * s.hero_light * (0.1 + 0.5 * drive))[:, None]
            silk = on * (body <= 0.0)
            rgb_add += c["silk"] * (silk * tug * loud * 0.6 * (0.3 + 0.7 * drive))[:, None]
        # the rails the string doesn't touch knock like a wooden floor
        rgb_add += c["resin"] * ((~on) * drive * (0.08 + 0.9 * knock * (ear.beats % 2 == 0)) * (1.4 if spilt else 1.0))[:, None]
        if act == 1:
            rgb_add *= 0.8
        # the thumb
        if not spilt:
            thumb = np.sqrt(np.clip(1 - np.square((u - THUMB) * 4 / 0.55), 0, 1)) * on
            rgb_add += c["bone"] * (thumb * alive * (0.35 + 0.75 * knock + 0.4 * h.level))[:, None]
    # Before the drop the string is drawn in until only the thumb's bead is left
    if s.togo < 12 and not spilt:
        room = 0.25 + 3.2 * np.clip((s.togo - 1) / 11, 0, 1)
        held = np.clip((room - np.abs(u - THUMB)) * 5, 0, 1) * on
        rgb_add *= (held * (0.45 + 0.55 * min(1.0, s.togo / 12)))[:, None]
    rgb += rgb_add * alive
    rgb *= max(s.light, 0.0)
    # The snap: both loose ends whip away from the thumb
    if s.since < 1.6 and s.drops:
        gone = s.since * 3.2
        away = np.where(on, np.abs((u - THUMB + 4) % 8 - 4), 9.0)
        end = np.clip(1 - np.abs(away - gone) / 0.45, 0, 1)
        rgb += c["bone"] * (end * 1.2)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
