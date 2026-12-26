"""A lift that doesn't stop at the roof. Champagne cabins ride hairline silver cables on the front posts, one
up while the other comes down, a floor a beat, and the storeys of the building fall past them: brown haze,
then blue, then nearly black. The bass slides the cabin doors, the snare rings a brass floor bell along the
rails. Then the cable runs out, or the whole
band comes in and it snaps, with brass pouring down the frame four times: the cabin comes off the top and tumbles through the frame in slow loops,
weightless, with its brass bell floating opposite and the blue curve of the Earth below.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, ball, inside, skin, turned

API = 1
SONG = {"title": "Swindle - Elevator Ft. TC", "artist": "", "bpm": 170.0, "seconds": 221}
SWATCHES = {"champagne": "#ffd9a0", "brass": "#ff9a14", "silver": "#b9cfe8", "haze": "#a34a08", "blue": "#0a4dff",
            "space": "#4a0fc0"}
TRIP = 32  # beats to the top, then as many in space


def setup(cube):
    g = Place(cube)
    g.x, g.y, g.z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    rng = np.random.default_rng(16)
    chunk = ((g.y + 1) * 13).astype(int) * 27 * 27 + ((g.x + 1) * 13).astype(int) * 27 + ((g.z + 1) * 13).astype(int)
    luck = rng.random(30000)[np.clip(chunk, 0, 29999)].astype(np.float32)
    front = np.where(g.z > 0.7, 1.0, 0.45).astype(np.float32)
    return {"hero": Hero("bass"), "score": Score(fade=False), "at": g, "front": front, "top": np.sqrt((g.x - 1) ** 2 + (g.y - 1) ** 2 + (g.z - 1) ** 2), "luck": luck,
            "xyz": cube.xyz.astype(np.float32), "earth": ball(cube.xyz - np.array([0, -3.95, 0.4]), 3.3).astype(np.float32),
            "cable": (g.post & (np.abs(g.x) > 0.97) & (np.abs(g.z) > 0.97)).astype(np.float32),
            "flat": ~g.post & (np.abs(g.y) > 0.75), "ride": 0.0, "count": 0, "step": 0.0, "busy": 0.0, "quiet": 9.0,
            "kick": 0.0, "snap": 0.0, "bell": 0, "loose": 0.0, "angle": 1.57, "wave": 9.0, "floors": 0.0,
            "loud": 0.0, "past": [], "peak": 1e-3, "heard": 0.0, "since": 99.0, "pours": 1}


def add(rgb, tone, much):
    """Add a colour only where there's any of it, which is far quicker than everywhere."""
    i = np.flatnonzero(much > 0.004)
    rgb[i] += np.outer(much[i], tone)


def render(f, rgb):
    m, c = f.state, f.colour
    g, h, front = m["at"], m["hero"], m["front"]
    s = m["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beat = dt / s.span
    if f.discontinuity:
        m.update(ride=0.0, count=0, step=0.0, loose=0.0, wave=9.0)
    alive = min(1.0, 3 * f.energy)
    m["quiet"] = 0.0 if ear.kick else m["quiet"] + beat
    want = max(s.drive, 0.8 * (m["quiet"] < 3)) * alive
    m["busy"] += (want - m["busy"]) * (1 - np.exp(-beat / 1.5))
    busy = float(m["busy"])
    m["kick"] = 1.0 if ear.kick else m["kick"] * np.exp(-beat / 0.5)
    m["snap"] = 1.0 if ear.snap else m["snap"] * np.exp(-beat / 0.45)
    m["bell"] += ear.snap
    m["ride"] += beat * (0.35 + 0.65 * busy)
    # The whole band coming in: a clear step louder than anything in the last five seconds
    wave, snaps = f.audio.wave, s.drop
    if f.discontinuity:
        m.update(loud=0.0, past=[], heard=0.0, since=99.0, pours=1)
    m["heard"], m["since"] = m["heard"] + dt, m["since"] + dt
    if wave is not None and len(wave) and dt > 0:
        now = float(np.sqrt(np.square(np.asarray(wave).mean(axis=1)).mean()))
        m["loud"] += (now - m["loud"]) * (1 - np.exp(-dt / 0.35))
        m["peak"] = max(m["loud"], m["peak"] * np.exp(-dt / 300))
        m["past"] = [one for one in m["past"] if one[0] > m["heard"] - 5]
        before = max((v for at_, v in m["past"] if at_ < m["heard"] - 0.6), default=9.0)
        m["past"].append((m["heard"], m["loud"]))
        snaps = snaps or m["heard"] > 5 and m["since"] > 8 and m["loud"] > max(1.25 * before, 0.75 * m["peak"], 0.05)
    if snaps:  # the cable parts here
        m["ride"], m["since"], m["pours"] = float(TRIP), 0.0, 4
    elif m["ride"] % (2 * TRIP) < TRIP:
        m["pours"] = 1
    trip = m["ride"] % (2 * TRIP)
    space = trip >= TRIP
    m["loose"] += (space - m["loose"]) * (1 - np.exp(-beat / 0.4))
    loose, k, p = float(m["loose"]), float(m["kick"]), float(m["snap"])
    high = min(1.0, trip / TRIP) if not space else 1.0
    air = c["haze"] + (c["blue"] - c["haze"]) * min(1, 2 * high) if high < 0.5 else c["blue"] + (c["space"] - c["blue"]) * (2 * high - 1)

    # --- the storeys falling past. The lift lurches on every beat ---------------------------
    if ear.beat:
        m["count"] += 1
    m["step"] += (m["count"] - m["step"]) * (1 - np.exp(-beat / 0.22))
    ride = m["step"] + 0.15 * m["ride"]
    if loose < 0.98:
        fall = (g.y * 1.6 + ride * 0.5) % 1.0
        floor = (fall < 0.17) * g.post + (fall < 0.17) * m["flat"] * 0.6
        add(rgb, air, floor * front * (0.55 + 0.45 * k) * alive * (1 - loose))
        add(rgb, c["silver"], m["cable"] * front * 0.42 * alive * (1 - loose))
        # the cabins: right one up, left one down, and the other way round behind
        lift = (ride / 8) % 1.0
        way = np.where((g.x > 0) == (g.z > 0), 1.0, -1.0)
        at = way * (lift * 2.9 - 1.45)
        d = np.abs(g.y - at)
        tall = 0.36 + 0.10 * k
        door = 0.03 + 0.22 * h.level * busy
        cabin = (d < tall) & (np.abs(g.x) > 0.7)
        rgb *= np.where(d < tall + 0.14, 0.1, 1.0)[:, None] * (1 - loose) + loose
        add(rgb, c["champagne"], cabin * (d > door) * front * (0.8 + 0.5 * k) * alive * (1 - loose))
        add(rgb, c["brass"], cabin * (d <= door) * front * 0.55 * alive * (1 - loose))

    # --- space: the Earth, stars and a wave of blue thrown up by each bass note ------------------
    if h.note:
        m["wave"] = 0.0
    m["wave"] += beat
    if loose > 0.02:
        ground = inside(m["earth"], 0.05)
        limb = skin(m["earth"], 0.12)
        add(rgb, c["blue"], ground * (0.40 + 0.35 * ear.rumble) * loose * alive)
        add(rgb, c["silver"], limb * 0.5 * loose * alive)
        shell = np.clip(1.5 - np.abs(m["earth"] - 1.35 * m["wave"]) / 0.12, 0, 1)
        add(rgb, c["blue"], shell * front * max(0.0, 1 - m["wave"] / 2.2) * 1.1 * busy * loose)
        star = (m["luck"] + 0.11 * (m["bell"] % 9)) % 1.0 < 0.10
        add(rgb, c["silver"], star * (g.y > -0.6) * (0.25 + 0.75 * p) * loose * alive)

    # the cable parts: brass bursts from the top of the shaft and runs down the whole frame
    gone = trip - TRIP
    if 0 <= gone < 4 * m["pours"]:
        turn, behind = gone % 4, gone % 4 - m["top"]  # a hard front with a long tail, down from the top
        burst = np.clip(behind * 10 + 1, 0, 1) * np.clip(1 - behind / 1.3, 0, 1)
        add(rgb, c["brass"] * 0.6 + c["champagne"] * 0.6, burst * float((1 - turn / 4) ** 0.6 * (1 - 0.12 * (gone // 4)) * alive))

    # --- the bell: brass running out along the front rails from the cabin's side ------------------
    side = 1 if m["bell"] % 2 else -1
    along = 1 - side * g.x  # 0 at the post it starts from
    ring = np.clip(1.5 - np.abs(along - 2.2 * (1 - p)) / 0.22, 0, 1) * m["flat"]
    row = g.y > 0 if m["bell"] % 4 < 2 else g.y < 0
    add(rgb, c["brass"], ring * row * front * (p > 0.05) * (0.4 + 0.6 * p) * 1.3 * busy)

    # --- the cabin, off its cable -----------------------------------------------------------------
    m["angle"] += beat * 2 * np.pi / 12
    if loose > 0.02:
        a = m["angle"]
        for sign, size, tone, hit in ((1, 0.62, "champagne", k), (-1, 0.44, "brass", p)):
            where = (sign * 1.15 * np.cos(a), 0.15 + sign * 1.1 * np.sin(a), 0.95)
            q = turned(m["xyz"], a * 0.7 * sign, 0.5 + a * 0.45, a * 0.9, where)
            r = float(size * (0.85 + 0.30 * hit * busy))
            d = np.abs(q).max(axis=1) - r
            rgb *= (1 - 0.9 * loose * np.clip(1.5 - np.maximum(d, 0) / 0.12, 0, 1))[:, None]
            add(rgb, c[tone], inside(d, 0.03) * loose * alive * (0.75 + 0.5 * hit))
            if sign == 1:  # its open door shows a slot of dark
                rgb *= (1 - 0.85 * loose * (np.abs(q[:, 0]) < 0.03 + 0.12 * h.level) * (d < 0))[:, None]
