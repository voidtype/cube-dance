"""Something is hiding behind a crater rim on the moon, and only its ears show: the two front posts, powder
white with a shell-pink stripe inside, over a floor of pewter dust. They perk one after the other on the
kick, swivel on every stab, and duck flat along the ground at the end of each phrase. The drop is one huge
kick from below: the whole slab of dust leaves the floor and stays up there, because nothing pulls it back,
and the ears come down through it upside down. After that the bunny hops between floor and sky."""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Stoto - Space Bunny (2nd Edit)", "artist": "", "bpm": 125.0, "seconds": 311}
SWATCHES = {"powder": "#f4f0ff", "shell": "#ff5f86", "pewter": "#6577b4"}


def setup(cube):
    at = Place(cube)
    ax, az = np.abs(at.x), np.abs(at.z)
    high = np.abs(at.y)
    post = (ax > 0.74) & (az > 0.74)
    rail = (az > 0.74) & (high > 0.74)  # the floor and roof edges of the front and the back
    mid = float(np.median(ax[post & at.post]))
    return {"hero": Hero("stab", 330, 1500), "score": Score(), "at": at, "ax": ax,
            "post": post, "rail": rail, "side": (at.x > 0).astype(int), "front": at.z > 0,
            "turn": np.arctan2(az - mid, ax - mid).astype(np.float32),
            "inner": ax < mid, "flat": high > 0.74,
            "len": np.array([0.2, 0.2]), "pose": np.zeros(2), "swivel": np.zeros(2), "aim": np.zeros(2),
            "base": 0.0, "hop": 0, "stab": 0, "kicks": [], "drift": 0.0, "tip": 0.0, "slow": 0.0}


def ears(st, g, base, length, pose, swivel):
    """Both ears from the floor (base 0) or the roof (base 1). Gives the white, the pink and the tips."""
    h = g.up if base == 0 else 1 - g.up
    side = st["side"]
    tall, lie, aim = (length * (1 - pose))[side], (length * pose)[side], swivel[side]
    along = 1 - st["ax"]  # 0 at the corner, 1 in the middle of the rail
    stand = st["post"] * np.clip((tall - h) * 22, 0, 1)
    down = st["rail"] * (h < 0.2) * np.clip((lie * 0.92 - along) * 22, 0, 1)
    face = np.clip(0.85 + 0.9 * np.cos(st["turn"] - aim), 0.55, 1)
    body = np.maximum(stand * face, down)
    pink = np.maximum(stand * (h < tall - 0.16) * (np.cos(st["turn"] - aim) < 0.35), down * (h > 0.09) * (along < lie * 0.92 - 0.14))
    tips = np.maximum(stand * (h > tall - 0.13), down * (along > lie * 0.92 - 0.13))
    return body, pink, tips


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, b = s.ear, dt / s.span
    if f.discontinuity:
        st["kicks"].clear()
    alive = min(1.0, 5 * f.energy)
    beat = ear.beat
    storm = s.storm
    pulse = max(s.drive, 0.65 if s._raging else 0.25) * alive  # the kick counts long before the chorus
    scene = s.scene % 4 if storm > 0.4 else -1
    n = s.opened
    close = float(np.clip(s.togo / 7, 0, 1))
    second = s.drops >= 2

    if beat:
        st["hop"] += 1
        st["kicks"] = st["kicks"][-2:] + [0.0]
    if ear.snap:
        st["tip"] = 1.0
    st["tip"] *= np.exp(-b / 0.35)
    if h.note:  # they turn to listen, one and then the other
        st["stab"] += 1
        st["aim"][st["stab"] % 2] = (0.0, 2.2, -1.4, 3.1)[st["stab"] // 2 % 4]
    st["swivel"] += (st["aim"] - st["swivel"]) * (1 - np.exp(-b / 0.12))
    odd = st["hop"] % 2

    # --- where the ears want to be
    pose, both = np.zeros(2), 0.0
    if storm < 0.4:
        st["base"] = 0
        tall = 0.36 + 0.40 * min(1.0, n / 64)
        length = np.array([tall + 0.22 * (odd == 0), tall + 0.22 * (odd == 1)])
        if s.drive < 0.3 and not s._raging:
            st["slow"] += b
            length = 0.62 + 0.33 * np.sin(st["slow"] * np.pi / 8 + np.array([0.0, 1.6]))
        elif n % 32 >= 29:
            pose[:] = 1.0  # flat, both of them
        elif n % 16 >= 14:
            pose[odd] = 1.0  # one folds
        if close < 1:
            pose[:], length[:] = 1.0, 0.25 + 0.5 * close
    elif scene == 0:
        st["base"] = 1
        length = np.array([0.95, 0.52]) if odd else np.array([0.52, 0.95])
    elif scene == 1:
        st["base"] = st["hop"] // 2 % 2  # floor, floor, roof, roof
        length = np.array([0.95, 0.95]) if odd else np.array([0.55, 0.55])
    elif scene == 2:
        st["base"] = 1 - (s.scene // 4) % 2
        length = np.array([0.95, 0.95])
        pose[st["hop"] % 2] = 1.0
    else:
        st["base"], both = 1, 1.0
        length = np.array([0.62, 0.34]) if odd else np.array([0.34, 0.62])
    if s.since < 3:
        length = np.full(2, np.clip((s.since - 0.4) * 0.8, 0, 0.98))
        pose[:] = 0
        if s.drop:
            st["len"][:], st["pose"][:] = 0, 0
    st["len"] += (length - st["len"]) * (1 - np.exp(-b / 0.13))
    st["pose"] += (pose - st["pose"]) * (1 - np.exp(-b / 0.16))

    # --- the dust: on the floor until the drop, then up under the roof with nothing to pull it down
    st["drift"] += b * (0.05 + 0.10 * pulse)
    wave = 0.035 * np.sin(3 * g.x + 9 * st["drift"]) + 0.035 * np.sin(4 * g.z - 7 * st["drift"])
    crater = 0.65 + 0.35 * np.sin(5.2 * g.x + 2 * np.sin(3.1 * g.z + 1)) * np.cos(4.3 * g.z)
    speck = 0.25 + 0.75 * (((g.grain + st["drift"] * (0.4 + g.lane)) % 1.0) > 0.45)
    near = np.where(st["front"], 1.0, 0.55)
    if storm < 0.4:
        floor = np.clip((0.17 + wave - g.up) * 20, 0, 1) * crater * (0.62 + 0.45 * ear.rumble * pulse)
        rgb += c["pewter"] * (floor * speck * near * alive * (0.3 + 0.7 * close))[:, None]
        if s.drive < 0.3 and not s._raging:  # a breakdown lets a few motes go
            mote = ((g.up * 1.1 - 2.2 * st["drift"] * (0.6 + g.lane) + 7 * g.lane) % 1.0) < 0.07
            rgb += c["pewter"] * (mote * 0.55 * alive * close)[:, None]
    else:
        roof = st["base"] if scene == 1 else 1
        hh = 1 - g.up if roof else g.up
        hang = np.clip((0.19 + 1.6 * wave + 0.07 * ear.rumble - hh) * 20, 0, 1)
        first = np.clip((s.since - 1.3) * 2, 0, 1) if s.since < 3 else 1.0
        rgb += c["pewter"] * (hang * speck * near * crater * first * (0.75 + 0.45 * ear.rumble) * storm)[:, None]

    # --- each kick knocks a slab of it loose. In the drop it goes all the way up.
    st["kicks"] = [k + b for k in st["kicks"] if k < 1.9]
    for k in st["kicks"]:
        if storm > 0.4:
            where, thick, bright = -0.1 + 1.15 * min(1.0, k / 0.9) ** 0.7, 0.11, 0.75 * np.clip(1.5 - k, 0, 1)
        else:
            where, thick, bright = 0.30 * np.sin(np.pi * min(1.0, k / 0.95)), 0.085, 1.1 * (k < 0.95)
        band = np.clip((thick - np.abs(g.up - where + wave)) * 25, 0, 1)
        shown = np.where(st["post"], 1.0, 0.45 * (storm < 0.4) + 0.35)
        rgb += (c["pewter"] * 0.8 + c["powder"] * 0.12) * (band * shown * bright * pulse * near * (0.4 + 0.6 * close) * (s.since > 2))[:, None]

    # --- the ears. Behind them, on the back posts, only their shadow.
    lit = alive * (0.25 + 0.75 * close) * (0.72 + 0.28 * pulse)
    skin, lining = (c["shell"], c["powder"]) if second and storm > 0.4 else (c["powder"], c["shell"])
    draw = [(st["base"], st["len"])] + ([(0, st["len"][::-1])] if both else [])
    rgb *= s.light
    for base, length in draw:
        body, pink, tips = ears(st, g, base, length, st["pose"], st["swivel"])
        body = body * lit
        here = st["front"] * s.hero_light
        rgb *= (1 - 0.9 * st["front"] * np.clip(body * 2, 0, 1))[:, None]
        rgb += skin * (body * (1 - pink) * here * (0.62 + 0.25 * h.level))[:, None]
        rgb += lining * (body * pink * here * (0.85 + 0.3 * h.level))[:, None]
        rgb += c["powder"] * (body * tips * here * (0.2 + 0.7 * st["tip"]))[:, None]
        rgb += c["pewter"] * (body * ~st["front"] * 0.8 * s.light)[:, None]

    # --- the one big kick: everything on the ground leaves it
    if s.since < 3:
        up = 1.15 * (1 - np.exp(-1.6 * s.since)) - 0.05
        slab = np.clip((0.24 - np.abs(g.up - up + wave)) * 18, 0, 1)
        fade = np.clip(3 - s.since, 0, 1)
        rgb += (c["pewter"] * 0.9 + c["powder"] * 0.35) * (slab * (0.5 + 0.5 * speck) * near * fade)[:, None]
