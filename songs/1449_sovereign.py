"""A coin press. A blank silver disc lies on the floor of the frame while a square iron ram winds
down its four screws, one thread a bar, its lower face glowing with every growl of the bass.
In a breakdown a gold coin stands on its edge and spins. The drop slams the ram: the blank comes
up hot gold with a crown and a milled rim, is flicked away end over end, and the next blank slides
in under the ram. From the second drop the minted coins pile up in a corner, one post at a time."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, turned, slab, inside

API = 1
SONG = {"title": "Sovereign - Original Mix", "artist": "Chroma", "bpm": 173, "seconds": 325}
SWATCHES = {"silver": "#8fb4ff", "iron": "#2c4a78", "gold": "#ff9d08", "hot": "#fff0b8", "ember": "#ff3a00"}


def setup(cube):
    x, y, z = cube.xyz.T
    along = np.where(np.abs(x) > np.abs(z), z, x)          # metres along whichever side a light is on
    at = Place(cube)
    return {
        "hero": Hero("bass", 45, 260), "score": Score(), "xyz": cube.xyz.astype(np.float32),
        "up": at.up.astype(np.float32), "x": at.x.astype(np.float32), "around": at.around.astype(np.float32),
        "floor": (at.up < 0.045).astype(np.float32), "roof": (at.up > 0.955).astype(np.float32),
        "tall": ((at.up > 0.045) & (at.up < 0.955)).astype(np.float32),
        "mill": np.floor((along + 1.4) / 0.1).astype(int), "quarter": at.quarter,
        "h": 0.92, "turn": 0.0, "hit": 9.0, "stamps": 0, "strike": 0.0, "notch": 0, "spin": 0.0,
        "edge": 0.0, "last": -1, "glint": 0.0,
    }


def render(f, rgb):
    v, c = f.state, f.colour
    h = v["hero"]
    s = v["score"].follow(f, h)
    if f.discontinuity:
        v.update(hit=9.0, stamps=0, strike=0.0, h=0.92, edge=0.0, last=-1)
    way = 0.0 if f.freeze else -1.0 if f.reverse else 1.0
    beats = f.dt / s.span
    up, floor, tall = v["up"], v["floor"], v["tall"]
    alive = min(1.0, 4 * f.energy)
    storm = s.storm > 0.6
    count = s.ear.beats - (s._began if storm else 0)

    # --- the machine: when it strikes, where the ram is ------------------------
    v["hit"] += beats
    pace = 4
    strike = s.drop or storm and s.ear.beat and count % pace == 0 and v["hit"] > 2.5
    if strike:
        v["hit"], v["h"], v["strike"] = 0.0, 0.0, 1.0
        v["stamps"] = 1 if s.drop else v["stamps"] + 1
    v["strike"] *= np.exp(-beats / 0.9)
    hit = v["hit"]
    calm = s.drive < 0.4 and not storm
    if storm:                                              # up smartly, then hang there waiting
        goal, quick = (0.0 if hit < 0.35 else 0.80), 0.45
    elif calm:
        goal, quick = 0.965, 2.0
    else:
        goal, quick = 0.90 - 0.10 * ((s.ear.beats // 4) % 8), 0.30
    was = v["h"]
    v["h"] += (goal - v["h"]) * (1 - np.exp(-beats / quick))
    v["turn"] += (was - v["h"]) * 9 * way                  # the screw only turns when the ram moves
    ram = v["h"]
    v["edge"] += ((1.0 if calm else 0.0) - v["edge"]) * (1 - np.exp(-beats / (2.0 if calm else 0.4)))
    if h.note:
        v["notch"] += 1

    # --- screws above the ram: hard slanting threads -----------------------------
    thread = ((up * 11 - v["around"] * 2 + v["turn"]) % 1.0 < 0.24) & (up > ram + 0.07)
    rgb += (thread * tall * (0.42 * alive * (1 - 0.75 * v["edge"])))[:, None] * c["iron"]

    # --- the blank: a cold line round the floor, slid in from alternate sides ------
    side = 1 if v["stamps"] % 2 else -1
    cold = 1.0 if not storm else float(hit > 1.9)
    slid = 9.0 if not storm else (hit - 1.9) * 2.4 - 1.05
    blank = floor * (v["x"] * side < slid) * cold
    v["glint"] = (v["glint"] + beats / 8 * way) % 1.0
    lap = (v["around"] - v["glint"]) % 1.0
    shine = 0.20 + 0.65 * (lap < 0.09)
    rgb += (blank * shine * alive * (1 - 0.6 * v["edge"]))[:, None] * c["silver"]

    # --- the coin on its edge, spinning through a breakdown ---------------------
    v["spin"] = (v["spin"] + beats * 0.30 * way) % (2 * np.pi)
    if v["edge"] > 0.03:
        lean = 0.16 * np.sin(v["spin"] * 2)
        p = turned(v["xyz"], yaw=v["spin"], pitch=np.pi / 2 + lean)
        coin = inside(slab(p, 0.17 + 0.08 * h.level), 0.012)
        rgb += (coin * v["edge"] * (0.45 + 0.5 * h.level))[:, None] * c["gold"]

    # --- struck: hot gold, crowned, milled --------------------------------------
    if storm and hit < 4.2:
        heat = float(np.exp(-hit / 0.55))
        tone = c["gold"] + (c["hot"] - c["gold"]) * heat
        milled = (v["mill"] + v["notch"]) % 2 == 0
        if hit < 1.5:                                      # still in the die
            rgb += (floor * np.where(milled, 1.0, 0.18 + 0.8 * heat))[:, None] * tone
            crown = tall * (up < 0.05 + 0.30 * np.exp(-hit / 0.5)) * (np.floor(up * 34) % 2 == 0)
            rgb += crown[:, None] * tone * 0.9
        else:                                              # flicked, end over end
            t = hit - 1.5
            where = (side * -0.75 * t, -1.2 + 2.1 * t - 0.28 * t * t, 0.0)
            p = turned(v["xyz"], yaw=0.5 * side, roll=side * 2.3 * t, at=where)
            coin = inside(slab(p, 0.14), 0.012)
            rgb += (coin * np.where(milled, 1.0, 0.5))[:, None] * c["gold"] * 0.95
        roof = v["roof"] * v["strike"] * (np.abs(v["x"]) < 0.62)   # the press shudders
        rgb += roof[:, None] * c["ember"] * 0.7

    # --- minted coins piling up in a corner ---------------------------------------
    if s.drops > 1 and storm:
        done = v["stamps"] % 32
        for q in range(4):
            tall_ = np.clip(done - 8 * q, 0, 8) / 8
            if tall_ > 0:
                pile = (v["quarter"] == q) * tall * (up < tall_ * 0.9) * (up * 17.8 % 1.0 < 0.55)
                rgb += pile[:, None] * c["gold"] * 0.38

    rgb *= s.light

    # --- the ram, with the bass burning on its face: always on top -----------------
    thick = 0.05 + 0.03 * h.level
    body = tall * (up > ram + 0.02) * (up < ram + 0.02 + 2 * thick)
    if ram < 0.09:
        body = body + floor
    face = tall * (np.abs(up - ram - 0.02) < 0.022 + 0.045 * h.level)
    if ram > 0.93:
        face = face + v["roof"] * (h.level > 0.35)
    if not calm:
        body = body * (0.35 + 0.65 * h.level)
        rgb += (body * alive * s.hero_light)[:, None] * (c["silver"] * 0.55)
    glow = c["ember"] + (c["hot"] - c["ember"]) * min(1.0, 0.7 * h.pitch)
    rgb += (face * (h.level * s.hero_light * (0.5 if calm else 1.0)))[:, None] * glow
