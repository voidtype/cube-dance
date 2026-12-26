"""Five suits of armour in the hall of a big old house. Four stand dead stiff against the posts and one in the
back doorway, dull pewter, with a slot of nothing where the eyes should be. A candle goes past and they show
as it passes; a gauntlet twitches. Whoever sings, one visor at a time glows, and the voice moves on to the next
suit. At the drop five visors clang up on blazing violet and they jump down as one: shoulder, stamp, turn, arms
flung, with the plates clattering in just behind. Then they do it in a round, one suit after another, and then
the plates go dark and only the violet nobody inside is dancing.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Everybody (Backstreet's Back) - Extended Version", "artist": "Backstreet Boys", "bpm": 108.06, "seconds": 287}
SWATCHES = {"pewter": "#8b97a6", "steel": "#dfe9f5", "violet": "#7a12ff", "hot": "#d59bff", "candle": "#ff9a2e"}
# boots, shins, thighs, chest, helmet: bottom and top of each plate up the post
PLATES = ((-1.02, -0.80), (-0.74, -0.45), (-0.39, -0.10), (0.00, 0.40), (0.52, 1.02))
EYES = 0.76
BEHIND = 0.06 + 0.24 * np.arange(24) / 23  # beats the plates follow the ghost by, boots first


def setup(cube):
    at = Place(cube)
    col = np.flatnonzero((np.abs(at.x) > 0.70) & (np.abs(at.z) > 0.70))
    sx, sz = np.sign(at.x[col]), np.sign(at.z[col])
    beam = np.flatnonzero((np.abs(at.x) <= 0.70) | (np.abs(at.z) <= 0.70))
    beam = beam[np.abs(at.y[beam]) > 0.70]
    door = np.flatnonzero((at.z < -0.70) & (np.abs(at.y) > 0.70) & (np.abs(at.x) < 0.62))
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "at": at, "col": col, "beam": beam, "door": door,
            "y": at.y[col].astype(np.float32), "who": at.quarter[col], "beam_who": at.quarter[beam],
            "face": np.arctan2(at.z[col] - 0.865 * sz, at.x[col] - 0.865 * sx).astype(np.float32),
            "level": np.clip((at.y[col] + 1.02) / 2.04 * 24, 0, 23).astype(int),  # which slice of the suit
            "tick": 0.0, "candle": 0.0, "singer": 0, "twitch": 9.0, "twitcher": 0, "blaze": np.zeros(5), "lines": 0}


def hump(u):
    return np.where((u > 0) & (u < 1), 4 * u * (1 - u), 0.0)


def ease(u):
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


def steps(b):
    """The routine, four beats and then its mirror: how high, how far turned, how far the arms are out."""
    p = b % 4
    lift = 0.10 * hump(p * 2) + 0.12 * hump((p - 1.5) * 2 + 1) + 0.22 * hump(p - 3)
    rattle = 0.025 * np.sin(38 * p) * np.exp(-3.5 * (p % 1.0))
    turn = np.pi * (np.floor(b / 4) + ease((p - 2) / 0.35))
    arms = ease((p - 3) / 0.18) * (1 - ease((p - 3.75) / 0.25))
    return lift + rattle, turn, arms


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, y, who, col = s.ear, st["y"], st["who"], st["col"]
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    storm, t = s.storm > 0.5, s.since
    if f.discontinuity:
        st.update(tick=0.0, twitch=9.0, blaze=np.zeros(5))
    st["tick"] = 0.0 if ear.beat else min(0.98, st["tick"] + beats)
    st["twitch"] += beats
    st["candle"] += beats / 16
    act = (s.scene + s.drops - 1) % 3 if storm else 0
    dancing = storm or (s.drive > 0.6 and s.opened > 32)

    # --- where everyone is in the routine
    b = (t if storm and t < 32 else ear.beats + st["tick"]) * 1.0
    each = np.arange(5) * (1.0 if storm and act == 1 else 0.0)  # in a round, a beat apart
    if storm:
        plate_lift, turn, _ = steps(b - each[:, None] - BEHIND)
        plate_lift, turn = plate_lift[who, st["level"]].astype(np.float32), turn[who, st["level"]].astype(np.float32)
        ghost_lift, _, arms = steps(b - each)
        big = 1.0
    else:  # they pretend not to: one shoulder, now and then
        busy = 0.0 if not dancing else 0.35
        plate_lift = (busy * steps(b - BEHIND)[0])[st["level"]].astype(np.float32) * (who == st["singer"])
        turn = 0.0
        ghost_lift, arms, big = np.zeros(5), np.zeros(5), 0.0
    if storm and t < 1:  # down off their stands
        plate_lift, ghost_lift, arms = 0.34 * (1 - t * t), np.full(5, 0.34 * (1 - t * t)), np.ones(5)

    # --- who is singing
    if h.note:
        st["lines"] += 1
        st["blaze"][st["singer"]] = 1.0
    if ear.beat and ear.beats % 8 == 0:
        st["singer"] = (st["singer"] + 2) % 5
    st["blaze"] *= np.exp(-beats / 0.9)
    open_ = np.full(5, ease(t / 0.15) * (0.70 + 0.30 * ear.thump)) if storm else st["blaze"] * (0.35 + 0.65 * h.level)

    # --- the plates, on the four posts
    suit, beams = np.zeros((len(col), 3), np.float32), np.zeros((len(st["beam"]), 3), np.float32)
    yy = y - plate_lift
    plate = np.zeros(len(col), bool)
    for lo, hi in PLATES:
        plate |= (yy > lo) & (yy < hi)
    slot = np.abs(yy - EYES) < 0.045 + 0.10 * open_[who]
    side = np.cos(st["face"] - np.pi / 2 - turn)
    lit = np.where(side > 0.1, 1.0, 0.18).astype(np.float32)  # their backs are dull
    if storm:
        shine = (0.42 + 0.45 * ear.thump) * lit
        shine = shine * (0.0 if act == 2 else 1.0)
        suit += c["steel"] * (plate * ~slot * shine * alive)[:, None]
    else:
        # only the candle shows them, and a very little moonlight on the edges
        where = np.array([0.125, 0.375, 0.625, 0.875])
        far = np.abs((where - st["candle"] + 0.5) % 1.0 - 0.5)
        seen = np.clip(1.25 - far / 0.17, 0, 1)
        edge = np.zeros(len(col), bool)
        for lo, hi in PLATES:
            edge |= (np.abs(yy - lo - 0.02) < 0.02) | (np.abs(yy - hi + 0.02) < 0.02)
        flick = 0.85 + 0.15 * np.sin(11 * f.t) * np.sin(7.3 * f.t)
        moon = 0.26 + 0.35 * ear.thump * s.drive
        suit += c["pewter"] * (edge * ~slot * alive * moon)[:, None]
        suit += (0.6 * c["pewter"] + 0.4 * c["candle"]) * (plate * ~slot * lit * seen[who] * flick * alive * 0.62)[:, None]
        # a gauntlet twitches: one small plate jumps
        if ear.snap and st["twitch"] > 3:
            st["twitch"], st["twitcher"] = 0.0, (st["twitcher"] + 3) % 4
        if st["twitch"] < 0.7:
            hand = np.abs(y + 0.25 - 0.10 * np.sin(20 * st["twitch"]) * np.exp(-4 * st["twitch"])) < 0.05
            suit += c["steel"] * (hand * (who == st["twitcher"]) * alive * 0.9)[:, None]

    # --- nobody, inside: violet in the visor, and in every gap once the plates go dark
    glow = slot * open_[who]
    suit += c["violet"] * (1.1 * glow * alive * s.hero_light)[:, None]
    suit += c["hot"] * ((np.abs(yy - EYES) < 0.05) * open_[who] * alive * s.hero_light * (0.3 + 0.6 * h.level))[:, None]
    if storm and (act == 2 or s.drops >= 2):
        ghost = y - ghost_lift[who]
        gaps = np.zeros(len(col), bool)
        for (_, lo), (hi, _) in zip(PLATES[:-1], PLATES[1:]):
            gaps |= (ghost > lo) & (ghost < hi)
        spine = gaps if act != 2 else gaps | (np.abs(ghost - 0.2) < 0.10) | (np.abs(ghost + 0.6) < 0.06)
        suit += c["violet"] * (spine * alive * (0.6 + 0.5 * ear.thump))[:, None]

    # --- arms flung along the roof, stamps along the floor
    beam, by = st["beam"], g.y[st["beam"]]
    arm, bw = g.arm[beam], st["beam_who"]
    if storm:
        reach = 0.30 + 0.52 * arms[bw]
        sleeve = (by > 0) & (arm < reach) & (arms[bw] > 0.05)
        cuff = sleeve & (arm > reach - 0.13)
        gap = np.abs(arm - 0.52) < 0.03  # the elbow
        metal = 0.55 if act != 2 else 0.0
        beams += c["steel"] * (sleeve * ~gap * metal * alive)[:, None]
        beams += (c["violet"] if act == 2 else c["steel"]) * (cuff * alive)[:, None]
        q = (b - each[bw]) % 4 - 1.5  # the stamp runs out from under the boots
        if t < 4:
            q = np.full(len(beam), t - 1.0)
        ring = (by < 0) & (q > 0) & (q < 1) & (np.abs(arm - 0.25 - 0.8 * q) < 0.10)
        beams += (c["steel"] if t < 4 else c["violet"]) * (ring * (1.1 - q) * alive)[:, None]
    else:
        flame = np.abs((g.around[beam] - st["candle"] + 0.5) % 1.0 - 0.5)
        beams += c["candle"] * ((by < 0) * np.clip(1.5 - flame / 0.018, 0, 1) * alive * flick)[:, None]
        beams += c["candle"] * ((by < 0) * np.clip(1 - flame / 0.07, 0, 1) ** 2 * alive * 0.35 * flick)[:, None]

    # --- the fifth, in the back doorway: helmet in the lintel, boots on the step
    door = st["door"]
    ax, dy = np.abs(g.x[door]), g.y[door]
    up = dy > 0
    grow = 0.30 + (0.32 * arms[4] if storm else 0.0)
    slit = up & (ax < 0.10 + 0.14 * open_[4])
    helm = up & (ax < grow) & ~slit
    boots = ~up & (np.abs(ax - 0.20 - 0.6 * ghost_lift[4]) < 0.09)
    metal = (0.0 if act == 2 else 0.45 + 0.45 * ear.thump) if storm else 0.20 + 0.45 * np.clip(1.25 - np.abs((0.75 - st["candle"] + 0.5) % 1.0 - 0.5) / 0.17, 0, 1)
    rgb[door] += (c["steel"] if storm else c["pewter"]) * ((helm | boots) * metal * alive)[:, None]
    rgb[door] += c["violet"] * (slit * open_[4] * 1.1 * alive * s.hero_light)[:, None]

    if storm and t < 0.5:  # the clang: hard white rims round every visor
        suit += c["steel"] * ((np.abs(np.abs(yy - EYES) - 0.15 - 0.2 * t) < 0.03) * 1.2)[:, None]
    rgb[col] += suit
    rgb[beam] += beams
    rgb *= s.light if s.light > 0.02 or s.hero_light < 0.05 else 0.02
    if s.light < 0.9 and not storm:  # five empty stares are the last thing left
        rgb[col] += c["violet"] * ((np.abs(y - EYES) < 0.04) * 0.55 * s.hero_light * (1 - s.light) * alive)[:, None]
