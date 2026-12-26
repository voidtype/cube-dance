"""Lunches crossing Mumbai. Steel tiffin towers, three tins each with chilli red, turmeric and leaf green
food inside, are carried round the front of the cube and passed on at every corner, where the next carrier
flashes the colour he has been handed. Kicks are footsteps. When the song opens up the clips flip: every
tower lifts apart, food glowing in the gaps, steam curls up the posts, then the tins click shut empty and
the next round of lunches is already on its way. In the breakdown one lunch waits alone on the doorstep.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Soul Food (Original Mix)", "artist": "Mat Zo ", "bpm": 125.0, "seconds": 305}
SWATCHES = {"chilli": "#ff1a08", "turmeric": "#ffb000", "leaf": "#18d43c", "steel": "#cfe2ff", "steam": "#ffe6d2"}


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    axis = np.abs(np.stack((x, y, z), 1)).argmin(1)
    # How far round its belt each light is, in edges. The front and back squares are one belt each
    ring = np.select([(axis == 1) & (x < 0), (axis == 0) & (y > 0), (axis == 1) & (x >= 0)],
                     [(y + 1) / 2, 1 + (x + 1) / 2, 2 + (1 - y) / 2], 3 + (1 - x) / 2)
    side = axis == 2
    u = np.where(side, np.where(y > 0, 1 - z, 1 + z) + np.where(x > 0, 0.9, 0.0), np.where(z > 0, ring, -ring))
    belt = np.where(side, 1, np.where(z > 0, 0, 2))
    return {"hero": Hero("stab", 250, 1600), "score": Score(fade=False), "at": at, "u": u.astype(np.float32), "belt": belt,
            "dim": np.array([1.0, 0.75, 0.6], np.float32)[belt], "front": z > 0.75,
            "curl": (0.10 * np.sin(5 * x + 9 * y) + 0.10 * np.sin(4 * z - 13 * y) + at.lane).astype(np.float32),
            "food": np.zeros((3, 3), np.float32), "go": 0.0, "steps": 0.0, "speed": 0.5, "steam": 0.0, "rise": 0.0, "lone": 0.0,
            "quick": 0.0, "slow": 0.0, "peak": 1e-3, "heard": 0.0, "open": 999.0, "was": 0.0, "feasts": 0, "gap": 0.0, "full": 1.0, "rattle": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st.update(quick=0.0, slow=0.0, heard=0.0, open=999.0, feasts=0, gap=0.0, full=1.0)
    alive = min(1.0, 3 * f.energy)

    # --- how loud it is now against lately: the big step up is where the lids come off
    wave = f.audio.wave
    loud = float(np.sqrt(np.square(np.asarray(wave)).mean())) if wave is not None and len(wave) else 0.1 * f.audio.level
    st["quick"] += (loud - st["quick"]) * (1 - np.exp(-beats / 1.0))
    st["slow"] += (loud - st["slow"]) * (1 - np.exp(-beats / (12 if st["heard"] > 12 else 2)))
    st["peak"] = max(st["peak"] * np.exp(-dt / 400), st["quick"], 1e-3)
    st["heard"] += beats * (alive > 0.3)
    st["open"] = min(999.0, st["open"] + beats)
    weight = min(1.0, st["quick"] / st["peak"])
    jump = st["heard"] > 16 and st["quick"] > 1.27 * st["slow"] and weight > 0.8 and ear.beat
    ready = st["open"] > 24 or st["open"] > 5 and st["quick"] > 1.25 * st["was"]  # it may step up twice
    if ready and (jump or s.drop):
        st["open"], st["was"] = 0.0, st["quick"]
        st["feasts"] += 1
    on = s.drive
    feast = st["feasts"] > 0 and on > 0.5 and st["open"] < 990

    # --- walking: half an edge on each beat, planted in between. Slowly when there's no beat
    if ear.beat and on > 0.35:
        st["steps"] += 0.5
    elif on <= 0.35:
        st["steps"] += beats * 0.06
    st["go"] += (st["steps"] - st["go"]) * (1 - np.exp(-beats / 0.16))
    st["lone"] += ((on < 0.35) - st["lone"]) * (1 - np.exp(-beats / 3))

    # --- eight beats of lunch: apart on the one, steam, shut on seven, full again on the next one
    turn = st["open"] % 8
    if feast:
        gap, full = (1.0, 1.0) if turn < 5.95 else (0.0, 0.0)
        if turn > 7.5:
            full = 1.0
    else:
        gap, full = (0.75, 1.0) if on < 0.35 else (0.0, 1.0)
    st["gap"] += (gap - st["gap"]) * (1 - np.exp(-beats / (0.12 if feast else 2.0)))
    st["full"] += (full - st["full"]) * (1 - np.exp(-beats / 0.15))
    click = float(np.exp(-(turn - 5.95) / 0.35)) if feast and turn > 5.95 else 0.0
    st["rattle"] = 1.0 if h.note else st["rattle"] * np.exp(-beats / 0.35)

    # --- the towers. Four to a belt, and every eight bars they turn round and go home the other way
    around = -1 if (int(st["open"]) // 32 if feast else 0) % 2 else 1
    far = st["u"] * around - st["go"]
    which = np.floor(far).astype(int) % 4
    size = 0.66 + 0.17 * st["gap"]
    v = (far % 1.0) / size
    tin = np.minimum((v * 3).astype(int), 2)
    q = v * 3 - tin
    has = v < 1
    rim = 0.13 - 0.03 * st["gap"]
    food_from = 0.62 - 0.14 * st["gap"]
    steel = has * ((q < rim) | (np.abs(q - food_from + rim / 2) < rim / 2))
    food = has * (q > food_from + 0.03) * (q < 0.98)
    # Its own lunch in each tin, and the snare shakes one of the three
    shake = np.array([1.0 + 0.7 * ear.crack * on * ((ear.beats + i) % 3 == 0) for i in range(3)], np.float32)
    power = alive * (0.40 + 0.60 * weight ** 1.5) * st["dim"]
    power = power * np.where(st["belt"] == 0, 1.0, on * (0.25 + 0.75 * weight) * (which % 2 == 0))  # half as many on the far belts
    waits = 1 - st["lone"] * (which != int(np.floor(-st["go"] + 3.5)) % 4)  # in a breakdown only the one on the doorstep
    power = power * waits * (1 + 0.55 * feast * np.exp(-st["open"] / 10))  # the first lids off are the brightest
    hot = food * power * st["full"] * (0.62 + 0.30 * ear.thump * on + 0.35 * st["rattle"]) * shake[tin]
    pots = np.stack((c["chilli"], c["turmeric"], c["leaf"]))
    rgb += pots[tin] * hot[:, None]
    rgb += c["steel"] * (steel * power * (0.42 + 0.35 * ear.thump * on + 0.9 * click))[:, None]
    # Shut and empty: bare steel, bright for a moment
    rgb += c["steel"] * (has * power * (0.9 * click * (q < 0.5) + 0.05))[:, None]

    # --- the carriers: a corner lights up in the colour that's being handed over
    pass_on = max(0.0, 1 - 1.6 * f.audio.beat) if on > 0.35 else 0.0
    corner = g.corner & ((g.near + ear.beats) % 2 == 0)
    rgb += pots[(g.near + ear.beats // 2) % 3] * (corner * pass_on * on * alive * (0.35 + 0.65 * weight) * st["dim"])[:, None]

    # --- steam, curling up from open tins
    to = st["gap"] * (0.35 + 0.65 * feast)
    st["steam"] += (to - st["steam"]) * (1 - np.exp(-beats / (0.8 if to > st["steam"] else 0.5)))
    st["rise"] += beats * (0.10 + 0.16 * on)
    if st["steam"] > 0.02:
        wisp = (1.1 * g.up + st["curl"] - st["rise"]) % 1.0
        puff = np.clip(1.3 - np.abs(wisp - 0.5) / 0.11, 0, 1) * (0.35 + 0.65 * g.up) * g.post
        puff = puff * np.where(st["front"], 1.0, 0.45) * (1 - 0.7 * np.minimum(1, food + steel))
        rgb += c["steam"] * (puff * st["steam"] * alive * (0.60 + 0.40 * ear.voice))[:, None]
