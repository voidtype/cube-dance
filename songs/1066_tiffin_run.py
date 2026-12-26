"""Lunches crossing Mumbai. Steel tiffin towers, three tins each with chilli red, turmeric and leaf green
food inside, are carried round the front of the cube and passed on at every corner, where the next carrier
flashes the colour he has been handed. Kicks are footsteps. When the song opens up the clips flip: every
tower lifts apart, the food blazes in the gaps and white steam bursts out round the whole front. Two bars later the
tins click shut empty and the next round is already on its way. In the quiet two full towers wait on the front
posts, red, yellow and green, with steam curling slowly off them.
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
    # The two lunches on the doorstep: three tins up each front post, and the steam's way out along each front edge
    post = np.flatnonzero((np.abs(x) > 0.66) & (z > 0.66))
    v = np.clip((y[post] + 1) / 2, 0, 0.999) * 3
    face = np.flatnonzero(z > 0.75)
    rail = np.abs(y[face]) > np.abs(x[face])
    out = np.where(rail, np.abs(x[face]), (y[face] + 1) / 2)
    return {"step": post, "tin": v.astype(int), "lid": (v % 1).astype(np.float32), "out": out.astype(np.float32), "face": face,
            "lows": np.zeros(5), "low": 0.0, "tick": 0.0, "hall": 1e-3, "here": 0.0, "burst": 9.0, "hero": Hero("stab", 250, 1600), "score": Score(fade=False), "at": at, "u": u.astype(np.float32), "belt": belt,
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
        st.update(quick=0.0, slow=0.0, heard=0.0, open=999.0, feasts=0, gap=0.0, full=1.0, low=0.0, tick=0.0, here=0.0, burst=9.0)
        st["lows"][:] = 0.0

    # --- how loud it is now against lately: the big step up is where the lids come off
    wave = f.audio.wave
    loud = float(np.sqrt(np.square(np.asarray(wave)).mean())) if wave is not None and len(wave) else 0.1 * f.audio.level
    # Quiet isn't silence: anything that can be heard keeps the lamps on
    there = min(1.0, max(3 * f.energy, loud / 0.008))
    st["here"] = max(there, st["here"] * np.exp(-beats / 4))
    alive = st["here"]
    st["quick"] += (loud - st["quick"]) * (1 - np.exp(-beats / 1.0))
    st["slow"] += (loud - st["slow"]) * (1 - np.exp(-beats / (12 if st["heard"] > 12 else 2)))
    st["peak"] = max(st["peak"] * np.exp(-dt / 400), st["quick"], 1e-3)
    st["heard"] += beats * (alive > 0.3)
    st["open"] = min(999.0, st["open"] + beats)
    weight = min(1.0, st["quick"] / st["peak"])
    jump = st["heard"] > 16 and st["quick"] > 1.27 * st["slow"] and weight > 0.8 and ear.beat
    # ...or the first hard kick after a few beats without one
    low = 0.0
    if wave is not None and len(wave) >= 64:
        mono = np.asarray(wave).mean(axis=1)
        spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 1024)) / len(mono)
        low = float(np.sqrt(np.square(spec[7:28]).sum()))
    st["hall"] = max(low, st["hall"] * np.exp(-dt / 400))
    kicked = st["heard"] > 24 and st["open"] > 5 and low > max(0.4, 0.62 * st["hall"], 1.6 * st["lows"][:4].max())
    st["low"], st["tick"] = max(st["low"], low), st["tick"] + beats
    if st["tick"] >= 1:
        st["lows"] = np.roll(st["lows"], 1)
        st["lows"][0], st["low"], st["tick"] = st["low"], 0.0, st["tick"] % 1
    ready = st["open"] > 24 or st["open"] > 5 and st["quick"] > 1.25 * st["was"]  # it may step up twice
    if kicked or ready and (jump or s.drop):
        st["open"], st["was"], st["burst"] = 0.0, st["quick"], 0.0
        st["feasts"] += 1
    st["burst"] = min(9.0, st["burst"] + beats)
    on = max(s.drive, float(st["open"] < 8))
    feast = st["feasts"] > 0 and on > 0.5 and st["open"] < 990

    # --- walking: half an edge on each beat, planted in between. Slowly when there's no beat
    if ear.beat and on > 0.35:
        st["steps"] += 0.5
    elif on <= 0.35:
        st["steps"] += beats * 0.06
    st["go"] += (st["steps"] - st["go"]) * (1 - np.exp(-beats / 0.16))
    st["lone"] += ((on < 0.35) - st["lone"]) * (1 - np.exp(-beats / 3))

    # --- lunch: two whole bars with the lids off, then shut and empty for a beat, full again, and open for three more bars
    turn = (st["open"] - 8) % 16 if st["open"] >= 8 else 99.0
    if feast:
        gap, full = (1.0, 1.0) if turn >= 4 else (0.0, float(turn >= 1.5))
    else:
        gap, full = (0.75, 1.0) if on < 0.35 else (0.0, 1.0)
    st["gap"] += (gap - st["gap"]) * (1 - np.exp(-beats / (0.12 if feast else 2.0)))
    st["full"] += (full - st["full"]) * (1 - np.exp(-beats / 0.15))
    click = float(np.exp(-turn / 0.5)) if feast and turn < 4 else 0.0
    st["rattle"] = 1.0 if h.note else st["rattle"] * np.exp(-beats / 0.35)

    # --- the towers. Four to a belt, and every eight bars they turn round and go home the other way
    around = -1 if (int(st["open"]) // 32 if feast else 0) % 2 else 1
    far = st["u"] * around - st["go"]
    which = np.floor(far).astype(int) % 4
    size = 0.66 + 0.24 * st["gap"]
    v = (far % 1.0) / size
    tin = np.minimum((v * 3).astype(int), 2)
    q = v * 3 - tin
    has = v < 1
    rim = 0.13 - 0.03 * st["gap"]
    food_from = 0.58 - 0.24 * st["gap"]
    steel = has * ((q < rim) | (np.abs(q - food_from + rim / 2) < rim / 2))
    food = has * (q > food_from + 0.03) * (q < 0.98)
    # Its own lunch in each tin, and the snare shakes one of the three
    shake = np.array([1.0 + 0.7 * ear.crack * on * ((ear.beats + i) % 3 == 0) for i in range(3)], np.float32)
    power = alive * (0.50 + 0.40 * weight ** 1.5) * st["dim"]
    power = power * np.where(st["belt"] == 0, 1.0, on * (0.25 + 0.75 * weight) * (which % 2 == 0))  # half as many on the far belts
    power = power * (1 - 0.88 * st["lone"] * (1 - 0.6 * weight))  # in the quiet the carriers stand back
    power = power * (1 + feast * (0.35 + 0.45 * np.exp(-st["open"] / 10)))  # the first lids off are the brightest
    hot = food * power * st["full"] * (0.74 + 0.30 * ear.thump * on + 0.35 * st["rattle"]) * shake[tin]
    pots = np.stack((c["chilli"], c["turmeric"], c["leaf"]))
    rgb += pots[tin] * hot[:, None]
    rgb += c["steel"] * (steel * power * (0.34 - 0.12 * feast + 0.25 * ear.thump * on + 0.9 * click))[:, None]
    # Shut and empty: bare steel, bright for a moment
    rgb += c["steel"] * (has * power * (0.9 * click * (q < 0.5) + 0.05))[:, None]

    # --- the doorstep: two full towers that never go out while there's anything to hear
    if st["lone"] > 0.02:
        idx, tin_, lid = st["step"], st["tin"], st["lid"]
        lift = 0.10 + 0.05 * np.sin(0.6 * st["rise"] * 6 + tin_)
        inside = (lid > lift) & (lid < 0.92)
        warm = st["lone"] * alive * (0.62 + 0.20 * weight + 0.35 * st["rattle"] * ((ear.beats + tin_) % 3 == 0))
        rgb[idx] *= (1 - 0.9 * st["lone"])
        rgb[idx] += pots[tin_] * (inside * warm)[:, None] + c["steel"] * (~inside * (0.45 * st["lone"] * alive))[:, None]

    # --- the carriers: a corner lights up in the colour that's being handed over
    pass_on = max(0.0, 1 - 1.6 * f.audio.beat) if on > 0.35 else 0.0
    corner = g.corner & ((g.near + ear.beats) % 2 == 0)
    rgb += pots[(g.near + ear.beats // 2) % 3] * (corner * pass_on * on * alive * (0.35 + 0.65 * weight) * st["dim"])[:, None]

    # --- the lids come off: steam shoots out along all four edges of the front
    if st["burst"] < 4:
        age, out, idx = st["burst"], st["out"], st["face"]
        jet = (out < 0.15 + 1.3 * age) & ((2.5 * out - 1.6 * age + st["curl"][idx]) % 1.0 < 0.55 - 0.10 * age)
        rgb[idx] += c["steam"] * (jet * (1 - age / 4) ** 0.7 * alive * 1.1)[:, None]

    # --- steam, curling up from open tins
    to = st["gap"] * (0.35 + 0.65 * feast)
    st["steam"] += (to - st["steam"]) * (1 - np.exp(-beats / (0.8 if to > st["steam"] else 0.5)))
    st["rise"] += beats * (0.10 + 0.16 * on)
    if st["steam"] > 0.02:
        wisp = (1.1 * g.up + st["curl"] - st["rise"]) % 1.0
        puff = np.clip(1.3 - np.abs(wisp - 0.5) / 0.11, 0, 1) * (0.35 + 0.65 * g.up) * g.post
        puff = puff * np.where(st["front"], 1.0, 0.45) * (1 - 0.7 * np.minimum(1, food + steel))
        rgb += c["steam"] * (puff * st["steam"] * alive * (0.60 + 0.40 * ear.voice) * (1 - 0.3 * st["lone"]))[:, None]
