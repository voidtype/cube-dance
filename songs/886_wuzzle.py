"""A household imp under the rug. All you get is a round cobalt lump scurrying along the floor rails,
stopping dead at a corner to poke two mustard ears up the post. The snare is somebody with a slipper:
a pink slab slaps down that post, the ears duck, the lump squashes flat and bolts. The bass is its
belly: every wobble swells the lump and stretches the ears. Somebody hunts it with a torch from upstairs, a warm
patch sliding along the top rail and down a front post, always a moment late, always the wrong post.

Breakdown: the torch goes out, nobody's hunting, so it creeps right up the post and peers about. Then the rug
starts to swell: it bulges up the front, blue glowing through the weave, far too much for one imp, until the music
holds its breath and it all falls flat. Drop: it bursts, and there are five.
They take turns every eight bars: hauling each other's ears along the floor and letting go with a twang
on the beat, standing guard up all four posts, piling into one giant with ears to the ceiling, or hanging
from the top rail pulling the ears of the ones below. Each drop starts with a different one.
"""
import numpy as np

from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Wuzzle", "artist": "Feed Me", "bpm": 128.0, "seconds": 240}
SWATCHES = {"lump": "#1746ff", "belly": "#58c8ff", "ear": "#ffb00a", "slipper": "#ff6fa0", "rug": "#c01a38", "torch": "#ffc890"}


def setup(cube):
    # The frame unrolled: w goes round it, a whole number at each post, and y goes up from 0 to 1
    x, y, z = cube.xyz.T / np.abs(cube.xyz).max()
    wide = np.abs(x) >= np.abs(z)
    w = np.where(~wide & (z > 0), 0.5 - x / 2, np.where(wide & (x <= 0), 1.5 - z / 2,
                 np.where(~wide, 2.5 + x / 2, 3.5 + z / 2))) % 4
    y = (y + 1) / 2
    side = (w + 0.5) % 1 - 0.5
    return {"w": w.astype(np.float32), "y": y.astype(np.float32),
            "two": np.abs(side) > 0.02,  # leaves a dark gap up a post, so there are two ears and not one
            "weave": (np.floor(w * 12) + np.floor(y * 40)) % 2 == 0,
            "hero": Hero("bass", 45, 260), "score": Score(),
            "at": np.zeros(5), "up": np.zeros(5), "ears": np.zeros(5), "flat": 0.0, "belly": 0.0,
            "goal": 0, "wait": 0.0, "slap": 9.0, "where": 0, "twang": 9.0, "turn": 0, "clock": 0.0, "sub": 0.0, "loud": 0.0,
            "share": 0.3, "heavy": 0.0, "gone": 0.0, "raid": False, "raids": 0, "usual": 0.0, "since": 999.0, "thin": 0.0, "swell": 0.0, "pace": 0.0, "grown": 0.0, "rest": 99.0, "mid": 0.0, "had": 0.0, "torch": 0.5, "lamp": 1.0, "peak": 0.0, "soft": 0.0}


def weigh(f, st, beats):
    """The drop here is the sub arriving, a kick alone isn't it. True as it lands."""
    wave, landed = f.audio.wave, False
    if wave is not None and len(wave) >= 64 and beats > 0:
        mono = np.asarray(wave).mean(axis=1)
        spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 1024)) / len(mono)
        k = 1 - float(np.exp(-beats / 0.25))
        st["sub"] += (float(np.sqrt(np.square(spec[8:28]).sum())) - st["sub"]) * k
        st["loud"] += (float(np.sqrt(np.square(mono).mean())) - st["loud"]) * k
    share = st["sub"] / (st["loud"] + 1e-4) if st["loud"] > 0.01 else 0.0
    st["share"] += (share - st["share"]) * (1 - float(np.exp(-beats / 4)))
    st["heavy"] = st["heavy"] + beats if share > 0.64 else 0.0
    st["gone"] = 0.0 if st["raid"] else st["gone"] + beats
    st["usual"] += (st["loud"] - st["usual"]) * (1 - float(np.exp(-beats / (16 if st["clock"] > 6 else 1))))
    st["peak"] = max(st["loud"], st["peak"] * float(np.exp(-beats / 400)))
    st["soft"] = st["soft"] + beats if st["loud"] < 0.6 * st["peak"] else 0.0
    if st["heavy"] > 0.12 and st["clock"] > 6 and st["gone"] > 8 and st["loud"] > 1.9 * st["usual"]:
        landed = st["raid"] = True  # much heavier than the last few bars
        st["since"], st["raids"] = 0.0, st["raids"] + 1
    elif not st["raid"] and st["gone"] > 2 and st["share"] > 0.65 and st["loud"] > 0.7 * st["peak"]:
        st["raid"] = True  # back from a fill, or mixed in halfway through
    elif st["raid"] and st["since"] > 12 and (st["share"] < 0.56 or st["soft"] > 3):
        st["raid"] = False
    st["since"] += beats
    st["thin"] = st["thin"] + beats if st["share"] < 0.2 and not st["raid"] else 0.0
    # The bass has gone but the rest is climbing: something's growing under the rug
    st["rest"] += beats
    st["mid"] += (st["loud"] - st["mid"]) * (1 - float(np.exp(-beats / 2)))
    st["had"] = max(st["share"], st["had"] * float(np.exp(-beats / 24)))
    just_gone = st["had"] > 0.35
    if st["grown"] == 0 and st["clock"] > 16 and st["rest"] > 16 and not st["raid"] and st["share"] < 0.26 and share < 0.5 \
            and st["loud"] > 0.6 * st["usual"] and (just_gone or st["mid"] > 1.22 * st["usual"]):
        st["grown"], st["pace"] = 1e-3, 1 / 6 if just_gone else 1 / 13
    elif st["grown"] > 0:
        st["grown"] += beats * st["pace"]
        if st["raid"] or st["share"] > 0.32 or st["loud"] < 0.5 * st["usual"] or st["grown"] > 3:
            st["grown"] = st["rest"] = 0.0
    goal = min(1.0, st["grown"]) ** 2
    st["swell"] += (goal - st["swell"]) * (1 - float(np.exp(-beats / 0.2)))
    return landed


def render(f, rgb):
    st, c, dt, w, y = f.state, f.colour, f.dt, f.state["w"], f.state["y"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st.update(slap=9.0, twang=9.0, wait=0.0, flat=0.0, heavy=0.0, raid=False, since=999.0, thin=0.0, swell=0.0, grown=0.0, rest=99.0)

    def to(now, goal, time):
        return now + (goal - now) * (1 - np.exp(-beats / time))

    alive = min(1.0, 6 * f.energy)
    drop = weigh(f, st, beats)
    storm, since = st["raid"], st["since"]
    calm = (s.drive < 0.4 and s.calm > 4 or st["thin"] > 6) and not storm
    scene = (int(since) // 32 + 3 * st["raids"]) % 4 if storm else -1
    st["clock"] += beats
    st["slap"] += beats
    st["twang"] += beats
    st["wait"] += beats
    st["belly"] = float(to(st["belly"], h.level, 0.08 if h.level > st["belly"] else 0.35))
    st["flat"] *= float(np.exp(-beats / 0.45))
    belly, at, up = st["belly"], st["at"], st["up"]

    # --- the slipper, and running away from it --------------------------------------------
    if st["goal"] % 4 > 1:  # it lives at the front, where the people are
        st["goal"] += 1 if st["goal"] % 4 == 3 else -1
    over = 1 if st["goal"] % 4 == 0 else -1  # the way to the other front post
    parked = abs(at[0] - st["goal"]) < 0.06
    if not storm and not calm:
        if ear.snap and parked and st["wait"] > 1.4 and st["slap"] > 1.5:
            st["slap"], st["where"] = 0.0, st["goal"] % 4
        if 0.22 < st["slap"] < 1.0 and st["wait"] > 1.0 or st["wait"] > 7.5:
            st["flat"] = 1.0 if st["slap"] < 1.0 else 0.3
            # to the other front post, and one time in six the long way, round the back
            st["goal"] += over if f.cube.rng.random() > 0.17 else -3 * over
            st["wait"] = 0.0
    elif calm and st["wait"] > 16:
        st["goal"] += over
        st["wait"] = 0.0
    if drop:
        st["goal"] = int(round(at[0]))
        at[:] = at[0]
        up[:] = 0
    if storm and ear.snap and st["slap"] > 1.5:  # the slipper hasn't given up
        st["slap"], st["where"] = 0.0, st["turn"] // 2 % 2
    if storm and (ear.beat or drop):
        st["turn"] += 1
        st["twang"] = 0.0

    # --- where all five want to be ----------------------------------------------------------
    pull = float(np.clip(st["twang"] / 0.75, 0, 1)) ** 2  # they haul through the beat, then let go
    odd = st["turn"] % 2
    k = np.arange(5)
    size, tall, count = (0.25 + 0.11 * belly) * (1 + 0.7 * float(np.exp(-since))), 0.0, 5
    if scene == 0:  # a ring of them on the floor, trotting round
        want = st["goal"] + k * 0.8 + 0.06 * st["clock"]
        climb, reach = np.zeros(5), pull
    elif scene == 1:  # one up each post, ears going up and down in turn, the fifth runs underneath
        want = st["goal"] + np.array([0, 1, 2, 3, (st["clock"] / 2) % 4])
        hop = (np.arange(5) + st["turn"]) % 2
        climb, reach = np.where(k < 4, 0.12 + 0.42 * hop * np.exp(-st["twang"] / 0.9), 0.0), 0.0
        tall = 0.18 + 0.15 * belly
    elif scene == 2:  # all in one
        want = np.full(5, st["goal"] + over * (st["turn"] // 8 % 2.0))
        climb, reach, size, tall, count = np.zeros(5), 0.0, 0.40 + 0.26 * belly, 0.30 + 0.42 * belly, 1
    elif scene == 3:  # two hang from the top, two stand below them, one is in the way
        want = st["goal"] + over * np.array([0, 0, 1, 1, 0.5 + 2 * ((st["turn"] // 4) % 2)])
        climb, reach = np.array([0.0, 1.0, 0.0, 1.0, 0.0]), 0.0
    else:
        want, count, reach = np.full(5, float(st["goal"])), 1, 0.0
        climb = np.full(5, 0.72 * np.sin(np.pi * min(1.0, st["wait"] / 14)) ** 2 if calm else 0.0)
        tall = (0.16 if calm else 0.30) + 0.38 * belly
        size = 0.27 + 0.13 * belly
    quick = 0.22 if storm else 0.8 if calm else 0.28
    was = at[0]
    at[:] = to(at, want, quick)
    up[:] = to(up, climb, 0.2 if storm else 1.0)
    if at[0] > 400 or at[0] < -400:
        shift = 400 * np.sign(at[0])
        at -= shift
        st["goal"] -= int(shift)
    fast = min(1.0, abs(at[0] - was) / max(beats, 1e-3) * 0.5)
    poke = 0.0 if st["slap"] < 1.0 and not storm else 1.0
    st["ears"][:] = to(st["ears"], tall * poke * (1 - fast) * (s.light if storm else 1), 0.10 if not poke else 0.22)

    # --- the rug --------------------------------------------------------------------------------
    dull = 0.14 + 0.05 * ear.thump
    lifted = 0.12 + (0.16 + 0.12 * storm) * ear.thump + 0.12 * st["flat"]  # every kick shakes it up off the floor
    swell = st["swell"]
    if swell > 0.01:  # a hump that heaves, highest at the front
        front = np.clip(1.6 - np.abs((w - 0.5 + 2) % 4 - 2), 0, 1)
        lifted = lifted + swell * front * (0.80 + 0.06 * np.sin(1.57 * st["clock"] + 9 * w))
    under = y < lifted
    rgb += c["rug"] * (under * st["weave"] * alive * (dull + 0.12 * ear.thump + 0.3 * st["flat"] + 0.32 * swell) * 2.4)[:, None]
    if swell > 0.01:
        rgb += c["belly"] * (under * ~st["weave"] * alive * swell * (0.60 + 0.30 * belly))[:, None]

    # --- the torch ------------------------------------------------------------------------------
    if not storm:
        wrong = 1 - st["goal"] % 4 if st["goal"] % 4 < 2 else 0.5
        st["torch"] = float(to(st["torch"], wrong, 1.6))
        st["lamp"] = float(to(st["lamp"], 0.0 if calm else 1.0, 1.0))  # nobody's hunting in the quiet
        off = np.abs((w - st["torch"] + 2) % 4 - 2)
        spot = (off < 0.30) * (y > 0.86) + (off < 0.19) * (y <= 0.86) * (y > 0.42 - 0.12 * ear.thump)
        rgb += c["torch"] * (spot * alive * st["lamp"] * (0.24 + 0.16 * ear.crack))[:, None]

    # --- the imps ---------------------------------------------------------------------------------
    blob, core, ears = np.zeros_like(w), np.zeros_like(w), np.zeros_like(w)
    for i in range(count):
        off = (w - float(at[i]) + 2) % 4 - 2
        rx = float(size * (1 + 1.3 * st["flat"] + 0.7 * fast))
        ry = float(size * (1.15 - 0.8 * st["flat"]))
        d = np.sqrt(np.square(off / rx) + np.square((y - float(up[i])) / ry))
        blob = np.maximum(blob, np.clip((1 - d) * 9, 0, 1))
        core = np.maximum(core, np.clip(1 - d * 1.5, 0, 1))
        top = float(up[i] + 0.55 * ry)
        if st["ears"][i] > 0.02:
            ears = np.maximum(ears, (np.abs(off) < 0.19) * st["two"] * (y > top) * np.clip((top + float(st["ears"][i]) + 0.05 - y) * 30, 0, 1))
        if reach > 0 and i < 5 and i % 2 == odd:  # got hold of the next one's ear
            length = 0.8 * reach
            ears = np.maximum(ears, (off > rx * 0.6) * (off < length) * (y < 0.13))
    if scene == 3:  # the long ears, floor to ceiling, twanging
        for i, grip in ((0, odd), (2, 1 - odd)):
            off = (w - float(at[i]) + 2) % 4 - 2
            grown = 0.18 + 0.82 * (pull if grip else 1 - pull)
            strip = (np.abs(off) < 0.19) * st["two"]
            ears = np.maximum(ears, strip * (np.abs(y - (1.0 if grip else 0.0)) < grown))
    dim = 0.75 * alive * (0.55 + 0.45 * belly + 0.2 * storm)
    rgb *= (1 - np.maximum(blob, ears))[:, None]
    rgb *= s.light
    seen = max(s.hero_light, s.light)
    rgb += c["lump"] * (blob * (1 - ears) * dim * 1.25 * seen)[:, None]
    rgb += c["belly"] * (core * (1 - ears) * belly * alive * 0.9 * seen)[:, None]
    rgb += c["ear"] * (ears * alive * (0.75 + 0.35 * belly) * seen)[:, None]

    # --- slap ------------------------------------------------------------------------------------
    if st["slap"] < 1.6:
        off = np.abs((w - st["where"] + 2) % 4 - 2)
        fall = 1 - min(1.0, st["slap"] / 0.22) ** 2
        fade = 1.0 if st["slap"] < 0.35 else float(np.exp(-(st["slap"] - 0.35) / 0.22))
        sole = (off < 0.13) * (y > fall) * (y < fall + 0.42) + (off < 0.30) * (y > fall - 0.01) * (y < fall + 0.09)
        rgb += c["slipper"] * (np.minimum(sole, 1) * fade * alive * s.light)[:, None]
    if since < 2:  # the burst: a ring of belly light thrown out from the corner it was in
        off = np.abs((w - st["goal"] + 2) % 4 - 2)
        front = np.abs(np.sqrt(off * off + y * y) - 1.1 * since)
        rgb += c["belly"] * (np.clip((0.24 - front) * 20, 0, 1) * (1 - since / 2))[:, None]
