"""A needle embroidering the night sky. A silver point dives in at one edge of the cube and comes up at another, one
stitch to every synth note, and leaves a running seam of pale gold through a navy dusk; high notes take long stitches
and low ones short. In the breakdown only the seam is left, twinkling, and the needle waits. At the drop somebody tugs
the thread: the whole sky puckers into one top corner, then every stitch flies loose, and falling stars with long gold
tails pour out of that corner over the edges. The second time the sky puckers low down and the stars fall upwards."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "9126293_Shooting_Stars_Original_Mix", "artist": "", "bpm": 125.0, "seconds": 235}
SWATCHES = {"navy": "#0a1a8c", "gold": "#ffd27a", "ember": "#e07018", "needle": "#eef5ff", "knot": "#ff6fae"}
# The seam: along an edge, then under the cloth to one that doesn't touch it, until all twelve are sewn
SEAM = ((2, 3), (7, 5), (4, 0), (1, 3), (6, 7), (5, 1), (0, 2), (6, 4), (3, 7), (4, 5), (0, 1), (2, 6))
STARS = 10
TAIL = 0.7  # of an edge


def _falls(cube, corner):
    """Every way down (or up) out of a corner, three edges long: lights, and how far along they are."""
    ways = []
    for a, b, d in ((4, 2, 1), (1, 2, 4), (2, 1, 4), (2, 4, 1), (4, 1, 2), (1, 4, 2)):
        at, idx, far = corner, [], []
        for k, turn in enumerate((a, b, d)):
            i, p = cube.route(at, at ^ turn)
            idx.append(i), far.append(p + k)
            at ^= turn
        ways.append((np.concatenate(idx), np.concatenate(far).astype(np.float32)))
    return ways


def setup(cube):
    xyz = cube.xyz.astype(np.float32)
    rng = cube.rng
    place = np.full(cube.n, -9.0, np.float32)  # how far along the whole seam each light is, in edges
    for k, (a, b) in enumerate(SEAM):
        i, p = cube.route(a, b)
        keep = np.isin(i, np.flatnonzero(cube.edges))
        place[i[keep]] = k + (p[keep] - 0.13) / 0.74
    tuck = {c: (np.linalg.norm(xyz - cube.corner_xyz[c], axis=1) / 2.7).astype(np.float32) for c in (7, 1)}
    return {"hero": Hero("lead", 330, 1500), "score": Score(fade=False), "y": xyz[:, 1], "place": place, "dash": (place > -5) & ((place * 4) % 1 < 0.46), "tuck": tuck,
            "falls": {c: _falls(cube, c) for c in (7, 1)}, "grain": rng.random(cube.n).astype(np.float32),
            "head": 0.0, "goal": 0.0, "flash": 0.0, "beat": 0.0, "sky": 0.0, "tug": 999.0, "turn": 0,
            "loud": 0.0, "usual": 0.0, "heard": 0.0, "rise": 0.0, "loose": False, "full": 0.0, "thin": 0.0, "tugs": 0,
            "way": rng.integers(0, 6, STARS), "gone": np.full(STARS, 9.0), "pace": np.ones(STARS), "pink": np.zeros(STARS, bool),
            "rng": rng}


def _launch(st, many, pace, late=0.0):
    """Send off the stars that have been gone the longest."""
    for i in np.argsort(-st["gone"])[:many]:
        if st["gone"][i] < 3 + TAIL:
            break  # they're all still falling
        st["way"][i] = st["turn"] % 6
        st["turn"] += 1
        st["gone"][i] = -late * st["rng"].random()
        st["pace"][i] = pace * (0.8 + 0.4 * st["rng"].random())
        st["pink"][i] = st["turn"] % 5 == 0


def _tugged(f, st, s, beats):
    """True when the full band comes in. This song grows in steps and seldom stops, so listen for a jump in weight."""
    wave = f.audio.wave
    now = f.energy * 0.3 if wave is None or len(wave) < 32 else float(np.sqrt(np.square(np.asarray(wave).mean(axis=1)).mean()))
    if now < 0.004 or f.dt <= 0:
        return False
    if st["heard"] < 1:
        st["loud"] = st["usual"] = now
    st["heard"] += beats
    st["loud"] += (now - st["loud"]) * (1 - np.exp(-beats / 0.4))
    st["usual"] += (now - st["usual"]) * (1 - np.exp(-beats / 9))
    st["rise"] = st["rise"] + beats if st["loud"] > 1.5 * st["usual"] else 0.0
    if st["loose"]:  # it's over when the band has been gone for a bar
        st["full"] = max(st["full"] * np.exp(-beats / 200), st["usual"] if st["tug"] > 8 else st["loud"] * 0.9)
        st["thin"] = st["thin"] + beats if st["loud"] < 0.68 * st["full"] else 0.0
        st["loose"] = st["thin"] < 4
    ready = st["heard"] > 26 and st["tug"] > 30 and st["rise"] > 0.2
    if (ready or s.drop and st["tug"] > 30) and (s.ear.beat or s.ear.kick or st["rise"] > 1.2):
        st.update(loose=True, full=st["loud"] * 0.9, thin=0.0, tugs=st["tugs"] + 1)
        return True
    return False


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, y = s.ear, st["y"]
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["gone"][:] = 9.0
        st.update(tug=999.0, heard=0.0, rise=0.0, loose=False)
    st["beat"] += beats
    if ear.beat:
        st["beat"] += (round(st["beat"]) - st["beat"]) * 0.6
    if _tugged(f, st, s, beats):
        st["beat"], st["tug"] = 0.0, 0.0
        st["gone"][:] = 9.0
    before, st["tug"] = st["tug"], min(999.0, st["tug"] + beats)
    corner = 1 if st["tugs"] > 0 and st["tugs"] % 2 == 0 else 7
    loose = st["loose"]
    scene = int(st["tug"] // 32) % 3

    # --- the needle takes a stitch for every note -----------------------------------------------------
    if h.note:
        st["goal"] = max(st["goal"], st["head"]) + 0.25 + 0.35 * float(np.clip(h.pitch, 0, 1))
        st["flash"] = 1.0
    st["flash"] *= np.exp(-beats / 0.5)
    st["head"] += (st["goal"] - st["head"]) * (1 - np.exp(-beats / 0.10))
    st["goal"] += beats * 0.04  # and creeps on by itself
    if st["head"] > 1200:
        st["head"] -= 1200
        st["goal"] -= 1200
    head = st["head"]

    # --- dusk: a dim navy hem that rises and sinks, never the whole sky ----------------------------------
    st["sky"] += beats / 32
    level = 0.55 + 0.35 * np.sin(6.283 * st["sky"])
    band = np.abs(y - level) < 0.16 + 0.10 * ear.rumble
    rgb[band] += c["navy"] * ((0.45 + 0.35 * ear.thump * s.drive) * alive * (0.35 if loose else 1.0))

    # --- the seam behind it, as dashes ----------------------------------------------------------------------
    behind = (head - st["place"]) % 12
    seam = st["place"] > -5
    pucker = st["tug"] < 2.0
    if pucker:  # tugged: each dash runs into the corner, and what's further off comes later
        gap = st["tuck"][corner]
        pull = np.clip(st["tug"], 0, 1) ** 0.7
        edge = 1.75 * (1 - pull) + 0.16
        creases = (gap / max(0.12, 1 - 0.75 * pull) * 5 + 2 * st["tug"]) % 1 < 0.45
        fold = np.clip(1 - st["tug"] / 1.6, 0, 1)
        rgb += c["gold"] * (creases * (gap < edge) * 1.1 * (0.4 + 0.6 * fold))[:, None]
        rgb += c["needle"] * ((np.abs(gap - edge) < 0.05) * fold * 1.2)[:, None]
        rgb += c["knot"] * ((gap < 0.17) * 1.0)[:, None]
    else:
        long_ = 4.5 if not loose else 1.8
        sewn = np.flatnonzero(st["dash"] & (behind < long_))
        old = 1 - behind[sewn] / long_
        twinkle = 0.75 + 0.25 * np.sin(6.283 * (st["beat"] / 4 + st["grain"][sewn]))
        thread = (0.24 + 0.55 * old * old) * twinkle
        rgb[sewn] += c["gold"] * (thread * alive * (0.45 if loose else 0.8 + 0.4 * (s.drive < 0.5)))[:, None]

    # --- the stars: all the stitches flying loose ----------------------------------------------------------------
    if before < 1.0 <= st["tug"]:
        _launch(st, 8, 1.0, late=2.0)
    if loose and st["tug"] > 2:
        if ear.beat and (scene != 2 or ear.beats % 2 == 0):  # one a beat, then faster, then in pairs
            _launch(st, 1 + (scene == 2), (0.75, 1.1, 0.85)[scene])
    elif not loose and s.drive > 0.5 and s.opened >= 32 and ear.beat and s.opened % 8 == 0:
        _launch(st, 1, 0.45)  # the odd one gets away early
    st["gone"] += beats * st["pace"]
    flying = np.flatnonzero(st["gone"] < 3 + TAIL)
    for i in flying:  # touch only the lights each star is passing
        idx, far = st["falls"][corner][st["way"][i]]
        gap = st["gone"][i] - far
        on = np.flatnonzero((gap > 0) & (gap < TAIL))
        idx, gap = idx[on], gap[on]
        hot = np.square(1 - gap / TAIL)[:, None]
        star = (c["ember"] * (1 - hot) + c["gold"] * hot) * (hot * 0.95 * alive)
        star[gap < 0.13] = c["knot"] if st["pink"][i] else c["needle"]
        rgb[idx] = np.maximum(rgb[idx], star)

    rgb *= s.light * (1 - 0.35 * h.shine * (not loose))

    # --- the needle itself, on top ------------------------------------------------------------------------------------
    if not pucker:
        ahead = (st["place"] - head + 6) % 12 - 6
        point = seam & (np.abs(ahead) < 0.11)
        eye = seam & (np.abs(ahead + 0.2) < 0.035)
        glint = 0.55 + 0.65 * max(st["flash"], h.shine * h.level)
        rgb[point] = c["needle"] * (glint * alive * s.hero_light)
        rgb[eye] = c["needle"] * (0.6 * glint * alive * s.hero_light)
        # where it dives in, the other side of the cloth dimples: the start of the next edge glows
        dive = seam & (np.abs((st["place"] - np.floor(head) - 1.07 + 6) % 12 - 6) < 0.07)
        rgb[dive] += c["knot"] * (st["flash"] * 0.8 * alive * s.hero_light)
