"""One trombone slide on a wet Friday night. Slate rain ticks down the posts in fat drops, and along a single edge a
gold slide runs out and back to nine marks, stopping dead on each note of the guitar. Every eight bars it is
played from another edge of the front: the top, a post, the floor, the other post. A few boots by the floor don't
look up. When the band lifts, the rain stops, the slide goes past the end of its edge, down the front post, along
the floor and up the far post with a thick bright bell at its tip, and every place it stops keeps a white nick
burning. The second time two slides set off from the middle of the front edge in opposite directions, right round
the roof, and meet on the other side.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Sultans Of Swing", "artist": "", "bpm": 148.24, "seconds": 350}
SWATCHES = {"rain": "#4f8fe0", "gold": "#ff9a0c", "bell": "#fff0c0", "boot": "#a8320e"}
MARKS = 9
BOOTS = (-0.62, -0.30, 0.55)


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    at = Place(cube)
    # Round the front from its top right corner, 0 to 4: the top edge, a post, the floor and the other post
    front = np.flatnonzero(z > 0.95)
    fx, fy = x[front], y[front]
    loop = np.select([fy > 0.95, fx < -0.95, fy < -0.95], [(1.3 - fx) / 2.6, 1 + (1.3 - fy) / 2.6, 2 + (fx + 1.3) / 2.6],
                     3 + (fy + 1.3) / 2.6).clip(0, 4).astype(np.float32)
    # Round the roof from the middle of the front edge, 0 to 4
    roof = np.flatnonzero(y > 0.95)
    rx, rz = x[roof], z[roof]
    lap = np.select([rz > 0.95, rx < -0.95, rz < -0.95], [(1.3 - rx) / 2.6, 1 + (1.3 - rz) / 2.6, 2 + (rx + 1.3) / 2.6],
                    3 + (rz + 1.3) / 2.6)
    lap = ((lap - 0.5) % 4).astype(np.float32)
    wet = np.flatnonzero((np.abs(x) > 0.95) & (np.abs(z) > 0.95) & (y < 0.95))
    boots = [np.flatnonzero((y < -0.95) & (z > 0.95) & (np.abs(x - at_) < 0.13)) for at_ in BOOTS]
    posts = np.flatnonzero((np.abs(x) > 0.95) & (z > 0.95) & (y < 0.95))
    return {
        "guitar": Hero("lead", 330, 1250), "score": Score(fade=False), "ways": ((front, loop), (roof, lap)),
        "wet": wet, "lane": (((x > 0) * 2 + (z > 0))[wet] * 0.37 % 1).astype(np.float32), "h01": (y[wet] + 1.3) / 2.6, "boots": boots,
        "posts": posts, "hang": (1.0 - y[posts]) / 2.0,
        "nick": [np.zeros(len(front), np.float32), np.zeros(len(roof), np.float32)],
        "pos": 0.0, "to": 0.3, "slide": 0.3, "mark": 2, "ring": 0.0, "far": 1.0, "back": 1, "home": 0,
        "tap": 0.0, "low": 0.3, "high": 0.6, "held": 9.0, "solo": False, "last": False,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["guitar"]
    s = st["score"].follow(f, h)
    ear = s.ear
    if f.discontinuity:
        for n in st["nick"]:
            n[:] = 0
        st.update(solo=False, last=False, home=0, slide=0.3, to=0.3)
    step = 0.0 if f.freeze else min(f.dt / s.span, 0.5)
    alive = min(1.0, 5 * f.energy)
    st["pos"] += step
    if ear.beat:
        st["pos"] += 0.5 * (np.round(st["pos"]) - st["pos"])

    # --- where in the night we are -----------------------------------------------------
    if s.drop:  # near the end of the record it's the last solo, wherever the deck was started
        st["last"] = s.drops >= 2 or bool(f.track and f.track.duration and f.track.elapsed > 0.8 * f.track.duration)
    last = st["last"]
    solo = s.drops > 0 and (last or s.since < 72)
    if s.drop:
        # Straight off the end of its edge
        st["far"], st["back"], st["ring"] = 0.45 if last else 1.12, 1, 1.0
        st["to"] = st["far"]
        st["slide"] = 0.0 if last else 0.9
        for n in st["nick"]:
            n[:] = 0
    elif st["solo"] and not solo:
        st["home"], st["to"], st["slide"] = 0, 0.5, 0.1
    st["solo"] = solo
    home = (s.opened // 32) % 4
    if not solo and home != st["home"]:
        st["home"], st["slide"] = home, home + 0.05
        st["to"] = home + (st["mark"] + 0.9) / (MARKS + 0.4)
    home = st["home"]

    # --- the slide: a new mark on every note, there in no time, and dead still ----------------
    st["held"] += step
    # In a solo the guitar is buried in the band, so a beat with no clear note moves it on as well
    if h.note or solo and (ear.beat or ear.snap) and st["held"] > 0.8:
        st["held"] = 0.0
        # The whole edge is for the notes it has been playing lately, low ones near the corner
        st["low"] = min(h.pitch, st["low"] + 0.03 * (h.pitch - st["low"]))
        st["high"] = max(h.pitch, st["high"] + 0.03 * (h.pitch - st["high"]))
        reach = (h.pitch - st["low"]) / max(st["high"] - st["low"], 0.15)
        mark = int(np.clip(reach * MARKS, 0, MARKS - 1))
        if mark == st["mark"]:  # the same note again still has to be played
            mark += 1 if mark < 4 else -1
        st["mark"], st["ring"] = mark, 1.0
        if solo:
            st["far"] += st["back"] * (0.16 if last else 0.20)
            low, high = (0.45, 3.85) if last else (1.2, 3.8)
            st["back"] = -1 if st["far"] > high else 1 if st["far"] < low else st["back"]
            st["to"] = float(np.clip(st["far"] + (mark - 4) * 0.045, 0.1, 3.97))
        else:
            st["to"] = home + (mark + 0.9) / (MARKS + 0.4)
    st["ring"] *= np.exp(-step / (2.5 if h.on else 0.7))
    gap, most = st["to"] - st["slide"], (5.0 if solo else 7.0) * step
    st["slide"] = now = st["slide"] + float(np.clip(gap, -most, most))
    stopped = abs(gap) > 1e-4 and abs(st["to"] - now) < 1e-4

    # --- fat rain, one notch down on every half beat. It holds its breath as a solo starts --------
    dry = float(np.clip((s.since - 8) / 4, 0, 1)) if solo else 1.0
    if dry > 0:
        half = st["pos"] * 2
        tick, fresh = np.floor(half), half % 1
        fall = (st["h01"] * 1.3 + tick * 0.13 + st["lane"]) % 1.0
        i = np.flatnonzero(fall < 0.25)
        drop = np.where(fall[i] < 0.20, 1.0 - 0.35 * fresh, 0.35 * (1 - fresh))
        rain = drop * (0.70 + 0.30 * ear.crack) * dry * (0.45 if solo else 1.0) * alive
        rgb[st["wet"][i]] += c["rain"] * rain[:, None]
        if ear.kick:
            st["tap"] = 1.0
        st["tap"] *= np.exp(-step / 0.3)
        if solo or home != 2:
            for k, i in enumerate(st["boots"]):
                rgb[i] += c["boot"] * ((0.55 + 0.45 * st["tap"] * (k == ear.beats % 3)) * alive * dry)

    # --- the gold ----------------------------------------------------------------------
    rgb *= 1 - 0.30 * h.shine
    lit = max(0.30, h.level * h.shine)
    ring = st["ring"]
    where, u = st["ways"][1 if solo and last else 0]
    burn = st["nick"][1 if solo and last else 0]
    burn *= np.exp(-step / (90 if last else 48))
    glow = np.zeros(len(u), np.float32)
    bell = np.zeros(len(u), np.float32)
    if solo:
        size = 0.13 + 0.05 * ring
        for q in (u, (4 - u) % 4) if last else (u - 0.0,):
            glow = np.maximum(glow, (q < now) * (0.62 + 0.25 * lit))
            bell = np.maximum(bell, np.clip((size - np.abs(q - now)) * 40, 0, 1))
            if stopped:
                burn[np.abs(q - np.round(now * 5 + 0.5) / 5 + 0.1) < 0.026] = 1.0  # five to an edge, with gold between
        glow *= 1 - 0.7 * (burn > 0.1)
        bell = np.maximum(bell, 0.9 * (burn > 0.12) * np.sqrt(burn))
    else:
        v = u - home
        on = (v >= 0) & (v < 1)
        rgb[where[on]] *= 0.12  # nobody gets rained on under the slide
        glow = on * ((u < now) * (0.50 + 0.40 * lit) + (np.abs((v * (MARKS + 0.4) - 0.4) % 1 - 0.5) < 0.09) * 0.12)
        bell = on * np.clip((0.075 + 0.02 * ring - np.abs(u - now + 0.04)) * 50, 0, 1) * (0.6 + 0.4 * ring)
    i = np.flatnonzero((glow > 0) | (bell > 0))
    rgb[where[i]] = rgb[where[i]] * (1 - bell[i])[:, None] + c["gold"] * (glow[i] * (1 - bell[i]) * alive)[:, None]
    rgb[where[i]] += c["bell"] * (bell[i] * alive)[:, None]
    if solo and last:  # the gold runs off the roof and down the front posts on every beat
        p, hang = st["posts"], st["hang"]
        reach = 0.25 + 0.6 * float(np.exp(-(st["pos"] % 1) / 0.5)) * (0.5 + 0.5 * ear.rumble)
        i = np.flatnonzero(hang < reach)
        rgb[p[i]] = c["gold"] * ((0.75 - 0.45 * hang[i] / reach) * alive)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
