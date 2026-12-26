"""One handrail, eleven steps, no music: just the voice counting him in.

The front of the cube is the spot. Its left post is a stair of eleven steps, and each syllable takes a small
cream dot up one. At the top he pops on to the rail: a thin line of cold steel along the top beam, slanting
through the corner's brace, down the right post, through the next brace and out along the floor. He grinds,
scraping up raw orange, clips it, bails, tumbles to the ground and has to walk back up. Every try gets a
little further, and the scrape stays where he got to.

Paving slabs run back along both sides from the front, rolling under him as fast as the voice pushes. In a chorus
the whole spot is there, with the same eleven steps on the back posts and slabs round behind.

A chorus skips the walk: he locks straight on in a long spray of sparks. Only the last chorus gets all the
way. The whole rail glows, and he rolls off into the dark.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "03. Kick Push (Acapella)", "artist": "", "bpm": 188.62, "seconds": 232}
SWATCHES = {"steel": "#5f9fd8", "cream": "#fff0cf", "raw": "#ff6212", "rust": "#a81a00"}
STEPS = 11
RAIL = np.array([(-1.02, 1.29), (0.90, 1.29), (1.29, 0.90), (1.29, -0.90), (0.90, -1.29), (-1.02, -1.29)])


def _along(p, points):
    """For each light: metres along a bent line to its nearest point, and metres away from it."""
    best, where, gone = np.full(len(p), 9.0), np.zeros(len(p)), 0.0
    for a, b in zip(points[:-1], points[1:]):
        long = np.linalg.norm(b - a)
        t = np.clip((p - a) @ (b - a) / long**2, 0, 1)
        away = np.linalg.norm(p - (a + t[:, None] * (b - a)), axis=1)
        near = away < best
        best[near], where[near] = away[near], gone + t[near] * long
        gone += long
    return where.astype(np.float32), best.astype(np.float32), gone


def _spot(u):
    """The place on the rail u metres from its start, and the way it runs there."""
    for i, (a, b) in enumerate(zip(RAIL[:-1], RAIL[1:])):
        long = np.linalg.norm(b - a)
        if u <= long or i == len(RAIL) - 2:
            break
        u -= long
    way = (b - a) / long
    return a + way * min(u, long), way


def setup(cube):
    front = np.flatnonzero(cube.xyz[:, 2] > 1.0)  # everything but the sparks happens on these lights
    x, y, _ = cube.xyz[front].T
    u, away, long = _along(cube.xyz[front, :2].astype(float), RAIL)
    stair = x < -1.0
    which = np.clip(((y + 1.35) / 2.7 * STEPS).astype(int), 0, STEPS - 1)
    tread = np.abs(y + 1.35 - (which + 0.5) * 2.7 / STEPS) < 0.062  # dark between the steps
    # The rest of the spot: slabs along the side and back beams, the same stairs up the back posts
    rest = np.flatnonzero(cube.xyz[:, 2] <= 1.0)
    bx, by, bz = cube.xyz[rest].T.astype(np.float32)
    column = (np.abs(by) < 1.0) & (np.abs(bx) > 1.0) & (bz < -1.0)
    path = 1.0 - bz + np.where(bz < -1.0, 1.3 - np.abs(bx), 0)
    step = np.clip(((by + 1.35) / 2.7 * STEPS).astype(int), 0, STEPS - 1)
    on = np.abs(by + 1.35 - (step + 0.5) * 2.7 / STEPS) < 0.062
    return {"rest": rest, "column": column & on, "slab": ~column, "path": path.astype(np.float32), "step_": step,
            "behind": bz < -1.0, "roll": 0.0, "hero": Hero("voice", 200, 1100), "score": Score(fade=False), "at": Place(cube), "u": u, "long": long,
            "front": front, "here_xyz": cube.xyz[front].astype(np.float32), "floor": y < -1.0,
            "rail": away < 0.085, "wide": away < 0.21, "stair": stair & tread, "which": which,
            "xyz": cube.xyz.astype(np.float32),
            "scrape": np.zeros(len(front), np.float32), "heat": np.zeros(len(front), np.float32),
            "mode": "count", "step": 0, "tries": 0, "here": 0.0, "goal": 0.3, "for": 0.0, "spray": 0.0, "lock": 9.0,
            "lift": np.zeros(STEPS), "fall": None, "splash": 9.0, "clock": 0.0, "chorus": False, "glory": 0.0}


def _last_chorus(f, drops):
    """Is this the final one? The deck knows. Without one, the third is it."""
    song = f.track if f.track and f.track.phrase else None
    if song is None:
        return drops >= 3
    after, rested = False, False
    now = song.elapsed or 0.0
    for part in song.phrases or ():
        if part.time <= now + 0.5:
            continue
        rested = rested or part.kind != "chorus"
        after = after or rested and part.kind == "chorus"
    return not after


def _lock_on(s, goal):
    s.update(mode="grind", here=0.0, goal=goal, lock=0.0)
    s["for"] = 0.0


def render(f, rgb):
    st, g, h, c = f.state, f.state["at"], f.state["hero"], f.colour
    s = st["score"].follow(f, h)
    level, shine = float(h.level), float(h.shine)
    beats, xyz, long = f.dt / s.span, st["xyz"], st["long"]
    if f.discontinuity:
        st["scrape"][:] = st["heat"][:] = 0
        st.update(mode="count", step=0, fall=None, splash=9.0, lock=9.0, spray=0.0, glory=0.0)
    alive, storm = float(min(1.0, 3 * f.energy)), float(s.storm) if s.drops else 0.0
    big = storm > 0.5
    st["clock"] += beats
    st["for"] += beats
    st["lock"] += beats
    st["splash"] += beats
    st["lift"] *= float(np.exp(-beats / 1.3))
    st["heat"] *= float(np.exp(-beats / 5.0))
    st["scrape"] *= float(np.exp(-beats / 150.0))
    st["glory"] *= float(np.exp(-beats / 7.0))

    # --- what he's doing --------------------------------------------------------------
    if s.drop:
        _lock_on(st, 1.0 if _last_chorus(f, s.drops) else min(0.85, 0.56 + 0.12 * s.drops))
    if st["mode"] == "count":
        if h.note:  # a step for each syllable, two at a time in a chorus
            for _ in range(2 if big else 1):
                st["lift"][min(st["step"], STEPS - 1)] = 1.0
                st["step"] += 1
        if st["step"] >= STEPS:
            st["tries"] += 1
            _lock_on(st, min(0.9, (0.45 if big else 0.16) + 0.075 * st["tries"]))
    elif st["mode"] == "grind":
        was = st["here"]
        st["here"] = min(long, was + beats * (0.72 if st["goal"] >= 1 else 0.42 if big else 0.30) * (0.25 + 0.9 * level))
        fresh = (st["u"] >= was - 0.05) & (st["u"] <= st["here"] + 0.02)
        st["heat"][fresh & st["wide"]] = 1.0
        st["scrape"][fresh & st["rail"]] = 1.0
        if st["here"] >= st["goal"] * long - 0.01:
            if st["goal"] >= 1.0:
                st.update(mode="roll", glory=1.0)
            else:
                spot, way = _spot(st["here"])
                st.update(mode="bail", fall=[*spot, *(way * 0.30 + (0, 0.16))])
            st["for"] = 0.0
    elif st["mode"] == "bail":
        x, y, vx, vy = st["fall"]
        vy -= 0.24 * beats
        x, y = np.clip(x + vx * beats, -1.29, 1.29), y + vy * beats
        st["fall"] = [x, y, vx, vy]
        if y < -1.28 or st["for"] > 9:
            st.update(mode="count", step=0, splash=0.0)
            st["for"] = 0.0
    elif st["for"] > 10:
        st.update(mode="count", step=0)
        st["for"] = 0.0
    grinding = st["mode"] == "grind"
    st["spray"] += (grinding * (0.35 + 0.65 * level) - st["spray"]) * (1 - np.exp(-beats / 0.5))

    # --- the spot: cold steel, and the orange he has scraped into it ------------------
    lit = np.zeros((len(st["front"]), 3), np.float32)
    cold = alive * (0.17 + 0.25 * level + 0.30 * storm) * (0.25 if st["mode"] == "roll" else 1.0)
    rail = st["rail"]
    lit[rail] += c["steel"] * cold
    if storm > 0.05:
        lit[st["wide"]] += c["steel"] * (0.22 * storm * alive)
    mark = np.where(rail, st["scrape"], 0) * alive * (0.34 + 0.40 * level + 0.2 * storm)
    lit += c["raw"] * mark[:, None]
    hot = st["heat"][:, None]
    lit += (c["rust"] * (1 - hot) + c["raw"] * hot) * (hot * (0.55 + 0.45 * storm) * alive)
    if st["glory"] > 0.02:  # he did it: the whole rail, white hot and cooling
        lit[st["wide"]] += (c["cream"] * st["glory"] + c["raw"] * (1 - st["glory"])) * st["glory"] ** 0.6

    # --- the stairs --------------------------------------------------------------------
    k, stair = st["which"], st["stair"]
    counting = st["mode"] == "count"
    done = (np.arange(STEPS) < st["step"]) * counting
    tread = stair * (0.05 + 0.30 * done[k] + 0.30 * storm) * alive
    lit += c["steel"] * tread[:, None]
    lit += c["cream"] * (stair * st["lift"][k] * (0.95 if counting else 0.5) * alive)[:, None]

    # --- the rest of the spot: slabs rolling away under him, and the stairs again behind -----
    st["roll"] += beats * (0.05 + 0.26 * level + 0.12 * storm)
    slab = (st["path"] * 1.7 - st["roll"]) % 1.0
    slab = st["slab"] * (slab < 0.38 + 0.06 * storm) * np.where(st["behind"], storm, 1.0)
    power = alive * (0.30 + 0.12 * level + 0.30 * storm)
    stone = slab * power + st["column"] * (alive * (0.10 + 0.32 * done[st["step_"]] + 0.42 * storm))
    rgb[st["rest"]] += c["steel"] * stone[:, None].astype(np.float32)

    # --- sparks ---------------------------------------------------------------------------
    spot, way = _spot(st["here"])
    if st["spray"] > 0.03:
        gap = xyz - np.array([*spot, 1.28], np.float32)
        far = np.sqrt(np.square(gap).sum(axis=1)) + 1e-3
        back = np.array([-way[0], -way[1] - 0.35, -0.45], np.float32)
        lean = gap @ (back / np.linalg.norm(back)) / far
        reach = (0.6 + 2.6 * storm) * (0.45 + 0.55 * st["spray"])
        streak = (g.grain * 5 + far * 0.8 - st["clock"] * 0.8) % 1.0 < 0.5
        spark = (lean > 0.50) * streak * np.clip(1.25 * (1 - far / reach), 0, 1) * st["spray"]
        white = np.clip(1 - 1.6 * far / reach, 0, 1)[:, None]
        rgb += (c["raw"] * (1 - white) + c["cream"] * white) * (spark * alive)[:, None]
    if st["lock"] < 5 and s.since < 6:  # wheels on steel: a hard shell rings out from where he landed
        gap = np.linalg.norm(xyz - np.array([-1.02, 1.29, 1.28], np.float32), axis=1)
        ring = np.abs(gap - 0.95 * st["lock"]) < 0.13
        rgb += c["cream"] * (ring * 0.9 * (1 - st["lock"] / 5))[:, None]
    if st["splash"] < 3:  # and concrete
        x = st["fall"][0] if st["fall"] else 0.0
        run = np.abs(np.abs(st["here_xyz"][:, 0] - x) - 0.45 * st["splash"]) < 0.07
        lit += c["raw"] * (run * st["floor"] * (1 - st["splash"] / 3) * 0.8)[:, None]

    # --- him, last so he stays on top -------------------------------------------------
    size = 0.17
    if counting:
        spot = np.array([-1.27, -1.35 + (max(0, min(st["step"], STEPS) - 1) + 0.5) * 2.7 / STEPS])
    elif st["mode"] == "bail":
        spot = np.array(st["fall"][:2])
        size = 0.20 + 0.07 * np.sin(4 * st["for"])
    elif st["mode"] == "roll":  # away along the floor and gone
        spot = np.array([-1.02 - 0.05 * st["for"], -1.29])
        size = 0.17 * max(0.05, 1 - st["for"] / 8)
    him = np.clip(1.8 - 1.8 * np.linalg.norm(st["here_xyz"] - np.array([*spot, 1.28], np.float32), axis=1) / (size * f.size * 1.35), 0, 1)
    him = him.astype(np.float32)[:, None]
    front = st["front"]
    rgb[front] = (rgb[front] + lit) * (1 - him) + c["cream"] * (him * (alive * (0.6 + 0.4 * shine)))
