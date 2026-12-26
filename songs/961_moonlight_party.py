"""Paper parasols on a lake pier at midnight. Before the drop there's only one: a big milk-white disc with three dark
ribs, standing in one corner of the front, twirling on the lead and popping wider on the kick, over a strip of ink-blue
water. Every two bars it folds and opens again somewhere else.
When the weight comes back everything goes black for a beat. Then one long white line snaps right round the front, all
the parasols seen edge-on, and three big moon-blue discs open out of it the other way up, holding pools of moonlight.
They flip on the kick, one after another, then circle the frame, then grow ribs and spin. The third time they open they
are coral paper lanterns, and that belongs to that part alone.
"""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "4069670_Moonlight_Party_Original_Mix", "artist": "", "bpm": 130.0, "seconds": 413}
SWATCHES = {"ink": "#1420a8", "milk": "#fff2e2", "moon": "#3f86ff", "coral": "#ff4a2e"}
ALONE = ((-0.50, 0.45), (0.52, 0.40), (0.48, -0.45), (-0.52, -0.40))   # where the one stands, in turn
THREE = np.array([[-0.72, 0.36], [0.70, 0.52], [0.05, -0.76]], np.float32)


def cut(d, soft=0.03):
    return np.clip(0.5 - d / (2 * soft), 0, 1)


def setup(cube):
    p = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (p.x, p.y, p.z))
    front, back = np.flatnonzero(z > 0.7), np.flatnonzero(z < -0.7)
    lap = np.arctan2(x[front], -y[front]) / TAU % 1.0      # round the front from the middle of the floor
    rim = np.maximum(np.abs(x[front]), np.abs(y[front])) > 0.90
    floor = np.flatnonzero(y < -0.8)
    return {"hero": Hero("lead", 350, 1500), "score": Score(fade=False), "front": front, "lap": lap.astype(np.float32),
            "rim": rim.astype(np.float32), "floor": floor, "fx": x[floor], "fz": z[floor],
            "faces": ((front, x[front], y[front]), (back, -x[back], y[back])),
            "tilt": np.zeros(3), "goal": np.zeros(3), "pop": np.zeros(3), "blaze": np.zeros(3), "twirl": 0.0, "spin": 0.0,
            "orbit": 0.0, "orbit_to": 0.0, "drift": 0.0, "home": 0, "at": np.array(ALONE[0]), "fold": 1.0,
            "steps": 0, "open": False, "since": 99.0, "waiting": False, "one": 0, "lost": 0.0, "loud": 0.0}


def parasol(fx, fy, centre, size, lean, flat, spin, ribs, pools):
    """A disc seen at a slant. Gives its paper and its rim."""
    dx, dy = fx - centre[0], fy - centre[1]
    ca, sa = float(np.cos(lean)), float(np.sin(lean))
    u, v = dx * ca + dy * sa, (dy * ca - dx * sa) / flat
    r = np.hypot(u, v)
    paper = cut(r - size)
    if ribs:
        for k in range(3):
            a = TAU * (spin + k / 3)
            along, off = u * np.cos(a) + v * np.sin(a), np.abs(v * np.cos(a) - u * np.sin(a))
            paper = paper * (1 - (along > 0) * cut(off - 0.075, 0.02))
    if pools:                                              # one dark ring going out through the water
        ring = (spin * 4) % 1.0 * 1.3 * size
        paper = paper * (1 - 0.85 * cut(np.abs(r - ring) - 0.07, 0.02))
    return paper, cut(np.abs(r - size + 0.05) - 0.05)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, drive = s.ear, s.drive
    way = 0 if f.freeze else -1 if f.reverse else 1
    beats = f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(open=False, waiting=False, since=99.0, lost=0.0, loud=0.0, fold=1.0)
        st["goal"] = np.round(st["goal"])
        st["tilt"] = st["goal"].copy()
        st["blaze"][:] = st["pop"][:] = 0

    # --- when they open: a beat of black, the line, then the discs ---------------------------------------
    st["since"] += beats
    st["loud"] = st["loud"] + beats if drive > 0.8 and not st["open"] else 0.0
    if s.drop or st["loud"] > 96:                         # or someone started the song in the middle of it
        st.update(open=True, waiting=True, since=0.0, lost=0.0)
    elif st["waiting"] and st["since"] > 0.5 and (ear.beat or st["since"] > 1.2):
        st.update(waiting=False, since=0.0)
        st["goal"] = np.round(st["goal"]) + 1
        st["tilt"] = st["goal"] - 0.5                     # edge-on, all of them, at once
    st["lost"] = st["lost"] + beats if drive < 0.5 else 0.0
    if st["open"] and st["since"] > 24 and st["lost"] > 6:  # the weight has gone, so it's back to the one
        st.update(open=False, fold=0.0)
    if st["waiting"]:
        return
    since = st["since"]

    for name, last in (("pop", 0.45), ("blaze", 0.7)):
        st[name] *= np.exp(-beats / last)
    st["twirl"] *= np.exp(-beats / 0.5)
    hit = ear.beat or ear.kick and drive > 0.4
    if hit:
        st["steps"] += 1
    if h.note:
        st["one"] = (st["one"] + 1) % 3
        st["blaze"][st["one"]] = 1.0
        st["twirl"] = 1.5
    st["drift"] += way * beats / 16
    sway = np.sin(TAU * (st["drift"] + np.array([0, 0.33, 0.67])))
    front = st["front"]
    lake = np.sin(9 * st["fx"] + TAU * st["drift"] * 4) + np.sin(7 * st["fz"] - TAU * st["drift"] * 3)

    if not st["open"]:
        # --- the one parasol, and the lake ---------------------------------------------------------------------
        st["spin"] += way * beats * (0.03 + 0.05 * drive + 0.20 * st["twirl"])
        if hit and st["steps"] % 8 == 0:                  # it folds and moves on
            st["home"], st["fold"] = (st["home"] + 1) % 4, 0.0
            st["at"] = np.array(ALONE[st["home"]])
        if ear.kick:
            st["pop"][0] = 1.0
        st["fold"] = min(1.0, st["fold"] + beats / (0.7 if drive > 0.4 else 1.6))
        flat = max(0.05, st["fold"] * (0.92 + 0.06 * sway[0]))
        size = (0.86 + 0.13 * st["pop"][0] * drive) * f.size
        idx, fx, fy = st["faces"][0]
        paper, rim = parasol(fx, fy, st["at"], size, 0.6 + 0.3 * sway[1], flat, st["spin"], True, False)
        glow = alive * (0.34 + 0.14 * st["pop"][0] * drive + 0.26 * st["blaze"].max() * h.level * s.hero_light)
        rgb[idx] += c["milk"] * (np.maximum(paper, 0.8 * rim) * glow)[:, None]
        wet = (lake > 0.2 - 1.1 * ear.rumble * max(drive, 0.3)).astype(np.float32)
        wet *= 0.45 + 0.35 * ear.thump * drive
        rgb[st["floor"]] += c["ink"] * (wet * alive)[:, None]
        return

    # --- three of them, the other way up -----------------------------------------------------------------------
    coral = s.drops % 5 == 3                              # one part of the night is all lanterns
    tone, ground = (c["coral"], c["coral"] * 0.45) if coral else (c["moon"], c["ink"] * 0.8)
    act = int(max(0, since - 1)) // 32 % 3
    if hit and since > 4:
        k = st["steps"] % 3
        st["pop"][k] = 1.0
        if act == 1:
            st["orbit_to"] += 1 / 12
            if st["steps"] % 4 == 0:
                st["goal"][k] += 1
        elif act == 0 or st["steps"] % 2 == 0:
            st["goal"][k] += 1                            # over it goes
    if act != 1:
        st["orbit_to"] = np.round(st["orbit_to"])         # home again
    st["orbit"] += (st["orbit_to"] - st["orbit"]) * (1 - np.exp(-beats / 0.15))
    st["spin"] += way * beats * (0.06 + 0.10 * drive + 0.15 * st["twirl"])
    if since > 0.9:
        st["tilt"] += (st["goal"] - st["tilt"]) * (1 - np.exp(-beats / 0.30))

    if since < 2:
        drawn = cut(np.abs(st["lap"] - 0.5) - 0.52 * min(1.0, since / 0.25), 0.01)   # it snaps shut round the front
        line = drawn * st["rim"] * min(1.0, max(0.0, (2.0 - since) / 0.9))
        rgb[front] += c["milk"] * line[:, None]
    if since < 0.9:
        return
    rgb[st["floor"]] += ground * ((lake > 0.6) * alive * (0.4 + 0.5 * ear.rumble))[:, None]
    a = TAU * st["orbit"]
    ca, sa = np.cos(a), np.sin(a)
    for side, (idx, fx, fy) in enumerate(st["faces"]):
        water, white = np.zeros(len(idx), np.float32), np.zeros(len(idx), np.float32)
        for k in range(3):
            if side and k == 2:
                continue                                  # only two at the back, faint
            flat = max(0.07, abs(float(np.cos(np.pi * st["tilt"][k]))))
            size = float(0.58 + 0.10 * st["pop"][k] + 0.03 * sway[k]) * f.size
            x, y = THREE[k]
            centre = (x * ca - y * sa, x * sa + y * ca)
            paper, rim = parasol(fx, fy, centre, size, (0.5, -0.5, 0.0)[k] + 0.3 * sway[k], flat,
                                 st["spin"] + k / 3, act == 2, act != 2)
            water = np.maximum(water, paper * (0.72 + 0.28 * st["pop"][k]))
            white = np.maximum(white, rim * (0.25 + 0.55 * ear.crack) + paper * 0.55 * st["blaze"][k] * h.level)
        share = 0.45 if side else 1.0
        up = max(alive, float(since < 6)) * share
        rgb[idx] += tone * (water * up)[:, None] + c["milk"] * (white * up * s.hero_light)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
