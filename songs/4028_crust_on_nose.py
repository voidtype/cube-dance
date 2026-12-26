"""Performing dogs. A caramel dog sits in each front corner post: a solid block with pricked ears, a wide cherry collar and
white paws that take turns on the tambourine. In the verses they crouch low, bobbing in turn like a soul group's
side-step, a tail sweeping the dim ground, a buttery square of crust balanced on one snout until a shout flicks it over
the roof to the other dog, who snaps it out of the air with a white clack. When the chorus lands both dogs leap to the
full height of the posts and the crust draws one thick butter streak right round the roof edge, held for eight beats and
bitten off in a front corner. In the second chorus two crusts chase round opposite ways, and the dogs change posts, one
running over the front rail and one along the ground."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Ain't Too Proud To Beg", "artist": "The Temptations", "bpm": 117.68, "seconds": 156}
SWATCHES = {"caramel": "#c8560c", "butter": "#ffc21a", "cream": "#fff0d2", "cherry": "#e8002e"}
FUR, BUTTER, CREAM, CHERRY = range(4)
HOLD = 8.0      # beats the full-height leap lasts, and the streak round the roof


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    front, post = z > 0.71, g.post | g.corner
    roof, floor = (y > 0) & ~post, (y < 0) & ~post
    face = front
    # The way from the left post to the right one, over the front rail or along the ground: a post is 2 long, a rail 2
    over = np.where(post, np.where(x < 0, y + 1, 5 - y), 3 + x)
    under = np.where(post, np.where(x > 0, 1 - y, 5 + y), 3 - x)
    return {"hero": Hero("voice", 260, 1100), "score": Score(fade=False), "x": x, "y": y, "front": front, "post": post,
            "roof": roof, "floor": floor, "rim": (y > 0.86) | front & roof, "right": x > 0,
            "over": np.where(face & ~floor, over, 99.0).astype(np.float32),
            "under": np.where(face & ~roof, under, 99.0).astype(np.float32),
            # A thrown crust's way across the front, from the left post to the right: -3 to 3
            "arc": np.where(face & ~floor, np.where(post, np.sign(x) * (2 - y), x), 9.0).astype(np.float32),
            "ear": (0.10 * np.sign(np.abs(x) - 0.85)).astype(np.float32),
            "round": ((np.arctan2(x, z) / TAU) % 1.0).astype(np.float32),   # 0 in the middle of the front, rising to the right
            "jaw": g.gaps[:, [int(np.argmin(np.abs(cube.corner_xyz - np.array(at) * np.abs(cube.corner_xyz).max()).sum(1)))
                              for at in ((-1, 1, 1), (1, 1, 1))]].astype(np.float32),
            "bob": np.array([-0.55, -0.55]), "foot": 0, "paw": 0, "pat": 0.0, "clack": 0.0, "bit": 0, "side": 0, "toss": 99.0,
            "rest": 0.0, "wag": 0.0, "spin": 0.0, "lean": 0.0, "kick": 0.0, "hang": 0.0, "act": 99.0}


def render(f, rgb):
    st, h, c = f.state, f.state["hero"], f.colour
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    x, y, front, post, right, floor, roof = (st[k] for k in ("x", "y", "front", "post", "right", "floor", "roof"))
    beats, alive = dt / s.span, min(1.0, 3 * f.energy)
    drive = max(s.drive, ear.drive)
    chorus = s.storm if s.drops else 0.0
    if f.discontinuity:
        st.update(toss=99.0, rest=0.0, clack=0.0, act=99.0)
    was, st["act"] = st["act"], min(99.0, st["act"] + beats)
    if s.drop:
        st["act"], st["toss"], st["rest"], st["clack"] = 0.0, 99.0, 0.0, 0.0
    act, pair = st["act"], s.drops > 1
    leap = act < (2 * HOLD if pair else HOLD)
    if ear.beat:
        st["foot"] += 1
        st["kick"] = 1.0
    if ear.snap and st["pat"] < 0.35:
        st["paw"] += 1
        st["pat"] = 1.0
    st["kick"] *= np.exp(-beats / 0.6)
    st["pat"] *= np.exp(-beats / 0.6)
    st["clack"] *= np.exp(-beats / 0.6)
    st["spin"] += beats * 0.75
    st["wag"] += beats * (0.25 + 0.35 * ear.rumble)
    st["lean"] += (np.sin(TAU * st["spin"] / 3) * (0.3 + 0.7 * h.level) - st["lean"]) * (1 - np.exp(-beats / 0.3))

    # How tall each dog sits, left then right. Low in a verse, lower still as a chorus comes, right up when it lands.
    up = st["foot"] % 2
    turn = np.array([1.0, -1.0]) * (1 if up else -1)
    if leap:
        goal = np.array([1.2, 1.2])
    elif chorus > 0.5:
        goal = 0.25 + 0.38 * turn
    else:
        goal = (-0.50 + 0.16 * turn * (0.4 + 0.6 * drive)) - (0.16 if s.togo < 4 else 0.0)
    st["bob"] += (goal - st["bob"]) * (1 - np.exp(-beats / (0.10 if leap else 0.15)))
    snout = st["bob"]
    top = np.where(right, snout[1], snout[0]).astype(np.float32) + st["ear"]
    if leap:
        top = np.where(front, top, -0.35)             # the back row stays down, so the two in front stand alone

    # The toss, between the big scenes. A shouted note starts it, or a long wait.
    st["rest"] += beats
    flying = st["toss"] < 4.0
    if not leap and not flying and s.togo > 5 and st["rest"] > (4 if chorus > 0.5 else 10) and (h.note and h.level > 0.4 or st["rest"] > 20) and f.energy > 0.15:
        st["toss"], st["hang"], flying = 0.0, 0.0, True
    if flying:
        hold = 1.5 < st["toss"] < 3.0 and h.on and st["hang"] < 2.0  # it hangs for as long as he holds the note
        st["hang"] += beats * hold
        st["toss"] += beats * (0.15 if hold else 1.0)
        if st["toss"] >= 4.0:
            st["side"] ^= 1
            st["clack"], st["bit"], st["rest"], flying = 1.0, st["side"], 0.0, False

    ink = np.zeros((4, len(x)), np.float32)
    calm = 0.0 if leap else 1.0 - 0.6 * chorus
    # --- the dogs. In the second chorus they change posts, two beats running and two sitting up
    swap = leap and pair and act > 2 and (act - 2) % 4 < 2
    here = np.where(front, 1.0, 0.45)
    if swap:
        run = 4 * ((act - 2) % 4) / 2
        run = 4 * (run / 4) ** 2 * (3 - 2 * run / 4)
        for way in (st["over"], st["under"]):
            at = way - run
            dog = (at > 0) & (at < 2)
            ink[FUR] += dog * 1.2
            for a, b, tone in ((1.35, 1.62, CHERRY), (1.80, 2.0, CREAM), (0.45, 0.72, CREAM)):
                part = (at > a) & (at < b)
                ink[FUR] *= ~part
                ink[tone] += part
        ink[FUR] += post * ~front * (y < -0.35) * 0.5
    else:
        tall = post & (y < top)
        gap = top - st["ear"] - y
        if leap:                                   # measured from the top of the post once it's all dog
            gap = np.minimum(gap, 1.0 - y)
        big = 1.0 if leap or chorus > 0.5 else 0.6
        ink[FUR] = tall * here * (0.70 + 0.35 * st["kick"] + 0.15 * chorus + 0.2 * leap)
        collar = post & (gap > 0.32 * big) & (gap < 0.62 * big)
        nose = post & front & (gap > 0) & (gap < 0.12) & tall
        # Paws: white blocks held out down the post, one then the other, patting the tambourine
        reach = (0.95 + 0.25 * st["pat"]) * big
        mine = np.full(len(x), True) if leap else right == (st["paw"] % 2 == 1)
        paws = post & front & (np.abs(gap - reach) < 0.13 * big) & mine
        ink *= 1 - (collar | nose | paws)
        ink[CHERRY] += collar * here
        ink[CREAM] += nose * 0.8 + paws * (0.7 + 0.3 * st["pat"])
    # --- the ground: dim, with a tail sweeping over it. All dark while they leap.
    if calm > 0.05:
        ink[FUR] += floor * np.where(front, 0.30, 0.18) * calm
        tail = floor & (np.abs(x - 0.55 * np.sin(TAU * st["wag"])) < 0.30)
        ink[FUR] += tail * front * (0.35 + 0.30 * ear.rumble)
        jingle = roof & front & (np.abs(np.abs(x) - 0.85 * (1 - st["pat"])) < 0.20)
        ink[CHERRY] += jingle * st["pat"] * (0.4 + 0.5 * drive)
    if chorus > 0.1 and not leap:                  # the back row sings too, stepping round the roof behind them
        step = (np.floor(st["round"] * 16) + st["foot"]) % 4 < 2
        ink[CHERRY] += roof * ~front * step * chorus
        ink[FUR] += floor * front * (np.abs(x) < 0.9 * st["kick"]) * chorus * 0.6
    ink *= alive * (1.05 if leap else (0.62 + 0.38 * chorus) * (0.7 + 0.3 * drive))

    # --- the crust
    shine = alive * 1.1
    if leap:
        # Once round the roof edge and held; two crusts instead go opposite ways without stopping
        rim, a = st["rim"], st["round"]
        if pair:
            head = 0.125 + act / 4
            streak = ((head - a) % 1.0 < min(0.36, act / 4 + 0.05)) | ((head + a) % 1.0 < min(0.36, act / 4 + 0.05))
        else:
            gone = (a - 0.875) % 1.0               # from the left front corner, by way of the crowd
            streak = (gone < act / 2 + 0.06) & (gone >= (act - HOLD + 1.0))
        streak = streak & rim
        ink *= 1 - streak
        ink[BUTTER] += streak * shine * (0.85 + 0.15 * st["kick"])
    else:
        side = st["side"]
        sign = 1 if side else -1
        if not flying:
            low = min(snout[side] + 0.05 + 0.10 * abs(st["lean"]), 0.62)
            tilt = 0.9 * st["lean"] * (np.abs(x) - 0.86)   # it tips: the outer strips ride higher than the inner, then lower
            crust = front & post & (right == bool(side)) & (y > low + tilt) & (y < low + tilt + 0.44)
            clear = front & post & (right == bool(side)) & (y > low + tilt - 0.08) & (y < low + tilt + 0.54)
        else:
            t, from_, to = st["toss"], 2 - snout[side], 2 - snout[side ^ 1]
            if t < 1.0:
                at = sign * (from_ + (1 - from_) * (1 - (1 - t) ** 2))
            elif t < 1.5:
                at = sign * (1 - 2 * (t - 1))
            elif t < 3.0:
                at = 0.10 * np.sin(TAU * st["spin"])
            else:
                at = -sign * to * (t - 3.0) ** 0.7
            wide = 0.24 + 0.12 * np.abs(np.sin(TAU * st["spin"] * 1.5))
            crust, clear = np.abs(st["arc"] - at) < wide, np.abs(st["arc"] - at) < wide + 0.10
            if 0.8 < t < 3.2:                      # the gold blur, whirling round the whole roof
                blur = st["rim"] & ((st["round"] * 2 - st["spin"]) % 1.0 < 0.42) & ~clear
                ink *= 1 - blur
                ink[BUTTER] += blur * ((0.35 + 0.4 * chorus) * alive)
        ink *= 1 - clear
        ink[BUTTER] += crust * shine

    # --- clack: a whole front corner snaps shut, white. Both corners when there are two crusts.
    end = 2 * HOLD if pair else HOLD
    if was < end <= act < end + 1:
        st["clack"], st["bit"] = 1.0, 2 if pair else 0
    if st["clack"] > 0.04:
        wide = 0.42 if act < end + 4 else 0.24
        near = st["jaw"].min(axis=1) if st["bit"] == 2 else st["jaw"][:, st["bit"]]
        jaw = near < wide * (0.6 + 0.4 * st["clack"])
        ink *= 1 - jaw * st["clack"]
        ink[CREAM] += jaw * (st["clack"] * alive)
    rgb += ink.T @ np.stack([c["caramel"], c["butter"], c["cream"], c["cherry"]])
    np.clip(rgb, 0, 1, out=rgb)
