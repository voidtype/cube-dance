"""Back to back, and only one fader. The front bottom edge is a crossfader with a white knob on it.
Icy blue on the left stacks up from the floor with the low end, amber on the right hangs from the
roof with the tops. In the intro the knob slides across and one side fades up as the other goes.

At the drop it's cut. A kick throws the knob to the blue end, a snare to the amber end, and every
fourth bar ends in a stutter. Each half of the cube only exists while the knob is there. What the
two play changes every eight bars: stacks, a record turning on each side wall that's scratched by the
throw, blocks fired along the roof, corners alone. Then the fader is stood up on the nearest post
and they fight over top and bottom instead of left and right, and after that the ends are swapped.
From the first beat to the last both of them keep playing in the other's gaps: each kick drives blue blocks in from the
left along the roof and floor, each snare amber blocks in from the right, till they collide, and the bass opens a wedge of
record turning on the front face.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "A.M.C - Back 2 Dance", "artist": "", "bpm": 174, "seconds": 172}
SWATCHES = {"ice": "#1f9dff", "amber": "#ff8a00", "knob": "#fbfdff", "rail": "#40506a"}
KNOBS = {"curve": Knob(.7, 0, 1), "stutter": Knob(1.0, 0, 1)}
PADS = {"cut": Pad("fire", "knob"), "swap": Pad("toggle", "amber")}


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    at = Place(cube)
    lying, along = cube.route(1, 5)
    standing, climb = cube.route(5, 7)
    ends = [np.asarray(cube.corner[i]) for i in (1, 5, 7)]
    wall = np.abs(x) > .94  # both side walls, each a square of posts and rails
    return {"hero": Hero("bass"), "score": Score(), "at": at, "x": x, "y": y, "z": z, "wall": wall,
            "lanes": [(i, q[i], np.where(z[i] > 0, 1.0, 0.65).astype(np.float32)) for i, q in
                      ((np.flatnonzero((np.abs(y) > .9) & (np.abs(z) > .9) & (np.abs(x) < 1.02)), x),
                       (np.flatnonzero(at.post & (np.abs(y) < 1.02)), y))],
            "face": np.flatnonzero((z > .9) & (at.post | at.corner)), "round": (np.arctan2(y, x) / TAU).astype(np.float32),
            "blue": 0.0, "gold": 0.0, "bass": 0.0, "turn": 0.0, "busy": 0.0,
            "post": np.asarray(cube.posts), "roof": (y > .9) & (np.abs(x) < 1.0) & ~at.corner,
            "corner": at.corner, "clock": (np.arctan2(y, z) / TAU).astype(np.float32),
            "fader": ((lying, along.astype(np.float32)), (standing, climb.astype(np.float32))), "ends": ends,
            "pos": .5, "to": 0.0, "from": .5, "held": 9.0, "slide": 0.0, "hit": 0.0, "side": 0,
            "disc": 0.0, "low": 0.0, "tops": 0.0, "shots": [], "steps": 0, "half": 0.0}


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["shots"].clear()
        st.update(held=9.0, hit=0.0)
    alive = .3 + .7 * min(1.0, 3 * f.energy)
    x, y = st["x"], st["y"]
    battle = s.since < 20 or s.drops and s.storm > .4
    act = s.scene % 12 if battle else 0
    upright = battle and act in (4, 5, 10)
    swapped = (battle and act in (6, 7, 8, 9)) != f.pad["swap"].active
    st["held"] += beats
    st["half"] += beats
    st["hit"] *= np.exp(-beats / .35)
    st["low"] = max(ear.thump, st["low"] * np.exp(-beats / .8), .25 * ear.rumble)
    st["tops"] = max(ear.crack, st["tops"] * np.exp(-beats / .8), .25 * ear.air)
    was = st["to"]

    # --- the hand on the fader
    if not battle:  # riding it across, quicker as the drop comes near
        period = 32 if s.opened < 32 else 16 if s.togo > 16 else 8
        st["slide"] += beats * (-1 if f.reverse else 1) / period
        st["to"] = .5 - .5 * np.cos(TAU * st["slide"])
        if ear.snap and s.drive > .3:  # little nervous nudges
            st["hit"] = .5
        goal = np.clip(st["to"] + .10 * st["hit"] * np.sign(.5 - st["to"]), 0, 1)
        st["pos"] += (goal - st["pos"]) * (1 - np.exp(-beats / .15))
        st["from"] = st["pos"]
        blend = np.clip(np.array([1 - st["pos"], st["pos"]]) * (1 + .6 * k["curve"]), 0, 1) ** 1.6
    else:  # cut
        if ear.beat:
            st["steps"] += 1
            st["half"] = 0.0
        stutter = ear.beats % 16 >= 14 and k["stutter"] > .5
        throw = None
        if s.drop:
            throw = 1.0
        elif stutter:
            if ear.beat or st["half"] > .5 and st["held"] > .42:
                throw = 1 - st["to"]
        elif ear.snap and st["held"] > .4:
            throw = 1.0
        elif ear.kick and st["held"] > .4:
            throw = 0.0
        if f.pad["cut"].pressed:
            throw = 1 - round(st["to"])
        if throw is not None and throw != round(was, 3):
            st["from"], st["to"], st["held"], st["hit"] = st["pos"], throw, 0.0, 1.0
            st["shots"] = st["shots"][-3:] + [[0.0, throw]]
        st["to"] = float(st["to"] > .5)
        st["pos"] += (st["to"] - st["pos"]) * (1 - np.exp(-beats / .05))
        blend = np.array([st["pos"] < .5, st["pos"] >= .5], np.float32) * (.80 + .35 * st["hit"])
    st["disc"] += beats * (.10 + .55 * st["hit"] * battle)

    # --- what each of them is playing. Their halves, then what's in them
    here = y > 0 if upright else x > 0
    look = (0, 1, 2, 3, 0, 1, 1, 2, 0, 3, 2, 1)[act]
    beat = max(st["low"], st["tops"])
    if look == 0:  # stacks: blue up from the floor, amber down from the roof, in hard blocks
        if upright:  # stood on its side: from the left wall, from the right
            tall = np.where(here, 1.30 - x, x + 1.30)
            where = np.abs(st["z"]) > .9
        else:
            tall = np.where(here, 1.36 - y, y + 1.36)
            # In the intro it's one post each. In the battle it's the whole side, joined up along its rails
            block = (st["z"] + 1.3) % .42 < .33
            where = st["post"] | g.corner | st["wall"] & block if battle or max(s.drive, st["busy"]) > .5 else (st["post"] | g.corner) & (st["z"] > 0)
        size = np.where(here, .35 + 2.1 * st["tops"], .35 + 2.1 * st["low"])
        size = np.ceil(size / .42) * .42
        shape = where & (tall < size) & (tall % .42 < .33)
    elif look == 1:  # a record on each wall, a third of it lit, pushed round by the cut
        spin = np.where(here, 1, -1) * (st["clock"] if not upright else g.around)
        shape = ((spin * 1.0 + st["disc"]) % 1 < .30) | ((spin + st["disc"] + .5) % 1 < .06)
        shape = shape & (st["wall"] | upright)
    elif look == 2:  # blocks fired from one end of the roof at the other, over a bare pair of posts
        shape = st["post"] & (np.where(here, y, -y) > .95 - 1.1 * beat) & (st["z"] > 0)
        for shot in st["shots"]:
            front = -1.3 + 2.4 * shot[0]
            gone = np.where(shot[1] > .5, -x, x) - front
            shape = shape | st["roof"] & (np.abs(gone) < .30) & (shot[0] < 1.2)
    else:  # nothing but corners, and the ends of the edges as it's thrown
        shape = g.arm < .25 + .55 * st["hit"]
    for shot in st["shots"]:
        shot[0] += beats
    st["shots"] = [q for q in st["shots"] if q[0] < 1.5]
    amount = blend[here.astype(int)] * shape * alive * (.75 + .25 * beat) * (1.0 if battle else .75)
    if look == 2:  # a shot belongs to whoever fired it, all the way over
        for shot in st["shots"]:
            if shot[1] == st["to"]:
                amount = np.where(st["roof"] & shape, .95 * alive, amount)
        here = np.where(st["roof"], st["to"] > .5, here)
    warm = here != swapped
    rgb += c["amber"] * (amount * warm)[:, None] + c["ice"] * (amount * ~warm)[:, None]

    # --- both of them at once, in whatever is still dark: as strong as the drums
    # An intro can be all drums and no weight, so count the hits as well
    st["busy"] = min(1.0, st["busy"] + .25) if ear.kick or ear.snap else st["busy"] * np.exp(-beats / 6)
    go = max(s.drive, .85 * st["busy"]) * alive * (1.0 if battle else .85)
    st["blue"] = 1.0 if ear.kick else st["blue"] * np.exp(-beats / .8)
    st["gold"] = 1.0 if ear.snap else st["gold"] * np.exp(-beats / .8)
    st["bass"] += (ear.rumble - st["bass"]) * (1 - np.exp(-f.dt / (.03 if ear.rumble > st["bass"] else .12)))
    st["turn"] += beats * (.125 + .25 * st["bass"]) * (-1 if f.reverse else 1)
    if go > .3:
        dark = rgb.max(axis=1) < .10
        left, right = (c["amber"], c["ice"]) if swapped else (c["ice"], c["amber"])
        i, q, near = st["lanes"][int(upright)]
        a, b = (np.ceil(2.1 * st[n] / .26) * .26 for n in ("blue", "gold"))
        solid = ((q + 1.3) % .26 < .20) & dark[i]
        if not s.drops:
            solid &= near > .9  # before the drop only the crowd's side of it
        ours = solid & (q + 1.3 < a) & ((st["blue"] >= st["gold"]) | (1.3 - q >= b))
        theirs = solid & (1.3 - q < b) & ~ours
        rgb[i] += left * (ours * near * (.40 + .45 * st["blue"]) * go)[:, None].astype(np.float32)
        rgb[i] += right * (theirs * near * (.40 + .45 * st["gold"]) * go)[:, None].astype(np.float32)
        i = st["face"]
        wedge = ((st["round"][i] + st["turn"]) * 2 % 1 < .10 + .55 * st["bass"]) & dark[i]
        much = wedge * (.30 + .50 * st["bass"]) * go
        mine = (y[i] if upright else x[i]) < 0
        rgb[i] += left * (much * mine)[:, None].astype(np.float32) + right * (much * ~mine)[:, None].astype(np.float32)

    rgb *= s.light

    # --- the fader itself: a thin slot, and the knob, the whitest thing there is
    led, along = st["fader"][int(upright)]
    show = alive * s.hero_light
    rgb[led] *= .15
    slot = (np.abs(along - .5) < .44) & (along * 20 % 1 < .22)
    rgb[led] += c["rail"] * (slot * .5 * show)[:, None]
    pos = .07 + .86 * st["pos"]
    cap = np.clip(1.5 - np.abs(along - pos) / (.045 + .02 * st["hit"]), 0, 1)
    if battle and st["held"] < .6:  # the smear of the throw
        a, b = sorted((.07 + .86 * st["from"], pos))
        cap = np.maximum(cap, ((along > a) & (along < b)) * .8 * (1 - st["held"] / .6) ** 2)
    rgb[led] += c["knob"] * (cap * 1.35 * show)[:, None]
    if battle and st["hit"] > .03:  # and it knocks against the end
        low, high = (1, 2) if upright else (0, 1)
        rgb[st["ends"][high if st["to"] > .5 else low]] += c["knob"] * (st["hit"] * .9 * show)
