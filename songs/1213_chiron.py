"""Chiron, the healer who can't heal himself. A centaur in slate blue stands in profile across the front: his back
is a heavy bar slung between the two front posts, his legs are the posts below it, his chest and arm the right post
and the top rail. A toxic yellow arrow is stuck in the left leg. Every kick is a step, the bar sags on the bad side, and
every growl of the bass is the pain: a yellow bolt that shoots up that leg, over the top and into his chest.

The weight of this song comes and goes without warning, so he listens for it himself: each time it lands is a new act.
Quiet parts: he binds other people's wounds, a dull green bandage winding up all four posts. The drop: he rears, the bar
tips until its right end hits the top, and he tears the arrow out. Then he draws it on his own bow: a yellow string hauled
back across the front, let go on the snare, and each shot leaves one more corner burning as a star. Then he gallops.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Chiron", "artist": "Shades/Alix Perez/Eprom", "bpm": 160.0, "seconds": 210}
SWATCHES = {"slate": "#1a45b0", "hide": "#7fa6dc", "toxic": "#d8ff00", "herb": "#3f8a34", "star": "#fff0c4"}
STARS = (7, 3, 6, 2, 5, 1, 4, 0)  # corners in the order the arrows reach them, the front top pair first


def setup(cube):
    g = Place(cube)
    left, right, top = g.x < -.8, g.x > .8, g.y > .8
    # The way the pain goes: up the bad leg, along the top, down into the chest
    way = np.where(left, g.up, np.where(top, 1 + (g.x + 1) / 2, np.where(right, 3 - g.up, -9))).astype(np.float32)
    floor = g.y < -.8
    legs = left | right
    turn = ((g.around * 1.0 + 0.25) % 1.0).astype(np.float32)
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": g, "way": way, "floor": floor, "legs": legs,
            "left": left, "right": right, "top": top, "rail": (np.abs(g.x) <= .8), "turn": turn,
            "depth": np.where(g.z > .8, 1.0, 0.5).astype(np.float32),
            "leg": (g.x > 0) * 2 + (g.z > 0), "foot": np.hypot(g.x + 1, 0.6 * (g.z - 1)), "foot2": np.hypot(g.x - 1, 0.6 * (g.z - 1)),
            "hit": np.zeros(4), "step": 0, "shock": [], "pain": [], "hl": .5, "hr": .62, "sag": 0.0, "paw": 0.0,
            "draw": 0.0, "shot": 9.0, "from": 0.0, "stars": 0, "glow": np.zeros(8), "run": 0.0, "bind": 0.0, "tear": 9.0, "still": 0.0,
            "land": 999.0, "lands": 0, "rest": 99.0, "was": True}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["shock"], st["pain"] = [], []
        st.update(shot=9.0, tear=9.0, draw=0.0, stars=0, bind=0.0, land=999.0, lands=0, rest=99.0, was=True)
        st["glow"][:] = 0
    alive = min(1.0, 3 * f.energy)
    # --- the weight landing: it comes back after a rest, or the deck says the chorus is here
    chorus = bool(f.track and f.track.phrase and f.track.phrase.kind == "chorus")
    st["land"] += beats
    heavy = s.drive > .6 and ear.rumble > .4
    came = heavy and st["rest"] > 10 and (ear.beat or ear.kick)
    came = (came or chorus and not st["was"] or s.drop) and st["land"] > 20 and f.energy > .1
    st["was"] = chorus
    st["rest"] = 0.0 if heavy or came else st["rest"] + beats
    if came:
        st["land"], st["tear"], st["pain"] = 0.0, 0.0, []
        st["lands"] += 1
    land = st["land"]
    work = max(s.drive, .75 * np.clip((36 - land) / 4, 0, 1))  # how hard he's going
    light, hero_light = (1.0, 1.0) if land < 4 else (s.light, s.hero_light)
    order = ("gallop", "limp") if st["lands"] == 1 else ("rear", "bow", "gallop", "limp") if st["lands"] % 2 == 0 else ("bow", "gallop", "rear", "limp")
    scene = order[int(land // 32) % len(order)] if st["lands"] and work > .3 else "limp"
    rear, bow, gallop = scene == "rear", scene == "bow", scene == "gallop"

    # --- a step on every kick, on the diagonal pair whose turn it is
    st["hit"] *= np.exp(-beats / (.45 if gallop else .9))
    st["sag"] *= np.exp(-beats / .8)
    st["paw"] *= np.exp(-beats / .6)
    if ear.kick:
        st["step"] += 1
        bad = st["step"] % 2
        st["hit"][[1, 2] if bad else [3, 0]] = 1.0
        st["sag"], st["paw"] = (1.0 if bad else .35), 1.0
        st["shock"] = st["shock"][-2:] + [[0.0, bad]]

    # --- where his back is: how high it meets the left and the right posts
    to_l, to_r = (.34, 1.02) if rear else (.44, .70) if bow else (.52, .62)
    if rear:
        to_r -= .16 * st["paw"]
    k = 1 - np.exp(-beats / .35)
    st["hl"] += (to_l - st["hl"]) * k
    st["hr"] += (to_r - st["hr"]) * k
    bounce = .10 * np.sin(np.pi * st["paw"]) if gallop else 0.0
    line = st["hl"] - (.15 + .13 * work) * st["sag"] * (not rear) + bounce + (st["hr"] - st["hl"] + .16 * work * st["sag"] * (scene == "limp")) * (g.x + 1) / 2
    d = g.up - line
    thick = .11 + .08 * work + .05 * ear.thump
    back = np.clip((thick - np.abs(d)) * 30, 0, 1)
    below = st["legs"] * np.clip((-d - thick) * 30, 0, 1)
    if rear:  # the front hooves are off the ground
        below = below * np.where(st["right"], np.clip((d + .50 + .15 * st["paw"]) * 30, 0, 1), 1.0)
    stand = (.14 + .22 * work) + (.25 + .60 * work) * st["hit"][st["leg"]]
    if rear:
        stand = np.where(st["left"], .55 + .45 * ear.thump, stand)
    chest = st["right"] * np.clip((d - thick) * 30, 0, 1)
    arm = np.clip((g.x - (1 - 1.9 * h.level * (.35 + .65 * work))) * 12, 0, 1) * st["top"] * st["rail"]
    flesh = (.55 + .45 * ear.thump) * (.35 + .65 * work) * back + below * stand
    flesh = flesh + (chest + arm) * (.18 + .55 * h.level) * (.4 + .6 * work)
    dim = alive * st["depth"]
    rgb += c["slate"] * (flesh * dim * 1.6)[:, None]
    # the crack of the snare whitens his back
    rgb += c["hide"] * ((back + .7 * (chest + arm)) * dim * (.15 + .75 * ear.crack) * work)[:, None]

    # --- hooves: each one sends a jolt along the floor
    jolt = np.zeros(g.n, np.float32)
    for one in st["shock"]:
        one[0] += beats
        far = st["foot"] if one[1] else st["foot2"]
        jolt += np.clip((.24 + .16 * work - np.abs(far - 1.7 * one[0])) * 8, 0, 1) * np.exp(-one[0] / .9)
    if gallop:
        st["run"] += beats * 1.0
        jolt += (((g.x * .9 + g.z * .35 + st["run"]) % 1.0) < .42) * .75 * work
    rgb += c["hide"] * (jolt * st["floor"] * dim * (.35 + .65 * work))[:, None]

    # --- quiet: he binds what he can, a bandage winding up the posts
    calm = (1 - work) * (s.opened >= 8) * (land > 36)
    st["bind"] = min(1.1, st["bind"] + beats / 20) if calm > .4 else max(0.0, st["bind"] - beats / 3)
    if st["bind"] > .01:
        wrap = (g.up * 3.0 - st["turn"]) % 1.0
        cloth = (wrap < .42) * np.clip((st["bind"] - g.up) * 25, 0, 1)
        end = np.clip(1 - np.abs(st["bind"] - g.up) / .04, 0, 1)
        rgb += c["herb"] * ((cloth * (.42 + .25 * h.level) + .6 * end) * alive * st["depth"])[:, None]

    # --- the stars he has hit
    for j in range(st["stars"]):
        st["glow"][j] += (1 - st["glow"][j]) * (1 - np.exp(-beats / .5))
        idx = f.cube.corner[STARS[j]]
        blink = .30 + .30 * np.sin(2.2 * f.t + 9 * g.grain[idx]) ** 2 + .35 * ear.crack
        rgb[idx] += c["star"] * (blink * st["glow"][j] * alive * (.35 + .5 * work))[:, None]
    rgb *= light

    # --- the arrow and the pain, last, so they stay on top
    pay = alive * hero_light
    wide = np.zeros(g.n, np.float32)
    st["tear"] += beats
    if not bow:
        # stuck in the leg: a slanted shaft through the bad post, trembling with the bass
        shaft = np.abs(g.up - (.27 + .25 * (g.x + 1) - .10 * (g.z - 1))) < .035 + .02 * h.level
        if st["tear"] > 8:
            wide += shaft * st["left"] * (g.z > .3) * (.65 + .35 * h.level)
    if h.note and (work > .3 or st["still"] > 1.5):
        st["pain"] = st["pain"][-3:] + [[0.0, .5 + .5 * h.level]]
        st["still"] = 0.0
    st["still"] += beats
    for one in st["pain"]:
        one[0] += beats
        behind = .27 + one[0] * 2.2 - st["way"]
        tail = .30 + .65 * work
        wide += (behind > 0) * np.clip(1 - behind / tail, 0, 1) * (st["way"] > .2) * one[1] * np.clip(2.2 - one[0], 0, 1)
    if st["tear"] < 6:  # torn out: one long yellow rip over the whole of him
        behind = .1 + st["tear"] * 1.5 - st["way"]
        wide += (behind > 0) * (st["way"] > -1) * np.clip(1.25 - behind / 2.6, 0, 1) * np.clip((6 - st["tear"]) / 2, 0, 1)

    st["shot"] += beats
    if bow:
        st["draw"] = min(1.0, st["draw"] + beats / 2.2) if st["shot"] > 1.2 else 0.0
        if st["draw"] > .6 and (ear.snap or st["shot"] > 7.5 and ear.beat):
            st["from"], st["shot"], st["draw"] = .9 - 1.75 * st["draw"], 0.0, 0.0
            st["stars"] = min(8, st["stars"] + 1)
        pull = .9 - 1.75 * st["draw"]
        flat = st["rail"] * (g.z > -2)
        if st["shot"] > 1.2:
            wide += flat * (np.abs(g.x - pull) < .07)
            wide += flat * (g.x > pull) * (.16 + .16 * st["draw"])
        limb = st["right"] * (.25 + .45 * st["draw"])  # the bow itself bends as it's drawn
        rgb += c["hide"] * (limb * dim * light * np.clip(1.25 - np.abs(g.y) * (1 - st["draw"]), 0, 1))[:, None]
    if st["shot"] < 1.6:
        head = st["from"] + st["shot"] * 6
        wide += st["rail"] * (g.x < head) * (g.x > head - 1.4) * np.exp(-st["shot"] / 1.2)
        climb = (st["shot"] - .3) * 2.2
        wide += st["right"] * (np.abs(g.y) < climb) * (np.abs(g.y) > climb - .7) * np.exp(-st["shot"] / 1.2)
    wide = np.clip(wide, 0, 1.1) * pay * st["depth"]
    rgb *= (1 - .75 * np.clip(wide, 0, 1))[:, None]
    rgb += c["toxic"] * wide[:, None]
