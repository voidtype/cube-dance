"""An empire goes up, is crowned, and the sand takes it back.

Heralds: every brass stab blows a trumpet out of one top corner, three arms that shoot along the
edges with a white bell on the end. The intro is a building site: stone drums fall down one post
at a time and stack into four columns, a beam is laid on them, then crimson banners unroll.
Torchbearers walk the scaffolding and, last, a crimson sun climbs through one side of the frame. At the drop the cube IS a crown: struck white hot on the first
beat, it cools to gold, and each brass note sets fire to one of the four jewels. Triumphal arches,
marching ranks, a chariot wheel, two crowns spinning like coins and a duel of gold and crimson follow.
In the breakdown a violet ruin is eaten from the windward side, then its ghost builds itself upside
down. The second drop is the crown fallen on its side: copper, with great bites out of it, rolling
over and over while a violet blade turns through it and burns white where the two cross.
"""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score, Walkers, ball, slab, turned

API = 1
SONG = {"title": "Empire", "artist": "Culture Shock", "bpm": 174, "seconds": 262}
SWATCHES = {"gold": "#ffa010", "ivory": "#fff0cc", "crimson": "#e00018", "copper": "#ff4a08", "dusk": "#4a18c8"}


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    # crumbs: lumps about 8 cm across on a front that comes in from the windward side
    cell = np.floor((cube.xyz + 2) / 0.08).astype(int)
    lump = cube.rng.random((64, 64, 64))[cell[:, 0], cell[:, 1], cell[:, 2]]
    crumb = (0.22 * lump + 0.78 * (0.5 + 0.25 * (x + z))).astype(np.float32)
    # a crown sitting on each of four sides, in the order it rolls: how high, and is it a point
    crowns = []
    for v, a, b in ((y, x, z), (-x, y, z), (-y, x, z), (x, y, z)):
        crowns.append(((v + 1) / 2, (np.abs(a) > 0.7) & (np.abs(b) > 0.7)))
    # an arch on each side of the cube: 0 at its two feet, 1 at the keystone
    arches = []
    for v, along in ((z, x), (x, z), (-z, x), (-x, z)):
        leg = (np.abs(along) > 0.72) & (v > 0.72)
        beam = (y > 0.72) & (v > 0.72)
        arches.append(np.where(beam, 0.66 + 0.34 * (1 - np.abs(along)), np.where(leg, 0.66 * at.up, 9.0)))
    tops = [i for i in range(8) if cube.corner_xyz[i][1] > 0]
    order = [tops[i] for i in (0, 3, 1, 2)]
    low = [int(np.linalg.norm(cube.corner_xyz + cube.corner_xyz[i], axis=1).argmin()) for i in order]
    return {"hero": Hero("stab", 300, 1400), "score": Score(), "at": at, "crumb": crumb, "crowns": crowns,
            "arches": arches, "heralds": order, "low": low, "pillar": (np.abs(x) > 0.7) & (np.abs(z) > 0.7),
            "wheel": np.arctan2(y, z) / TAU, "calls": [], "turn": 0, "beats": 0.0, "last": 0.0, "laid": 0.0,
            "ruin": 0.0, "step": 0.0, "hit": 0.0, "fall": 0.0, "roll": 0,
            "torches": Walkers(cube, 6), "fallen": False, "ghost": False, "xyz": cube.xyz.astype(np.float32)}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, up = s.ear, g.up
    if f.discontinuity:
        st["calls"].clear()
        st["laid"] = st["ruin"] = st["beats"] = 0.0
        st["fallen"] = st["ghost"] = False
    alive = min(1.0, 5 * f.energy)
    beats = f.dt / s.span * (alive > 0.2)
    st["beats"] += beats
    st["fall"] += beats
    st["hit"] = 1.0 if ear.beat or ear.kick else st["hit"] * np.exp(-f.dt / (0.3 * s.span))
    hit = st["hit"]
    if ear.beat:
        st["step"] = np.floor(st["step"]) + 1.0
        st["roll"] += 1
    second = s.drops >= 2
    # Under a verse the score keeps a little storm going. Here it's the crown or nothing.
    storm = float(np.clip((s.storm - 0.6) / 0.3, 0, 1))
    gold = c["copper"] if second else c["gold"]

    def paint(where, tone, much=1.0):
        on = np.flatnonzero(where)  # few lights are on at a time, so only touch those
        much = much[on, None] if np.ndim(much) else much
        rgb[on] += (where[on, None] * much) * tone

    # --- the building site, and its ruin ---------------------------------------------
    after = s.drops > 0
    if storm > 0.5:
        st["fallen"], st["ghost"], st["ruin"], st["laid"] = True, False, 0.0, 56.0
    elif st["fallen"]:  # the wind takes it first. After the second reign nothing is built again
        st["ruin"] = min(1.0, st["ruin"] + beats / 40)
        if st["ruin"] >= 1 and not second:
            st["fallen"], st["ghost"], st["ruin"], st["laid"] = False, True, 0.0, 0.0
    elif st["laid"] < 128:
        st["laid"] += beats * (0.85 if after else 0.5)
    if storm < 0.98:
        laid, much = st["laid"], alive * (1 - storm)
        ruined, ghost = st["fallen"], st["ghost"]
        tone = c["dusk"] if after else c["gold"]
        kept = (st["crumb"] > st["ruin"] * 1.02).astype(np.float32)
        rise = 1 - up if ghost else up  # the ghost hangs its columns from the top
        n = int(min(laid, 32))
        joint = (up * 8 % 1.0 > 0.16)  # dark seams between the drums
        swift = laid >= 72  # nearly finished: the columns answer each other in pairs
        # last, a sun comes up through one corner of it all, with a white rim
        sun = laid >= 96 and not after
        disc = ball(st["xyz"] - np.array([1.0, -2.2 + 3.3 * min(1, (laid - 96) / 26), 1.0], np.float32), 0.95) if sun else 9.0
        for k in range(4):
            mine = st["pillar"] & (g.quarter == (0, 2, 1, 3)[k])
            have = min(8, max(0, n - 8 * k))
            if ruined and k >= (2 if second else 3):  # some of it has gone already
                continue
            if have:
                building = n < 32 and n // 8 == k
                stands = mine & (rise < have / 8)
                called = st["roll"] % 2 == k // 2 if swift else st["roll"] % 4 == k
                if building or ruined or called and s.drive > 0.4:  # the kick lights one column a beat
                    paint(stands & joint & (disc > 0.06), tone, much * (0.6 if building or ruined else 0.8 * hit) * kept)
                bare = laid < 48 or ruined or ghost  # once the banners hang, the stones go dark behind them
                paint(stands & ~joint, tone, 0.55 * much * kept * (bare and not building))  # finished ones are just seams
            if n < 32 and n // 8 == k:  # the next drum comes down and lands
                drop = 1 - (1 - have / 8) * min(1.0, 1.25 * (laid % 1.0)) ** 2
                paint(mine & (rise > drop - 0.0125) & (rise < drop + 0.115), c["ivory"], much)
        if sun:
            paint((disc < 0) & ((up * 9 - 0.25 * st["beats"]) % 1.0 < 0.78), c["crimson"], 1.1 * much)
            paint((disc < 0) & (disc > -0.09), c["ivory"], (0.5 + 0.5 * hit) * much)
        if ruined and st["ruin"] < 1:  # a burning edge where the wind is biting
            paint(st["pillar"] & (g.quarter != 3) & (np.abs(st["crumb"] - st["ruin"] * 1.02) < 0.035), c["copper"], 1.2 * much)
        else:  # torchbearers on the scaffolding, one more for every eight stones
            torches = st["torches"]
            torches.move(beats * (0.5 if swift else 0.25))
            lamps = torches.light(0.10)[:, :int(min(6, 1 + laid // 8))].max(axis=1)
            paint(np.minimum(1, 2 * lamps), c["copper"], 1.1 * much)
        # a beam is pushed across the tops, from one side of the cube to the other
        beam = np.clip((laid - 32) / 14, 0, 1)
        if beam > 0:
            front = -1.05 + 2.1 * beam
            top = (g.y > 0.9) & ~st["pillar"]
            paint(top & (g.across < front) & (g.arm * 6 % 1.0 < 0.4), tone, 0.5 * much * kept)
            if beam < 1:
                paint(top & (np.abs(g.across - front) < 0.1), c["ivory"], much)
        # banners unroll down two faces, with folds of cloth blowing through them
        cloth = np.clip((laid - 48) / 20, 0, 1)
        if cloth > 0 and st["ruin"] == 0 and not sun:
            folds = (up * 3 + 0.8 * g.x + st["beats"] * 0.5) % 1.0
            hem = 1 - 0.85 * cloth - 0.05 * np.sin(TAU * st["beats"] / 4)
            side = np.abs(g.z) > 0.86
            flag = side & (up > hem) & (g.x * (1 if int(st["beats"] / 16) % 2 else -1) > 0)
            paint(flag & (folds < 0.6), c["copper"] if ghost else c["crimson"], much)
        if ruined:  # what broke off runs down the posts and heaps on the floor
            stream = (up * 1.6 + 0.5 * st["fall"] * (0.35 + 0.3 * g.lane) + g.lane) % 1.0
            loose = min(1.0, 4 * st["ruin"]) * (1 - 0.6 * st["ruin"])
            paint((stream < 0.10) & (g.lane < 0.5) & (np.abs(g.y) < 0.95), c["gold"], 0.8 * loose * much)
            heap = 0.02 + 0.22 * st["ruin"] * (1 + 0.6 * np.sin(2.2 * g.x + 1.5 * g.z + 0.12 * st["beats"]))
            paint((up < heap) & (g.grain > 0.45), c["copper"], 0.4 * much)
            paint(np.abs(up - heap) < 0.018, c["gold"], 0.8 * much)

    # --- the drop: coronation, triumph, legions, chariot --------------------------------
    if storm > 0.02:
        now = s.since
        scene = 0 if now < 28 else int(s.scene) % 6
        if second:
            scene = (0, 4, 1, 3, 5, 2)[scene]
        pulse = storm * (0.8 + 0.4 * hit)
        eaten = np.ones(len(up), np.float32)
        struck = min(1.0, max(0.0, 2 - now)) if now < 2 else 0.0  # white hot, then it cools
        metal = gold + (c["ivory"] - gold) * struck
        if second:  # the wind has taken great round bites out of everything, and they wander
            for k in (0, 1):
                a = TAU * (now / (24 - 8 * k) * (1 - 2 * k) + 0.4 * k + 0.1)
                there = (1.25 * np.cos(a), 1.1 * np.sin(1.5 * a + k), 1.25 * np.sin(a))
                eaten *= ball(st["xyz"] - np.asarray(there, np.float32), 0.74) > 0
        if scene == 0:
            side = (1 + int(now // 2)) % 4 if second else 0
            high, point = st["crowns"][side]
            tall = (0.56 if second else 0.74) if now < 1 else 0.36 + 0.34 * hit
            crown = (high < 0.14) | (point & (high < tall))
            if second:  # a blade of violet sand turns through it, white where it cuts
                d = slab(turned(st["xyz"], TAU * now / 32, 0.5, TAU * now / 16 + 0.6), 0.10)
                paint(crown & (d > 0.10), metal, pulse * eaten)
                paint((d < 0) & ~crown, c["dusk"], 1.2 * storm)
                paint((d < 0) & crown, c["ivory"], storm)
            else:
                paint(crown, metal, pulse)
            for q in range(4):  # each note of the brass sets fire to the next jewel
                lit = 1.0 if now < 1 or q == st["turn"] % 4 else 0.22
                paint(point & (high > 0.86) & (g.quarter == q), c["dusk"] if second else c["crimson"], 1.4 * storm * lit)
        elif scene == 4:  # two crowns thrown up, spinning like coins, and white where they cross
            lean = 0.5 + 0.12 * hit
            one = slab(turned(st["xyz"], TAU * now / 8, lean), 0.24)
            two = slab(turned(st["xyz"], -TAU * now / 16 + 1.0, -1.1), 0.18)
            both = (one < 0) & (two < 0)
            paint((one < 0) & ~both, gold, pulse * eaten)
            paint((two < 0) & (one > 0.08), c["dusk"] if second else c["crimson"], 1.1 * storm)
            paint(both, c["ivory"], 1.2 * storm)
        elif scene == 5:  # a duel: gold climbs one diagonal, crimson hangs from the other, and they swap
            way = 1 if int(now // 4) % 2 else -1
            push = 0.28 + 0.34 * hit
            ours, theirs = st["pillar"] & (g.x * g.z * way > 0), st["pillar"] & (g.x * g.z * way < 0)
            rail = ~st["pillar"]
            paint(ours & (up < push) | rail & (g.y < -0.72) & (g.x * way > 0), gold, pulse * eaten)
            paint(theirs & (up > 1 - push) | rail & (g.y > 0.72) & (g.x * way < 0),
                  c["dusk"] if second else c["crimson"], 1.1 * pulse * eaten)
            paint(ours & (np.abs(up - push) < 0.03) | theirs & (np.abs(up - 1 + push) < 0.03), c["ivory"], 1.3 * storm)
        elif scene == 1:  # an arch goes up on one side, then the next, and the old one burns down red
            part = now % 2.0
            k = int(now // 2) % 4 * (-1 if second else 1)
            arch, old = st["arches"][k % 4], st["arches"][(k - (-1 if second else 1)) % 4]
            grown = min(1.0, 1.8 * part)
            paint(arch < grown + 0.01, gold, pulse * eaten)
            paint((arch < 1.5) & (np.abs(arch - grown) < 0.07), c["ivory"], storm)
            paint((old < 1.5) & (old < 1 - 0.55 * part), c["dusk"] if second else c["crimson"], 0.6 * storm * eaten)
        elif scene == 2:  # ranks take one pace on every kick. The floor goes one way, the top the other
            pace = st["step"] - 1 + min(1.0, 1.6 * (1 - hit)) if hit > 0.05 else st["step"]
            line = np.where(np.abs(g.x) > np.abs(g.z), g.z * np.sign(g.x), -g.x * np.sign(g.z))
            rail = ~st["pillar"] & (np.abs(g.y) > 0.72)
            rank = (line * 1.5 - np.sign(g.y) * pace * 0.5) % 1.0 < 0.42
            paint(rail & rank & (g.y < 0), c["crimson"], (0.75 + 0.25 * hit) * storm * eaten)
            paint(rail & rank & (g.y > 0), gold, pulse * eaten)
            flag = st["pillar"] & (g.quarter == int(now // 4) % 4)  # one standard carried round
            paint(flag & (up < min(1.0, now % 4 * 1.5)), c["ivory"], 0.7 * storm * eaten)
        else:  # spokes: whole edges flash by as they pass, points run round the two wheels
            turn = now / 16 * (-1 if second else 1) + 0.02 * hit
            spoke = ((st["wheel"] - turn) * 5) % 1.0
            paint(spoke < 0.24, gold, pulse * eaten)
            paint((spoke > 0.24) & (spoke < 0.36) & (np.abs(g.x) > 0.86), c["crimson"], storm * eaten)
        if second:  # sand streaming sideways, off whatever is standing
            blow = (g.across * 1.2 + 0.7 * g.lane - 0.35 * st["beats"]) % 1.0
            paint((blow < 0.05) & (eaten < 1), c["ivory"], 0.8 * storm)

    bow = 0.5 * h.shine * (0.6 + 0.4 * (storm < 0.5)) * (s.since > 2)  # everything bows to the brass
    rgb *= s.light * (1 - bow)

    # --- the trumpets ------------------------------------------------------------------
    calls = st["calls"]
    if h.note and alive > 0.2:
        st["turn"] += 1
        calls.append([0.0, st["turn"], 0.42 + 0.36 * h.pitch])
        del calls[:-2]
    for call in calls:
        newest = call is calls[-1]
        call[0] += beats * (0.35 if newest and h.on else 1.0)
        age, turn, reach = call
        glow = np.exp(-max(0.0, age - 0.25) / 0.55)
        if glow < 0.03:
            continue
        long = reach * min(1.0, 0.25 + 3.5 * age)
        corner = st["heralds"][turn % 4]
        if storm > 0.5 and turn % 2:  # on the drop every other call is answered from the floor
            corner = st["low"][turn % 4]
        gap = g.gaps[:, corner]
        if storm < 0.5:  # one arm while they build, along a different edge each time
            gap = np.where(st["pillar"] if turn % 3 == 0 else np.abs(g.x if turn % 3 == 1 else g.z) < 0.86, gap, 9.0)
        if newest and storm < 0.5:  # on the drop only the bells fly, so the shapes stay clean
            paint((gap < long) & (gap > 0.05), c["gold"], 0.6 * glow * s.hero_light * alive)
        paint(np.abs(gap - long) < 0.055 + 0.03 * h.level, c["ivory"], 1.4 * glow * s.hero_light * alive)
    calls[:] = [q for q in calls if q[0] < 3]
