"""An empire goes up, is crowned, and the sand takes it back.

Heralds: every brass stab blows a trumpet out of one top corner, three arms that shoot along the
edges with a white bell on the end. The intro is a building site: stone drums fall down one post
at a time and stack into four columns, a beam is laid on them, then crimson banners unroll.
At the drop the cube IS a crown: a gold band falls from the top to the floor, four points spring
up from it, and four jewels burn on the tips with the top edges left black. Triumphal arches,
marching ranks and a chariot wheel follow. In the breakdown the columns crumble in the wind. The
second drop is the same crown fallen off: copper, half eaten by sand, rolling over and over.
"""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Empire", "artist": "Culture Shock", "bpm": 174, "seconds": 262}
SWATCHES = {"gold": "#ffa010", "ivory": "#fff0cc", "crimson": "#e00018", "copper": "#ff4a08", "dusk": "#4a18c8"}


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    # crumbs: lumps about 8 cm across, eaten from the windward side
    cell = np.floor((cube.xyz + 2) / 0.08).astype(int)
    lump = cube.rng.random((64, 64, 64))[cell[:, 0], cell[:, 1], cell[:, 2]]
    crumb = (0.62 * lump + 0.38 * (0.5 + 0.25 * (x + z))).astype(np.float32)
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
            "ruin": 0.0, "step": 0.0, "hit": 0.0, "fall": 0.0, "roll": 0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, up = s.ear, g.up
    if f.discontinuity:
        st["calls"].clear()
        st["laid"] = st["ruin"] = st["beats"] = 0.0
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
    storm = s.storm
    gold = c["copper"] if second else c["gold"]

    def paint(where, tone, much=1.0):
        rgb[:] += (where * much)[:, None] * tone

    # --- the building site, and its ruin ---------------------------------------------
    after = s.drops > 0
    if storm < 0.5:
        if after and s.calm < 40:  # the wind takes it first
            st["ruin"] = min(1.0, st["ruin"] + beats / 32)
            st["laid"] = 32.0 + 24
        elif after and st["ruin"] >= 0.99:
            st["ruin"], st["laid"] = 0.0, 0.0
        elif st["laid"] < 96:
            st["laid"] += beats * (0.5 if not after else 0.85)
    else:
        st["ruin"] = 0.0
    if storm < 0.98:
        laid, much = st["laid"], alive * (1 - storm)
        tone = c["gold"] if not after else 0.55 * c["copper"] + 0.45 * c["dusk"]
        kept = (st["crumb"] > st["ruin"] * 1.02).astype(np.float32)
        n = int(min(laid, 32))
        joint = (up * 8 % 1.0 > 0.16)  # dark seams between the drums
        for k in range(4):
            mine = st["pillar"] & (g.quarter == (0, 2, 1, 3)[k])
            have = min(8, max(0, n - 8 * k))
            if have:
                building = n < 32 and n // 8 == k
                stands = mine & (up < have / 8)
                if building or st["roll"] % 4 == k and s.drive > 0.4:  # the kick lights one column a beat
                    paint(stands & joint, tone, much * (0.6 if building else 0.75 * hit) * kept)
                paint(stands & ~joint, tone, 0.55 * much * kept * (not building))  # finished ones are just seams
            if n < 32 and n // 8 == k:  # the next drum comes down and lands
                drop = 1 - (1 - have / 8) * min(1.0, 1.25 * (laid % 1.0)) ** 2
                paint(mine & (up > drop - 0.125 * 0.1) & (up < drop + 0.115), c["ivory"], much)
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
        if cloth > 0 and st["ruin"] == 0:
            folds = (up * 3 + 0.8 * g.x + st["beats"] * 0.5) % 1.0
            hem = 1 - 0.85 * cloth - 0.05 * np.sin(TAU * st["beats"] / 4)
            side = np.abs(g.z) > 0.86
            flag = side & (up > hem) & (g.x * (1 if int(st["beats"] / 16) % 2 else -1) > 0)
            paint(flag & (folds < 0.6), c["crimson"], 1.0 * much)
        if after and st["ruin"] > 0:  # what broke off runs down the posts and heaps on the floor
            stream = (up * 1.6 + 0.5 * st["fall"] * (0.35 + 0.3 * g.lane) + g.lane) % 1.0
            loose = min(1.0, 4 * st["ruin"]) * (1 - 0.6 * st["ruin"])
            paint((stream < 0.10) & (g.lane < 0.5) & (np.abs(g.y) < 0.95), c["gold"], 0.8 * loose * much)
            heap = 0.02 + 0.22 * st["ruin"] * (1 + 0.6 * np.sin(2.2 * g.x + 1.5 * g.z + 0.12 * st["beats"]))
            paint((up < heap) & (g.grain > 0.45), c["copper"], 0.4 * much)
            paint(np.abs(up - heap) < 0.018, c["gold"], 0.8 * much)

    # --- the drop: coronation, triumph, legions, chariot --------------------------------
    if storm > 0.02:
        now = s.since
        scene = 0 if now < 28 else int(s.scene) % 5
        pulse = storm * (0.8 + 0.4 * hit)
        eaten = np.ones(len(up), np.float32)
        if second:  # the wind chews at everything, in gusts
            gust = 0.27 + 0.17 * np.sin(TAU * st["beats"] / 16)
            eaten = (((st["crumb"] * 1.7 - 0.12 * st["beats"]) % 1.0) > gust).astype(np.float32)
        if scene in (0, 4):
            side = st["roll"] // (2 if scene == 0 else 1) % 4 if second else 0
            high, point = st["crowns"][side]
            if not second and now < 1.6:
                band = 1 - min(1.0, now) ** 2  # it falls to the floor in one beat
                tall = np.clip((now - 1) / 0.5, 0, 1) * 0.74
            else:
                band, tall = 0.0, 0.62 + 0.14 * hit
            paint(np.abs(high - band) < 0.14, gold, pulse * eaten)
            paint(point & (high < tall) & (high > 0.14), gold, 0.85 * pulse * eaten)
            if tall > 0.5:
                bright = 0.35 + 0.65 * (g.quarter == int(st["beats"] * 2) % 4) if side % 2 == 0 else 0.8
                paint(point & (high > 0.86), c["dusk"] if second else c["crimson"], storm * 1.3 * bright)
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
            paint((blow < 0.06) & (g.grain > 0.4), c["ivory"], 0.55 * storm)

    rgb *= s.light * (1 - 0.5 * h.shine * (0.6 + 0.4 * (storm < 0.5)))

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
