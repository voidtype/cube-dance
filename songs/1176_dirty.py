"""A hair in the gate. A cream picture hangs on the front of the cube, dim and with pieces missing, and along its bottom
edge a fat black hair wriggles and jitters, impossible not to watch. Then come dust spots, popping on the snare. Then a
green scratch down the whole height of the frame that hops sideways.

At the drop the print tears. It's black, and scratches rain down every post, a white gouge from the top on each
kick. On the snare black hairs whip out of the corners through scraps of cream, and the growl of the bass is the
green scratch going mad on the front posts. The second time the film runs off its sprockets and the scratches tear along the rails too.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "DIRTY (Metrik Remix)", "artist": "Dirtyphonics, Metrik", "bpm": 174.0, "seconds": 253}
SWATCHES = {"cream": "#e8c890", "white": "#fff4dc", "green": "#18e060"}


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    front, plain = z > 0.74, ~at.corner
    rail = ~at.post & plain
    low = front & rail & (y < 0)
    lanes = cube.rng.permutation(len(cube.runs)) * 0.381966
    # Along a rail: 0 at a corner, 1 in the middle. Depth on side rails, width on the others
    side = rail & (np.abs(x) > 0.74) & (np.abs(z) < 0.74)
    along = np.where(side, z, x)
    return {
        "hero": Hero("bass", 50, 500), "score": Score(fade=False), "at": at, "front": front, "low": low, "plain": plain,
        "rail": rail, "post": at.post & plain, "lane": (lanes % 1.0)[at.run].astype(np.float32),
        "down": ((1 - y) / 2).astype(np.float32), "along": along.astype(np.float32), "inward": (1 - np.abs(along)).astype(np.float32),
        "ring": (np.arctan2(y, x) / (2 * np.pi) % 1.0 * 12).astype(np.float32),
        "near": np.where(z > 0.74, 1.0, np.where(z < -0.74, 0.55, 0.75)).astype(np.float32),
        "clock": 0.0, "reel": 0.0, "slip": 0.0, "missing": np.zeros(12, bool), "hair": np.zeros(4), "at_x": 0.2, "to_x": 0.2, "wait": 0.0,
        "dust": np.zeros((4, 2)), "spot": 9.0, "line": -0.95, "torn": 0.0, "kick": 9.0, "snare": 9.0, "was": False, "tears": 0, "run": 0.0, "growl": 0.0,
    }


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, rng = s.ear, f.dt / s.span, f.cube.rng
    if f.discontinuity:
        st.update(torn=0.0, was=False, tears=0, reel=0.0)
    alive = min(1.0, 3 * f.energy)
    for name in ("clock", "reel", "kick", "snare", "spot", "wait"):
        st[name] += beats
    if ear.beat:
        st["kick"] = 0.0
    if ear.snap:
        st["snare"] = 0.0
    song = f.track if f.track and f.track.phrase else None
    chorus = song.phrase.kind == "chorus" if song else s.since < 24 or s.storm > 0.6
    ahead = song and not chorus and song.next_phrase and song.next_phrase.kind == "chorus" and song.next_phrase_in is not None
    togo = song.next_phrase_in / s.span if ahead else 99.0
    if chorus and not st["was"] and f.energy > 0.1:
        st.update(tears=st["tears"] + 1, kick=0.0, snare=0.0, torn=1.0)
    st["was"] = chorus and (st["was"] or f.energy > 0.1)
    st["torn"] += (float(st["was"]) - st["torn"]) * (1 - np.exp(-beats / (0.05 if chorus else 1.5)))
    torn, whole = st["torn"], 1 - st["torn"]
    st["growl"] += (h.level - st["growl"]) * (1 - np.exp(-beats / (0.06 if h.level > st["growl"] else 0.35)))
    going = np.clip((8 - togo) / 7, 0, 1)

    # --- the picture, and what's wrong with it --------------------------------------------------------------------------------------
    if whole > 0.02:
        kind = song.phrase.kind if song else ""
        dirt = max(st["reel"] // 64, 1 if kind in ("up", "down") else 0, 2 if ahead or st["tears"] else 0)
        if ear.beat and int(st["clock"]) % 4 == 0 or going > 0.3 and ear.beat:
            st["missing"] = rng.random(12) < 0.38 + 0.3 * going
        # the frame weaves in the gate, a jolt with each beat
        weave = 0.09 * np.exp(-st["kick"] / 0.15) * s.drive
        piece = (st["ring"] + 12 * weave) % 12
        there = ~st["missing"][piece.astype(int) % 12] & (piece % 1.0 > 0.10)
        gate = 0.20 + 0.03 * np.sin(st["clock"] * 11) + 0.10 * np.exp(-st["kick"] / 0.3) * s.drive
        picture = st["front"] & st["plain"] & ~st["low"]
        rgb += c["cream"] * (picture * there * gate * whole * alive * (1 - 0.7 * going))[:, None]
        # the bottom edge is always there, so the hair can be seen
        if st["wait"] > 0.5 or h.note:
            st["wait"], st["hair"] = 0.0, rng.uniform(-1, 1, 4)
            if rng.random() < 0.2:
                st["to_x"] = rng.uniform(-0.35, 0.35)
        st["at_x"] += (st["to_x"] - st["at_x"]) * (1 - np.exp(-beats / 0.4))
        a = st["hair"]
        up = (g.y + 0.86) * 7    # -1 at the bottom of the rail, 1 at the top
        bend = st["at_x"] + 0.22 * np.sin(2.2 * up + 1.4 * a[0]) + 0.08 * a[1] * up
        hair = np.minimum(np.abs(g.x - bend), np.abs(g.x - bend - 0.40 - 0.12 * a[2]))
        rgb += c["cream"] * (st["low"] * (hair > 0.125 + 0.05 * going) * (0.55 + 0.12 * a[3]) * whole * alive * (1 - 0.5 * going))[:, None]
        if dirt >= 1:
            if ear.snap or st["spot"] > 4:
                st["spot"], st["dust"] = 0.0, rng.uniform(-0.8, 0.8, (4, 2))
                st["dust"][:, 0] = np.where(rng.random(4) < 0.6, 0.86 * np.sign(st["dust"][:, 0]), st["dust"][:, 0])
            for k, (x, y) in enumerate(st["dust"]):
                y = y if abs(x) == 0.86 else 0.86
                spot = st["front"] & st["plain"] & (np.square(g.x - x) + np.square(g.y - y) < 0.022)
                rgb += c["white"] * (spot * np.exp(-max(0.0, st["spot"] - 0.4) / 0.4) * whole * alive)[:, None]
        if dirt >= 2:
            if ear.beat and rng.random() < 0.4:
                st["line"] = rng.choice([-0.98, -0.74, 0.74, 0.98])
            line = st["front"] & (np.abs(g.x - st["line"]) < 0.045)
            rgb *= (1 - line * whole)[:, None]
            rgb += c["green"] * (line * (0.75 + 0.25 * st["growl"]) * whole * alive)[:, None]

    # --- the filth: scratches down every post ----------------------------------------------------------------------------------------------
    rain = max(torn, 0.5 * s.drive * whole * (st["tears"] > 0))
    if rain > 0.03:
        st["run"] += beats * (0.55 + 0.5 * st["growl"])
        behind = (st["run"] + 1.5 * st["lane"] - st["down"]) % 1.5
        streak = st["post"] * np.clip(1.15 - behind / 0.55, 0, 1) * (behind < 0.55)
        green = st["lane"] > 0.62
        if st["tears"] % 2 == 0 and st["tears"]:    # and the second time, along the rails too
            behind = (st["run"] * np.where(g.y > 0, 1.0, -1.0) + 1.5 * st["lane"] - (st["along"] + 1) / 2) % 1.5
            streak = np.maximum(streak, st["rail"] * (behind < 0.42) * 0.85)
        glow = (streak * rain * st["near"] * alive)[:, None]
        rgb += np.where(green[:, None], c["green"], c["cream"]) * glow
    if torn > 0.05:
        # the kick gouges every post from the top
        gouge = 1.9 * st["kick"]
        hit = st["post"] * (st["down"] < gouge) * np.clip(1.3 - (gouge - st["down"]) / 0.5, 0, 1)
        rgb += c["white"] * (hit * torn * st["near"])[:, None]
        # the snare whips hairs out of the corners, black through scraps of cream
        q = st["snare"]
        if q < 1.0:
            reach = 1.05 * (1 - np.exp(-q / 0.22))
            hairs = np.sin(st["inward"] * 17 - 9 * q + 5 * st["lane"]) > -0.1
            scrap = st["rail"] * (st["inward"] < reach + 0.2) * hairs * np.clip(1.6 - 1.6 * q, 0, 1)
            rgb *= (1 - scrap * torn)[:, None]
            rgb += c["cream"] * (scrap * torn * st["near"])[:, None]
        # the bass is the green scratch, gone mad
        sway = 0.55 * np.sin(st["clock"] * np.pi / 2)
        mad = st["front"] & st["post"] & (np.abs(g.y - sway * np.sign(g.x)) < 0.62 * st["growl"]) & (np.abs(g.x) > 0.9)
        rgb *= (1 - 0.9 * mad * torn)[:, None]
        rgb += c["green"] * (mad * torn * alive)[:, None]
    if togo < 1.5:
        rgb *= 0.03
