"""The service of shadows. Seven fat tallow candles stand up a black triangle on the front of the cube, three on each
post and one at the point. As the service goes on they're put out one at a time, bottom left, bottom right, climbing, each
leaving a red wick and a thread of smoke. The last flame isn't blown out. It's carried round behind the altar and
down the back post, and then it is totally dark.

The drop is the noise they make then: books slammed on benches. Every beat a bone-grey slab hits one side of the cube,
never the same side twice, and on the snare two sides are hit at once. The dust jumps back along the rails and
it's black before the next. Later the one flame is brought back, and it stands at the point and roars with the bass.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Dirge", "artist": "Apex, Evol Intent, Ewun, Spor", "bpm": 173.0, "seconds": 407}
SWATCHES = {"tallow": "#c98a3c", "flame": "#ffb650", "wick": "#d01800", "bone": "#b3a68c", "smoke": "#5b6068"}
WICKS = [(-1, -0.52), (1, -0.52), (-1, 0.05), (1, 0.05), (-1, 0.62), (1, 0.62)]


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    front, plain = z > 0.74, ~at.corner
    top = front & (y > 0.74) & plain
    post = front & at.post & plain
    # The way the last flame goes: along the top, back down the side, and down the back post
    way = np.full(cube.n, 99.0)
    way = np.where((y > 0.74) & (x > 0.74), 1 + (1 - z), way)
    way = np.where(front & (y > 0.74) & (x <= 0.74), x, way)
    way = np.where((z < -0.74) & (x > 0.74) & (y <= 0.74), 3 + (1 - y), way)
    # Each side of the cube as a slab, and how far every light is from it
    walls = [(1 + x), (1 - y), (1 - x), (1 + y), (1 - z)]
    return {
        "hero": Hero("bass", 50, 420), "score": Score(fade=False), "at": at, "top": top, "way": way.astype(np.float32),
        "stand": [post & (x * a > 0) for a, _ in WICKS], "walls": [w.astype(np.float32) for w in walls],
        "near": np.where(z < -0.74, 0.55, 1.0).astype(np.float32),
        "out": np.full(7, 99.0), "gone": 0, "flick": np.zeros(7), "clock": 0.0, "slabs": False, "age": 999.0, "was": False,
        "light": 0.0, "hit": 9.0, "sides": (0,), "last": 0, "wait": 9.0, "turns": 0, "kick": 0.0, "service": 0.0, "roar": 0.0,
    }


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats, rng = s.ear, f.dt / s.span, f.cube.rng
    if f.discontinuity:
        st.update(slabs=False, age=999.0, was=False, gone=0, service=0.0, turns=0, light=0.0, hit=9.0)
        st["out"][:] = 99.0
    alive = min(1.0, 3 * f.energy)
    for name in ("clock", "age", "hit", "wait"):
        st[name] += beats
    st["kick"] = 1.0 if ear.beat else st["kick"] * np.exp(-beats / 0.5)
    song = f.track if f.track and f.track.phrase else None
    chorus = bool(song and song.phrase.kind == "chorus")
    togo, whole = 99.0, 0.0
    if song and not chorus:
        ahead = next((p.time for p in song.phrases if p.kind == "chorus" and p.time > song.elapsed), None)
        if ahead is not None:
            began = max([p.end for p in song.phrases if p.kind == "chorus" and p.end <= song.elapsed + 0.01] or [0.0])
            togo, whole = (ahead - song.elapsed) / s.span, max(1.0, (ahead - began) / s.span)
    came = s.drop or chorus and not st["was"] and f.energy > 0.1
    st["was"] = chorus and (st["was"] or came)
    if came and (st["age"] > 16 or not st["slabs"]):
        st.update(slabs=True, age=0.0, turns=st["turns"] + 1, wait=9.0, light=0.0)
    st["light"] = 0.0 if chorus or s.drive > 0.5 else st["light"] + beats
    if st["slabs"] and st["light"] > 6:
        st.update(slabs=False, gone=0, service=0.0)
        st["out"][:] = 99.0

    if not st["slabs"]:
        # --- the candles ---------------------------------------------------------------------------------------------------------
        st["service"] += beats
        if togo < 90 and whole > 24:
            done = np.clip((whole - togo) / (whole - 14), 0, 1)
            gone = min(6, int(done * 6.01 + 0.35)) if done < 1 else 6
        else:
            gone = min(6, int(st["service"] // 32))
        if gone > st["gone"]:
            st["out"][st["gone"]:gone] = 0.0
        st["gone"] = gone
        st["out"] += beats
        st["flick"] += (rng.random(7) - 0.5 - st["flick"]) * (1 - np.exp(-beats / 0.12))
        flare = 0.05 * st["kick"] * s.drive + 0.03 * ear.voice
        for i, (_, y) in enumerate(WICKS):
            stand, up = st["stand"][i], g.y - y
            if i >= gone:
                body = stand * (up > -0.20) * (up < 0.0)
                tall = 0.075 + flare + 0.03 * st["flick"][i]
                fire = stand * np.clip(1 - np.abs(up - 0.02 - tall / 2) / tall, 0, 1) ** 0.5
                rgb += c["tallow"] * (body * (0.26 + 0.2 * st["kick"] * s.drive) * alive)[:, None]
                rgb += c["flame"] * (fire * (1.0 + 0.3 * st["flick"][i]) * alive)[:, None]
            elif st["out"][i] < 12:
                q = st["out"][i]
                rgb += c["wick"] * (stand * (np.abs(up - 0.05) < 0.06) * np.exp(-q / 4) * alive)[:, None]
                rgb += c["smoke"] * (stand * np.clip(1 - np.abs(up - 0.1 - 0.16 * q) * 6, 0, 1) * np.exp(-q / 3) * 0.7 * alive)[:, None]
        # the one at the point, and where it's carried
        carried = np.clip((11 - togo) / 8, 0, 1) * 4.6
        size = 0.20 + flare + 0.04 * st["flick"][6]
        fire = np.clip(1.5 - np.abs(st["way"] - carried) / size, 0, 1) * (1 if togo > 2.6 else 0)
        rgb += (c["tallow"] * 0.3 + c["flame"] * 0.8) * (fire * (1 + 0.3 * st["flick"][6]) * alive)[:, None]
        return

    # --- the books, slammed ----------------------------------------------------------------------------------------------------------
    age, full = st["age"], st["turns"] > 1 or st["age"] > 120
    if age == 0 or ear.beat and st["wait"] > 0.8 and (s.drive > 0.25 or age < 32):
        st["wait"], st["hit"] = 0.0, 0.0
        turn = [0, 2, 3, 2, 0, 1, 3] if full else [0, 2, 3]
        st["last"] = (st["last"] + 1) % len(turn)
        one = turn[st["last"]]
        both = song.beat in (2, 4) if song and song.beat else ear.snap
        st["sides"] = ((0, 2) if one in (1, 3) else (1, 3)) if both else (one,)
        if age < 0.5:
            st["sides"] = (4,)
    q = st["hit"]
    if q < 1.2:
        hard = np.exp(-max(0.0, q - 0.22) / 0.16)
        thud = 0.88 + 0.12 * np.cos(q * 40)
        dust = 0.26 + 1.0 * q
        for k in st["sides"]:
            wall = st["walls"][k]
            slab = (wall < 0.30) * hard * thud
            # the dust jumps back off the bench
            puff = (np.abs(wall - dust) < 0.13) * np.clip(1.1 - q, 0, 1) * 0.55
            rgb += c["bone"] * ((slab + puff) * st["near"] * (1.0 if full else 0.8))[:, None]
    # --- the one flame, brought back ----------------------------------------------------------------------------------------------------
    back = np.clip((age - 64) / 4, 0, 1)
    st["roar"] += (h.level - st["roar"]) * (1 - np.exp(-beats / (0.08 if h.level > st["roar"] else 0.5)))
    if back > 0:
        reach = (0.10 + 0.62 * st["roar"]) * back
        off = np.abs(g.x)
        tongue = st["top"] * np.clip((reach - off) * 9, 0, 1)
        heart = np.clip(1.2 - off / max(reach, 0.05), 0, 1)
        rgb *= (1 - 0.8 * tongue)[:, None]
        rgb += (c["wick"] + (c["flame"] - c["wick"]) * heart[:, None]) * (tongue * alive)[:, None]
    if togo < 1.4 and age > 8:    # a breath, and they begin again
        rgb *= 0.05
