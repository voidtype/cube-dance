"""A barrel of plastic monkeys. In the verses one red monkey hangs by an arm from a top front corner, hooks a yellow one,
then a blue one, and the chain swings on one post over the heap still jumping in the barrel. When the bass falls out the
whole chain is dropped on the floor and it goes dark. The bass comes back and they all slam into a ring round the front,
nobody left in the barrel, going hand over hand. The second time there are two rings turning opposite ways, and then the
chain is flung through the cube to the back and hauled in again."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "We Are Your Friends (Original)", "artist": "Justice vs. Simian", "bpm": 122.99, "seconds": 258}
SWATCHES = {"red": "#ff1408", "yellow": "#ffc800", "blue": "#0a3cff", "green": "#00d040", "white": "#fff4e0"}
TOYS = ("red", "yellow", "blue", "green")
LONG = 0.62  # a hanging monkey, in edges
FIRST = ("ring", "leap", "ring")  # what the ring does, eight bars each
LATER = ("against", "fling", "leap", "against", "ring")


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    # Round a face in edges: 0 top left, 1 bottom left, 2 bottom right, 3 top right
    lap = np.select([x <= -np.abs(y), y <= -np.abs(x), x >= np.abs(y)],
                    [(1 - y) / 2, 1 + (x + 1) / 2, 2 + (y + 1) / 2], 3 + (1 - x) / 2).astype(np.float32)
    outer = np.maximum(np.abs(x), np.abs(y)) > 0.88
    faces = [{"at": k, "lap": lap[k], "outer": outer[k], "y": y[k].astype(np.float32)}
             for k in (np.flatnonzero(z > 0.72), np.flatnonzero(z < -0.72))]
    rails = np.flatnonzero(np.abs(z) <= 0.72)
    # A chain hangs down either front post and on along the floor
    both = np.concatenate([face["at"] for face in faces])  # with a fainter copy at the back
    hang = [np.where(lap[both] < 2, lap[both], 9).astype(np.float32),
            np.where((lap[both] >= 1) & (lap[both] < 3), 3 - lap[both], 9).astype(np.float32)]
    floor = np.flatnonzero((y < -0.72) & (np.abs(x) < 0.72) | (y < -0.72) & (np.abs(z) < 0.72))
    heap = np.where(np.abs(x[floor]) < 0.72, x[floor], z[floor]) / 1.44 + 0.5
    return {"hero": Hero("voice", 300, 1500), "score": Score(fade=False), "faces": faces, "hang": hang, "both": both,
            "near": np.where(z[both] > 0, 1.0, 0.42).astype(np.float32), "inout": outer[both],
            "rails": rails, "deep": ((1 - z[rails]) / 2).astype(np.float32), "way": (y[rails] > 0) * 1 + (x[rails] > 0) * 2,
            "floor": floor, "lump": np.clip(heap * 4, 0, 3.99).astype(np.float32), "where": (x[floor] > 0) * 1 + (z[floor] > 0) * 2,
            "count": 1, "wait": 0.0, "fall": 9.0, "ring": False, "for": 0.0, "post": 0, "links": np.zeros(4),
            "turned": 0.0, "goal": 0.0, "lean": 0.0, "push": 0.0, "side": 1, "n": 0, "began": 0, "lands": 0,
            "quick": 0.0, "slow": 0.0, "bass": 0.0, "most": 1e-3, "gap": 0.0, "hole": 0.0, "heard": 0.0,
            "kick": 0.0, "clap": 0.0, "grin": 0.0, "bang": 0.0, "dark": 0.0}


def weigh(f, st, beats):
    """Landed as the bass comes back after a hole, and whether we're in the hole now."""
    wave, dt = f.audio.wave, f.dt
    if wave is None or len(wave) < 64 or dt <= 0:
        return st["score"].drop, False
    mono = np.asarray(wave).mean(axis=1)
    now = float(np.sqrt(np.square(mono).mean()))
    spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 192)) / len(mono)
    low = float(np.sqrt(np.square(spec[1:6]).sum()))
    st["quick"] += (now - st["quick"]) * (1 - np.exp(-dt / 0.35))
    st["slow"] += (now - st["slow"]) * (1 - np.exp(-dt / 8))
    st["most"] = max(st["most"] * np.exp(-dt / 120), low, 1e-3)
    st["bass"] = max(low, st["bass"] * np.exp(-dt / 0.18))
    st["heard"] += beats
    st["hole"] = st["hole"] + beats if st["bass"] < 0.20 * st["most"] else 0.0
    landed = False
    if st["bass"] < 0.25 * st["most"]:
        st["gap"] += beats
    elif low > 0.45 * st["most"]:
        landed = 3.5 < st["gap"] < 40 and st["heard"] > 20
        st["gap"] = 0.0
    hole = st["heard"] > 20 and (st["quick"] < 0.72 * st["slow"] or 1.7 < st["hole"] < 9)
    return landed, hole and not landed


def monkey(m, outer, wide):
    """A fat body, and two thin arms: forward on the outside of the truss, back on the inside."""
    body = np.abs(m - 0.5) < wide
    arm = np.where(outer, m >= 0.5, m < 0.5) & (np.abs(m - 0.5) < 0.46) & ~body
    return body + 0.42 * arm


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, min(0.3, f.dt / s.span)
    if f.discontinuity:
        st.update(count=1, fall=9.0, ring=False, turned=0.0, goal=0.0, quick=0.0, slow=0.0, gap=0.0, hole=0.0,
                  heard=0.0, lands=0, dark=0.0)
        st["links"][:] = 0
    landed, hole = weigh(f, st, beats)
    alive = min(1.0, 3 * f.energy)
    st["for"] += beats
    st["wait"] += beats
    st["fall"] += beats
    if ear.beat:
        st["n"] += 1
        st["side"] = -st["side"]
        st["goal"] += 0.25  # hand over hand, half a monkey a beat
    if landed:
        st.update({"ring": True, "for": 0.0, "bang": 1.0, "began": st["n"], "dark": 0.0, "fall": 9.0})
        st["lands"] += 1
    elif hole and st["dark"] == 0.0 and st["fall"] > 16 and not (st["ring"] and st["for"] < 6):  # dropped
        st.update({"ring": False, "fall": 0.0, "dark": 0.01, "count": 1, "wait": 0.0})
    # it stays dark until the bass is really back
    st["dark"] = st["dark"] + beats if 0 < st["dark"] < 7 and (hole or st["gap"] > 1) else 0.0
    if st["ring"] and st["for"] > 160:
        st.update({"ring": False, "fall": 0.0, "count": 1, "for": 0.0})
    st["kick"] = 1.0 if ear.kick else st["kick"] * np.exp(-beats / 0.45)
    st["clap"] = 1.0 if ear.snap else st["clap"] * np.exp(-beats / 0.35)
    st["bang"] *= np.exp(-beats / 1.5)
    if h.note and st["grin"] < 0.3:
        st["grin"] = 1.0
    st["grin"] *= np.exp(-beats / 0.8)
    st["turned"] += (st["goal"] - st["turned"]) * (1 - np.exp(-beats / 0.14))
    if st["goal"] > 64:
        st["goal"] -= 4
        st["turned"] -= 4
    paint = np.array([c[t] for t in TOYS], np.float32)
    front = st["faces"][0]

    # --- dropped: they clatter down the posts and lie there going out
    if st["fall"] < 2.0 and not st["ring"]:
        t = st["fall"]
        y, lap = front["y"], front["lap"]
        top = 1.05 - 1.5 * t * t
        k = np.floor(lap / 0.5).astype(int)
        on = (np.abs(y - max(top, -0.95)) < 0.34) & (np.abs(lap / 0.5 - k - 0.5) < 0.40)
        rgb[front["at"]] += paint[k % 4] * (on * alive * 0.8 * np.clip(2.0 - t, 0, 1))[:, None]
        return
    if st["dark"] > 0 and st["dark"] < 9:  # nothing but one arm still holding on
        on = (st["hang"][st["post"]] < 0.16)
        rgb[st["both"]] += c["red"] * (0.25 * on * st["near"] * alive)[:, None]
        return

    if not st["ring"]:
        # --- one, two, three on a post, swinging out along the floor
        if st["wait"] > 5 and (ear.beat or h.note):
            st["count"] += 1
            st["wait"] = 0.0
            if st["count"] > 3:  # too heavy: start again on the other post
                st["count"], st["post"] = 2, 1 - st["post"]
                st["links"][:] = 0
        st["links"] += ((np.arange(4) < st["count"]) - st["links"]) * (1 - np.exp(-beats / 0.12))
        heavy = 0.10 + 0.05 * st["count"]
        st["push"] += (12 * (st["side"] * heavy - st["lean"]) - 3.0 * st["push"]) * beats
        st["lean"] += st["push"] * beats
        path = st["hang"][st["post"]]
        u = (path - st["lean"] * path) / LONG
        n = np.floor(u).astype(int)
        shape = monkey(u - n, st["inout"], 0.31 + 0.06 * st["kick"])
        there = np.where((n >= 0) & (n < 4), st["links"][np.clip(n, 0, 3)], 0)
        tone = paint[n % 4] * (shape * there * (0.62 + 0.15 * st["kick"]))[:, None]
        word = (np.abs(u - n - 0.5) < 0.10) & (n == st["count"] - 1)
        tone += c["white"] * (word * st["grin"] * 0.7)[:, None]
        rgb[st["both"]] += tone * (alive * st["near"])[:, None]
        # the heap in the barrel jumps on the kick
        lump = st["lump"]
        k = lump.astype(int)
        hop = (k + st["n"] + st["where"]) % 2 == 0
        heap = np.abs(lump - k - 0.5) < np.where(hop, 0.27 + 0.15 * st["kick"], 0.25)
        rgb[st["floor"]] += paint[(k + st["where"]) % 4] * (heap * np.where(hop, 0.26 + 0.34 * st["kick"], 0.22) * alive)[:, None]
        return

    # --- everybody links up
    acts = FIRST if st["lands"] < 2 else LATER
    beat = st["n"] - st["began"]
    act = acts[beat // 32 % len(acts)]
    slam = min(1.0, st["for"] / 0.3)
    fling = act == "fling"
    p = f.audio.beat if f.audio.bpm else 0.5
    for which, face in enumerate(st["faces"]):
        if which and act in ("ring", "leap") and st["lands"] < 2:
            continue
        spin = st["turned"] if which == 0 else -st["turned"]
        if act == "leap":
            spin = 0.25 * (beat // 8)
        u = (face["lap"] - spin) / 0.5
        n = np.floor(u).astype(int)
        shape = monkey(u - n, face["outer"], 0.34 + 0.06 * st["kick"])
        much = np.ones(len(n), np.float32)
        if act == "leap":  # every other one jumps, turn about
            much = np.where((n + beat + which) % 2 == 0, 1.0, 0.30)
        elif fling:  # four beats out to the back, four beats home; the front keeps half of them
            out = np.clip(1.5 - abs((beat + p) % 8 - 4.5) / 2, 0, 1)
            much = np.where(n % 2 == 0, 1.0, 1 - out if which == 0 else out)
            much = much * (1.0 if which == 0 else (n % 2 == 1))
        level = (0.72 + 0.28 * st["kick"] + 0.5 * st["bang"]) * (1.0 if which == 0 else 0.75)
        tone = paint[n % 4] * (shape * much * level)[:, None]
        word = (np.abs(u - n - 0.5) < 0.12) & (n % 4 == st["n"] // 2 % 4)
        tone += c["white"] * (word * (0.7 * st["grin"] + 0.3 * st["clap"]))[:, None]
        # the ring slams shut from the two posts to the middle of the top and the floor
        gap = np.abs((face["lap"] - 0.5) % 2 - 1)  # 1 on the posts, 0 in the middles
        rgb[face["at"]] += tone * (alive * (gap >= 1 - slam))[:, None]
    if fling:  # monkeys in the air, one on each of the four rails through the cube
        go = 1 - abs((beat + p) % 8 - 4.5) / 3.5
        on = np.abs(st["deep"] - np.clip(go * 1.2, -0.2, 1.2)) < 0.24
        rgb[st["rails"]] += paint[st["way"]] * (on * alive * (0.7 + 0.3 * st["kick"]))[:, None]
