"""A timber that has carried a house for ninety years, and the night it stops. One oak post on the crowd's right
holds cold grey floors, and another floor is set down on it every few bars while raw orange splinters open in its
side. On the drop it kicks sideways out from under them: the floors pancake one, two, three, four, dust rolls up,
and the orange splinter stands alone and whips across the front with every growl of the bass. From then on each
kick drops another floor. The house leans, then its walls fold in, and the second time there are two splinters."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "02. YAANO - Had Enough", "artist": "", "bpm": 172, "seconds": 186}
SWATCHES = {"slab": "#8fa6bd", "oak": "#5e2606", "raw": "#ff5200", "dust": "#4d5763", "hot": "#ffc48a"}
REST = (0.99, 0.80, 0.62, 0.44, 0.27)  # where each floor sits, from the roof down
STANCE = (-1.0, 0.35, 1.0, -0.35, -1.0, 1.0, 0.0)


def setup(cube):
    g = Place(cube)
    return {"hero": Hero("bass", 60, 260), "score": Score(), "at": g,
            "front": np.clip((g.z - 0.55) * 12, 0, 1), "end": np.abs(g.z) > 0.62,
            "wood": (0.55 + 0.45 * (np.sin(g.up * 46 + 5 * g.lane) > -0.3)).astype(np.float32),
            "grit": ((g.grain > 0.55) * (0.5 + 0.5 * g.grain)).astype(np.float32),
            # Floors are boards with gaps between them. Where they meet a post they are solid.
            "plank": np.where(np.abs(g.y) > 0.86, ((g.x + g.z) * 2.5 % 1.0 < 0.55) * 1.0, 1.0).astype(np.float32),
            "quiet": 0.0, "falls": [], "wait": 0.0, "dust": 0.0, "press": 0.0, "step": 0, "px": -1.0, "to": -1.0,
            "flare": 0.0, "lean": 0.0, "gash": 0.0}


def paint(rgb, mask, colour):
    """A solid thing hides what's behind it."""
    m = np.clip(mask, 0, 1)[:, None]
    rgb *= 1 - m
    rgb += m * colour


def hard(d, half, soft=0.025):
    return np.clip((half - np.abs(d)) / soft + 0.5, 0, 1)


def render(f, rgb):
    st, g, h, c = f.state, f.state["at"], f.state["hero"], f.colour
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["falls"].clear()
        st.update(quiet=0.0, dust=0.0, wait=0.0, gash=0.0)
    alive = min(1.0, 4 * f.energy)
    raging = s.since < 16 or s.storm > 0.45
    st["quiet"] = 0.0 if raging else st["quiet"] + beats
    st["press"] = 1.0 if ear.beat and s.drive > 0.15 or ear.kick else st["press"] * np.exp(-beats / 0.35)
    st["dust"] *= np.exp(-beats / 1.1)
    st["flare"] = 1.0 if h.note or ear.snap else st["flare"] * np.exp(-beats / 0.4)
    second = s.drops >= 2
    up = g.up

    if not raging:
        # The house: floors stacked on one post, each one landing with a thud
        q, side = st["quiet"], -1 if s.drops else 1
        tight = float(np.clip(s.togo / 6, 0.12, 1))  # it holds its breath before the drop
        for i, rest in enumerate(REST):
            age = q - 9 * i
            if age <= 0:
                break
            fall = min(1.0, age / 1.2) ** 2
            y = 1.35 + (rest - 1.35) * fall - 0.022 * st["press"] * (i + 1) / 2
            glow = 0.34 + 0.5 * np.exp(-max(age - 1.2, 0) / 1.2) + 0.2 * st["press"]
            paint(rgb, hard(up - y, 0.042) * st["plank"], c["slab"] * (glow * tight * alive))
        strain = min(1.0, q / 45)
        post = (g.x * side > 0.70) & (g.z > 0.70)
        rgb[post] = (c["oak"] * (0.85 + 0.25 * st["press"]) * alive) * st["wood"][post, None]
        # Splinters: one gash in its side, then another, worked open by every hit of the bass
        want = 0.05 + 0.20 * strain + 0.12 * h.level
        st["gash"] += (want - st["gash"]) * (1 - np.exp(-beats / 0.3))
        for k, y in enumerate((0.56, 0.24, 0.84)):
            if strain > 0.33 * k:
                bright = 0.65 + 0.5 * st["flare"]
                paint(rgb, hard(up - y, st["gash"] * (1 - 0.3 * k)) * post, c["raw"] * bright * alive)
        # and the strain runs out along the floorboards at its foot and head
        run = 0.25 + 1.5 * strain * (0.55 + 0.45 * st["press"])
        crack = (g.z > 0.80) & (1 - g.x * side < run) & (np.abs(g.y) > 0.86)
        rgb[crack] += c["raw"] * (0.40 * strain * alive)
        rgb *= s.light
        return

    since = s.since
    scene = (s.scene + (2 if second else 0)) % 4
    # Which way is down. The house stands, leans over with the beat, or folds in from the sides
    st["lean"] += ((0.42 * (1 if ear.beats // 2 % 2 else -1) if scene in (1, 3) else 0) - st["lean"]) * (1 - np.exp(-beats / 0.35))
    height = up + st["lean"] * g.x * 0.5
    if scene == 2:
        height = 1 - np.abs(np.abs(g.x) - 1)  # 1 at the side walls, 0 in the middle
    # Dust, thrown up by whatever lands
    top = 0.05 + 0.12 * ear.rumble + 0.34 * st["dust"]
    cloud = np.clip((top - up) * 9, 0, 1) * st["grit"]
    rgb += (c["dust"] * 0.75 + c["slab"] * 0.75 * st["dust"])  * (cloud * alive)[:, None]

    st["wait"] -= beats
    if since < 4.5:  # one, two, three, four
        for i, rest in enumerate(REST[::-1][:4]):
            t = since - i
            if t < 0:
                y = rest + 0.12
            else:
                y = max(0.0, (rest + 0.12) * (1 - (t / 0.55) ** 2))
                if t < 0.55 <= t + beats:
                    st["dust"] = 1.0
            paint(rgb, hard(up - y - 0.04, 0.085) * st["plank"], c["slab"] * (1.0 if t < 1.2 else 0.5))
    else:
        if (ear.kick or ear.beat) and st["wait"] <= 0:
            st["falls"] = st["falls"][-3:] + [0.0]
            st["wait"] = 0.9
        for i, age in enumerate(st["falls"]):
            new = age + beats
            st["falls"][i] = new
            if age < 0.95 <= new:
                st["dust"] = 1.0
            if new < 1.25:
                y = 1 - min(1.0, new / 0.95) ** 2
                paint(rgb, hard(height - y, 0.055 + 0.03 * y) * st["plank"], c["slab"] * (1.0 if new < 0.95 else max(0.0, 4.1 - 3.3 * new)) * alive)
        st["falls"] = [a for a in st["falls"] if a < 1.5]
    # The timber itself, kicked out sideways along the front
    if since < 2.5:
        go = 1 - 2.6 * min(1.0, since / 1.6) ** 0.7
        paint(rgb, hard(g.x - go - 0.5 * since * g.y, 0.20) * (g.z > 0.6), c["oak"] * 2.0)

    rgb *= s.light * (1 - 0.35 * h.shine)
    # The splinter: a jagged wedge, thick at the foot, that jumps to a new stance with the bass
    if h.note and since > 4 or ear.snap and h.since > 1:
        st["step"] += 1
        st["to"] = STANCE[st["step"] % len(STANCE)]
    if since < 4:
        st["to"] = 1.0
    st["px"] += (st["to"] - st["px"]) * (1 - np.exp(-beats / 0.10))
    wide = (0.17 + 0.22 * h.level + 0.10 * st["flare"]) * f.size
    taper = wide * (1.15 - 0.45 * up) * (0.5 + 0.5 * st["front"])
    tone = c["raw"] * (0.80 + 0.35 * st["flare"])
    for k in range(2 if second else 1):
        px = st["px"] * (1 - 2 * k)
        off = g.x * np.where(g.z > 0, 1, -1) - px - 0.10 * np.sin(9 * up) * (1 - abs(px))
        blade = hard(off, taper, 0.04) * st["end"]
        blade *= 0.35 + 0.65 * st["front"]  # its shadow stands at the back
        paint(rgb, blade, tone * s.hero_light)
        core = hard(off, taper * 0.28, 0.04) * st["front"]
        paint(rgb, core * st["flare"], c["hot"] * s.hero_light)
