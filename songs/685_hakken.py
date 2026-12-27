"""The Eiffel Tower laces up. Amber ironwork climbs in narrowing tiers while the
vocal hook throws a pair of searchlights across the crown. The first drop tears
one trainer off the ground at a time, the next crosses the feet in diagonal
pairs. In the long break the beacon searches a scaffold of half-built legs.
At the last drop both knees jump together and the tower sparkles on the hour."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Gabbers In Pariz - Original Mix", "artist": "F. Noize, System Overload", "bpm": 100, "seconds": 257}
SWATCHES = {"lamp": "#ff930b", "iron": "#ff4104", "stripe": "#ffcd50",
            "beacon": "#f7fcff", "trainer": "#e61639"}


def setup(cube):
    x, y, z = cube.xyz.T / 1.3
    # The long front lintel turns down both front posts.
    lintel = np.zeros(cube.n, bool)
    lintel[cube.paths[3]] = True
    face = np.flatnonzero(lintel | ((z > 0) & (cube.posts | cube.corners) & (y > -0.25)))
    arc = np.where(lintel, x, np.sign(x) * (0.84 + 1 - y))[face]
    leg = np.flatnonzero(cube.posts)
    shoe = np.flatnonzero((cube.rails | cube.corners) & (y < 0))
    crown = np.flatnonzero((cube.rails | cube.corners) & (y > 0))
    return dict(score=Score(), hook=Hero("lead", 295, 755), leg=leg, y=(y[leg] * .65 + .5),
                rib=(np.abs(x[leg]) > .9), side=(x[leg] > 0), back=(z[leg] < 0),
                shoe=shoe, sole=1 - np.minimum(abs(x[shoe]), abs(z[shoe])),
                foot=(x[shoe] > 0), heel=(z[shoe] < 0), xlace=cube.diagonals[shoe],
                crown=crown, seam=np.minimum(abs(x[crown]), abs(z[crown])),
                lamp=(x[crown] > 0), near=(z[crown] > 0), cross=cube.diagonals[crown],
                dust=cube.rng.random(len(crown)).astype(np.float32), face=face, arc=arc,
                step=0, knee=8., clap=8., hand=False, aim=.3, target=.3, clock=0., note=9.)


def add(rgb, where, tone, amount):
    for k in range(3):
        rgb[where, k] += tone[k] * amount


def render(f, rgb):
    t, c = f.state, f.colour
    h = t["hook"]
    s = t["score"].follow(f, h)
    e, dt = s.ear, f.dt / s.span
    if f.discontinuity:
        t.update(step=0, knee=8., clap=8., note=9., clock=0.)
    t["clock"] += dt
    if s.drop:
        t["step"] = 0
    if e.kick or s.drop:
        t["knee"] = 0.
        t["step"] += 1
    if e.snap:
        t["clap"], t["hand"] = 0., not t["hand"]
    if h.note:
        t["target"] = (.18 + 1.17 * h.pitch) * (-1 if t["target"] > 0 else 1)
        t["note"] = 0.
    t["aim"] += (t["target"] - t["aim"]) * (1 - np.exp(-dt * 14))
    for key in ("knee", "clap", "note"):
        t[key] += dt
    alive = min(1., f.energy * 3.5)
    punch = max(0., min(1., (12 - s.since) / 4))
    drive = max(s.drive, punch)
    block = int(s.since // 8 if s.since < 900 else e.beats // 8)
    flip = block % 2
    act = (s.scene + s.drops) % 3
    phrase = f.track.phrase.kind if f.track and f.track.phrase else ""
    quiet = phrase in ("intro", "down", "outro") or s.calm > 5
    dance = phrase == "chorus" or punch > 0 or (not phrase and s.storm > .55)
    double = s.drops >= 2 and s.storm > .5
    jump = double and (s.drops >= 3 or block % 4 == 2) and t["step"] % 4 in (1, 3)
    right = bool((t["step"] + flip) % 2)
    # A fast upstroke, a weightless instant and a stamp. The other foot stays down.
    hop = np.sin(np.pi * min(1., t["knee"] / (.46 if s.storm > .45 else .74))) ** .8
    hop *= (.22 + .78 * drive) * (1 if dance else .44 if quiet else .78)
    def lifting(side, rear):
        return (side == right) ^ (rear & double) | jump
    raised = lifting(t["side"], t["back"])
    knee = raised * hop
    y = t["y"]
    ankle = knee * (.53 if act != 2 else .7)
    top = .53 + .46 * drive + .19 * np.sin(t["clock"] * .53) + .23 * e.lift
    # Stagger the disappearing sections of the two iron ribs to make a lattice.
    rung = (y - ankle) / (1.09 - ankle)
    step = rung * (3 + (block // 2) % 2) + .35 * t["rib"] + .25 * t["side"]
    if quiet:
        top = .30 + .32 * h.shine + .20 * np.sin(t["clock"] * .62)
    bar = (step % 1 < .61 - .38 * y + .08 * e.rumble) & (y > ankle) & (y < top)
    glow = (.53 + .24 * drive + .18 * punch) * np.where(t["back"], .34 + .35 * drive, 1.)
    glow *= ~t["back"] | (dance & (raised | (punch > .5)))
    add(rgb, t["leg"], c["lamp"], bar * glow)
    cuff = np.abs(y - ankle - .1) + 2 * (t["back"] & (not dance))
    add(rgb, t["leg"], c["trainer"], (cuff < .105) * (.38 + .56 * drive))
    add(rgb, t["leg"], c["stripe"], ((cuff < .031) | ((cuff > .053) & (cuff < .075))) * (.42 + .55 * knee))
    # The sub pushes four soles out along the floor, the toe retracts on lift.
    up = lifting(t["foot"], t["heel"]) * hop
    toe = .12 + (.14 + .33 * e.rumble) * (1 - up) + .1 * punch
    d = toe - t["sole"]
    d -= 3 * (t["heel"] & (not dance))
    sole = (d > 0) & (~t["xlace"]) & (up < .65) & (not quiet)
    add(rgb, t["shoe"], c["iron"], sole * (.37 + .54 * e.rumble) * np.where(t["heel"], .45, 1.))
    add(rgb, t["shoe"], c["stripe"], ((abs(d) < .055) | (t["xlace"] & ~t["heel"])) * (.32 + .62 * drive) * (1 - up))
    # Clap tears open the X panels, then skates down from one shoulder.
    age = t["clap"]
    seam = t["seam"]
    hand = (t["lamp"] == t["hand"]) | (double & t["near"])
    hand &= t["near"] | dance
    wing = np.abs(seam - (1 - age * 1.65))
    add(rgb, t["crown"], c["stripe"], hand * (wing < .27) * max(0., 1 - age) * (.65 + .35 * drive))
    add(rgb, t["crown"], c["lamp"], (t["cross"] & t["near"] & (hand | dance)) * (.50 + .4 * e.crack))
    # Quarter-beat offbeats at the double-time kick rate pick out pin lights.
    tick = max(0., 1 - abs((f.audio.beat * 2) % 1 - .5) * 3.5)
    glitter = (t["dust"] + .17 * t["clock"]) % 1 < .025 + .09 * punch
    hour = max(0., 1 - (s.since % 16) / 3) if s.storm > .5 else 0.
    add(rgb, t["crown"], c["beacon"], glitter * (.21 + .60 * tick * e.air + .66 * hour))
    rgb *= alive * s.light * min(1., .22 + .098 * max(0., s.togo)) * (1 - .22 * h.shine)
    # White slot at the pitch of the hook with a smaller reflected beam.
    aim = t["aim"] + .28 * np.sin(t["clock"] * 1.15)
    beam = abs(t["arc"] - aim)
    echo = abs(t["arc"] + aim)
    attack = np.exp(-t["note"] * 4)
    add(rgb, t["face"], c["beacon"], ((beam < .105 + .18 * h.level + .09 * punch) * (.52 + .47 * h.level + .25 * attack)
        + (echo < .10 + .13 * drive) * (.08 + .54 * dance)) * s.hero_light * alive)
