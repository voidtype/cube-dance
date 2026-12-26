"""Got To Go. Two white shoes pick out the riff across a floor of basalt biscuits.
Each landing leaves a red print that cools from the outside in. The kick heaves
the floor apart, bass pumps through its cracks and claps knock clinker off
the roof. With the drums gone the shoes tiptoe over the last cool stones.
One tile survives the melt. Grab the right post, then the left next time,
then hang by both hands and swing across the roof on the last chorus.
"""
import numpy as np
from cube_dance.songkit import Place, Hero, Score

API = 1
SONG = {"title": "Got To Go (Original Mix)", "artist": "Gr4m4tik", "bpm": 136, "seconds": 379}
SWATCHES = {"stone": "#83829b", "melt": "#ff1802", "jet": "#ff7604",
            "cinder": "#ffbb51", "shoe": "#f4ffff", "slag": "#97102e"}


def setup(cube):
    g = Place(cube)
    x, y, z = cube.xyz01.T
    # Unroll the front square into 24 footholds, starting at bottom left.
    side = np.isin(g.edge, [3, 7, 9, 11])
    frame = np.flatnonzero(~side & ((z > .5) | (cube.edges & (g.lane < .34))))
    t = np.where(np.isin(g.edge, [0, 2, 4, 6]), np.where(x > .5, 1+y, 4-y),
                 np.where(y > .5, 3-x, x))[frame] * 6
    cell = np.floor(t).astype(int) % 24
    fine = np.abs(t % 1 - .5)
    front = z[frame] > .5
    flanks = np.flatnonzero(side & ((z > .5) | (cube.edges & (g.lane < .5))))
    return dict(h=Hero("lead", 335, 860), score=Score(), frame=frame, t=t, cell=cell,
                fine=fine, front=front, flanks=flanks, depth=1-z[flanks],
                left=x[flanks] < .5, low=y[flanks] < .5, hot=np.zeros(24, np.float32),
                shoe=[1, 3], foot=0, last=0, strike=9., fall=9., beat=0, sign=1,
                tick=0., time=0., note=9., bass=0.)


def put(rgb, i, colour, power):
    j = np.flatnonzero(power > .012)
    rgb[i[j]] += power[j, None] * colour


def render(f, rgb):
    a, c = f.state, f.colour
    h = a["h"]
    s = a["score"].follow(f, h)
    e, db = s.ear, f.dt/s.span
    if f.discontinuity or s.drop:
        a.update(shoe=[1, 3], foot=0, last=0, strike=9., fall=9., beat=0, sign=1,
                 tick=0., time=0., note=9., bass=0.)
        a["hot"].fill(0)
    a["time"] += db
    if e.beat and not s.drop:
        a["beat"] += 1
    beat = a["beat"]
    block = beat // 8
    reverse = block % 2
    split = (block // 2) % 2
    act = s.scene % 4
    burst = min(1., max(0., (10-s.since)/2))
    go = max(s.drive, burst)
    active = min(1., 3.6*f.energy)
    molten = s.storm > .68
    i, t, cell, fine = a["frame"], a["t"], a["cell"], a["fine"]
    front = a["front"]
    strength = np.where(front, 1., .47).astype(np.float32)
    # Distance from the middle of the floor up either wall.
    d = np.abs((t+9) % 24 - 12)
    a["strike"] = 0. if e.kick or s.drop else a["strike"] + db
    a["fall"] += db
    if e.snap:
        a["fall"] = 0.
        a["sign"] *= -1
    a["bass"] += (e.rumble-a["bass"])*(1-np.exp(-db/.14))
    bass = a["bass"]
    a["tick"] = max(a["tick"]*np.exp(-db/.19), min(1., 2.8*e.air)
                    if .43 < f.audio.beat < .65 else 0.)
    a["hot"] *= np.exp(-db/2.6)
    a["note"] += db
    # Each note picks a landing by pitch. The ankle behind springs past the other one.
    if h.note or s.drop:
        a["note"] = 0.
        a["foot"] ^= 1
        foot = a["foot"]
        old = a["shoe"][foot]
        a["hot"][old] = 1
        k = min(5, int(6*h.pitch))
        if reverse:
            k = 5-k
        if molten:
            wall = (s.drops == 2) ^ bool(reverse)
            if s.drops >= 3 and not split:
                wall = bool(foot)
            k = (12 + k if wall else 17-k) if act == 1 or split else (23-k if wall else 6+k)
        elif act == 2 and go > .5:
            k = (k*2-3) % 24
        if k == a["shoe"][1-foot]:
            k = (k+1 if k % 6 < 5 else k-1)
        a["shoe"][foot], a["last"] = k, old

    # Crust, then the sole cool island between two rivers at the drop.
    heat = a["hot"][cell]
    width = .25 + .05*e.thump
    stones = (fine < width) & ((cell < 6) | ((d < 8.9) & (go > .42) & ((cell+reverse) % 2 == 0)))
    if molten:
        stones = (cell == (2 if s.drops % 2 else 3)) & (fine < .42)
    put(rgb, i, c["stone"], stones*strength*(.34+.19*go)*(1-heat))
    put(rgb, i, c["melt"], strength*heat*(fine < .42*heat))
    surge = 1.25*np.sin(1.57*a["time"] + 2.4*reverse)
    reach = 2.1 + go*(1.1 + 2.4*bass) + burst*1.8 + surge*(t < 12)*go
    crack = (fine > .46-.155*bass-.055*burst) & (d < reach)
    put(rgb, i, c["melt"], crack*strength*(.32+.55*bass+.25*burst))
    if molten:
        put(rgb, i, c["slag"], (cell < 6)*(~stones)*(fine < .26)*strength*(.72+.2*bass))

    # Kick splits outwards, or folds back in off the walls in the answer.
    u = a["strike"]
    if u < 1.1:
        head = 1.5 + 9*u if not split else 8.5-8*u
        gap = (head-d)*(1-2*split)
        jet = np.clip(1-gap/2.55, 0, 1)*(gap > -.29)*(d < 9)*(fine < .35)
        put(rgb, i, c["jet"], jet*strength*go*(.65+.35*(fine < .38)))

    # A clap sends two broken chunks down one post and its opposite echo.
    v = a["fall"]
    if v < 1:
        gap = d-(10.5-8*v)
        shards = ((np.abs(gap) <  .87) | (np.abs(gap-2) < .43))
        chosen = ((t < 12) == (a["sign"] > 0)) == front
        put(rgb, i, c["cinder"], shards*(chosen | (split & front))*go*(1-.74*v))
    put(rgb, i, c["stone"], (d > 9)*(fine < .26)*((cell+beat)%2 == 0)*strength*a["tick"])

    # Bass makes separate plugs of lava climb out along the depth beams.
    j, z, low = a["flanks"], a["depth"], a["low"]
    phase = np.where(a["left"], .5*split, 0)
    lava = np.abs((z*3 + phase - .25*a["time"]*(-1 if reverse else 1)) % 1-.5)
    put(rgb, j, c["melt"], low*(lava < .08+.17*bass+.055*burst)*go*(.36+.58*bass))
    put(rgb, j, c["jet"], low*(z < .14+.71*e.thump)*(lava < .13)*go)
    put(rgb, j, c["cinder"], (~low)*(np.abs(z-.84*v) < .13)*go*(v < 1))
    if molten:
        # Fingers hooked at the top. At the third melt both hands take the strain.
        grip = 12.4+5.2*(.5+.5*np.sin(1.57*a["time"])) if s.drops >= 3 else (18 if s.drops == 2 else 12)
        fingers = np.abs(t-grip)
        if s.drops >= 3:
            fingers = np.minimum(fingers, np.abs(t-30+grip))
        put(rgb, i, c["jet"], (fingers < 1.25+burst)*(fine < .38)*strength*(.68+.34*burst))
    rgb *= active*s.light*(.95-.24*h.shine)*min(1., .27+.089*s.togo)
    # Heel, black instep, toe. During takeoff the toe climbs to the next handhold.
    for foot, where in enumerate(a["shoe"]):
        moving = foot == a["foot"]
        leap = max(0., 1-a["note"]/.24) if moving else 0.
        offset = (a["last"]-where+12) % 24-12
        loc = where+.5+offset*leap**2
        dist = t-loc
        dist -= 24*np.rint(dist/24)
        if s.since < 1.55:
            loc = 3 + (-1 if s.drops == 2 or (s.drops >= 3 and foot) else 1)*min(8.9, 7*s.since+foot)
            dist = (t-loc+12) % 24-12
        sole = (np.abs(dist+.28) < .17) | (np.abs(dist-.19) < .20+.12*h.level)
        rgb[i[front & (np.abs(dist) < .60)]] *= .09
        put(rgb, i, c["shoe"], sole*front*(1+.38*h.level if moving else .56)*active*s.hero_light)
