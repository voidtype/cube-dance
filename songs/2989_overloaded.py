"""Make It Weighty. A blue getaway van tries to haul its gold up one
front post and over the roof. Every word kicks the tailgate, every bass
note grounds the axle. When the springs go the van shoots away, leaving
a bouncing cargo that doubles, changes lanes and finally buries the road."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Make It Weighty", "artist": "Danny Byrd, Serocee", "bpm": 175.0, "seconds": 225}
SWATCHES = {"van": "#1043ea", "glass": "#6cbdff", "road": "#092eb8",
            "gold": "#ffb400", "glint": "#fff397", "scrape": "#fc5504"}
KNOBS = {"load": Knob(1., .35, 1.55), "bounce": Knob(1., .15, 1.7)}
PADS = {"spill": Pad("fire", "gold"), "convoy": Pad("toggle", "van")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    depth = cube.rails & (abs(x) > abs(z))
    across = cube.rails & ~depth
    ramp = (cube.posts | cube.corners) & (z > 0)
    i = np.flatnonzero(ramp | (depth & (y > 0)) | (across & (y < 0) & (z > 0)))
    # Two roads branch from the middle of the sill. The gutters are on
    # the innermost strips, leaving room for a separate set of tyres.
    u = np.where(depth, 2-.5*z, np.where(across, abs(x)*.5, 1+.5*y))
    outer = np.where(depth, abs(x), np.where(across, -y, abs(x))) > .92
    j = np.flatnonzero(across & (y > 0))
    k = np.flatnonzero((depth & (y < 0)) | (cube.posts & (z < 0)) | (cube.corners & (z < 0)))
    return dict(hero=Hero("voice", 310, 865), score=Score(),
                road=(i, u[i], x[i] > 0, outer[i], cube.diagonals[i]),
                gate=(j, x[j], z[j] > 0), gutter=(k, np.where(depth[k], .5-.5*z[k], 1.5+.5*y[k]), x[k] > 0),
                t=0., spill=99., kick=9., snap=9., word=9., start=0, load=0., coast=.42,
                push=0., sign=1, side=0, act=0, blocks=[], wheel=0., last=9., ramp=.45)


def add(rgb, i, col, power):
    keep = np.flatnonzero(power > .01)
    ids, w = i[keep], power[keep]
    for ch in range(3):
        rgb[ids, ch] += col[ch]*w


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice", 310, 865), t=0., spill=99., kick=9., snap=9., word=9.,
                 start=0, load=0., coast=.42, push=0., sign=1, side=0, act=0,
                 blocks=[], wheel=0., last=9., ramp=.45)
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    v["t"] += dt
    v["last"] += dt
    v["word"] += dt
    if h.note:
        v.update(word=0., push=.10+.14*h.pitch)
    if e.snap:
        v["sign"] *= -1
    if s.drop or f.pad["spill"].pressed:
        if s.drop:
            v["act"] = s.drops
            if f.track and f.track.phrase:
                seq = f.track.phrases
                v["act"] = max(s.drops, sum(p.kind == "chorus" and (not j or seq[j-1].kind != "chorus")
                    for j, p in enumerate(seq) if p.time <= (f.track.elapsed or 0)+.15*s.span))
        v.update(spill=0., start=e.beats, blocks=[], ramp=v["coast"], side=v["act"]%2)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snap"] = 0. if e.snap or s.drop else v["snap"]+dt
    t, age, act = v["t"], v["spill"], v["act"]
    launch = min(1., max(0., (10-age)/2))
    quiet = f.track and f.track.phrase and f.track.phrase.kind in ("intro", "down", "outro")
    go = max(s.drive*(.5 if quiet else 1.), launch)
    block = (e.beats-v["start"])//8
    if e.beat and block%2 and (e.beats-v["start"])%8 == 0 and age > 9:
        v["side"] = 1-v["side"]
    side = v["side"]
    k, sn = v["kick"], v["snap"]
    bass = min(1.3, e.rumble*f.knob["load"])
    v["load"] += (bass-v["load"])*(1-np.exp(-dt/.21))
    v["push"] *= np.exp(-dt/.56)
    load = v["load"]
    word = max(.53*h.level, max(0., 1-v["word"]/.61))
    # The suspension drops under the sub. The engine fights uphill in
    # short strokes and loses the distance in a single skid.
    climb = (t/(8 if block//2%2 else 12))%1
    grade = min(1., climb*1.5, (1-climb)*3)
    aim = .54+.72*grade+.13*np.sin(3*t)+v["push"]-.26*load
    if s.togo < 8:
        aim = 1.1-.27*load
    v["coast"] += (aim-v["coast"])*(1-np.exp(-dt/.28))
    centre = v["coast"]
    if age < 4:
        centre = v["ramp"]+.38*age+.23*age**2
    v["wheel"] += dt*(.43+go*(.5+.63*e.thump))
    i, u, right, outer, diag = v["road"]
    # Broken lane markings stretch apart under weight and buckle on kicks.
    pitch = (3.5, 4., 2.5, 3.)[block//4%4]
    rip = np.abs(u-1.68*k)
    stripes = np.cos((pitch*u-v["wheel"]+.15*load+right*.5)*2*np.pi)
    lane = (stripes > .8-.38*load)*outer
    add(rgb, i, c["road"], lane*(.48+.49*go))
    add(rgb, i, c["glass"], (rip < .126)*max(0., 1-k/1.25)*(.24+.41*go))
    # A snare throws the toll gates apart. Under the floor, the springs
    # compress towards the front, then kick out between hits.
    j, x, near = v["gate"]
    split = abs(x) if act%2 or launch else x*v["sign"]*.5+.5
    bar = abs(split-.17-1.18*sn)
    strength = np.where(near, 1., go*.39*(block%2))
    add(rgb, j, c["glass"], (bar<.188)*max(0., 1-sn)*strength*(.39+.41*go))
    hazard = np.sin(12*x+v["sign"]*v["wheel"]*2) > .46
    add(rgb, j, c["van"], hazard*strength*(.33+.39*go))
    if launch:
        add(rgb, j, c["gold"], (np.sin(12*x+v["sign"]*v["wheel"]*2)<-.19)*near*launch*.88)
    j, z, other = v["gutter"]
    coil = np.sin(z*(12+7*load)-v["wheel"]*2.2+other*np.pi) > .58
    add(rgb, j, c["road"], coil*(other != side)*go*(.48+.5*load))
    add(rgb, j, c["van"], (abs(z-1.8*k)<.14)*go*max(0., 1-k))
    # The cargo spills in staggered pairs, then in opposite lanes,
    # then in a cascade down the same side. Each brick has two bounces.
    if (age < 9. and v["last"] >= (.46 if act < 4 else .32)) or age == 0.:
        n = int(age*2+.1)
        which = side if act == 3 else (side+n)%2
        v["blocks"].append([0., which, 1.50+.16*(n%3)])
        if act in (2, 4) or age < dt+.001:
            v["blocks"].append([-.19, 1-which, 1.35])
        v["last"] = 0.
    elif act and v["last"] > .85 and go > .5 and (e.snap or h.note) and age >= 9:
        v["blocks"].append([0., 1-side, 1.42 if block%2 else 1.1])
        v["last"] = 0.
    v["spill"] += dt
    puddle = 0.
    for brick in v["blocks"][-8:]:
        brick[0] += dt
        a, face, peak = brick
        if a < 0:
            continue
        if a < 1.42:
            pos = .09+(peak-.09)*(1-(a/1.42)**2)
        else:
            jump = (a-1.42)/.72
            p = jump%1
            pos = .09+f.knob["bounce"]*.54*4*p*(1-p)*(.39**int(jump))
            puddle = max(puddle, 1-p*3)
        w = max(0., min(1., (2.84-a)*2))
        d = u-pos
        gold = (right == face) & (abs(d)<.087+.018*load)
        add(rgb, i, c["gold"], gold*w*.89)
        add(rgb, i, c["glint"], (gold & (d < -.045))*w*.67)
    v["blocks"] = [r for r in v["blocks"][-8:] if r[0] < 2.84]
    if puddle:
        add(rgb, i, c["scrape"], (abs(u-.38+.17*puddle)<.13)*puddle)
    # The cab is on outside strips, the wheels on the two inner tracks.
    # A bright stack of bars bashes the back doors on every syllable.
    hold = .2+.8*min(1., max(0., s.togo/8))
    rgb *= s.light*hold*(.65+.23*go+.12*launch)
    both = f.pad["convoy"].active or (act >= 2 and block%4 == 2 and go > .6)
    for lane in ([side, 1-side] if both else [side]):
        off = u-(centre if lane == side else 1.86-centre)
        here = right == lane
        shell = here & (off > -.44) & (off < .46)
        wheel = abs(abs(off)-.265)
        door = off+.34+.17*word+.10*load
        power = s.hero_light*(.53+.47*hold)
        rgb[i[shell]] *= .14
        add(rgb, i, c["van"], (shell & (outer | diag | (wheel>.115)))*.88*power)
        add(rgb, i, c["glass"], (shell & (off>.32) & outer)*power)
        add(rgb, i, c["glass"], (here & ~outer & (wheel<.085) & (wheel>.026))*power)
        # Two punched-out hubs let the wheels read through the bodywork.
        rgb[i[here & (wheel < .036)]] *= .05
        bars = (abs(door)<.2) & (np.cos(45*door)>-.32)
        add(rgb, i, c["gold"], (here & bars & (wheel>.036))*(.62+.59*word)*power)
        add(rgb, i, c["glint"], (here & (abs(door)<.063))*word*power)
        scrape = (off < -.42) & (off > -.42-.40*load) & ~outer
        add(rgb, i, c["scrape"], (here & scrape)*load*power)
    rgb *= min(1., .21+3.4*f.energy)
