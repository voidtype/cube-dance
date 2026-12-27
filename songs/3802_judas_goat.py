"""A white goat with two horns and a brass bell leads a scruffy flock.
Every syllable jerks its collar and the wool bumps up behind it. At the
chorus it ducks down a side passage, the scarlet gate slams down and the
sheep concertina against it. Next time the opposite gate closes, then
two gates chase each other down the ramp. The bell is already back."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "You're Gonna Go Far, Kid", "artist": "The Offspring", "bpm": 126.84, "seconds": 176}
SWATCHES = {"kid": "#fffdfa", "bell": "#ffc638", "fleece": "#9d9c91",
            "gate": "#ff0015", "rust": "#a60821"}
KNOBS = {"trot": Knob(1, .55, 1.65), "flock": Knob(1, .45, 1.45)}
PADS = {"escape": Pad("fire", "kid"), "slam": Pad("fire", "gate")}


def setup(cube):
    x, y, z = (cube.xyz/1.3).astype(np.float32).T
    # A continuous front path with one unit from mid-rail to corner.
    m = np.maximum(abs(x), abs(y))
    u, v = x/m, y/m
    arc = np.where(abs(u)>abs(v), np.sign(u)*(2+v), np.where(v>0, 4-u, u))
    front = np.flatnonzero(z>.76)
    side = np.flatnonzero(cube.rails & (abs(z)<.76) & ((abs(x)>.91) | (abs(y)>.91)))
    gate = np.flatnonzero((cube.posts & ((z>0) | (abs(x)>.91))) | (cube.corners & (z>0)))
    outer = m > .90
    grit = cube.rng.random(cube.n).astype(np.float32)
    return dict(score=Score(), voice=Hero("voice", 325, 965),
                path=(front, arc[front], outer[front], grit[front], y[front]),
                aisle=(side, x[side], y[side], .8-z[side], grit[side]),
                bars=(gate, y[gate], x[gate], z[gate]>0, cube.diagonals[gate]),
                head=0., pace=0., age=99., slam=99., kick=9., snap=9., bell=9.,
                slip=9., sign=1., count=0, note=0, start=0, t=0., bass=0., jam=0.)


def render(f, rgb):
    a, c = f.state, f.colour
    if f.discontinuity:
        a.update(head=0., pace=0., age=99., slam=99., kick=9., snap=9., bell=9.,
                 slip=9., sign=1., count=0, note=0, start=0, t=0., bass=0., jam=0.,
                 voice=Hero("voice", 325, 965))
    h = a["voice"]
    s = a["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    a["t"] += dt
    for key in ("age", "slam", "kick", "snap", "bell", "slip"):
        a[key] += dt
    if s.drop:
        a["count"] = s.drops
        if f.track and f.track.phrases and f.track.elapsed is not None:
            phrases = f.track.phrases
            a["count"] = max(s.drops, sum(p.kind=="chorus" and (i==0 or phrases[i-1].kind!="chorus")
                                          for i,p in enumerate(phrases) if p.time<=f.track.elapsed+.15))
        a.update(age=0., head=3., start=e.beats, sign=1. if a["count"]%2 else -1.)
    if s.drop or f.pad["escape"].pressed:
        a["slip"] = 0.
    if s.drop or f.pad["slam"].pressed:
        a["slam"] = 0.
    if e.kick or s.drop:
        a["kick"] = 0.
    if e.snap:
        a["snap"] = 0.
    if h.note or f.pad["escape"].pressed:
        a["bell"], a["note"] = 0., a["note"]+1
        a["pace"] += .15+.13*h.pitch
    a["bass"] += (e.rumble-a["bass"])*(1-np.exp(-dt/.13))
    age, kick, crack, slip = a["age"], a["kick"], a["snap"], a["slip"]
    n, low = e.beats-a["start"], a["bass"]
    second, pair = a["sign"]<0, a["count"]>=3
    drop = min(1., max(0., (10-age)*.5))
    go = max(s.drive, drop)
    phase = f.audio.beat if getattr(f.audio, "beat_confidence", 0)>.4 else a["t"]%1
    ring = max(h.level*.8, np.exp(-a["bell"]/.37))
    hat = max(0., 1-abs(phase-.50)*6)*min(1., e.air*3)
    # Steer the goat round to the escape door over the last eight beats.
    if s.togo < 8:
        turn = -1. if a["count"]%2 else 1.
        if turn != a["sign"]:
            a["head"], a["sign"] = -a["head"], turn
        gap = (3.-a["head"])%8
        a["head"] += gap*min(1., dt/max(.05,s.togo))
        a["pace"] = 0.
    elif slip >= 1.7:
        step = a["pace"]*(1-np.exp(-dt/.105))
        a["pace"] -= step
        a["head"] += step + dt*f.knob["trot"]*(.20+.35*go+.17*(n//8%2))
    else:
        a["pace"] = 0.
    a["head"] %= 8
    jam = min(1., age*2.2)*min(1., max(0.,(7-age)/2))
    a["jam"] += (jam-a["jam"])*(1-np.exp(-dt/.27))
    # The sheep run to the closed gate while their leader is out of sight.
    i, path, outer, grit, y = a["path"]
    u = path*a["sign"]
    behind = ((3. if age<5 else a["head"])-u)%8
    if 5<=age<9:
        behind = (3.+((a["head"]-3.)%8)*((age-5)/4)-u)%8
    spacing = .59-.21*a["jam"]+.055*np.sin(2.6*a["t"])+.055*(n//16%2)
    lag = behind - (.38-.28*a["jam"]) + .115*low
    curl = lag/spacing + .095*np.sin(7*lag-4*a["t"]) + .12*outer
    size = (.216+.077*low+.071*a["jam"])*f.knob["flock"]
    flock = (lag>0) & (lag<2.45+2.10*go+.72*s.storm) & (abs(curl-np.rint(curl))<size)
    wool = flock*(.33+.54*grit)*(.65+.35*go)
    ink = wool[:, None]*c["fleece"]
    # Ramp teeth climb the posts. The kick shoves the entire queue uphill.
    shove = abs(behind-(.42+min(1.,kick*1.45)*3.7)) < .37+.15*low
    ramp = (lag>0) & (lag<3.75) & ~outer & (grit>.42) & ~flock
    ink += (ramp*(.22+.36*low)*go)[:, None]*c["rust"]
    ink += (shove*go*max(0.,1.1-kick)*.84)[:, None]*c["gate"]
    rgb[i] = ink

    # Guillotine gate. One scarlet leading edge, followed by iron slats.
    j, height, x, front, cross = a["bars"]
    t = a["slam"]
    lead = 1.1-2.13*min(1.,t*1.36)**2
    if pair and t<1.45:
        late = 1.1-2.13*min(1.,max(0.,t-.56)*1.36)**2
        lead = np.where(x*a["sign"]<0,late,lead)
    shutter = (height>=lead) & (front | (x*a["sign"]>0) | pair)
    teeth = height*(2.05 if second else 1.65)+.23*low+.21*e.thump
    if pair:
        teeth += .38*(x<0)
    iron = (abs(teeth-np.rint(teeth))<.22) | cross
    close = min(1., max(0.,(10-t)/2))
    bar = shutter*iron*close
    rebound = np.abs(height-lead)<.16
    # Snare clang echoes up the opposite post, then trades sides.
    clang = abs(height+1.-min(2.,crack*3.3))<.27
    clang &= ((x>0)==bool((n//2)%2)) | (front & (close>.5))
    power = np.maximum(bar*.93, clang*max(0.,1-crack)*go)
    slats = rgb[j]*(1-.91*power[:,None]) + power[:,None]*c["gate"]
    slats += (rebound*close*shutter*.82)[:,None]*c["bell"]
    rgb[j] = slats

    j, x, high, depth, grit = a["aisle"]
    rail = (x*a["sign"]>0) & (high>0)
    # The bell is visible through the gap and doubles back on the same side.
    travel = 1.54*np.sin(np.pi*min(1.,slip/1.7))
    escape = rail & (abs(depth-travel)<.26) & (slip<1.7)
    rails = (abs(depth-(.25+min(kick,.7)*1.75))<.31) & (high<0)
    fence = (np.sin(13*depth+.5*(x>0))>.13) & (high>0)
    tracks = (rails*max(0.,1.1-kick)*go)[:,None]*c["gate"]
    tracks += (fence*(.22*go+.56*hat+.49*drop))[:,None]*c["rust"]
    tracks += ((high<0)*(grit>.57)*(depth<.35+1.12*low)*go*.60)[:,None]*c["fleece"]
    tracks += (escape*.94)[:,None]*c["kid"]
    rgb[j] = tracks
    rgb *= s.light*(.23+.77*min(1.,max(0.,s.togo/8)))

    # High outer rods carry twin horns, the bell swings on the low rod.
    d = (u-a["head"]+4)%8-4
    body = (abs(d+.08)<.30) & (~outer | (abs(d)<.16))
    horns = outer & (abs(abs(d-.22)-.14)<.076)
    bell = (~outer & (abs(d-.34-.065*ring)<.14+.042*ring))
    shown = .18 if slip<1.7 else 1.
    kid = (body | horns)*shown*(.75+.28*ring)
    mark = np.flatnonzero(abs(d)<.59)
    face = i[mark]
    white = kid[mark,None]
    rgb[face] = (rgb[face]*(1-.90*shown)
                 + white*c["kid"]*s.hero_light
                 + (bell[mark]*(.58+.55*ring)*s.hero_light)[:,None]*c["bell"])
    rgb *= min(1., .16+3.7*f.energy)
