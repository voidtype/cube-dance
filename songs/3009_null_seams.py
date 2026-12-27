"""Dead Space. Four leaks in the corners of a containment window. Red matter and
blue antimatter reach for each other, leaving a black seam between white tips.
The bass tears a hole in one joint at a time. On the drop all four rupture,
venting down the depth rails. The next rupture pulls the far universe through
the window and turns the advancing edges into a set of broken teeth."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Dead Space", "artist": "Enei, Mefjus", "bpm": 170.0, "seconds": 276}
SWATCHES = {"matter": "#ff0918", "anti": "#009fff", "cut": "#e1fcff"}
KNOBS = {"void": Knob(1, .45, 1.55), "jets": Knob(1, .3, 1.8)}
PADS = {"rupture": Pad("fire", "cut"), "invert": Pad("toggle", "anti")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    # Each side of the window has a signed coordinate going clockwise.
    depth = cube.rails & (abs(z) < abs(x))
    i = np.flatnonzero(~depth)
    post = (abs(x[i]) > abs(y[i]))
    side = np.where(post, np.where(x[i] > 0, 1, 3), np.where(y[i] > 0, 0, 2))
    u = np.where(post, -y[i]*np.sign(x[i]), x[i]*np.sign(y[i]))
    j = np.flatnonzero(depth)
    return dict(score=Score(), bass=Hero("bass", 48, 240), i=i, side=side, u=u,
                front=z[i]>0, corners=cube.corners[i], lace=cube.diagonals[i],
                j=j, d=(1-z[j])*.5, pair=x[j]*y[j]>0,
                age=99., hit=99., snap=99., t=0., start=0, flip=0, n=0,
                holes=np.zeros(4, np.float32), centre=np.zeros(4, np.float32),
                target=np.zeros(4, np.float32))


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(age=99., hit=99., snap=99., start=0, flip=0, n=0, bass=Hero("bass",48,240))
        for name in ("holes","centre","target"):
            v[name].fill(0)
    h = v["bass"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["t"] += b
    if s.drop:
        v["start"] = e.beats
        v["flip"] = s.drops % 2 == 0
        if f.track and f.track.phrase and f.track.elapsed is not None:
            v["flip"] = sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                            for k,p in enumerate(f.track.phrases) if p.time <= f.track.elapsed+.1) >= 2
    if s.drop or f.pad["rupture"].pressed:
        v["age"] = 0.
        v["holes"][:] = 1
        v["target"][:] = 0
    else:
        v["age"] += b
    v["hit"] = 0. if e.kick or s.drop else v["hit"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    n, t, age = e.beats-v["start"], v["t"], v["age"]
    blast = min(1., max(0., (12-age)/4))
    go = max(s.drive, blast)
    active = max(s.storm if s.drops else 0., blast)
    reverse = bool(v["flip"]) != f.pad["invert"].active
    red, blue = (c["anti"],c["matter"]) if reverse else (c["matter"],c["anti"])
    mode = (s.scene + 2*int(v["flip"])) % 4

    # Each growl moves one fracture. Its opposite edge answers in the next eight.
    v["holes"] *= np.exp(-b/.66)
    if h.note:
        v["n"] += 1
        side = (1,3,0,2)[(v["n"] + n//16)%4]
        v["holes"][side] = 1.
        v["target"][side] = np.clip(1.3*(h.pitch-.32), -.36,.36)
        if n//8%2 or blast:
            v["holes"][side^2] = .85
            v["target"][side^2] = -v["target"][side]
    v["centre"] += (v["target"]-v["centre"])*(1-np.exp(-b/.11))
    i, u, side, front = v["i"], v["u"], v["side"], v["front"]
    swing = (.06+.24*go)*np.sin(t*(.42,.91,.65,1.31)[mode])
    centre = v["centre"][side] + (swing if mode%2 else swing*(1-2*(side%2)))
    gap = .12 + .26*v["holes"][side] + .19*h.level
    gap *= (1-.8*e.lift)*f.knob["void"]
    if age < 2:
        gap = .045+.46*np.sin(np.pi*age/2)
    # At first just the two leaks on the posts. Later the separating
    # wall buckles, shunting a pair of cuts right across the front.
    early = not s.drops and s.opened < 16 and e.lift == 0
    if early:
        centre = .37*np.cos(t*.43)*(1-2*(side%2))
    elif n%32 >= 16 and age>10:
        fold = min(1., go+.2)*np.sin(np.pi*t/(4 if mode%2 else 8))
        centre = np.where(side%2 == mode%2, .73*fold, -.4*fold)
        gap *= .65
    delta = u-centre
    behind = abs(delta)-gap
    matter = (delta>0) ^ (side%2==1) ^ (~front)
    thickness = .21+.19*go+.12*e.rumble+.22*blast
    band = np.clip(32*behind,0,1)*np.clip((thickness-behind)*18,0,1)
    if mode in (2,3) and active>.4:
        band *= np.where((behind*5.5)%1>.68,.04,1.)
    # Kick drives opposite red/blue reservoirs into the gap. Snare strips
    # the insulation off the other two corners and sends a recoil to the rear.
    fire = matter == bool(n//8%2)
    charge = np.where(fire, e.thump, e.crack)
    tank = (v["corners"] & (v["lace"] | (charge>.42) | (age<1.5)))
    amp = np.where(front, .66+.32*active, .37*active)
    if early:
        amp *= (side%2==1) | (v["corners"] & matter)
    elif not s.drops and s.opened < 24:
        amp *= np.where((side%2)==1,1.,.36)
    layer = np.maximum(band, tank*(.22+.75*charge+.35*blast)*go)
    layer *= amp * (.68+.32*charge)
    for channel in range(3):
        rgb[i,channel] = layer*np.where(matter,red[channel],blue[channel])
    j, d, pair = v["j"], v["d"], v["pair"]
    if reverse:
        d = 1-d
    if mode==3:
        d = abs(2*d-1)
    lag = np.where(pair, v["hit"], v["snap"])*1.36 - d
    if age<1.15:
        lag = age*1.3-d
    tail = np.clip(1-lag/(.42*f.knob["jets"]),0,1)*(lag>=0)
    glint = (abs(lag)<.046)*(.62+e.air)
    jet = go*(.65+.35*active)
    rgb[j] = (tail*jet)[:,None]*np.where(pair[:,None],red,blue)
    rgb[j] += (glint*jet)[:,None]*c["cut"]
    rgb *= s.light*(1-.79*e.lift**3)*(1-.21*h.level)
    rim = (abs(behind-.045)<.034+.057*v["holes"][side]) * front
    if early:
        rim &= side%2==1
    rgb[i[rim]] += c["cut"]*s.hero_light*(.35+.54*h.level+.39*blast)
    rgb *= min(1.,.25+3*f.energy)
