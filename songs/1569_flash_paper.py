"""Without a Trace. A grey strip with a sulphur tip is written, lit, and eaten in one stroke.
The sub cuts a moving hole through the paper. Kick folds the bottom strips out and snares
strike the upper ones. Four matches catch the front square at the drop and leave an empty
frame for half a beat. The next fire starts halfway down the strips and the last doubles back."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Without a Trace", "artist": "Skeptical/Alix Perez", "bpm": 172.0, "seconds": 249}
SWATCHES = {"paper": "#7795b7", "match": "#ffad00", "heart": "#ffe357", "edge": "#f45100"}
KNOBS = {"burn speed": Knob(1., .55, 2.), "cutout": Knob(1., .1, 1.55)}
PADS = {"strike": Pad("fire", "heart"), "inside out": Pad("toggle", "match")}


def setup(cube):
    x, y, z = p = (cube.xyz/1.30).astype(np.float32).T
    a = np.abs(p).argmin(axis=0)
    # Unfold the front square clockwise, then its shadow, then the depth rails.
    side = np.where(a == 0, np.where(y > 0, 0, 2), np.where(x > 0, 1, 3))
    edge = np.where(a == 2, 8 + (x > 0).astype(int) + 2*(y < 0), side + 4*(z < 0))
    u = np.where(a == 2, -z, np.where(a == 0, np.sign(y)*x, -np.sign(x)*y))
    lane = np.zeros(cube.n, np.float32)
    for run in cube.runs:
        lane[run] = cube.rng.uniform(-.075, .075)
    return dict(hero=Hero("lead", 365, 1230), score=Score(), edge=edge, u=u, r=np.abs(u),
                lane=lane, clock=0., kick=9., snap=9., note=9.,
                start=0, cut=0., pick=0, target=0, fire=99., flip=1, pitch=.5, low=0.,
                ink=np.zeros(12, np.float32), heat=0.)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(kick=9., snap=9., note=9., fire=99., low=0., heat=0., start=0, hero=Hero("lead",365,1230))
        v["ink"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["clock"] += b
    if s.drop:
        v["start"] = e.beats
    n = e.beats-v["start"]
    act = (s.scene + s.drops) % 4
    pair = n//8 % 2
    turn = 1 if n//16 % 2 else -1
    if s.drop or f.pad["strike"].pressed:
        v["fire"] = 0.
    else:
        v["fire"] += b
    t = v["fire"]
    blaze = min(1.,max(0., (9.-t)/1.5))
    go = max(blaze, s.drive)
    low = min(1., max(e.rumble, f.audio.bass))
    v["low"] += (low-v["low"])*(1-np.exp(-b/.17))
    v["cut"] += b*(.38 + go*(.6+v["low"]))
    v["kick"] = 0. if e.kick else v["kick"]+b
    if e.snap:
        v["snap"], v["flip"] = 0., -v["flip"]
    else:
        v["snap"] += b
    v["note"] += b*f.knob["burn speed"]
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.19 and v["note"]>.32):
        v["pick"] += 1
        v["target"] = (0,3,1,2,3,0,1,2)[v["pick"]%8] ^ (2*pair)
        v.update(note=0., pitch=h.pitch)
    d, r, u = v["edge"], v["r"], v["u"]
    front, deep = d<4, d>=8
    # Each new sheet unrolls from the previous fold. In the break only a pencil
    # goes around the front, lifting clear for longer than it touches the paper.
    clock = v["clock"]
    ink = v["ink"]
    ink *= np.exp(-b/(1.65 if go>.45 else 1.))
    if e.beat or s.drop:
        j = ((0,2,3,1) if act%2 else (3,0,1,2))[n%4]
        ink[j] = 1.
        if go>.45:
            ink[4+(j+turn)%4] = .62
            ink[8+(j^pair)] = .82
    if e.kick:
        ink[[2,10,11]] = 1.
    if e.snap:
        ink[[0,8,9]] = 1.
    offset = np.sin(v["cut"] + d*1.57).astype(np.float32)
    gap = np.abs(u - (.58 if act<2 else .33)*offset)
    if act == 3:
        gap = np.abs(r-.48-.21*offset)
    notch = (.06+.35*v["low"])*f.knob["cutout"]
    paper = (gap>notch)*(r<.37+.69*ink[d])*(ink[d]>.26)
    pencil = (d==int(clock/3)%4) & (u < -1+2*min(1.,clock%3)) & (clock%3<1.35)
    grey = np.maximum(paper*ink[d]*(.28+.27*go), pencil*.63)
    grey *= np.where(front,1.,.66*go)
    # The sub chews into both upright strips. The two exposed edges curl up orange.
    post = (d==1)|(d==3)
    lip = np.abs(gap-notch)
    grey = np.maximum(grey, post*(lip<.26)*(.24+.36*v["low"])*go)
    ember = post*(lip<.105)*(.28+.69*v["low"])*go
    k, a = v["kick"], v["snap"]
    bottom = (d==2)|(d==10)|(d==11)|((d==6)&(pair==1))
    top = (d==0)|(d==8)|(d==9)|((d==4)&(pair==0))
    fold = np.abs(r-min(1.,k*1.45)) < .32
    rip = np.abs(u*v["flip"] - (1.-a*2.7)) < .43
    hot = bottom*fold*max(0.,1.-k)*go + top*rip*max(0.,1.-a)*go
    grey *= 1-.7*hot
    # A bright note ignites one edge, and at full weight a second strip burns in reverse.
    age = v["note"]
    selected = (d==v["target"]) | ((d==(v["target"]^2)) & (go>.5) & (act!=0 or pair==1))
    progress = u*turn*(1-2*(d!=v["target"])) + v["lane"]
    if age<1.36:
        cut = -1.12+2.65*age
        grey = np.where(selected,(progress>cut)*.68,grey)
        hot = np.maximum(hot, selected*(np.abs(progress-cut)<.28+.18*h.pitch))
        ember = np.maximum(ember,selected*(np.abs(progress-cut-.32)<.18))
    # Four simultaneous ignitions. The flame leaves absolutely nothing behind.
    if t<2.6:
        inside = (s.drops==2) ^ f.pad["inside out"].active
        dist = (r if inside else 1.-r)+v["lane"]
        if s.drops>=3:
            dist = np.abs(2*dist-1.)
        edge = .09+.74*t
        grey = front*(dist>edge+.2)*.69
        hot = front*(np.abs(dist-edge)<.245)*1.02
        ember = (front|deep)*(np.abs(dist-edge-.17)<.16)*.93
    elif blaze:
        hot = np.maximum(hot, (front|deep)*(np.abs(r-.5-.34*np.cos(1.57*t))<.18)*blaze*.73)
    level = min(1.,.24+3.5*f.energy)
    dim = min(1.,.19+.105*max(0.,s.togo))
    # A close succession of strikes gets one shared peak. Keep each new
    # tip sharp, but let less of the paper show through the flame.
    v["heat"] *= np.exp(-b/.9)
    scale = .90 - .27*v["heat"] if t>2.6 else 1.
    if h.note or e.snap or e.kick:
        v["heat"] = 1.
    rgb += c["paper"]*(grey*(1-.86*np.minimum(1.,hot)))[:,None]
    rgb += c["edge"]*ember[:,None]
    rgb *= s.light*dim*(.85+.27*blaze)
    rgb += c["match"]*(hot*s.hero_light*dim*scale)[:,None]
    rgb += c["heart"]*((hot>.8)*(hot-.8)*1.14*scale*s.hero_light*dim)[:,None]
    # Limit coincident accents on the fast break without smearing their edges.
    if t > 2.6:
        np.minimum(rgb, .82, out=rgb)
    rgb *= level
