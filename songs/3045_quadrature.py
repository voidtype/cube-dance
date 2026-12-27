"""Leibniz. A white curve over the graphite rectangles of an integral.
The kick compresses them, the snare slides the ruler and each bass attack
bites out the orange error between the two. Four, eight, sixteen intervals.
On the drop the sum becomes a single curved cobalt blade. It turns through
the frame on its long axis. The next integral closes on it from above.
"""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title":"Leibniz", "artist":"InsideInfo, Mefjus", "bpm":172.0, "seconds":335}
SWATCHES = {"graphite":"#495575", "error":"#ff5700", "curve":"#c9faff",
            "area":"#063eff", "steel":"#008eff"}
KNOBS = {"bend":Knob(1,.3,1.45), "swing":Knob(1,0,1.65)}
PADS = {"integrate":Pad("fire","area"), "halve":Pad("toggle","error")}


def reset(v):
    v.update(hero=Hero("bass",52,205), t=0., hit=8., cut=8., age=999., note=8.,
             lean=0., target=0., notch=0, beat=0, fold=0, sweep=0., hand=1, pitch=.5)


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    # An abscissa for every long rail, including the two short returns.
    rail = np.flatnonzero(cube.rails)
    depth = abs(z[rail])<abs(x[rail])
    v = dict(score=Score(), x=x.copy(), y=y.copy(), z=z.copy(), rail=rail,
             edge=np.where(depth,z[rail],x[rail]), depth=depth, top=y[rail]>0,
             close=z[rail]>.65, index=np.arange(cube.n), floor=cube.rails&(y<0)&(z>.65),
             post=cube.posts)
    reset(v)
    return v


def draw(rgb,i,c,amount):
    j = np.flatnonzero(amount>.008)
    led,a = i[j],amount[j].astype(np.float32,copy=False)
    for ch in range(3):
        rgb[led,ch] += c[ch]*a


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        reset(v)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["age"] += b
    v["t"] += b
    if e.beat:
        v["beat"] += 1
    if s.drop or f.pad["integrate"].pressed:
        if s.drop:
            v["fold"] = s.drops
            if f.track and f.track.phrase:
                phrases = f.track.phrases
                v["fold"] = max(s.drops,sum(p.kind=="chorus" and (not j or phrases[j-1].kind!="chorus")
                    and p.time<=(f.track.elapsed or 0)+s.span*.25 for j,p in enumerate(phrases)))
        v.update(age=0.,beat=0,sweep=0.,hand=1,cut=0.,hit=0.)
    age,t,n = v["age"],v["t"],v["beat"]
    v["hit"] = 0. if e.kick else v["hit"]+b
    v["cut"] = 0. if e.snap else v["cut"]+b
    if e.snap:
        v["hand"] *= -1
    v["note"] += b
    if h.note:
        v["notch"] += 1
        slope = (-1 if v["notch"]%2 else 1)*(.18+.5*h.pitch)
        v.update(note=0., target=slope, pitch=h.pitch)
    v["lean"] += (v["target"]-v["lean"])*(1-np.exp(-b/.21))
    hit,cut = v["hit"],v["cut"]
    snap = max(0.,1-cut/1.08)
    kick = max(0.,1-hit/.87)
    bite = max(np.exp(-v["note"]/.54), h.level*.69)
    blast = min(1.,max(0.,(12-age)/4))
    solid = age<10 or (s.drops and s.storm>.56 and s.calm<5)
    pair = v["fold"]>=2 and solid
    go = max(s.drive, blast)
    act,flip,mirror = n//32%4,n//16%2,n//8%2
    if s.togo<32:
        power = 2 if s.togo<10 else 1 if s.togo<20 else 0
    else:
        power = (n//8)%3
    count = 4 << (power+int(f.pad["halve"].active))
    # An inclined section through a bent sheet. Rotating the drawing plane
    # makes the same curve cut the floor and lintel as well as the posts.
    v["sweep"] += b*(.19+.37*go+.22*e.rumble)*f.knob["swing"]
    swing = v["sweep"]
    roll = .49*np.sin(t*.29)+v["lean"]*(.48+.52*go)
    if solid:
        roll = (1-2*flip)*(.73*np.sin(swing)+v["lean"]*.74)
        if act==1:
            roll = swing*.64
        elif act==2:
            roll += v["hand"]*.67*snap
        elif act==3:
            roll = np.pi*.5+roll
    co,si = np.float32(np.cos(roll)),np.float32(np.sin(roll))
    x,y,z = v["x"],v["y"],v["z"]
    u,w = co*x+si*y,co*y-si*x
    tip = .38*np.sin(swing*.64) if solid else .21*np.sin(t*.18)
    w = w+tip*(z-.88)
    centre = .32*np.sin(.61*swing)+.18*v["hand"]*snap
    bend = (.43+.23*e.rumble)*f.knob["bend"]*(1 if not mirror else -1)
    base = .19*np.cos(.82*swing)+.24*kick-.07
    line = base+bend*((u-centre)**2-.62)
    d = w-line
    # The cutting edge projects furthest into the sides on bass hits.
    reach = .57-.48*e.rumble-.41*blast if solid else .64-.35*go
    front = z>reach
    all_led = v["index"]
    if not solid:
        # Midpoint rule in the tilted plane. The amber excess alternates
        # above and below the exact ordinate as the tangent changes sign.
        col = (u+1.)*(count*.5)
        mid = (np.floor(col)+.5)*(2./count)-1.
        approx = base+bend*((mid-centre)**2-.62)
        error = w-approx
        ruled = np.abs(col-np.rint(col))>.14
        area = (error<0)&(w>-1.13+.38*kick)&ruled&front
        draw(rgb,all_led,c["graphite"],(area&~v["floor"])*(.54+.26*go))
        gap = ((error*d<0)|(abs(error)<.28/count+.09*bite))&front
        draw(rgb,all_led,c["error"],(gap&~v["floor"])*(.52+.41*bite))
        # The area difference is also unfolded onto the front lower
        # rail, as one orange cap at the end of each grey interval.
        j = v["rail"]
        part = (v["edge"]+1.)*count*.5
        fraction = part-np.floor(part)
        lower = (~v["top"])&v["close"]
        cap = .115+(.14+.17*bite)*4/count
        draw(rgb,j,c["graphite"],lower*(fraction>cap)*(fraction<.73)*.85)
        draw(rgb,j,c["error"],lower*(fraction<cap)*.9)
    else:
        # A finite blade. Its heel kicks up, the edge stays curved.
        wide = .73+.32*go+.32*blast-.35*kick
        body = (d<0)&(d>-wide)&front
        draw(rgb,all_led,c["area"],body*(.81+.31*blast))
        draw(rgb,all_led,c["steel"],body*(d<-.69*wide)*(.47+.36*kick))
        if pair:
            # A complementary area descends from above with opposite skew.
            other = w+line-.46-.36*np.cos(swing*1.64)
            overlap = (other>0)&(other<.59)&(z>.19)
            draw(rgb,all_led,c["steel"],overlap*(.51+.32*blast))
            draw(rgb,all_led,c["error"],overlap*body*.8)
        # A delayed cross-section catches the distant two uprights.
        echo = (z<-.72)&(abs(d+.33)<.31)&v["post"]
        draw(rgb,all_led,c["area"],echo*(.36+.32*e.rumble))
    # The kick strikes the origin then separates the two halves. A snare
    # throws the vernier over the top in the opposite direction each time.
    j,r = v["rail"],v["edge"]
    lo = ~v["top"]
    loc = .69*(1-kick)
    origin = (abs(abs(r)-loc)<.14+.16*kick)&lo&(v["close"]|(v["depth"]&(r>0)))
    draw(rgb,j,c["steel"] if solid else c["error"],origin*kick*go*.93)
    ruler = abs(r*count*.5-np.rint(r*count*.5))<.135
    gate = v["top"]&(v["close"]|(v["depth"]&(r>.21)))
    slide = abs(r*v["hand"]+1-2*min(1.,cut*1.24))
    draw(rgb,j,c["steel"],gate*ruler*(.36+.46*go))
    draw(rgb,j,c["curve"],gate*(slide<.38)*snap*.73)
    # Leave the true edge visible after the approximation has faded.
    dim = min(1.,max(0.,s.togo/8))
    rgb *= s.light*(.24+.76*dim)
    rim = abs(d)
    draw(rgb,all_led,c["curve"],(rim<.092+.074*bite)*front*(.56+.24*bite)*s.hero_light)
    # A bass note punches a parallel cut at its own distance from the edge.
    score = abs(d+.27+.44*v["pitch"])
    draw(rgb,all_led,c["error"],(score<.13)*front*(~v["floor"]|bool(solid))*bite*s.hero_light)
    rgb *= min(1.,.16+3.5*f.energy)*(.78+.10*blast)
