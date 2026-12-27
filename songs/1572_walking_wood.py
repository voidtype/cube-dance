"""Birnam Wood comes to the gate. Gold battlements above an army of
fir branches that takes one more step every time the guard blinks.
The bass shakes the boughs and the crown jumps with each growl.
On the drop the boughs fall, revealing polished pikes. The crown rolls
off the parapet and the soldiers bat it between them. In the second
siege two ranks charge from opposite ends and capture a crown each."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Kingdom", "artist": "Spor", "bpm": 171.7, "seconds": 365}
SWATCHES = {"pine": "#008439", "leaf": "#84ed12", "steel": "#92d6cf",
            "edge": "#eefff5", "gold": "#ffac03"}
KNOBS = {"stride": Knob(1., .45, 1.45), "crown": Knob(1., .62, 1.5)}
PADS = {"charge": Pad("fire", "steel"), "forest": Pad("hold", "leaf")}


def setup(cube):
    g = Place(cube)
    x,y,z = g.x,g.y,g.z
    # Parapet, then the right-hand descent. Edge units from front centre.
    ring = np.where(abs(x)<abs(z),np.where(z>0,x*.5,2-x*.5),
                    np.where(x>0,1-z*.5,-1+z*.5))
    top = np.flatnonzero(y>.82)
    face = np.flatnonzero(z>.8)
    border = np.where(abs(x)<abs(y),np.where(y>0,x*.5,2-x*.5),
                      np.where(x>0,1-y*.5,-1+y*.5))
    post = np.flatnonzero(cube.posts)
    rail = np.flatnonzero(cube.rails)
    return dict(g=g, score=Score(), hero=Hero("bass",55,225), top=top,
                walk=ring[top].astype(np.float32), face=face, line=border[face].astype(np.float32),
                post=post, rail=rail, track=ring[rail].astype(np.float32),
                file=(g.lane[post]-.5).astype(np.float32), step=0, age=9., cut=9.,
                after=np.zeros((cube.n,3),np.float32), time=0., force=0., side=1, pace=0., roll=0., start=0, rush=99.,
                hit=9., act=0, tip=.5)


def crown(rgb,c,i,u,centre,size,power):
    # Three high points and a pair of lower ones on a narrow gold band.
    x = ((u-centre+2)%4-2)/size
    cell = x*7
    teeth = abs(cell-np.rint(cell))
    rgb[i[abs(x)<.44]] = 0.
    on = abs(x)<.36
    rgb[i[on]] = c["gold"]*(power*np.where(teeth[on]<.27,1.16,.07))[:,None]
    rgb[i[abs(x)<.032]] += c["edge"]*.61*power


def render(f, rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a["after"].fill(0)
        a.update(hero=Hero("bass",55,225),step=0, age=9., cut=9., time=0.,
                 force=0., side=1, pace=0., roll=0., start=0, rush=99., hit=9., act=0, tip=.5)
    h,g = a["hero"],a["g"]
    s = a["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    a["time"] += dt
    a["rush"] += dt
    if s.drop or f.pad["charge"].pressed:
        a.update(rush=0.,start=e.beats,roll=0.,step=0,act=s.drops)
        if f.track and f.track.phrase:
            a["act"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0))
    if e.kick:
        a["step"] += 1
    if e.snap:
        a["side"] *= -1
    a["age"] = 0. if e.kick else a["age"]+dt
    a["cut"] = 0. if e.snap else a["cut"]+dt
    a["hit"] += dt
    if h.note or (h.on and abs(h.pitch-a["tip"])>.22 and a["hit"]>.34):
        a.update(hit=0.,tip=h.pitch)
        a["roll"] += (.24+.52*h.pitch)*a["side"]
    a["force"] += (h.level-a["force"])*(1-np.exp(-dt/.17))
    a["pace"] += (a["step"]-a["pace"])*(1-np.exp(-dt/.075))
    n, t, charge = e.beats-a["start"], a["time"], a["rush"]
    bang = np.exp(-a["hit"]/.43)
    opening = min(1.,max(0.,(12-charge)*.5))
    go = max(s.drive,opening)
    war = (opening or (s.drops and s.storm>.52 and s.calm<4)) and not f.pad["forest"].held
    double = a["act"]>=2
    sub = a["force"]
    k,cut = a["age"],a["cut"]
    # Snare opens the guard's eyes. The entire green rank moves while
    # the light is low. Alternating files stand a step further forward.
    blink = 1-.42*max(0.,1-cut*4)
    i = a["post"]
    y,x,z = g.up[i],g.x[i],g.z[i]
    lane = a["file"]
    near = np.where(z>0,1.,.42)
    stride = f.knob["stride"]
    step = (a["step"]%8)/8
    rise = .26+.38*step+.22*sub+.11*np.sin(t*.7+x*2)
    rise = np.maximum(rise, .94-s.togo/33)
    if f.pad["forest"].held:
        rise = .95
    if war:
        rise = np.full_like(y,.12+.82*max(0.,1-charge*.72)**2+.17*sub)
    # Offset strips make tiers of branches with a scalloped silhouette.
    v = y-.15*lane-.07*np.sin(t*2.2+lane*9)*sub
    branches = (v*4.5+.14*a["step"]+.24*x)%1.
    tree = (v<rise*stride) & ((branches<.56) | (abs(lane)<.10))
    tree &= (z>0) | ((x*a["side"]>0)&(lane<0))
    glow = near*blink*(.61+.39*go)
    rgb[i[tree]] = c["pine"]*glow[tree,None]
    tip = tree & ((branches<.18) | (v>rise*stride-.09))
    rgb[i[tip]] = c["leaf"]*glow[tip,None]
    # Spears break cover on the kick. During the siege a snare reverses
    # the thrust, and a second formation counters from above.
    thrust = min(1.,k*1.6)
    dep = y if n//8%2==0 else 1-y
    if double and war:
        dep = np.where(x*a["side"]>0,dep,1-dep)
    height = (.18+.65*thrust+.15*sub if war else .08+.68*thrust)
    dst = height-dep+.16*lane
    if war:
        dst += .21*np.sin(n//4+t*.85+x*2.5)
        if s.scene%3==1:
            dst = abs(dep-.5)*1.4-height+.22*lane
    shaft = (dst>-.09) & (dst<(.39 if war else .15)) & ((lane<.21) | (dst<.14))
    shaft &= (z>0) | (x*a["side"]<0)
    gleam = near*(.32+.68*go)*(.92 if war else max(0.,1-k))
    rgb[i[shaft]] += (c["steel"] if war else c["leaf"])*gleam[shaft,None]
    point = (abs(dst)<.055) & ((z>0) | (x*a["side"]<0))
    if war:
        rgb[i[point]] = c["edge"]*near[point,None]
    # The ground ranks march in broken files, the nearest one advances
    # against the others. At the reveal they throw the green boughs down.
    i,u = a["rail"],a["track"]
    front = g.z[i]>.76
    top = g.y[i]>0
    march = u*(3 if n//16%2 else 4) + .31*a["pace"]*np.where(front,-1,1)
    gaps = abs(march-np.rint(march))
    troops = (~top) & (gaps<.127+.14*sub) & (front | ((g.x[i]*a["side"]>0) & (g.z[i]>-.77)))
    level = (.34+.6*go)*np.where(front,1.,.66)
    rgb[i[troops]] = c["pine"]*level[troops,None]*1.4
    points = troops & (gaps<.07+.07*bang)
    rgb[i[points]] = c["leaf"]*level[points,None]
    stone = top & (abs(u)<1.28) & (abs(u)>.43) & (abs(u*5-np.rint(u*5))<.155)
    rgb[i[stone]] += (c["steel"] if war else c["gold"])*(.26+.44*go)
    if war:
        # Steel swings out in broad arcs, crossing over the gate on the clap.
        path = u*a["side"] if not double else abs(u)
        slash = abs((path+.73-cut*1.9+1)%2-1)
        on = (slash<.26) & (cut<1.1) & (g.z[i]>-.6)
        rgb[i[on]] = c["steel"]*(.88-.53*cut)
        if opening:
            blades = top & (gaps>.29) & (g.z[i]>-.4)
            rgb[i[blades]] += c["edge"]*opening*.79
            rgb[i[points]] += c["gold"]*opening
    else:
        sweep = abs(g.arm-(cut*1.45))
        rgb[(sweep<.16)&(g.z>.2)] += c["leaf"]*(.16+.44*go)
    # Crossed swords over the front gate.
    laces = f.cube.diagonals & (g.z>0) & ((g.x*g.y*a["side"]>0) | bool(opening))
    rgb[laces] += (c["edge"] if war else c["leaf"])*(.29+.44*e.crack+.3*opening)
    rgb *= s.light*(.2+.8*min(1.,max(0.,s.togo/8)))*(1-.15*bang)
    scale = f.knob["crown"]*(.84+.25*sub+.22*bang)
    power = (.76+.48*bang+.21*sub)*s.hero_light
    if war and charge>2:
        fall = min(1.,(charge-2)/2)
        where = (-.5+2.5*fall**2 + .68*np.sin(t*1.7)*fall+a["roll"]*fall)%4
        crown(rgb,c,a["face"],a["line"],where,scale,power)
        if double:
            crown(rgb,c,a["face"],a["line"],-where,scale*.85,power)
    else:
        where = .875*charge**2 if war else .34*np.sin(.72*t+a["roll"])+.1*bang*a["side"]
        crown(rgb,c,a["top"],a["walk"],where,scale,power)
        if war and double:
            crown(rgb,c,a["top"],a["walk"],-where,scale,power)
    rgb *= min(1.,.12+3.4*f.energy)
    # Brief persistence takes the glare off rapid opposing sword strokes.
    a["after"] += (rgb-a["after"])*(1-np.exp(-dt/.128))
    rgb[:] = a["after"]
