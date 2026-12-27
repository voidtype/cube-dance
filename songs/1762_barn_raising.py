"""Brace. A pair of blond timbers hang from knotted ropes. The bass hauls them
up, the break kicks the feet out and a slate gust takes a bite out of the roof.
Each pitched call throws a white mallet at the loose joint. The first drop pins
the front square then the back, eight blows in eight beats. Wind now splinters
on the braces. The second time the barn goes up in crossed pairs from below."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero, Place

API = 1
SONG = {"title": "Brace", "artist": "June Miller", "bpm": 172.0, "seconds": 223}
SWATCHES = {"pine": "#ffac39", "sap": "#ff6c0a", "iron": "#4460b8", "storm": "#77b9ff", "nail": "#fff5d3"}
KNOBS = {"hoist": Knob(1., .55, 1.5), "gust": Knob(1., .1, 1.8)}
PADS = {"hammer": Pad("fire", "nail"), "brace": Pad("hold", "pine")}


def setup(cube):
    g = Place(cube)
    x,y,z = cube.xyz.T
    return dict(score=Score(), hero=Hero("lead", 285, 840), x=x, y=y, z=z, joint=g.near,
                posts=np.flatnonzero(cube.posts), roof=np.flatnonzero(cube.rails & (y>0)),
                sill=np.flatnonzero(cube.rails & (y<0)), corners=np.flatnonzero(cube.corners),
                rail=np.where(abs(x)<abs(z), x, z), diag=cube.diagonals,
                distance=(g.gaps.T*2.6).astype(np.float32), clock=0., lean=0., gust=9.,
                kick=9., hit=9., target=3, lift=.24, blow=0, count=0, order=1,
                nails=np.full(8, 99.), side=1)


def put(rgb, i, tone, power):
    a = np.flatnonzero(power>.012)
    if len(a):
        idx, light = i[a], power[a].astype(np.float32)
        for ch in range(3):
            rgb[idx,ch] += light*tone[ch]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(clock=0., gust=9., kick=9., hit=9., lean=0., lift=.24, hero=Hero("lead",285,840))
        v["nails"][:] = 99.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v.update(blow=0, count=e.beats, order=s.drops)
        if f.track and f.track.phrase and f.track.elapsed is not None:
            v["order"] = sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                             for k,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed+.1) or s.drops
        v["nails"][:] = 99.
    v["clock"] += dt
    t = v["clock"]
    n = e.beats-v["count"]
    act = s.scene%3
    swap = 1-2*(n//8%2)
    double = v["order"]%2==0
    slam = np.clip((11-s.since)/3,0,1)
    go = max(s.drive,slam)
    tight = max(slam, float(f.pad["brace"].held), float(s.drops>0 and s.calm<4)*.86)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["gust"] += dt
    if e.snap:
        v["side"] *= -1
        v["gust"] = 0.
    k,w = v["kick"],v["gust"]
    wind = v["side"]*np.exp(-w*1.8)*np.cos(4*w)*f.knob["gust"]
    v["lean"] += (wind*(1-tight)-v["lean"])*(1-np.exp(-dt/.12))
    lean = v["lean"]
    v["lift"] += (e.rumble-v["lift"])*(1-np.exp(-dt/.18))
    bass = v["lift"]
    v["nails"] += dt
    order = (1,7,5,3,6,0,2,4) if double else (3,7,5,1,4,6,2,0)
    if s.since<8 and v["blow"]<=int(s.since):
        v["nails"][order[v["blow"]]] = 0.
        v["blow"] += 1
    v["hit"] += dt
    if h.note or f.pad["hammer"].pressed:
        end = 3 if h.pitch>.35 else 1
        v.update(hit=0.,target=end+(4 if v["target"]<4 else 0))
        v["nails"][v["target"]] = 0.
    x,y,z = v["x"],v["y"],v["z"]
    # Unequal ropes shorten as the mass comes up. The front pair shares
    # a crossbeam. One end goes down by exactly what the other end gains.
    i = v["posts"]
    sign = np.sign(x[i])*swap
    front = z[i]>0
    swing = .26*np.sin(.8*t+np.where(front,0.,1.7))
    rack = sign*(.54*lean+swing*(1-tight))
    rise = .21+.42*min(1,t/32)+.85*bass*f.knob["hoist"]
    height = np.clip(rise+rack+.14*go, .25, 2.)
    height += (2.-height)*tight
    u = y[i]+1
    if n//16%2 and not slam:
        u = np.where(sign>0,2-u,u)
    cut = height-u
    face = np.where(front,1.,.025+.11*slam)
    # Repeating mortises open in the timber as the break gets faster.
    notch = (np.abs(np.sin((cut+.15)*(5 if act==1 else 3.2)))<.29) & (cut>.18)
    timber = (cut>0)*(cut<.56+.41*go+.59*slam)*(~notch)*face*(.35+.24*go+.28*bass+.19*slam)
    wood = c["pine"] if not double or s.since>=16 else c["storm"]
    put(rgb,i,wood,timber)
    put(rgb,i,c["iron"],(cut<=0)*(abs(x[i])>1.2)*(z[i]>1.2)*face*(.53+.38*(np.sin(cut*23)>0)))
    put(rgb,i,c["nail"],(abs(cut)<.095)*face*(.5+.5*h.level))
    # Kick drives paired wedges through the feet and up into the uprights.
    foot = 1.9*k if not double else 2-1.9*k
    wedge = (abs(u-foot)<.27)*(k<1.16)*face
    put(rgb,i,c["sap"],wedge*(.4+.7*go))
    i = v["sill"]
    a = v["rail"][i]
    bank = np.where(z[i]>1.,1.,np.where((abs(z[i])<1.) & (x[i]*swap>0),.45*go,0.))
    d = abs(a) if act!=2 else abs(a-.3*swap)
    foot = np.clip(2.6*k,0,1)
    put(rgb,i,c["sap"],(d<.12+.76*bass)*(.25+.53*go)*bank)
    put(rgb,i,c["nail"],(abs(d-foot)<.21)*(k<.62)*(.24+.58*go)*bank)
    # The snare shoves the lintel sideways. Once pinned, the same
    # pressure breaks in two at the joint and travels back down the roof.
    i = v["roof"]
    a = v["rail"][i]
    line = a*v["side"]
    if tight>.6:
        line = 2*abs(line)-1 if not double else 1-2*abs(line)
    edge = line+1.15-2.25*w
    shade = np.where(z[i]>1.,1.,np.where((abs(z[i])<1.) & (x[i]*swap<0),.55*go,.04))
    beam = (abs(a-.52*lean)<.14+.47*bass+.31*slam)*(abs(edge)>.46)
    put(rgb,i,wood,beam*shade*(.19+.46*go+.24*slam))
    put(rgb,i,c['pine'] if double else c['storm'],(abs(edge)<.48)*shade*(.43+.55*go))
    put(rgb,i,c["iron"],(abs(edge-.6)<.18)*shade*(.45+.52*e.air))
    # Each pin strikes all three arms. Crossed steel stays behind it.
    i = v["corners"]
    j = v["joint"][i]
    age = v["nails"][j]
    front = z[i]>0
    wired = v["diag"][i]
    diagonal = ((x[i]*y[i]*swap>0) if not double else (y[i]*swap>0))
    ready = (age<1.25) | ((s.since<10) & (age<10))
    iron = wired*((front & diagonal) | ready)*(.25+.43*go+.28*e.crack)
    put(rgb,i,c["storm"],iron*(.68+.32*diagonal))
    put(rgb,i,c["pine"],(~wired)*ready*(.27+.58*slam+.14*bass)*np.where(front,1.,.57))
    put(rgb,i,c["nail"],np.exp(-age/.32)*.83)
    if s.since<9:
        joint = order[max(0,v["blow"]-1)]
        r = v["distance"][joint]
        ring = np.clip((.24-abs(r-.28-1.6*min(1.,s.since%1)))*12,0,1)
        lit = np.flatnonzero(ring)
        rgb[lit] += ring[lit,None]*(c["pine"]*.8)
    rgb *= s.light*(.19+.81*np.clip(s.togo/8,0,1))*(1-.23*h.level)
    # Mallet head traverses the three connected beams. A held tone
    # keeps the head on the pin while the shaft springs back.
    r = v["distance"][v["target"]]
    age = v["hit"]
    place = .22+1.52*max(0.,1-4*age)**2
    head = (abs(r-place)<.18)*max(np.exp(-age/.43), h.level*.63)
    lit = np.flatnonzero(head)
    rgb[lit] += head[lit,None]*(c["nail"]*s.hero_light)
    rgb *= min(1.,.21+3.5*f.energy)
