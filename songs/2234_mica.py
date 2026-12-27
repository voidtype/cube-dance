"""Emkay. A smoky slab of mica tilts between two hands. The bass opens
a bronze seam in its side. Each pluck peels a translucent leaf into the air,
turning from tea to sea glass. The first drop riffles a fan upwards from
the bottom edge. The second unfolds sideways, leaves crossing in pairs."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Emkay", "artist": "Bonobo", "bpm": 130.0, "seconds": 325}
SWATCHES = {"smoke":"#633673","bronze":"#db6934","tea":"#aa4829",
            "glass":"#16bbaf","clear":"#cefff1"}
KNOBS = {"tilt":Knob(1.,.25,1.8), "leaf":Knob(1.,.45,1.65)}
PADS = {"peel":Pad("fire","clear"), "fan":Pad("fire","glass")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Treat each truss as the bevel on the edge of a transparent solid.
    i = np.flatnonzero(z>0)
    return dict(score=Score(), hero=Hero("lead",282,685), xyz=(x,y,z),
                front=(i,x[i],y[i],1-z[i]), grain=cube.rng.random(cube.n).astype(np.float32),
                depth=np.clip(.48+.65*z,.05,1.), clock=0., sway=0., bass=0., kick=9.,
                snap=9., pitch=.5, note=9., leaves=[], count=0, fan=99., drop=0, start=0)


def tint(rgb,col,a,index=None):
    j = np.flatnonzero(a>.008)
    if j.size:
        rgb[j if index is None else index[j]] += a[j,None]*col


def edge(d,half):
    return np.clip((half-abs(d))*21+.5,0,1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",282,685),sway=0.,bass=0.,kick=9.,snap=9.,
                 note=9., leaves=[], count=0, fan=99., drop=0, start=0,clock=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,leaves=[],drop=s.drops)
        if f.track and f.track.phrase:
            v["drop"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                 for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.2*s.span))
    v["fan"] = 0. if s.drop or f.pad["fan"].pressed else v["fan"]+b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["clock"] += b
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.24))
    bass,t = v["bass"],v["clock"]
    n = e.beats-v["start"]
    side = -1 if n//8%2 else 1
    scene = (s.scene+v["drop"])%4
    across = bool(v["drop"] and v["drop"]%2==0) ^ bool(n//32%2 and s.since>16)
    age = v["fan"]
    fan = min(1.,max(0.,(13-age)/4))
    go = max(fan,s.drive)
    level = (.53+.37*go+.15*fan)*s.light
    close = min(1.,max(0.,1-s.togo/11))
    level *= 1-.8*close
    v["sway"] += b*(.094+.10*go+.06*bass)
    lean = f.knob["tilt"]*(1-close)*(.31*np.sin(v["sway"])+.12*np.cos(.35*t))
    wave = .25*np.sin(.206*t)+.085*np.sin(.51*t)
    k,slap = v["kick"],v["snap"]
    thud = max(0.,1-k/.82)
    x,y,z = v["xyz"]
    # The stone rocks as one piece. Only two cut surfaces and the mineral
    # seam are visible. Behind it the same planes meet at a sharper angle.
    u,w = (x,y) if across else (y,x)
    slope = lean*w + (.24+.19*np.sin(.27*t))*(1-z)
    centre = wave-.19*thud+.11*bass
    plane = u-slope-centre
    thick = .32+.24*bass+.13*thud
    face = abs(plane)-thick
    depth = v["depth"]
    cut = edge(face,.092+.032*go)
    body = (face<-.11)*(.24+.42*v["grain"])
    tint(rgb,c["smoke"],(cut+.33*body)*level*depth)
    seam = plane-.1*np.sin(.3*t)-.14*w*side
    tint(rgb,c["bronze"],edge(seam,.082+.084*bass)*depth*level*(.54+.53*bass))
    tint(rgb,c["tea"],edge(face+.03,.056)*level*depth)
    # A kick separates both lips, a clap shears the top one obliquely.
    if k<1:
        fault = edge(abs(plane)-thick-.68*k,.09)
        tint(rgb,c["glass"],fault*level*(1-k)*depth)
    if slap<1.3:
        angle = y-.48*side*x+.26*(1-z)+.65-1.5*slap
        tint(rgb,c["bronze"],edge(angle,.117)*level*depth*(1-slap/1.3))
    if fan:
        # A sliver pivots about the floor rail. Where its far edge meets
        # the roof it becomes a stripe going back towards the booth.
        strength = np.zeros_like(z)
        warm = np.zeros_like(z,dtype=bool)
        for j in range(5):
            progress = min(1.,max(0.,(age-.21*j)/2.5))
            angle = .12+(.24*j+.16)*(.24+.76*progress)+.13*np.sin(1.42*age+.9*j)
            lateral = .12*w*(j-2)
            d = (1-z)*np.cos(angle)-(u+.91)*np.sin(angle)+lateral+.068*(j-2)
            if across and j%2:
                d += 2*u*np.sin(angle)
            glint = edge(d,.053+.014*bass)*(.98-.06*j)
            warm[glint>strength] = j%2==0
            np.maximum(strength,glint,out=strength)
        rgb *= (1-.78*fan*strength[:,None])
        tint(rgb,c["glass"],strength*~warm*fan*level)
        tint(rgb,c["bronze"],strength*warm*fan*level)
    rgb *= 1-.22*h.shine

    # The newest edge is opaque and clean. The older leaf drifts through
    # it with just the brittle edge left, as if looking through smoked glass.
    v["note"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.18 and v["note"]>.33) or f.pad["peel"].pressed or s.drop:
        v.update(note=0.,pitch=h.pitch,count=v["count"]+1)
        direction = (-1 if v["count"]%2 else 1) if scene in (1,3) else side
        v["leaves"] = v["leaves"][-2:]+[[0.,h.pitch,direction,centre,lean,across]]
    i,xx,yy,zz = v["front"]
    for leaf in v["leaves"]:
        a,p,sign,origin,tilt,cross = leaf
        leaf[0] += b
        u,w = (xx,yy) if cross else (yy,xx)
        bend = (.14+.32*p)*np.sin(a*.87)*sign
        lift = sign*(.13+.39*a+.12*p)
        d = u-origin-lift-w*(tilt+bend)+zz*(.32+a*.21)
        fade = max(0.,1-a/4.5)
        half = f.knob["leaf"]*(.075+.07*fade+.04*h.level)
        tint(rgb,c["glass"],edge(d,half)*fade*s.hero_light,i)
        tint(rgb,c["clear"],edge(d-sign*half*.52,.06)*fade**2*s.hero_light,i)
    v["leaves"] = [p for p in v["leaves"] if p[0]<4.5]
    rgb *= min(1.,.3+3.4*f.energy)
