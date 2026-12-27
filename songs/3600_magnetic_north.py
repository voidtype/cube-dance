"""Crave You. A tangerine bead steps round the front on Giselle's syllables.
Thirty-five powder-blue compasses try to follow, swinging past her and back.
One on the right rear post never turns. She passes it twice, then stops
directly in front of it. The others spin loose, first in waves and then in
opposite pairs, leaving her alone in a circle of empty space."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Crave You", "artist": "Flight Facilities, Giselle", "bpm": 119.93, "seconds": 231}
SWATCHES = {"north": "#83d5ff", "south": "#175add", "pearl": "#e1faff",
            "her": "#ff5b0a", "gold": "#ffc264"}
KNOBS = {"stride": Knob(1., .32, 1.8), "pull": Knob(1., .4, 2.)}
PADS = {"whirl": Pad("fire", "north"), "linger": Pad("hold", "her")}
TAU = np.pi*2


def setup(cube):
    x, y, z = cube.xyz.T
    # Divide each truss into three dials. The visible projection of a
    # needle shortens as it turns across the truss, then swaps ends.
    ids, local, cell, centres, axes = [], [], [], [], []
    for j, i in enumerate(cube.paths):
        p = cube.xyz[i]
        axis = np.ptp(p, axis=0).argmax()
        u = p[:, axis] / np.max(np.abs(p[:, axis]))
        slot = np.clip(np.floor(1.5*(u+1)).astype(int), 0, 2)
        ids.append(i)
        local.append((u*3+2-2*slot).astype(np.float32))
        cell.append(3*j+slot)
        for part in range(3):
            centres.append(p[slot == part].mean(axis=0))
            axes.append(axis)
    centre = np.asarray(centres)
    still = np.argmin(np.linalg.norm(centre-[1.15, 0, -1.15], axis=1))
    face = np.flatnonzero(z > .98)
    a, b = x[face], y[face]
    scale = np.maximum(abs(a), abs(b))
    a, b = a/scale, b/scale
    rim = np.where(b>=abs(a), a+1, np.where(a>=abs(b), 3-b,
                   np.where(-b>=abs(a), 5-a, 7+b))) % 8
    j = np.flatnonzero(cube.corners)
    return dict(hero=Hero("voice", 315, 850), score=Score(), ids=np.concatenate(ids),
                u=np.concatenate(local), cell=np.concatenate(cell), centre=centre,
                axis=np.array(axes), still=still, angle=np.zeros(36), speed=np.zeros(36),
                pins=np.arange(36), face=face, rim=rim, corner=j, upper=y[j]>0,
                depth=np.where(z[j]>0, 1., .42), cross=cube.diagonals[j],
                band=np.maximum(abs(x[j]),abs(y[j]))-1., step=0., walk=0., spin=99.,
                beat=0, time=0., kick=9., clap=9., note=9., drop=0)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",315,850), spin=99., step=0., walk=0., time=0.,
                 kick=9., clap=9., note=9., beat=0, drop=0)
        v["speed"][:] = v["angle"][:] = 0.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    v["time"] += dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["clap"] = 0. if e.snap else v["clap"]+dt
    v["note"] = 0. if h.note else v["note"]+dt
    if s.drop:
        v.update(beat=e.beats, spin=0., walk=3., step=3., drop=s.drops)
        if f.track and f.track.phrase:
            v["drop"] = sum(p.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                            for i,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.12)
    if f.pad["whirl"].pressed:
        v["spin"] = 0.
    age = v["spin"]
    v["spin"] += dt
    n = e.beats-v["beat"]
    rush = np.clip((10-age)/2, 0., 1.)
    go = max(s.drive, rush)
    second = v["drop"] >= 2
    act = (s.scene+2*second)%4
    way = -1 if (act==1 or act==3 and n//8%2) else 1
    if f.reverse:
        way *= -1
    if not f.pad["linger"].held and age >= 4 and not f.freeze:
        if s.togo < 12:
            # Two diminishing passes of the one that won't turn.
            v["step"] = 3 + (s.togo/5)*np.sin(np.pi*s.togo/4)
        else:
            if h.note:
                v["step"] += way*(.24+.56*h.pitch)*f.knob["stride"]
            v["step"] += way*dt*(.065+.11*go)*f.knob["stride"]
        v["walk"] += ((v["step"]-v["walk"]+4)%8-4)*(1-np.exp(-dt/.22))
    w = v["walk"]%8
    girl = np.array([np.clip(2-abs(w-3),-1,1), np.clip(abs(w-5)-2,-1,1), 1.15])
    p, axis, pin = v["centre"], v["axis"], v["pins"]
    delta = girl-p
    along = delta[pin,axis]
    across = delta[pin,(axis+1)%3] + .39*delta[pin,(axis+2)%3]
    target = np.arctan2(across,along)
    # A damped magnetic bearing, kicked off course by the snare.
    a, speed = v["angle"], v["speed"]
    if e.snap:
        speed += (1-2*(pin%2))*(2+5*go)
    if age < 8:
        sign = 1-2*(pin%2) if second else np.sign(p[:,0]+.01)
        speed[:] = sign*(3.9+1.2*np.cos(age*1.5-pin*.45)+1.6*e.thump)
    else:
        if act==2 and go>.4:
            target += (pin%3-1)*.95*np.sin(v["time"]*1.58)
        error = (target-a+np.pi)%TAU-np.pi
        speed += (error*9*f.knob["pull"]-speed)*(1-np.exp(-dt*5.8))
    a[:] = (a+speed*dt)%TAU
    a[v["still"]] = 0.
    i, u, cell = v["ids"], v["u"], v["cell"]
    direction = np.cos(a)
    bass = min(1., e.rumble*1.35)
    reach = (.26+.30*go+.25*bass+.18*rush)*(.32+.68*abs(direction))
    reach[v["still"]] = .87
    front = p[:,2]>.85
    level = np.where(front, .75, .22+.23*go)
    # In the distance one bank at a time answers the front. The second
    # chorus leaves only the middle bearings and splits the reflection.
    bank = (pin + pin//3 + n//(2 if act==2 else 4))%3
    if rush:
        level[~front & (bank==0)] = 0.
    else:
        level[~front & (bank!=0)] = 0.
        if act==1:
            level[front & ((pin+n//2)%3==0)] = 0.
    if s.calm>4:
        level[~front & (pin%3!=1)] = .04
    level *= .76+.24*np.cos(.8*v["time"]+pin*.69)+.48*rush
    level[v["still"]] = .8
    pos = u*np.sign(direction[cell])
    length = reach[cell]
    tip = np.abs(pos-length)<.108
    body = (pos>.02)&(pos<length-.10)
    tail = (pos<-.10)&(pos>-.66*length)
    power = level[cell]*(1-.22*h.shine)
    rgb[i] = ((body*power)[:,None]*c["north"] + (tail*power)[:,None]*c["south"]
              + (tip*power*1.38)[:,None]*c["pearl"])
    # Bottom compass cases punch in from their rims. A clap springs
    # the top catches open, exposing the blue enamel crosses inside.
    j, top, cross = v["corner"], v["upper"], v["cross"]
    hit = np.where(top,v["clap"],v["kick"])
    ring = abs(v["band"]-.3*np.clip(1-hit*1.65,0,1))<.094
    bright = np.maximum(0., 1-hit*1.28)*go
    bright *= np.where(v["depth"]>.6, 1., .23)
    rgb[j] = c["north"]*(bright*(ring|cross)*.81)[:,None]
    rgb[j] += c["south"]*(v["depth"]*(~cross)*(.16+.36*bass)*go*(top==(n//8%2))*(v["depth"]>.6)*(v["band"]>.20))[:,None]
    if rush:
        rgb[j] += c["north"]*(v["depth"]*rush*cross*.56)[:,None]
    build = np.clip(s.togo/8,.18,1.) if s.since>12 else 1.
    rgb *= s.light*build
    # A single warm mark. On each word its two detached gold rims
    # travel away in opposite directions even when she stands still.
    i = v["face"]
    gap = abs((v["rim"]-w+4)%8-4)
    r = .16+.14*h.level+.12*rush
    rgb[i] *= np.clip((gap-r-.18)*6,0,1)[:,None]
    t = v["note"]
    rings = (abs(gap-r-.12-t*(1.4 if act!=3 else 2.4))<.077)*max(0.,1-t/.9)
    rgb[i] += c["her"]*((gap<r)*1.1*s.hero_light)[:,None]
    rgb[i] += c["gold"]*((rings+(gap<r*.48)*(.32+.64*h.level))*s.hero_light)[:,None]
    if second and rush:
        mirror = abs((v["rim"]+w+4)%8-4)
        window = abs(mirror-.42*np.sin(np.pi*age/2)**2)
        mask = np.clip((.29-window)*24,0,1)*rush
        rgb[i] = rgb[i]*(1-mask[:,None])+c["her"]*mask[:,None]*.83
    rgb *= min(1., .16+3*f.energy)
