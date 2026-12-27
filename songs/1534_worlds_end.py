"""Horizon. Each clear note lights a ship that sails from the centre of the sky,
turns the corner and drops below a level teal sea. Bass swells under the hulls,
kicks throw up spray and snares split the clouds. The sea pours off the world
at the drop, revealing a second sun underfoot. Next time gravity turns over."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Horizon (with Skrillex)", "artist": "Noisia", "bpm": 172.0, "seconds": 323}
SWATCHES = {"sea": "#008886", "lip": "#0fffd5", "foam": "#c2fff2",
            "sun": "#ff4a06", "lamp": "#ffcf62"}
KNOBS = {"tide": Knob(0, -.36, .36), "sail": Knob(1, .45, 2.1)}
PADS = {"ship": Pad("fire", "lamp"), "invert": Pad("toggle", "sea")}


def setup(cube):
    g = Place(cube)
    x, y, z = (cube.xyz/1.3).astype(np.float32).T
    p = np.flatnonzero(cube.posts)
    r = np.flatnonzero(~cube.posts)
    # Distance along the two halves of the proscenium, over the lip and down.
    banks = []
    for sign in (-1, 1):
        j = np.flatnonzero((z > .77) & (x*sign >= 0))
        banks.append((j, tuple(np.where(cube.posts[j], 2-y[j]*up,
                      np.where(y[j]*up>0, abs(x[j]), 4-abs(x[j]))) for up in (1,-1))))
    cross = np.abs(x[r]) < np.abs(z[r])
    return dict(score=Score(), hero=Hero("lead", 385, 1090), p=p, r=r, banks=banks,
                xp=x[p], yp=y[p], zp=z[p], lp=g.lane[p].astype(np.float32),
                xr=x[r], yr=y[r], zr=z[r], lr=g.lane[r].astype(np.float32),
                pf=np.where(z[p]>0,1.,.29).astype(np.float32),
                rf=np.where(z[r]>.75,1.,np.where(cross,.018,.39)).astype(np.float32),
                trim=np.flatnonzero(cube.corners & ~cube.diagonals),
                u=np.where(cross, x[r], z[r]), cross=cross, t=0., fleet=[], side=0,
                kick=9., snap=9., low=0., fall=0., origin=0, verse=0, sun=0.)


def paint(rgb, j, tone, amount):
    k = np.flatnonzero(amount > .009)
    rgb[j[k]] += amount[k, None] * tone


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",385,1090), fleet=[], kick=9., snap=9., low=0.,
                 origin=0, verse=0, t=0., fall=0., sun=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v.update(origin=e.beats, verse=s.drops, fall=0., sun=0., fleet=[])
        if f.track and f.track.phrase:
            phrases = f.track.phrases
            v["verse"] = sum(p.kind == "chorus" and (i == 0 or phrases[i-1].kind != "chorus")
                             for i,p in enumerate(phrases) if p.time <= (f.track.elapsed or 0)) or s.drops
    n = e.beats-v["origin"]
    act = (n//32)%4
    flood = max(0.,min(1.,(10-s.since)/2))
    go = max(s.drive, flood)
    pouring = max(flood, s.storm*go if s.drops else 0.)
    flip = bool(v["verse"] and v["verse"]%2 == 0 and s.calm < 6) ^ f.pad["invert"].active
    sign = -1 if flip else 1
    v["t"] += b
    t = v["t"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.19))
    low = v["low"]
    v["fall"] += b*(.34+.38*low+.28*e.thump)
    v["sun"] += b*(.22+.24*low)*(1 if act != 2 else -1)
    tide = f.knob["tide"] + .09*np.sin(t*.45) + .16*low
    # A rolling swell across the four posts. The surface levels out in the build.
    j = v["p"]
    x, y, z, lane = v["xp"], sign*v["yp"], v["zp"], v["lp"]
    front = v["pf"]
    chop = .19*np.sin(1.28*t + 1.7*x + z)*(1-e.lift)
    if act == 1:
        chop += x*.29*np.sin(.8*t)*go
    d = tide + chop - y
    water = (d>0) & (d<.22+.28*low+.09*go)
    paint(rgb,j,c["sea"],water*front*(.62+.36*low))
    paint(rgb,j,c["lip"],(abs(d)<.056+.065*low)*front*(.68+.27*go))
    k = v["kick"]
    spray = np.abs(d+min(1.,k*1.48)*(.66+.34*lane))
    paint(rgb,j,c["lip"], (spray<.19)*max(0.,1-k)*front*go)
    # Parabolic streams break into ropes and foam as they accelerate.
    if pouring>.02:
        delay = .22*(z<0) + (.20*(x>0) if n//8%2 else 0.)
        run = np.sqrt(np.maximum(0.,d+.40)) - v["fall"] + .19*lane + delay
        rope = np.abs(run* (1.8 if act==3 else 1.16) - np.rint(run*(1.8 if act==3 else 1.16)))
        open_sea = (d>-.36) & (d < .25+2.5*min(2.,s.since)**2)
        paint(rgb,j,c["foam"],open_sea*(rope<.145+.07*flood)*np.maximum(front,.43*flood)*pouring*.9)
        paint(rgb,j,c["lip"],open_sea*(rope>.421)*front*pouring*.72)

    # The two horizons. A crack tears open the cloud bank from its centre.
    j, u = v["r"], v["u"]
    top = v["yr"]*sign > 0
    front = v["rf"]
    r = np.abs(u)
    wake = .5+.5*np.cos(12*u+v["zr"]*3-2*t)
    surf = (wake>.78-.12*low) & ~top
    paint(rgb,j,c["sea"],surf*front*(.51+.44*go))
    wave = np.abs(r-(.98-1.18*k))
    paint(rgb,j,c["lip"],(~top)*(wave<.23)*front*go*max(0.,1.2-k))
    split = abs(r - (v["snap"]*1.38+.06))
    paint(rgb,j,c["foam"],top*(split<.21)*front*go*max(0.,.93-v["snap"]*.88))
    # Dark cloud islands with silver caps. In the chorus their edges pour inward.
    bank = np.sin((8 if n//16%2 else 5)*r+t*.63+v["xr"]*1.2)
    paint(rgb,j,c["sea"],top*(bank>.64)*front*(.48+.46*go))
    paint(rgb,j,c["foam"],top*(bank>.80)*front*e.air*.66)
    if pouring>.02:
        roll = np.cos(8*r+v["fall"]*4+v["lr"]*.77)
        paint(rgb,j,c["lip"],top*(roll> .72-.18*flood)*front*pouring*.9)
        # An orange sun slides below the falling water. Later it splits in two.
        sx = .81*np.sin(v["sun"])
        off = abs((r-abs(sx)) if act in (1,3) or flip else (u-sx))
        rgb[j[(~top) & (off<.68) & (front>.9)]] *= 1-pouring
        disc = (~top)*v["cross"]*front*pouring
        paint(rgb,j,c["sun"],disc*(off<.34+.10*low+.11*flood)*1.2)
        paint(rgb,j,c["lamp"],disc*(off<.12+.06*e.thump)*.85)
        paint(rgb,j,c["foam"],(~top)*(roll>.78)*(off>.48)*front*pouring*.78)
    rgb *= s.light*(.24+.76*min(1.,max(0.,s.togo/8)))*(1-.18*h.shine)
    # A ship keeps its launch pitch. Its bow falls faster after it tips over.
    if h.note or f.pad["ship"].pressed or s.drop:
        v["side"] ^= 1
        v["fleet"] = v["fleet"][-3:]+[[v["side"],0.,h.pitch]]
        if s.drop or f.pad["ship"].pressed:
            v["fleet"].append([1-v["side"],0.,1.-h.pitch])
    for boat in v["fleet"]:
        side, a, pitch = boat
        j, tracks = v["banks"][side]
        boat[1] += b*(.27+.34*go+.27*pitch)*f.knob["sail"]
        pos = a+.9*max(0.,a-.97)**2
        dist = pos-tracks[int(flip)]
        fade = max(0.,min(1.,(3-pos)*1.8))*s.hero_light
        paint(rgb,j,c["sun"],((dist>0)&(dist<.26+.12*pitch))*fade*.9)
        paint(rgb,j,c["lamp"],(abs(dist)<.083+.035*pitch)*fade*1.3)
    v["fleet"] = [q for q in v["fleet"] if q[1]<2.1]
    rgb[v["trim"]] *= .08
    rgb *= min(1.,.24+f.energy*3)
