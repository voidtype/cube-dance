"""Panzer rides on olive track shoes. The kick advances the links in jolts and the
sub compresses two huge front springs. Each growl drives a brass round up the
steel barrel, a snare kicks out a hot casing. The turret hunts across the roof,
locks, fires and recoils, punching a shock down both struts. On the heavy drops
it fires a second shot from the other shoulder and counter-rotates the tracks."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Panzer", "artist": "Dimension", "bpm": 174.0, "seconds": 253}
SWATCHES = {"shoe": "#99ac20", "steel": "#7292a0", "brass": "#ffa711",
            "hot": "#ff4105", "blast": "#fff6dc"}
KNOBS = {"gearing": Knob(1., .35, 1.75), "travel": Knob(1., .35, 1.3)}
PADS = {"fire": Pad("fire", "blast"), "pivot": Pad("hold", "shoe")}


def setup(cube):
    x, y, z = (cube.xyz/1.3).T
    a, b = x/np.maximum(abs(x), abs(z)), z/np.maximum(abs(x), abs(z))
    # Zero at left front. A quarter turn is one edge in these units.
    u = .5*np.where(b >= abs(a), a+1, np.where(a >= abs(b), 3-b, np.where(-b >= abs(a), 5-a, 7+b)))
    def ring(mask):
        i = np.flatnonzero(mask)
        return i, u[i], z[i], cube.diagonals[i]
    i = np.flatnonzero(cube.posts)
    return dict(hero=Hero("bass", 73, 265), score=Score(), floor=ring(~cube.posts & (y<0)),
                roof=ring(~cube.posts & (y>0)), posts=(i, cube.xyz01[i,1], x[i], z[i]),
                gear=0., slack=0., turn=0., time=0., start=0, salvo=0, fire=99.,
                kick=9., case=9., load=9., side=1, pitch=.5, spring=0.)


def mark(rgb, i, ink, weight):
    j = np.flatnonzero(weight > .01)
    rgb[i[j]] += ink*weight[j,None]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(gear=0., slack=0., fire=99., kick=9., case=9., load=9., turn=0.,
                 start=0, salvo=0, spring=0., hero=Hero("bass", 73, 265))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    v["time"] += dt
    if s.drop:
        v.update(start=e.beats, salvo=s.drops, turn=0., slack=0.)
        if f.track and f.track.phrase:
            v["salvo"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    heavy = v["salvo"]>0 and v["salvo"]%2==0
    n = e.beats-v["start"]
    act = (s.scene+v["salvo"])%3
    v["fire"] += dt
    if s.drop or f.pad["fire"].pressed or (heavy and s.since-dt < 2 <= s.since):
        v.update(fire=0., side=-1 if heavy and s.since>=2 else 1)
    shot = v["fire"]
    recoil = min(1., shot*6)*np.exp(-shot/.64)
    rush = min(1., max(0., (11-s.since)/3))
    go = max(s.drive, rush)
    lock = min(1., max(0., (9-s.togo)/6))
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["case"] = 0. if e.snap else v["case"]+dt
    v["load"] += dt
    if h.note or s.drop or (h.on and abs(h.pitch-v["pitch"])>.16 and v["load"]>.32):
        v.update(load=0., pitch=h.pitch)
    if e.kick or s.drop:
        v["slack"] += .68+.54*go
    take = v["slack"]*(1-np.exp(-dt/.15))
    v["slack"] -= take
    v["gear"] += (take+dt*(.07+.66*s.storm+.75*rush))*(1-lock)*f.knob["gearing"]
    v["spring"] += (max(e.rumble, h.level*.84)-v["spring"])*(1-np.exp(-dt/.13))
    low = v["spring"]
    # The front edge turns onto a flank for two beats, then swings back on target.
    pivot = f.pad["pivot"].held or (n%16 >= 13 and n>0)
    target = (1 if n//16%2 else -1)*float(pivot)*(1-lock)
    v["turn"] += (target-v["turn"])*(1-np.exp(-dt/.48))
    aim = v["turn"]+.16*np.sin(v["time"]*.63)*(1-lock)*(1-rush)
    flip = (n//8%2==1) ^ (v["side"]<0)
    way = -1 if flip else 1

    i,u,z,diag = v["floor"]
    reverse = pivot or (heavy and act!=2)
    travel = np.where(u>2, -1., 1.) if reverse else 1.
    tread = (u*6-travel*(v["gear"]-recoil*1.65))%1
    face = np.where(z>.62, 1., .31+.42*go)*(z>-.72 if not heavy or go<.4 else True)
    shoes = (tread<.38+.09*low)*(~diag)*(z>-.8 if go<.4 else True)
    mark(rgb,i,c["shoe"], shoes*face*(.44+.26*go+.17*e.thump+.16*rush))
    mark(rgb,i,c["brass"], (tread<.115)*face*(.26+.43*e.thump+.16*rush))
    mark(rgb,i,c["hot"], diag*(.05+.26*low+.18*e.thump)*face*go)

    # The spring pitch changes under load. A kick shoves the shock absorber
    # into the spring from below. The spent case tumbles down the other post.
    i,y,x,z = v["posts"]
    front = z>0
    strength = np.where(front, .61+.33*go, go*(.11+.36*rush))
    crush = f.knob["travel"]*(.21*low+.15*e.thump+.3*recoil)
    length = .82-crush
    height = y if act!=2 else np.where(x>0,y,1-y)
    coil = (height/length*(3 if n//16%2 else 4)+x*.11)%1
    mark(rgb,i,c["shoe"], (coil<.41)*(height<length)*strength*(.52+.32*low))
    piston = abs(y-(.16+.53*min(1.,v["kick"]*1.8)-.16*recoil))
    mark(rgb,i,c["brass"], (piston<.106)*strength*max(0.,1-v["kick"])*.82)
    case = abs(y-(.91-.95*v["case"]**2))
    mark(rgb,i,c["hot"], (case<.166)*(x*way<0)*strength*max(0.,min(1.,(1.18-v["case"])*4)))
    if shot<1.6:
        wave = abs(1-y-1.09*shot)
        mark(rgb,i,c["hot"], (wave<.21)*strength)
        mark(rgb,i,c["blast"], (wave<.064)*strength*.82)
    if rush:
        mark(rgb,i,c["steel"], (y>length+.06)*(y<length+.2)*rush*strength*.58)

    i,u,z,diag = v["roof"]
    d = ((u-.5-aim+2)%4-2)*way+.5+.21*recoil
    barrel = (d>.01)&(d<1.01)
    mark(rgb,i,c["steel"], barrel*(.22+.13*go+.13*rush)*(1-.28*h.level))
    mark(rgb,i,c["brass"], ((d<.25)&(d>0))*(.36+.36*low))
    mark(rgb,i,c["hot"], (abs(d-.94)<.054)*(.44+.54*e.crack))
    # Blast travels back down the sides, leaving the breech hot.
    if shot<2.4:
        wave = abs(abs(d-.96)-shot*.98)
        mark(rgb,i,c["hot"], (wave<.23)*min(1.,2.4-shot))
        mark(rgb,i,c["blast"], (abs(d-.96)<.21)*max(0.,1-2*shot))
    mark(rgb,i,c["steel"], (abs(d+.76*v["case"])<.21)*max(0.,1-v["case"])*go)
    rgb *= s.light*(1-.76*lock)
    round_at = .12+.74*min(1.,v["load"]*(1.6+v["pitch"]))
    gap = abs(d-round_at)
    mark(rgb,i,c["blast"], (gap<.094)*s.hero_light*(.08+.79*max(h.level*.59,np.exp(-v["load"]/.52))))
    rgb *= min(1., .12+3*f.energy)
