"""Paralysis. A pair of ivory eyes darts along the front of a grey bed on
each new breath. The slab above them sinks in steps with the kick. A clap
briefly exposes the tall red shadow on the side they just looked away from.
A finger twitches and the weight breaks loose. The slab flies straight up
and stays jammed against the ceiling, then comes apart in falling chips.
Next time its two halves break away separately and trap the shadow between."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Mat Zo & Olan - Illusion of Depth - 10 Paralysis", "artist": "", "bpm": 128.0, "seconds": 239}
SWATCHES = {"weight":"#a5072a", "panic":"#ff2336", "bone":"#ffeed2", "ash":"#a79aa9"}
KNOBS = {"pressure":Knob(1.,.25,1.5), "gaze":Knob(1.,.3,1.25)}
PADS = {"twitch":Pad("fire","bone"), "stare":Pad("hold","panic")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Give the frame of the bed one horizontal strip, and the shadow a single long side.
    post = cube.posts | (cube.corners & (abs(y)<np.minimum(abs(x),abs(z))))
    deep = abs(z)<abs(x)
    u = np.where(deep,z,x)
    outer = np.where(deep,abs(x),abs(z))>.93
    return dict(hero=Hero("voice",215,1070), score=Score(), x=x,y=y,z=z,u=u,
                foot=np.flatnonzero(~post & (y<0)), head=np.flatnonzero(~post & (y>0)),
                post=np.flatnonzero(post), eyes=np.flatnonzero((z>.76) & (y<-.75)),
                outline=outer & (abs(y)>.93), stripe=abs(x)>.93, deep=deep,
                look=0., target=0., direction=1, alarm=9., kick=9., snap=9., time=0.,
                lifts=0, free=999., quick=0., slow=0., peak=.001, bass=0., breath=0., weight=0.)


def draw(rgb,i,tone,value):
    j = np.flatnonzero(value>.008)
    rgb[i[j]] += tone*value[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",215,1070),look=0.,target=0.,alarm=9.,kick=9.,snap=9.,time=0.,
                 lifts=0,free=999.,quick=0.,slow=0.,peak=.001,bass=0.,breath=0.,weight=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    t = v["time"]
    v["free"] += b
    v["alarm"] += b
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    wave = f.audio.wave
    body = float(np.sqrt(np.mean(wave**2))) if wave is not None and len(wave) else f.energy
    for name,goal,lag in (("quick",body,1.3),("slow",body,10),("bass",e.rumble,.22),
                          ("breath",h.level,.68),("weight",e.thump,.16)):
        v[name] += (goal-v[name])*(1-np.exp(-b/lag))
    v["peak"] = max(v["quick"],v["peak"]*np.exp(-b/300))
    # Distinguish the last, sustained jump in level from individual gasps.
    surge = t>19 and v["quick"]>max(.94*v["peak"],1.23*v["slow"]) and e.drive>.75 and e.beat
    if f.pad["twitch"].pressed or (v["free"]>26 and (s.drop or e.drop or surge)):
        v.update(free=0.,lifts=v["lifts"]+1,target=0.,alarm=0.)
    age = v["free"]
    release = min(1.,max(0.,(16-age)/5))
    split = v["lifts"]%2==0 and v["lifts"]>0
    go = max(release,s.drive)
    # A pair of eyes jumps together, then stays still even when the slab moves.
    if h.note and age>.6:
        v["direction"] *= -1
        v["target"] = v["direction"]*(.15+.41*h.pitch)
        v["alarm"] = 0.
    stare = f.pad["stare"].held
    v["look"] += ((0. if stare else v["target"]*f.knob["gaze"])-v["look"])*(1-np.exp(-b/.085))
    hit = max(float(stare),np.exp(-v["alarm"]/.43),h.level)
    air = .5-.5*np.cos(.785*t)
    bass = v["bass"]
    snap = v["snap"]
    kick = v["kick"]
    # Slab in negative space. Two oxblood lips move together around a pitch black slot.
    i = v["post"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    near = np.where(z>0,1.,.29*go)
    slant = (.135 if e.beats//8%2 else -.135)*x + .10*z
    if e.beats//16%2:
        slant *= np.sign(z)
    squeeze = (.25*bass+.40*v["weight"]+.11*v["breath"])*f.knob["pressure"]
    centre = .16+.21*air-squeeze + slant
    jump = np.maximum(0.,age-.12-(.56*(x>0) if split else 0.))
    rise = 1-(1-np.minimum(1.,jump/1.45))**3
    if release:
        ceiling = .65+.12*np.sin(jump*3+x)-.4*v["weight"]
        centre = centre*(1-release)+release*(-.56+(ceiling+.56)*rise)
    gap = y-centre
    dark = .09+.12*bass
    width = .116+.086*go+.08*release
    lips = abs(abs(gap)-dark-width*.5)<width*.5
    draw(rgb,i,c["weight"],lips*near*(.84+.4*go))
    draw(rgb,i,c["panic"],lips*near*(gap<0)*(.45+.48*bass))
    draw(rgb,i,c["ash"],(abs(gap+dark+width)<.032)*near*(.48+.52*go))
    # The shadow stands up, then narrows to one rod and disappears.
    tall = (x*v["direction"]<0)&(y<-1+min(2.,.61+6*snap))&((abs(gap)>dark) | (snap<.18))
    draw(rgb,i,c["panic"],tall*near*go*max(0.,1-snap)*(v["stripe"][i]+.23))
    if release:
        chip = (y+.38*jump+.23*x+.16*z)% .66
        draw(rgb,i,c["bone"],(chip<.089)*(y<centre)*release*near*.83)
    # Grey bed rails, with the bass pinning them down from the corners inwards.
    i = v["foot"]
    u,z = v["u"][i],v["z"][i]
    bed = np.where(z>.6,1.,.48)
    draw(rgb,i,c["ash"],v["outline"][i]*bed*(.32+.13*air))
    crush = (abs(u)>.87-.32*bass)*(abs(u)<.865)
    draw(rgb,i,c["weight"],crush*bed*(.35+.79*go))
    pulse = abs(abs(u)-.93+1.7*kick)
    draw(rgb,i,c["panic"],(pulse<.17)*bed*go*max(0.,1.18-kick))
    if age<.68:
        draw(rgb,i,c["bone"],(abs(u-.61+.19*np.sin(9*age))<.098)*(z>.78)*1.35)
    # The ceiling cracks from the centre, the two sides falling out of register.
    i = v["head"]
    u,z = v["u"][i],v["z"][i]
    near = np.where(z>.55,1.,.34)
    offset = .25*np.sin(.82*t) if s.scene%2 else .19*v["direction"]
    crack = abs(u-offset)
    cut = abs(crack-.14-1.36*snap)
    draw(rgb,i,c["panic"],(cut<.155)*go*near*max(0.,1-snap))
    blocks = (abs(u+.12*np.sign(z))<.21+.154*bass) & (crack>.11)
    draw(rgb,i,c["weight"],blocks*near*go*(.8+.57*e.air))
    if release:
        split_at = .17+.33*e.thump
        edge = abs(abs(u)-split_at)
        draw(rgb,i,c["panic"],(edge<.25)*near*release)
        draw(rgb,i,c["bone"],(edge<.069)*near*release)
    rgb *= (.66+.14*go+.53*release)*s.light*(.23+.77*min(1.,max(0.,s.togo/8)))
    # Hold a black surround and punch two pupils out of the whites.
    i = v["eyes"]
    d = abs(abs(v["x"][i]-v["look"])-.184)
    rgb[i[d<.14]] *= .08
    pupil = (d<.079+.049*hit)&((d>.024) | (v['y'][i]<-.94))
    draw(rgb,i,c['panic'],(d<.132)*(.35+.47*hit)*s.hero_light)
    draw(rgb,i,c["bone"],pupil*(.94+.52*hit)*s.hero_light)
    rgb *= min(1.,.2+3.6*f.energy)
