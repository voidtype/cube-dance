"""War Machine. An oxhide siege tower advances a shove at a time, snuffing
out the torches on the approach. A stab opens a firing slit on one floor.
The kick bucks its wheels and the snare jerks the chains. The bridge falls
onto the front parapet at the drop, spilling fire and splinters down it.
On alternate assaults a ram breaks through from below instead."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "War Machine", "artist": "Reso", "bpm": 170.0, "seconds": 303}
SWATCHES = {"hide":"#b30803", "iron":"#fc2804", "torch":"#ff7605", "chip":"#ffde93"}
KNOBS = {"weight":Knob(1.,.5,1.5), "chain":Knob(1.,.5,1.6)}
PADS = {"breach":Pad("fire","torch"), "barricade":Pad("hold","hide")}


def setup(cube):
    a = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    data = {}
    for name,mask in (("tower",a.post),("wall",cube.rails & (abs(x)<abs(z)) & (z>0)),
                      ("road",cube.rails & (abs(x)>abs(z))),("joints",a.corner & (z>0))):
        i = np.flatnonzero(mask)
        data[name] = i,x[i],y[i],z[i],a.grain[i],cube.diagonals[i]
    return dict(hero=Hero("stab",360,1480), score=Score(), data=data,
                t=0., fall=40., shove=0., step=0, clock=0., kick=9., snap=9.,
                start=0, siege=0, low=0., slit=1, hit=9., pull=0., ratchet=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("stab",360,1480), t=0., fall=40., shove=0., step=0,
                 clock=0., kick=9., snap=9., start=0, siege=0, hit=9., low=0., pull=0., ratchet=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    def light(col, amount):
        j = np.flatnonzero(amount>.014)
        rgb[i[j]] += c[col]*amount[j,None]
    v["t"] += b
    v["fall"] += b
    v["clock"] += b
    v["hit"] += b
    if s.drop or f.pad["breach"].pressed:
        v.update(fall=0., start=e.beats, siege=v["siege"]+1)
        if s.drop and f.track and f.track.phrase:
            v["siege"] = max(1,sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.3*s.span))
    if e.beat:
        v["clock"] = 0.
        if e.beats%4==1:
            v["step"] = (v["step"]+1)%16
    n = e.beats-v["start"]
    act = (s.scene+v["siege"])%4
    left = n//8%2
    ram = v["siege"]%2==0 and v["siege"]>0
    if e.snap:
        v["ratchet"] += (-1 if left else 1)*.5
    if h.note:
        v["slit"] = (v["slit"]+1+int(2*h.pitch))%4
        v["hit"] = 0.
    v["pull"] += (v["ratchet"]-v["pull"])*(1-np.exp(-b/.10))
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.13))
    age,low,k,snap = v["fall"],v["low"],v["kick"],v["snap"]
    breach = min(1.,max(0.,(10-age)/2))
    go = max(s.drive,breach)
    closed = f.pad["barricade"].held
    if closed:
        breach = 0.
    # The wall consumes the approach lights bar by bar. Bass makes it
    # lurch ahead on its axles. In the break the road is almost empty.
    target = max(v["step"]/16, e.lift, breach)
    v["shove"] += (target-v["shove"])*(1-np.exp(-b/.29))
    position = -1.+1.83*v["shove"]+.12*low
    i,x,y,z,g,d = v["data"]["road"]
    wheel = z-position
    on = abs(wheel)<.127+.105*low*f.knob["weight"]
    light("hide",on*(.63+.32*go))
    light("iron", (abs(wheel)<.085)*(1.1-.4*min(k,1.)))
    light("torch",(wheel>.2)*(abs(np.sin(z*8))<.28)*(.25+.55*e.air))
    if k<1.2:
        light("iron",(y<0)*(abs(z+1.-1.9*k)<.31)*go)
    if breach:
        reach = min(1.,age*2.1)
        light("torch",((y<0)==ram)*(abs(z-1.67*reach+.75)<.39)*breach)
        light("iron",((y<0)==ram)*(z>.15)*breach*.63)

    # Four courses of oxhide. The rows of narrow eyes stay still as
    # chains run through them, then shear in opposite directions.
    i,x,y,z,g,d = v["data"]["tower"]
    front = z>0
    sign = np.sign(x)
    swing = (.07+.12*go)*np.sin(.83*v["t"])*sign if act in (0,3) else 0.
    shaft = y+swing+.105*e.thump*go
    floor = shaft*2+.5
    if act==2 and not breach:
        floor = 2.6*abs(shaft)+.2
    eye = abs(floor-np.rint(floor))
    strength = np.where(front,1.,.025+.105*go*(x>0 if left else x<0))
    width = min(.44,(.123+.096*low+.041*breach)*f.knob["weight"])
    if closed:
        width = .46
    # The bridge casts a hard shadow across successive floors.
    dark = ((shaft*sign>0)==bool(left)) & (abs(shaft)>.29)
    strength *= np.where(dark & (not closed),.09,1.)
    light("hide",(eye<width)*strength*(.72+.36*low))
    light("torch",(eye<.064)*strength*(.37+.44*h.level))
    chain = (shaft*4.7*f.knob["chain"]+v["pull"]*sign)
    teeth = abs(chain-np.rint(chain))<.13
    light("iron",teeth*(eye>width)*strength*(.08+.61*go)*(x*y>0 if left else x*y<0))
    if snap<.92:
        jolt = abs(y*sign*(1-2*left)-.84+2.21*snap)
        light("torch",(jolt<.24)*go*front)
    # The free edge falls quadratically. A second tide of hot
    # splinters overtakes it as the bridge strikes the stone.
    if breach:
        fall = min(1.,age/.92)**2
        height = y*(-1 if ram else 1)
        rgb[i[abs(height-(1.-2*fall))<.39]] *= .08
        light("iron",(height>1.-2*fall)*teeth*front*breach)
        edge = 1.-2*fall
        light("torch",(abs(height-edge)<.185)*front*breach)
        chips = (age%2.0)*(.9+g*.78)
        light("chip",(abs(height-1.+chips)<.18)*(g>.47)*front*breach*.8)
    # Kick fires the two halves of the ram along the bottom beam.
    # Snare spreads from the pin to the ends of the parapet.
    i,x,y,z,g,d = v["data"]["wall"]
    crown = (y<0)==ram
    r = abs(x)
    centre = .75*min(1.,1.65*k)
    if n//16%2:
        centre = .75-centre
    spokes = abs(r-centre)
    light("iron", (~crown)*(spokes<.13+.11*low)*(.37+.68*go))
    light("torch", (~crown)*(spokes<.12)*max(0.,1.-k)*go)
    if snap<1.:
        light("torch",crown*(abs(r-.96*snap)<.24)*go)
    notch = abs(np.sin((x+.16*v["pull"])*10))<.58
    light("hide",crown*notch*(.41+.46*go))
    if breach:
        cut = .21+.17*np.cos(age*3.14)
        light("torch",crown*(r>cut)*breach)
        light("chip",crown*(abs(r-cut)<.075)*breach)
        light("iron",(~crown)*notch*breach)
    i,x,y,z,g,d = v["data"]["joints"]
    chosen = ((x*y>0)==bool(left))
    light("hide",chosen*(.38+.64*low))
    light("iron",d*((y<0)==ram)*(.15+.82*e.crack))
    light("torch", (~d)*breach*(.56+.4*e.thump)*((y<0)==ram))
    rgb *= s.light*(.21+.79*min(1.,max(0.,s.togo/8)))*(1-.22*h.shine)
    # A new stab cracks one pair of slits open, exposing the fire inside.
    i,x,y,z,g,d = v["data"]["tower"]
    aim = (v["slit"]-1.5)*.43
    if n//16%2:
        aim = aim*sign
    hole = abs(y-aim)
    hit = max(np.exp(-v["hit"]/.44),h.level*.81)
    rgb[i[(hole<.235)&front]] *= 1.-.88*hit
    light("torch",(hole<.105+.075*hit)*front*hit*s.hero_light)
    light("chip",(hole<.078)*front*hit*s.hero_light)
    rgb *= min(1.,.24+3.4*f.energy)
    np.minimum(rgb,.90,out=rgb)
