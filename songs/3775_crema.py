"""Milk in black coffee. A pin-thin pour turns into a rolling cauliflower
on impact. The kick dents the pool, bass swells the lobes, a clap throws
flecks up the glass. Each synth note tips the jug or knocks the spoon.
Four stirs pull out one long arm, a pair, opposing curls and a broken spiral.
The last traces of cream turn to caramel as the music recedes."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title":"Moloko - Original Mix", "artist":"Skidka, Hard Rock Sofa", "bpm":128.0, "seconds":343}
SWATCHES = {"milk":"#fff5df", "cream":"#ffcc81", "toffee":"#d26a22", "coffee":"#742606"}
KNOBS = {"pour":Knob(1,.5,1.6), "twist":Knob(1,.4,1.65)}
PADS = {"spoon":Pad("fire","cream"), "refill":Pad("hold","milk")}
TAU = 2*np.pi


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.30).T
    side = np.maximum(abs(x),abs(z))
    a,b = x/side,z/side
    around = np.where(b>=abs(a),a,np.where(a>=abs(b),2-b,np.where(b<=-abs(a),4-a,6+b)))
    near = (z>.72)
    pot = np.flatnonzero((y<-.78)|cube.posts|near)
    pours = []
    for sign in (-1,1):
        # Distance from where the milk lands under the two front spouts.
        d = np.sqrt((x-sign)**2+(z-1)**2+(.93*(1+y))**2)
        rail = np.flatnonzero(cube.posts&near&(x*sign>0))
        pours.append((rail,1-y[rail],(abs(x[rail])+z[rail])>1.88,d[pot]))
    lip = np.flatnonzero((y>.79)&~cube.posts)
    base = np.flatnonzero((y<-.79)&~cube.posts)
    return dict(score=Score(),hero=Hero("lead",340,1040),pours=pours,pot=pot,
                a=around.astype(np.float32), y=y, front=near, lane=g.lane.astype(np.float32),
                depth=np.where(near,1.,np.where(z>-.1,.57,.32)).astype(np.float32),
                curl=(x*4.5+y*5.3-z*2.4).astype(np.float32), grain=g.grain,
                lip=lip,base=base,post=np.flatnonzero(cube.posts), cross=cube.diagonals,
                hand=0, clock=0., kick=9., slap=9., pour=9., note=9., pitch=.5, turn=0.,
                edition=0, start=0, push=0., low=0., size=np.array([.45,.0]), stir=99., count=0)


def add(rgb,i,tone,w):
    j = np.flatnonzero(w>.008)
    if len(j):
        p = i[j]
        for k in range(3):
            rgb[p,k] += tone[k]*w[j]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",340,1040), hand=0,clock=0.,kick=9.,slap=9.,pour=9.,note=9.,pitch=.5,
                 turn=0.,edition=0,start=0,push=0.,low=0.,size=np.array([.45,.0]),stir=99.,count=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v.update(edition=s.drops,start=e.beats,turn=0.,push=0.)
        if f.track and f.track.phrase:
            v["edition"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                     for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed))
    v["stir"] = 0 if s.drop or f.pad["spoon"].pressed else v["stir"]+dt
    age = v["stir"]
    wide = min(1.,max(0.,(10-age)*.5))
    n,mode = e.beats-v["start"], (v["edition"]-1)%4
    go = max(s.drive,wide)
    stirring = age<10 or (s.storm>.6 and s.drops and s.calm<4)
    v["clock"] += dt
    t = v["clock"]
    v["kick"] = 0 if e.kick or s.drop else v["kick"]+dt
    v["slap"] = 0 if e.snap else v["slap"]+dt
    k,clap = v["kick"],v["slap"]
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.15))
    bass = v["low"]
    v["note"] += dt
    v["pour"] += dt
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.17 and v["note"]>.25) or s.drop or f.pad["refill"].pressed:
        v.update(note=0.,pitch=h.pitch,count=v["count"]+1,push=v["push"]+.35+.34*h.pitch)
        if v["pour"]>.74:
            v["hand"] = (v["count"]//3+n//8)%2
            v["pour"] = 0.
    pulse = max(h.level,np.exp(-v["note"]/.45))
    refill = f.pad["refill"].held
    if refill:
        v["pour"] = min(.5,v["pour"])
    v["size"] *= np.exp(-dt/6)
    if .46<v["pour"]<.89 or refill:
        v["size"][v["hand"]] = min(1.25,v["size"][v["hand"]]+dt*1.18)
    flick = v["push"]*(1-np.exp(-dt/.18))
    v["push"] -= flick
    way = -1 if (mode+n//16)%2 else 1
    v["turn"] += way*(dt*(.32+.39*go+.26*bass+2.2*np.exp(-age/.8))+flick)*f.knob["twist"]
    a,y = v["a"],v["y"]
    if not stirring:
        # Fold scallops into the contact surface, with a second, tighter
        # curl running back into the first. Keep a black moat between folds.
        i = v["pot"]
        w = v["curl"][i]
        fold = .19*np.sin(w+.94*t+1.8*np.cos(w*.61-.53*t))+.095*np.sin(2.55*w-.8*t)
        field = np.full(len(i),8.,np.float32)
        for j,(_,_,_,r) in enumerate(v["pours"]):
            radius = .24+.59*v["size"][j]+.33*bass+.11*go
            if j!=v["hand"] and not (s.opened>8 or s.drops):
                radius *= .44
            np.minimum(field,r-radius+fold*(1 if j else -1),out=field)
        shade = v["depth"][i]*(.55+.34*go)
        add(rgb,i,c["coffee"],((field<-.34)&(np.sin(w*1.45-.9*t)>.14))*shade*(.84+.44*bass))
        add(rgb,i,c["toffee"],(abs(field+.245)<.12)*shade)
        add(rgb,i,c["cream"],(abs(field)<.095)*shade)
        add(rgb,i,c["milk"],(abs(field-.21)<.053)*shade*(.38+.62*pulse))
    else:
        # A spoon deforms the surface into a helix. The third stir runs
        # the upper and lower halves against one another. The fourth has
        # short broken arms spaced along the length of the spiral.
        twist = (1.32,1.06,1.48,2.37)[mode]+.18*np.sin(t*.76)
        sign = np.where(y>0,1.,-1.) if mode==2 else 1.
        count = 2 if mode in (1,3) or n//16%2 else 1
        curl = .24*np.sin(v["curl"]+t*.84)+.15*v["lane"]
        q = (a*.125+twist*y*.39-sign*v["turn"]*.125+curl*.17)*count
        dist = np.abs(q-np.rint(q))
        width = .078+.031*bass+.019*wide
        power = (.66+.24*wide+.13*e.thump)*v["depth"]
        if mode==3 or s.scene%2:
            power = power*np.where(np.sin(a*5.4+y*7+t*2)>.22,1.,.16)
        # The cut face of a swirl is pale, the wake is caramel.
        ribbon = np.clip((width-dist)*38,0,1)
        wake = np.clip((width+.046-dist)*36,0,1)-ribbon
        rgb += c["toffee"]*(wake*power)[:,None]
        rgb += c["cream"]*(ribbon*power)[:,None]
        rgb += c["milk"]*((dist<.044)*power*(.45+.42*pulse))[:,None]
    # Kick ripples over the saucer, bass pushes a ridge out behind it.
    i = v["base"]
    radius = abs((a[i]+2)%4-2)
    d = abs(radius-2.42*k)
    weight = v["depth"][i]*go
    add(rgb,i,c["cream"],(d<.235)*weight*max(0.,1.24-k))
    add(rgb,i,c["toffee"],(abs(radius-.35-.92*bass)<.23)*weight*(.45+.63*bass))
    # The clap breaks the meniscus. Flecks travel on the inside of the glass.
    i = v["post"]
    arc = 1.03-2.1*(clap-.14)**2
    off = abs(y[i]-arc+.42*v["grain"][i])
    add(rgb,i,c["cream"],(off<.175)*v["depth"][i]*go*max(0.,1-clap*.87))
    i = v["lip"]
    angle = abs((a[i]+4)%8-4)
    edge = abs(angle-1.92*clap)
    add(rgb,i,c["milk"],(edge<.235)*go*max(0.,1-clap))
    hat = min(1.,e.air*3)*max(0.,1-5*abs(f.audio.beat-.5))
    add(rgb,i,c["toffee"],v["cross"][i]*v["front"][i]*(.11+.66*hat))
    dim = min(1.,.15+s.togo/10)
    rgb *= s.light*dim*(1-.17*h.shine)
    # A hard silver spoon lies across the front lip, pivoting on each
    # note, then dips into the pour on the corresponding front post.
    tip = (.18+.56*v["pitch"])*(1 if v["count"]%2 else -1)
    spoon = abs(a[i]-tip)
    add(rgb,i,c["milk"],(spoon<.15+.14*pulse)*(.33+.82*pulse)*s.hero_light)
    add(rgb,i,c["toffee"],(spoon<.30+.15*wide)*(.32+.50*pulse)*s.hero_light)
    rail,down,outer,_ = v["pours"][v["hand"]]
    head = 4.1*v["pour"]
    thread = (down<head)&(down>head-(.95+1.1*h.shine)*f.knob["pour"])
    add(rgb,rail,c["milk"],thread*(outer|refill)*s.hero_light*(.65+.55*pulse))
    rgb *= min(1.,.12+f.energy*3)
