"""Set Me Free. Down in a blue slate shaft a yellow eye paces the same few
yards of rail. Lead chops pull the chain tight, kicks knock out the sleepers
and the clap strikes a spark against the winding wheel. Daylight widens overhead.
The first lift rockets up the shaft and the pony gallops right round the front
through wet grass. Later lifts go the other way, throw the gate open in halves,
then set two ponies running nose to nose."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Set Me Free", "artist": "Phonat", "bpm": 125.84, "seconds": 243}
SWATCHES = {"slate":"#244ac2", "steel":"#68adff", "lamp":"#ffb000",
            "field":"#00ed70", "fern":"#00955a", "cream":"#fff5ce"}
KNOBS = {"stride": Knob(1,.45,1.85), "mane": Knob(1,.3,1.65)}
PADS = {"whinny": Pad("fire","lamp"), "twin": Pad("toggle","cream")}


def setup(cube):
    x,y,z = (cube.xyz.astype('f')/1.3).T
    front = np.flatnonzero(z>.76)
    a,b = x[front],y[front]
    r = np.maximum(abs(a),abs(b))
    a,b = a/r,b/r
    track = np.where(-b>=abs(a),a,np.where(a>=abs(b),2+b,np.where(b>=abs(a),4-a,6-b)))
    return dict(score=Score(), hero=Hero("voice",285,815), x=x,y=y,z=z,
                front=front,track=track, depth=np.flatnonzero((abs(z)<=.76)&cube.rails),
                posts=np.flatnonzero(cube.posts), roof=np.flatnonzero((y>.74)&(z>.76)),
                sill=np.flatnonzero((y<-.74)&(z>.76)), grain=cube.rng.random(cube.n).astype('f'),
                start=0,t=0.,pace=0.,pull=0.,kick=9.,snap=9.,cry=9.,low=0.,run=0.,
                free=0.,gate=0, side=1, step=0, head=0., lash=0.)


def put(rgb,i,tone,w):
    j = np.flatnonzero(w>.012)
    if j.size:
        rgb[i[j]] += tone*w[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",285,815),start=0,pace=0.,pull=0.,kick=9.,snap=9.,cry=9.,
                 low=0.,run=0.,free=0.,gate=0,step=0,head=0.,lash=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats, gate=s.drops, run=0., pull=0.)
        if f.track and f.track.phrase:
            v["gate"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.12)
    n,age = e.beats-v["start"], s.since
    gate = v["gate"]
    way = 1 if gate%2 else -1
    hoist = age<2
    release = min(1.,max(0.,(12-age)/3))
    outside = s.drops and (release or (s.storm>.6 and s.drive>.25 and s.togo>12))
    v["free"] += (float(bool(outside))-v["free"])*(1-np.exp(-dt/(.26 if outside else 1.1)))
    free = v["free"]
    mine = 1-free
    go = max(s.drive,release)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    if e.snap:
        v["side"] *= -1
    k,clap = v["kick"],v["snap"]
    v["low"] += (min(1.,e.rumble)-v["low"])*(1-np.exp(-dt/.11))
    low = v["low"]
    v["t"] += dt
    t = v["t"]
    if h.note or f.pad["whinny"].pressed or s.drop:
        v["cry"] = 0.
        v["pull"] += .19+.22*h.pitch
        v["lash"] = 1.
    else:
        v["cry"] += dt
        v["lash"] *= np.exp(-dt/.31)
    shout = max(v["lash"],h.level*.75)
    if e.kick:
        v["step"] += 1
    stride = f.knob["stride"]
    v["pace"] += (.16*v["step"]+.085*t-v["pace"])*(1-np.exp(-dt/.18))
    v["head"] += (v["pull"]-v["head"])*(1-np.exp(-dt/.09))
    walk = .77*np.sin(v["pace"]*stride+.73*v["head"])
    if outside and not hoist:
        v["run"] += dt*stride*(1.32+.65*low+1.05*v["lash"]+.38*(n//8%2)+.28*e.thump)
    # The hoist stops for one breath as it hits the top. On the third
    # lift the two platforms are geared to each other in opposite directions.
    lift = -1+2*(1-(1-min(1.,age/1.85))**2)
    i = v["posts"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    side = np.where(z>0,1.,.325).astype('f')
    rail = y*(1.95 if n//16%2 else 1.52)+.24*np.sign(x)*v["side"]
    rock = abs(np.sin(np.pi*(rail+v["pace"]*.36+low*.48)))
    put(rgb,i,c["slate"],(rock<.285+.239*low)*side*mine*(.45+.46*go))
    # Brass counterweights fall in answer to the kick. The snare releases
    # the opposite brake, sending a separate shoe screaming up the shaft.
    drop = abs(y-.86+min(1.,k*1.48)*1.65)
    brake = abs(y+.78-min(1.,clap*1.22)*1.66)
    put(rgb,i,c["steel"]*mine+c["field"]*free,(drop<.142+.085*low)*side*max(0.,1.21-1.35*k)*(.36+.49*go))
    put(rgb,i,c["steel"]*mine+c["cream"]*free,(brake<.226)*(x*v["side"]>0)*side*max(0.,1-clap)*(.42+.39*go))
    if hoist:
        level = y*np.sign(x) if gate==3 else y
        car = abs(level-lift)
        put(rgb,i,c["lamp"],(car<.43)*side*.92)
        put(rgb,i,c["cream"],(abs(car-.41)<.081)*side*.74)
        put(rgb,i,c["steel"],(level>lift+.55)*(np.sin(level*27-10*t)>.42)*side*.71)

    # Parallax down the tunnel. The bass pushes the sleepers towards us,
    # the offbeat hats pick out their iron ends. They turn into hedgerows.
    i = v["depth"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    travel = 1.8*z-.7*v["pace"]-v["run"]*.55-.52*low
    ties = abs(travel-np.rint(travel))
    weight = np.where(y<0,.79,.31)*(.48+.52*go)
    put(rgb,i,c["steel"]*mine+c["fern"]*free,(ties<.071+.051*low)*weight)
    hat = max(0.,1-abs(f.audio.beat-.5)*4)*min(1.,e.air*4)
    put(rgb,i,c["cream"],(ties>.39)*(y>0)*hat*.56)

    # The coin above the shaft and the jolting rail below.
    i = v["roof"]
    x = v["x"][i]
    coin = abs(x-.56*np.sin(t*.24))
    put(rgb,i,c["cream"],(coin<.105+.26*e.lift+.08*h.shine)*mine*(.46+.32*shout))
    spark = abs(x*v["side"]+.89-min(1.,clap*1.8)*1.79)
    put(rgb,i,c["steel"]*mine+c["field"]*free,(spark<.34)*max(0.,1-clap)*(.28+.39*go))
    i = v["sill"]
    x = v["x"][i]
    put(rgb,i,c["slate"],(abs(x)<.76)*(.38+.39*low)*mine)
    put(rgb,i,c["steel"]*mine+c["field"]*free,(abs(abs(x)-1.53*k)<.32)*max(0.,1-k)*.78)

    # Pasture grows across the front in long wet combs bent by the bass.
    i,u = v["front"],v["track"]
    if free>.02:
        grass = u*(1.38 if s.scene%2 else .87)+.21*np.sin(u*3+t*1.7)-.32*v["run"]
        blade = abs(grass-np.rint(grass))
        put(rgb,i,c["field"],(blade<.092+.088*low)*free*(.64+.19*e.thump))
        put(rgb,i,c["fern"],(blade>.39)*(v["grain"][i]>.36)*free*(.61+.27*low))
    rgb *= s.light*(.18+.82*max(0.,min(1.,s.togo/8)))
    # Black silhouette cuts through everything, including the chain.
    # The same lamp stays exactly at its nose as the animal gets free.
    if hoist:
        nose = 2+lift
    elif outside:
        nose = 3+v["run"]
    else:
        nose = walk
        way = 1 if np.cos(v["pace"]*stride+.73*v["head"])>=0 else -1
        nose *= way
    twins = f.pad["twin"].active or (outside and (gate>=4 or n//16%2))
    for sign in (1,-1) if twins else (1,):
        gap = (nose-u*(way*sign)+4)%8-4
        mane = (.91+.66*shout)*f.knob["mane"]
        dark = (gap>-.294)&(gap<.54)
        rgb[i[dark]] *= .03
        eye = abs(gap)<.145+.099*shout
        tail = (gap>.48)&(gap<.48+mane)
        link = abs(np.sin(11*gap+v["lash"]*2.4))>.63
        bright = s.hero_light*(.79+.21*shout)
        put(rgb,i,c["steel"],tail*link*mine*bright*.73)
        put(rgb,i,c["cream"],tail*free*bright*.88*np.clip(1-(gap-.58)/mane,0,1))
        put(rgb,i,c["lamp"],eye*bright*1.12)
        put(rgb,i,c["cream"],(abs(gap)<.056)*shout*.72*s.hero_light)
    rgb *= min(1.,.19+f.energy*3.4)
