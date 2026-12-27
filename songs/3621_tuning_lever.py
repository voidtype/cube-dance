"""Highly Strung. Three piano wires on the left post beat against one
another. The lever over the doorway turns a pin on every note, a felt
hammer cuts the trembling straw lines and garnet strain gathers at the pins.
At the drop the wires lock into a single ivory blade for two beats, then
snap back from both ends. Later tunings free the lid, the bass strings,
then all four sides in a descending cascade.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Highly Strung - Original Mix", "artist": "Huxley, Olly Hillier", "bpm": 124.0, "seconds": 420}
SWATCHES = {"straw": "#ffcc60", "pin": "#cf0026", "felt": "#850018", "ivory": "#fff9ed"}
KNOBS = {"detune": Knob(1.,0.,2.), "tension": Knob(1.,.4,1.7)}
PADS = {"unison": Pad("hold","ivory"), "snap": Pad("fire","pin")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T
    # Each upright has three actual strips. The outside chord belongs
    # to both visible faces. The other two are tuned either side of it.
    outer = max(abs(x))-.14
    wire = (abs(x)<outer).astype(np.float32)-(abs(z)<outer).astype(np.float32)
    i = np.flatnonzero(cube.posts)
    r = np.flatnonzero(cube.rails)
    p = np.flatnonzero(cube.corners)
    u = np.where(abs(x[r])<abs(z[r]),x[r],z[r])
    return dict(h=Hero("lead",292,715), score=Score(), i=i, y=y[i], right=x[i]>0,
                front=z[i]>0, wire=wire[i], r=r, top=y[r]>0, depth=abs(z[r])<abs(x[r]), near=z[r]>.96, u=u,
                p=p, diag=cube.diagonals[p], face=z[p]>0, high=y[p]>0, east=x[p]>0,
                t=0., wobble=0., tune=.8, hammer=9., pluck=9., twist=0., tap=9., pin=1,
                pitch=.5, turn=0., start=0, release=99., chorus=0, lane=0)


def lay(rgb, i, colour, strength):
    on = np.flatnonzero(strength>.008)
    rgb[i[on]] += strength[on,None]*colour


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(h=Hero("lead",292,715),start=0, release=99., chorus=0, twist=0.,
                 hammer=9., pluck=9., tap=9., tune=.8, wobble=0., turn=0.)
    h = v["h"]
    s = v["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    v["t"] += b
    v["release"] += b
    v["pluck"] += b
    v["hammer"] = 0. if e.kick or s.drop else v["hammer"]+b
    v["tap"] += b
    if e.snap:
        v.update(tap=0.,pin=-v["pin"])
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["pluck"]>.23):
        v.update(pluck=0.,lane=(v["lane"]+1)%3,pitch=h.pitch)
        v["twist"] += (1 if v["pin"]>0 else -1)*(.35+.58*h.pitch)
    if s.drop:
        v.update(start=e.beats,release=0.,chorus=s.drops,turn=0.,twist=0.)
        if f.track and f.track.phrase:
            v["chorus"] = max(s.drops,sum(p.kind=="chorus" and
                (not j or f.track.phrases[j-1].kind!="chorus")
                for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.1*s.span))
    if f.pad["snap"].pressed:
        v["release"] = 2.
    age = v["release"]
    t, k, tap = v["t"],v["hammer"],v["tap"]
    n = e.beats-v["start"]
    act, flip, answer = (n//32+v["chorus"])%4, n//8%2, n//16%2
    big = max(0.,min(1.,(11-age)/3))
    tight = max(0.,min(1.,1-s.togo/12))
    unison = age<2 or f.pad["unison"].held
    go = max(big,s.drive)
    power = (.39+.44*go+.16*big)*(1-.79*tight)
    strike = np.exp(-k/.36)
    note = max(h.level,np.exp(-v["pluck"]/.33))
    # A slow turn of the lever can bring them almost into tune.
    # A slip on the backbeat sets them beating against one another again.
    v["turn"] += (v["twist"]-v["turn"])*(1-np.exp(-b/.15))
    want = (.19+.81*abs(np.cos(np.pi*t/8))+.34*e.crack)*(1-tight)
    v["tune"] += (want-v["tune"])*(1-np.exp(-b/.53))
    v["wobble"] += b*(.46+1.6*v["tune"])*(-1 if f.reverse else 1)
    # Bright tuning pins in a dark block. The clap wrenches two
    # diagonally opposite pins, the hat catches the unused facets.
    p, face = v["p"],v["face"]
    pair = (v["high"] ^ v["east"]) == (v["pin"]>0)
    stress = min(1.,(.24+.45*e.rumble+.39*tight+.22*go)*f.knob["tension"])
    hat = max(0.,1-5*abs(f.audio.beat-.5))*min(1.,3.2*e.air)
    lay(rgb,p,c["pin"],face*v["diag"]*(pair | (big>.1) | (tight>.1))*stress*(.45+.5*go+.32*tight))
    lay(rgb,p,c["pin"],pair*(~v["diag"])*face*power*e.crack)
    lay(rgb,p,c["straw"],(~pair)*face*v["diag"]*hat*go*.53)
    if big:
        lay(rgb,p,c["straw"],(~v["diag"])*face*big*.65)
    # A bass string on the wrest plank and its red felt damper.
    # The high end is a lever hinged alternately on the two top pins.
    r,u,top,near = v["r"],v["u"],v["top"],v["near"]
    other = (1-2*flip)
    bridge = abs(u-.17*np.sin(v["turn"]))-.68*e.rumble
    seam = abs(bridge)<.16+.12*e.rumble
    lay(rgb,r,c["pin"],seam*(~top)*near*power)
    lay(rgb,r,c["straw"],(abs(bridge)<.072)*(~top)*near*power)
    hammer = abs(u)-1.+1.78*k
    lay(rgb,r,c["straw"],(abs(hammer)<.18)*(~top)*near*go*max(0.,1-k))
    arm = u*other
    pivot = .11+.63*np.sin(v["turn"])+.15*e.thump
    lever = (arm>pivot)&top&near
    lay(rgb,r,c["felt"],lever*power)
    lay(rgb,r,c["straw"],(abs(arm-pivot)<.16)*top*near*power)
    # The clap bends the sounding board inwards from both pins.
    dent = abs(u)-1+1.85*tap
    lay(rgb,r,c["pin"],(abs(dent)<.23)*top*near*go*max(0.,1-tap)*power)
    # Sympathetic strings on the sides. The kick tugs a pair of
    # bridges into the case. After sixteen beats they answer from
    # the other end, with the clap releasing a second harmonic.
    echo = (1-2*answer)*u-.64*np.cos(.78*t+v["turn"]*.5)
    depth = v["depth"]
    lay(rgb,r,c["pin"],depth*(abs(echo)<.18+.11*e.rumble)*go*power)
    lay(rgb,r,c["straw"],depth*(abs(u-.88+1.94*k)<.21)*(~top)*go*power*max(0.,1-k))
    lay(rgb,r,c["straw"],depth*(abs(echo+.54)<.14)*top*e.crack*power)
    # Three independent vibrating lengths and the black bite of the felt.
    i,y,w = v["i"],v["y"],v["wire"]
    lead = (v["right"]==bool(answer))
    active = v["front"] & (lead | (go>.4 and (s.opened>=8 or big>.1)))
    tilt = (0. if unison else f.knob["detune"]*v["tune"])
    error = w*tilt*(.82*np.sin(v["wobble"])+.27*y)
    direction = np.where(lead,1.,-1.) if flip else 1.
    mode = (1.,1.5,2.,2.5)[act]
    phi = mode*np.pi*y+direction*(.72*t+v["turn"])+error*2.45
    voice = np.cos(phi)
    wire = np.clip((voice+.05+.20*e.rumble)*3.5,0,1)
    bite = abs(y-(.94-min(1.,2.3*k)*1.84))
    wire *= 1.-(bite<.32)*max(0.,1-k)
    if unison:
        wire = (lead | (v["chorus"]%2==0)).astype(np.float32)
    rear = (~v["front"]) & (w==0) & (big>.1)
    lay(rgb,i,c["straw"],wire*((active & (lead | (w!=0) | (big>.1))) | rear)*power*np.where(lead,1.,.68))
    lay(rgb,i,c["pin"],(bite<.28)*active*max(0.,1.1-k)*go*(not unison))
    # The blade holds still, then every pin lets go. A snapped string
    # recoils from both ends, later from above or below in succession.
    if unison:
        lay(rgb,i,c["ivory"],(lead| (v["chorus"]%2==0))*v["front"]*.98)
    if 2<=age<10:
        sort = v["chorus"]%4
        phase = (age-2)%2
        lag = (0 if sort==1 else .26*v["right"] if sort==2 else .22*(w+1))
        d = 1-abs(y) if sort!=0 else (1+y)*.5
        whip = abs(d-(phase-lag)*1.29)
        lay(rgb,i,c["ivory"],(whip<.19)*np.where(v["front"],.92,.31))
        wave = abs(1-abs(u)-(phase-.28*(top if sort==2 else ~top))*1.31)
        lay(rgb,r,c["straw"],(wave<.19)*np.where(near,.98,.49))
    rgb *= s.light
    # A note plucks just one wire end to end and leaves a bright
    # travelling node on all three. High notes start high on the post.
    pick = (w==v["lane"]-1)&active&lead
    pos = 1.42*v["pitch"]-.71
    node = abs(abs(y-pos)-1.68*v["pluck"])
    lay(rgb,i,c["ivory"],pick*note*s.hero_light*(.98-.45*tight))
    lay(rgb,i,c["ivory"],(node<.126)*active*max(0.,1.-v["pluck"])*s.hero_light)
    rgb *= min(.94,.19+3.3*f.energy)
