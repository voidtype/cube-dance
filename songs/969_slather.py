"""Slather. A steel comb drags hot tar across the truss. Each bass
attack yanks the blade forward, leaving a heavy violet lip on each
strip. The snare flicks strings off the teeth. First the blade strips
the front from top to bottom, leaving bare metal and a shuddering
pool. Next it pulls sideways. Last, two blades squeeze in together."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Slather", "artist": "Bassnectar/Digital Ethos", "bpm": 140.0, "seconds": 202}
SWATCHES = {"pitch": "#48009e", "wet": "#9300ff", "sheen": "#df77ff", "steel": "#f7f4ff"}
KNOBS = {"viscosity": Knob(1., .48, 1.8), "teeth": Knob(5., 2., 9.)}
PADS = {"scrape": Pad("fire", "steel"), "reverse": Pad("toggle", "wet")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # A strip carries a continuous string of tar. Adjacent ones separate
    # under their own weight, then come back together at the blade.
    lane = np.zeros(cube.n,np.float32)
    for run in cube.runs:
        lane[run] = cube.rng.uniform(-1,1)
    u = np.where(cube.posts, y, np.where(abs(x)<.78, x, z))
    rim = (abs(cube.xyz)>1.25).sum(axis=1)>=2
    return dict(score=Score(), growl=Hero("bass",48,252), x=x,y=y,z=z, lane=lane, u=u,
                rim=rim, post=np.flatnonzero(cube.posts), roof=np.flatnonzero((y>.77)&(z>-.62)),
                foot=np.flatnonzero((y<-.77)&(z>-.65)), front=np.flatnonzero(z>.74),
                sweep=0., shove=0., kick=9., snap=9., rasp=9., age=99., drop=0, first=0,
                t=0., low=0., tone=.3, way=1, shift=0., coat=np.zeros(cube.n,np.float32))


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(growl=Hero("bass",48,252), sweep=0., shove=0., kick=9., snap=9.,
                 rasp=9., age=99., drop=0, first=0, low=0., shift=0.)
        v["coat"].fill(0)
    h = v["growl"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(drop=s.drops, first=e.beats)
        if f.track and getattr(f.track,"phrases",None):
            v["drop"] = max(s.drops,sum(p.kind=="chorus" and
                (not j or f.track.phrases[j-1].kind!="chorus") for j,p in enumerate(f.track.phrases)
                if p.time <= (f.track.elapsed or 0)+.15))
    v["age"] = 0. if s.drop or f.pad["scrape"].pressed else v["age"]+b
    age = v["age"]
    surge = min(1., max(0., (10-age)*.5))
    go = max(s.drive,surge)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["way"] *= -1
    v["rasp"] += b
    if h.note or (h.on and v["rasp"]>.3 and abs(v["tone"]-h.pitch)>.16):
        v["shove"] += .14+.36*h.pitch
        v.update(rasp=0.,tone=h.pitch)
    v["low"] += (max(h.level,e.rumble)-v["low"])*(1-np.exp(-b/.115))
    low = v["low"]
    viscosity, teeth = f.knob["viscosity"],f.knob["teeth"]
    v["t"] += b/viscosity
    t = v["t"]
    push = v["shove"]*(1-np.exp(-b/(.12*viscosity)))
    v["shove"] -= push
    n = e.beats-v["first"]
    flip,fold,act = n//8%2, n//16%2,s.scene%3
    way = (-1 if f.pad["reverse"].active else 1)*(1-2*flip)
    v["sweep"] += way*(push+b*(.117+.29*go)/viscosity)
    v["shift"] += b*(.17+.72*low)/viscosity
    x,y,z,lane,u = v["x"],v["y"],v["z"],v["lane"],v["u"]
    # A long pull follows the front rail, turns both corners and drags
    # down the uprights. On the next pass it combs up one, down the other.
    track = np.where(f.cube.posts, 2-y, np.where(y>0,abs(x),4-abs(x)))
    if fold:
        track = np.where(x>0,4-track,track)
    if act == 1:
        track = u*1.75+np.sign(y)*.4
    if act == 2:
        track = abs(track-2)*1.33
    off = track+.55*(1-z)+lane*.085
    d = (off-v["sweep"]+8)%2.05
    edge = abs(d-1.025)
    # Hold the last pass in memory. A new stroke overwrites the ridges.
    film = v["coat"]
    film *= np.exp(-b/(2.5*viscosity))
    contact = edge<.17+.12*low
    film[contact] = 1.
    teeth_at = (.5*teeth*u+.17*lane+.24*np.sin(3*u+v["shift"])+.14*v["shift"])
    tooth = abs(teeth_at-np.rint(teeth_at))
    ridges = (tooth<.120)&(film>.31)&(z>.04)
    wet = (contact | ridges)&(z>(-.12 if go>.45 else .65))
    amount = wet*(.35+.65*film)*(.45+.46*go)*np.clip(.73+.38*z,.2,1.)
    for k in range(3):
        rgb[:,k] += c["pitch"][k]*amount
    rgb[np.flatnonzero(ridges & (tooth<.047))] += c["wet"]*(.31+.43*low)
    # The bright leading edge lurches on the distorted bass attacks.
    bite = max(h.level*.71, np.exp(-v["rasp"]/.55))
    cut = (edge<.049+.047*bite)&(z>.4)
    rgb[np.flatnonzero(cut)] += c["sheen"]*(.42+.58*bite)
    # Ropes bulge at the end then neck down as they run out.
    i = v["post"]
    string = lane[i]
    slow = (.23+.09*string)*v["shift"]+.2*string+.21*np.sign(x[i])
    fall = (slow-np.floor(slow))**1.7
    lip = 1.-2.15*fall+.07*np.sin(11*t+string*3)*low
    gap = y[i]-lip
    run = (gap>-.11)&(gap<.23+.48*low)&((z[i]>0)|(bool(fold)&(string>.24)))
    rgb[i[run]] += c["wet"]*(.22+.55*low)
    rgb[i[run & (gap<.055)]] += c["sheen"]*(.41+.54*low)
    # Kick drives the mound outwards. The backbeat whips the loose ends
    # across the upper rail and drops a strand on alternating sides.
    i = v["foot"]
    k, snap = v["kick"],v["snap"]
    dist = abs(x[i])+.61*(1-z[i])
    pool = abs(dist-(.12+1.5*min(.89,k))-.09*np.sin(9*x[i]+t*8))
    rgb[i[pool<.24]] += c["wet"]*go*max(0.,1.15-k)
    rgb[i[pool<.085]] += c["steel"]*max(0.,.86-k)
    if snap<1.05:
        i = v["roof"]
        lash = x[i]*v["way"]+.34*lane[i]+1.1-2.9*snap
        rgb[i[abs(lash)<.25]] += c["sheen"]*(1.05-snap)*(.4+.63*go)
        i = v["post"]
        drip = (x[i]*v["way"]>0)&(abs(y[i]-1.4+2.6*snap)<.19)&(z[i]>0)
        rgb[i[drip]] += c["wet"]*go
    # The side where the blade has lifted is left clean for a beat.
    clean = (d<.43) & ~f.cube.posts
    rgb[clean] *= .07
    rgb *= s.light*min(1.,.16+.84*max(0.,s.togo)/8)

    # Scrape. The metal is bare behind the blade. Tar collects ahead of
    # it, then climbs back over the raw face in separate ropes.
    if age<10:
        i = v["front"]
        mode = (max(1,v["drop"])-1)%3
        across = (1-y[i])*.5 if mode==0 else (1+x[i])*.5 if mode==1 else 1-abs(y[i])
        a = min(1.,age/1.63)
        head = .085+.92*(1-(1-a)**2)
        behind = head-across
        bare = (behind>0)&v["rim"][i]
        channel = (behind>.05)&(~v["rim"][i])
        rgb[i[channel]] *= 1.-.96*surge
        white = (.92-.39*min(1.,age/4))*surge
        rgb[i[bare]] = c["steel"]*white
        rgb[i[abs(behind)<.086]] = c["steel"]*surge
        level = .15+.095*low+.055*np.sin(9*t+5*u[i]+3*lane[i])
        bank = (behind>-.06)&(behind<level)
        rgb[i[bank]] = c["wet"]*1.17*surge
        rgb[i[bank & (behind>level-.048)]] += c["sheen"]*surge
        # Knife stays visible on the leading side of the moving pool.
        knife = (abs(behind+.012)<.065)&(a<1.)
        rgb[i[knife]] = c["steel"]*surge
        # The mound kicks rubbery filaments across the cleaned channels.
        # They stretch most on the last drop, under tension from both ends.
        recoil = 1.-min(1.,k/.84)
        tension = .16*low+.11*mode
        tip = level + (.13+tension)*np.sin(np.pi*recoil)
        threads = channel & (behind>level)&(behind<tip+.07)
        rgb[i[threads]] = c["wet"]*(.45+.65*low)*surge
        flick = (abs(behind-.28-1.15*snap)<.113)&channel
        rgb[i[flick]] = c["sheen"]*surge
        if mode==2:
            spring = abs(x[i])-.16*lane[i]
            hooks = (spring<.24+.42*low)&channel
            rgb[i[hooks]] += c["wet"]*surge*(.44+.41*low)
    rgb *= min(1.,4*f.energy)
