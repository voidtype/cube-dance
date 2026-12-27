"""Move Higher. Two orange display jets in a low pass with cobalt shock
diamonds behind them. Each call of the hook pulls their noses one station
higher. The snare breaks a pair of decoys away from the tips. At the drop
the formation splits four ways over the crowd. Next time a second team
comes down from overhead and the two flights thread through one another.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Move Higher", "artist": "Sub Focus, Culture Shock", "bpm": 126.0, "seconds": 252}
SWATCHES = {"jet": "#ff6500", "nose": "#fff3bc", "gas": "#1543ff", "core": "#699eff"}
KNOBS = {"span": Knob(1,.52,1.6), "exhaust": Knob(1,.45,1.65)}
PADS = {"break": Pad("fire","jet"), "dive": Pad("toggle","gas")}


def setup(cube):
    x,y,z = cube.xyz.T
    # Distance from the centre of the runway, splitting to port and
    # starboard. Each flight has three choices at the top of the climb.
    paths = []
    for side in (-1,1):
        routes = []
        for route in range(3):
            a = side*x
            upright = (a>.94) & (z>.94)
            front = (a>=0) & (z>.94)
            bottom = front & (y<-.94)
            over = front & (y>.94)
            turn = (a>.94) & (y>.94)
            back = (a>.94) & (z<-.94)
            base = (a>.94) & (y<-.94)
            if route == 0:  # both meet over the crowd
                mask = bottom | upright | over
                u = np.where(bottom,a,np.where(over,5.2-a,2.6+y))
                chord = np.where(u<1.3,abs(y),np.where(u>3.9,y,a))
            elif route == 1:  # split and fly away over the two sides
                mask = bottom | upright | turn | back | base
                u = np.where(bottom,a,np.where(upright,2.6+y,np.where(turn,5.2-z,
                             np.where(back,7.8-y,10.4+z))))
                chord = np.where(upright,a,abs(y))
            else:  # wing over, facing back into the crowd
                mask = over | upright | base | back | turn
                u = np.where(over,a,np.where(upright,2.6-y,np.where(base,5.2-z,
                             np.where(back,7.8+y,10.4+z))))
                chord = np.where(upright,a,abs(y))
            i = np.flatnonzero(mask)
            routes.append((i,u[i].astype(np.float32),chord[i]>1.15,(z[i]>.92),cube.diagonals[i]))
        paths.append(routes)
    i = np.flatnonzero(cube.rails)
    u = np.where(abs(x[i])<1.01,x[i],z[i])
    return dict(paths=paths, score=Score(), hero=Hero("voice",305,840), rails=i, u=u,
                sky=y[i]>0, near=z[i]>.95, side=abs(x[i])>1.01, wing=x[i]>0,
                t=0., kick=9., snare=9., call=9., start=0, split=99., level=0, pitch=.5,
                aim=0., up=0., low=0., formation=0, turn=1, slot=-1, gas=0.)


def mark(rgb,i,paint,v):
    j = np.flatnonzero(v>.01)
    rgb[i[j]] += paint*v[j,None]


def flight(rgb,path,c,head,power,wide,tail,heat,phase,voice):
    i,u,outer,near,cross = path
    d = head-u
    # Short bright fuselage, wide swept wing and a black gap at the nozzle.
    plane = (d>-.12) & (d<.38*wide)
    wing = (abs(d-.36*wide)<.14*wide) & ~cross
    cone = (d>.56*wide) & (d<.56*wide+tail)
    stripe = (d-.56*wide)*2.55+phase
    plume = cone * np.clip(1.17-(d-.56*wide)/tail,0,1)
    diamond = abs(stripe-np.rint(stripe)) < (.15+.11*heat)
    weight = np.where(near,power,power*.62).astype(np.float32)
    mark(rgb,i,c["gas"],plume*weight*(.31*outer+.80*diamond))
    mark(rgb,i,c["core"],plume*weight*diamond*~outer*.54)
    mark(rgb,i,c["jet"],(plane | wing)*weight*1.12)
    mark(rgb,i,c["nose"],(abs(d)<.07+.11*voice)*weight*(.76+.4*voice))


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(kick=9.,snare=9.,call=9.,split=99.,start=0,level=0,aim=0.,up=0.,
                 formation=0,low=0.,hero=Hero("voice",305,840))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["t"] += dt
    v["split"] += dt
    if s.drop or f.pad["break"].pressed:
        v.update(split=0.,start=e.beats,level=0,formation=max(1,s.drops))
        if s.drop and f.track and f.track.phrase:
            v["formation"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                       for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.08))
    n = max(0,e.beats-v["start"])
    t,age = v["t"],v["split"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snare"] = 0. if e.snap else v["snare"]+dt
    if e.snap:
        v["turn"] *= -1
    v["call"] += dt
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.185 and v["call"]>.32):
        v.update(call=0.,pitch=h.pitch,level=(v["level"]+1)%8)
    voice = max(h.level,np.exp(-v["call"]/.46))
    punch = max(0.,min(1.,(10-age)/2))
    drive = max(s.drive,punch)
    fast = age<12 or (s.storm>.59 and v["formation"]>0)
    second = (v["formation"]%2==0 and v["formation"]>0) ^ f.pad["dive"].active
    flip, shift = n//8%2, n//16%2
    mode = s.scene%3
    low = min(1.,max(e.rumble, f.audio.bass))
    v["low"] += (low-v["low"])*(1-np.exp(-dt/.13))
    low = v["low"]
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else v["t"]%1
    slot = int(phase*4)
    if slot != v["slot"]:
        v["slot"] = slot
        if low>.19:
            v["gas"] = (v["gas"]+.13+.24*low)%1
    # Low pass. Lead and wingman take alternate steps, then tuck in
    # together before the break. Leave the bright point when the bass dies.
    lift = min(1.,max(0.,1-s.togo/16))
    rung = v["level"] if not shift else 7-v["level"]
    v["aim"] = .82+.38*rung+.31*v["pitch"]
    if v["call"]>1.25:  # a rolling climb when the voice leaves space
        v["aim"] += min(1.,v["call"]-1.25)*(2.42-1.28*np.cos(t*1.55)-v["aim"])
    v["up"] += (v["aim"]-v["up"])*(1-np.exp(-dt/(.14 if drive>.4 else .44)))
    wide = f.knob["span"]*(.84+.22*voice+.15*e.thump)
    tail = f.knob["exhaust"]*(1.02+.75*low+.45*drive+.42*punch)
    for side, routes in enumerate(v["paths"]):
        lead = side==flip
        stagger = (0. if lead else -.64)*(1-lift)
        if fast:
            # Four-beat climb and roll out. Late in the phrase the
            # wingmen split on alternate beats or bank in a mirror.
            rate = 4 if mode!=2 else 2
            step = (age/rate+(0 if lead or age<8 else (.25 if shift else .12)))%1
            head = .92+4.45*step
            route = 2 if second else 1
            if age>8 and (flip or mode==1):
                route = 0 if lead else (1 if shift else 2)
            flight(rgb,routes[route],c,head,1.,wide*1.21,tail,low,v["gas"],voice)
            # One pair stays in the front plane as the other turns away.
            other = (.56+4.36*step) if second else (.88+4.08*step)
            back = (1 if second else 0) if route==2 else 2
            flight(rgb,routes[back],c,other,.68+.28*punch,wide,tail*.74,low,-v["gas"],voice)
        else:
            head = (v["up"]+stagger+.34*(not lead)*e.thump+.16*np.sin(1.7*t+side)+.23*e.thump)*(1-lift)+lift*.71
            head = max(.42,head)
            flight(rgb,routes[0],c,head,.75+.25*voice,wide,tail,low,v["gas"],voice)
        # Decoys shear off in opposite directions with each snare.
        i,u,outer,near,cross = routes[0]
        snap = v["snare"]
        gap = abs(u-(2.6+v["turn"]*(2*side-1)*min(2.3,3.1*snap)))
        mark(rgb,i,c["core"],(gap<.27+.16*drive)*max(0.,1-snap)*(.34+.59*drive))
    # Runway chevrons close on the kick. The bass opens two jet intakes
    # in the approach lanes. Hats mark the tips of the high gate.
    i,u,sky,near = v["rails"],v["u"],v["sky"],v["near"]
    d = abs(u)
    k = v["kick"]
    speed = min(1.,k*1.4)
    intake = abs(d-(.15+.59*low))<.14+.14*low
    runway = (~sky) & (near | v["side"])
    mark(rgb,i,c["gas"],runway*intake*(.5+.52*low)*(.4+.6*drive))
    mark(rgb,i,c["jet"],runway*(abs(d-.95+speed)<.265)*max(0.,1.15-k)*(.38+.62*drive))
    hat = max(0.,1-abs(phase-.5)*5)*min(1.,3*e.air)
    tip = sky & (d>.64) & (near | v["side"])
    mark(rgb,i,c["nose"],tip*hat*.67)
    gate = sky & (near | (v["side"] & (v["wing"]==bool(flip))))
    bars = abs(3*u-np.rint(3*u))<.16+.09*low
    mark(rgb,i,c["gas"],gate*bars*(.27+.44*drive))
    if fast:
        mark(rgb,i,c["jet"],sky*v["side"]*(abs(u-1+2*((age/2)%1))<.32)*(.52+.48*punch))
    rgb *= s.light*(.18+.82*min(1.,f.energy*3))*(1-.81*min(1.,lift*2)**2)*(.88+.16*punch)
