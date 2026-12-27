"""Unconscious. The brass grip creeps up the right post, caught by each
bass growl. A railway green lamp burns above it while tunnel ribs stream by.
The grip flies up at the drop, killing the lamp. Four brake shoes bite and
showers of filings rip along the floor. A second emergency stop sends the
sparks up both windscreens and restarts the train in reverse."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Unconscious", "artist": "State of Mind, Black Sun Empire", "bpm": 174.0, "seconds": 292}
SWATCHES = {"clear": "#28fa54", "iron": "#157740", "brass": "#ffac29",
            "grind": "#ff5104", "spark": "#fff276"}
KNOBS = {"speed": Knob(1,.35,1.8), "friction": Knob(1,.38,1.65)}
PADS = {"brake": Pad("fire","spark"), "grip": Pad("hold","clear")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    lane = np.zeros(cube.n,np.float32)
    for run in cube.runs:
        lane[run] = cube.rng.random()
    filings = cube.rng.random(cube.n).astype(np.float32)
    posts = np.flatnonzero(cube.posts)
    track = np.flatnonzero(cube.rails & (y<0))
    roof = np.flatnonzero(cube.rails & (y>0))
    cross = abs(x)<abs(z)
    # Track progress is positive towards the audience, splitting left
    # and right underneath the driver. Each rail has its own hot streaks.
    road = np.where(cross,1-abs(x)*2,z)
    return dict(hero=Hero("bass",50,238), score=Score(), time=0., travel=0., grip=-.35,
                k=9.,clank=9.,release=99.,start=0,slip=0.,stop=0,low=0.,catch=9.,side=0,
                posts=(posts,y[posts],x[posts]>0,z[posts]>0,lane[posts],filings[posts]),
                track=(track,road[track],cross[track],x[track]>0,z[track],lane[track],filings[track]),
                roof=(roof,road[roof],cross[roof],z[roof],x[roof],lane[roof]),
                lamp=np.flatnonzero(cube.corners & (x>0)&(z>0)&(y>0)),
                shoes=np.flatnonzero(cube.corners & (y<0)&cube.diagonals),
                flange=np.flatnonzero(cube.corners & (y<0)&~cube.diagonals))


def add(rgb,i,col,w):
    j = np.flatnonzero(w>.007)
    rgb[i[j]] += col*w[j,None]


def strips(p,r):
    return np.clip((r-abs(p-np.rint(p)))*24+.5,0,1)


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("bass",50,238),grip=-.35,k=9.,clank=9.,release=99.,
                  stop=0,slip=0.,start=0,catch=9.,low=0.,travel=0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    st["time"] += b
    st["release"] += b
    st["catch"] += b
    if s.drop:
        st.update(start=e.beats,stop=s.drops)
        if f.track and getattr(f.track,"phrases",None):
            st["stop"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.2) or s.drops
    if s.drop or f.pad["brake"].pressed:
        st["release"] = 0.
    rev = st["stop"]>=2
    n = e.beats-st["start"]
    swap,answer,act = n//8%2,n//16%2,(n//32+rev)%4
    age = st["release"]
    stop = max(0.,min(1.,(10-age)*.65))
    holding = f.pad["grip"].held
    brake = 0. if holding else max(stop, min(1.,s.storm*1.35) if s.drops and s.calm<4 else 0.)
    go = max(stop,s.drive)
    st["k"] = 0. if e.kick or s.drop else st["k"]+b
    st["clank"] = 0. if e.snap else st["clank"]+b
    if e.snap:
        st["side"] ^= 1
    k,a = st["k"],st["clank"]
    st["low"] += (min(1.,e.rumble)-st["low"])*(1-np.exp(-b/.115))
    low = st["low"]
    # Run away, lock the wheels for one beat, then jerk into motion.
    speed = (1-.95*np.clip((age-3)/3,0,1)*np.clip(8-age,0,1))
    st["travel"] += b*f.knob["speed"]*speed*(.12+.49*go+.23*low+.27*e.lift)*(-1 if rev else 1)
    travel = st["travel"]
    if h.note or holding:
        st["catch"] = 0.
        st["slip"] = min(.85,st["slip"]*.46+.23*h.pitch)
    st["slip"] = min(.93,st["slip"]+b*(.05+.18*e.lift))
    target = -.46 if holding else .57 if stop else -.49+st["slip"]+.22*e.lift
    st["grip"] += (target-st["grip"])*(1-np.exp(-b/(.12 if stop or target<st["grip"] else .38)))
    grip = st["grip"]
    bite = max(h.level,np.exp(-st["catch"]/.43))
    thud = max(0.,1-k/.94)
    # Cutting lights and tunnel ribs. Snare striking the roof advances
    # the joint down alternate posts. The other side answers after 16.
    i,r,across,z,x,lane = st["roof"]
    arch = strips(r*(1.26+.37*answer)-travel+lane*.09,.078+.034*low)
    add(rgb,i,c["iron"],arch*(.49+.41*go)*np.where(across & (z<0),.11,1.))
    strike = abs((abs(x) if swap else x*(-1 if st["side"] else 1))-(1-2.2*a))
    add(rgb,i,c["spark"],(strike<.27)*across*(z>0)*max(0.,1-a*.92)*(.56+.44*go))
    i,y,right,front,lane,grain = st["posts"]
    way = np.where(right,-1.,1.) if answer else 1.
    ribs = strips((1.25+act*.23)*y*way+travel*.68+lane*.11,.092+.03*low)
    window = np.where(front,1.,.14+.31*answer)*np.where(right & front,.12,1.)
    add(rgb,i,c["clear"],ribs*window*(.27+.42*go)*(1-.78*brake))
    clank = abs(y-.88+1.96*a)
    add(rgb,i,c["brass"] if brake>.5 else c["clear"],
        (clank<.24)*max(0.,1-a)*np.where(right==st["side"],1.,.42)*(.34+.66*go))
    # The flying sparks die under gravity, with a new spray on every kick.
    friction = f.knob["friction"]
    height = .2+(.45+low*.45)*brake+.45*stop*rev
    rise = max(0.,1-(1-1.32*min(1.52,k))**2)
    hot = np.clip((height*rise-y-.85+.38*lane)*4,0,1)
    add(rgb,i,c["grind"],hot*front*(.19+.56*brake)*friction*(.54+.46*(grain>.38)))
    spit = strips(2.2*y-1.65*travel+lane*2,.15)
    add(rgb,i,c["spark"],hot*spit*(grain<.73)*brake*friction)
    # The kick sends two steel shoes into the middle of the front track.
    # Bass pressure controls the length of contact, then sparks tear free.
    i,r,across,right,z,lane,grain = st["track"]
    near = np.where(across & (z<0),.13+.4*stop,1.)
    toe = -.76+1.62*min(1.,1.65*k)
    if swap:
        toe = -toe
    shoe = abs(r-toe)<(.15+.28*low+.15*stop)
    add(rgb,i,c["brass"],shoe*near*(.22+.66*go)*(.58+.42*thud)*max(0.,min(1.,(1.12-k)*5)))
    rail = strips(r*(1.6+.5*answer)-travel+lane*.26,.071+.038*low)
    add(rgb,i,c["iron"],rail*(.55+.39*go)*(1-brake))
    if brake>.03:
        skid = np.where(right,1.,-1.) if act in (1,3) else 1.
        heat = strips(.81*r-skid*travel*.58+lane*.37,.104+.048*bite+.05*stop)
        grit = strips(2.26*r-travel*1.91+lane*2+grain*.18,.135)
        add(rgb,i,c["grind"],heat*near*brake*(.65+.35*low)*friction)
        add(rgb,i,c["spark"],grit*near*brake*(grain<.70)*(.54+.49*thud)*friction)
    rgb[st["shoes"]] += c["grind"]*(.095+.78*brake)*(.3+.7*bite)
    rgb[st["flange"]] += c["brass"]*(.42*stop+.26*thud*go)
    rgb *= s.light*(.22+.78*min(1.,max(0.,s.togo/8)))
    # Punch a clean hole in the passing scenery for the handle and catch.
    i,y,right,front,lane,grain = st["posts"]
    cab = front & (right | (rev & (brake>.5)))
    d = np.where(right,y,-y)-grip
    rgb[i[cab & (abs(d)<.40)]] *= .055
    add(rgb,i,c["brass"],cab*(abs(d)<.158)*s.hero_light*(.75+.32*bite))
    add(rgb,i,c["spark"],cab*((abs(d)<.055)|(abs(d+.24)<.034))*s.hero_light*(.5+.65*bite))
    rgb[st["lamp"]] += (c["clear"]*(1-brake)*(.42+.46*bite)+c["brass"]*stop*.68)*s.hero_light
    rgb *= min(1.,.22+3*f.energy)
