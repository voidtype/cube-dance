"""Troglodyte VIP. Firelight animates an ochre mammoth on the cave wall.
Growls carve the ivory longer, each snare strikes flint off its back. At the
drop four feet crush the hearth. Only two tusks swing out into the dark.
The next charge hooks them up over the brow. Later a herd comes through
in broken strides, leaving the old red drawing behind on the rock.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Troglodyte VIP", "artist": "Culture Shock", "bpm": 174.0, "seconds": 300}
SWATCHES = {"ivory": "#ffda85", "tip": "#fff5dc", "ochre": "#ff8400",
            "rust": "#c12a04", "soot": "#771200"}
KNOBS = {"curl": Knob(1., .55, 1.38), "stride": Knob(1., .4, 1.7)}
PADS = {"charge": Pad("fire", "ivory"), "flint": Pad("hold", "ochre")}


def setup(cube):
    x,y,z = cube.xyz.T/1.3
    cross = cube.rails & (abs(x)<abs(z))
    wall = np.flatnonzero((cube.posts | cross | cube.corners) & (z>0))
    other = np.flatnonzero((cube.posts | cross | cube.corners) & (z<0))
    # Two paths begin at the centre of the brow and meet again at the hearth.
    u = np.where(cross, np.where(y>0, abs(x), 4-abs(x)), 2-y)
    u[cube.corners] = np.where(y[cube.corners]>0, 1., 3.)
    # Cut the taper across strips, leaving one bright cutting edge.
    ranks = np.zeros(cube.n, np.float32)
    for run in cube.runs:
        ranks[run] = cube.rng.uniform(.08,.89)
    ranks[cube.corners] = np.where(cube.diagonals[cube.corners], .19, .7)
    def surface(i):
        return i,u[i],np.sign(x[i]),ranks[i],cube.rng.random(len(i)).astype(np.float32)
    rails = np.flatnonzero(cube.rails & ~cross)
    return dict(hero=Hero("bass", 72, 265), score=Score(), wall=surface(wall),
                far=surface(other), rails=rails, high=y[rails]>0, z=z[rails], side=np.sign(x[rails]),
                dust=cube.rng.random(len(rails)).astype(np.float32), gait=0., growl=9.,
                which=1, foot=1, stamp=9., spark=9., age=99., start=0, charge=0,
                low=0., pitch=.3, length=0., clock=0.)


def mark(rgb, i, colour, v):
    j = np.flatnonzero(v>.012)
    rgb[i[j]] += v[j,None]*colour


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("bass",72,265), gait=0., growl=9., stamp=9., spark=9.,
                  age=99., start=0, charge=0, low=0., length=0., clock=0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    st["clock"] += dt
    if s.drop or f.pad["charge"].pressed:
        st.update(age=0., start=e.beats, gait=0., charge=st["charge"]+1)
        if s.drop and f.track and f.track.phrase:
            pp = f.track.phrases
            st["charge"] = max(s.drops, sum(p.kind=="chorus" and (n==0 or pp[n-1].kind!="chorus")
                       for n,p in enumerate(pp) if p.time <= (f.track.elapsed or 0)+.3*s.span))
    else:
        st["age"] += dt
    age, n, turn = st["age"], e.beats-st["start"], st["charge"]
    rush = min(1.,max(0.,(11-age)/3))
    live = max(s.drive,rush)
    walking = rush>0 or (s.drops and s.storm>.61 and s.calm<4)
    act = (s.scene+max(0,turn-1))%4
    st["stamp"] = 0. if e.kick or age==0 else st["stamp"]+dt
    st["spark"] = 0. if e.snap or f.pad["flint"].pressed else st["spark"]+dt
    if e.kick:
        st["foot"] *= -1
    st["growl"] += dt
    # A change in the growl's formant can articulate a second hit on a
    # sustained bass note. Lock that pitch to the swinging pair until the next.
    if h.note or (h.on and abs(h.pitch-st["pitch"])>.19 and st["growl"]>.32) or age==0:
        st.update(which=-st["which"], pitch=h.pitch, growl=0.,
                  length=min(1.,st["length"]+.085))
    st["length"] *= np.exp(-dt/(8 if s.calm>4 else 72))
    low = min(1.,max(e.rumble*1.24,h.level))
    st["low"] += (low-st["low"])*(1-np.exp(-dt/.14))
    low = st["low"]
    note = np.exp(-st["growl"]/.52)
    k,a = st["stamp"],st["spark"]
    t = st["clock"]
    st["gait"] += dt*f.knob["stride"]*(.34+.4*live+.37*low)*(-1 if n//16%2 else 1)
    lean = np.sin(st["gait"])*(.21+.31*live) + st["which"]*.32*note
    shove = min(1.,a*1.8)
    heat = max(float(f.pad["flint"].held),max(0.,1.-a/1.25))
    # Front-to-back rails are the cave ceiling and floor. A blow dislodges
    # a shower of cinders. Hooves leave an expanding black print in the sparks.
    j,z,up = st["rails"],st["z"],st["high"]
    side = st["side"]
    grain = st["dust"]
    stride = (side==st["foot"]) ^ (z<0)
    fall = abs(z-(.84-1.68*shove)*side)
    chip = up & (fall<.33) & (grain>.15)
    mark(rgb,j,c["ochre"],chip*heat*(.38+.61*live))
    split = abs(z-.24*np.sin(t*.6)) < .21+.31*low
    ash = (grain<.40+.27*np.sin(12*z+t*3.3)) & (split & ~up)
    mark(rgb,j,c["rust"],ash*(.45+.42*live+.27*rush))
    prints = (~up) & (abs(abs(z)-(.8-.65*min(k,1.)))<.28+.11*low)
    mark(rgb,j,c["ochre"],prints*(stride | (age<2))*max(0.,1.-k*.8)*live)
    if walking:
        # The ceiling is combed by the bristles on the animal's back.
        hide = up & (z>-.3) & (np.sin(z*(12+4*(n//8%2))+side*st["gait"]*3)>.58)
        mark(rgb,j,c["rust"],hide*(.54+.47*low))
    # Behind the drawing is its shadow. In the charge it lags half a stride.
    for far, (i,u,side,lane,grain) in enumerate((st["wall"],st["far"])):
        weight = .52 if far else 1.
        stomp = (side==st["foot"]*(-1 if far else 1)) | (age<1.4)
        foot = abs(u-(2.85-.57*min(1.,k))) < .21+.21*low
        mark(rgb,i,c["rust"],foot*stomp*live*max(0.,1.-k*.68)*weight*1.33)
        if far:
            if rush and turn%2==0:
                # On the return charge a second pair bursts through the roof.
                ghost = abs(u-(1.08+side*.55*lean+.34*np.sin(st["gait"])))<.48
                mark(rgb,i,c["ochre"],ghost*rush*.86)
            continue
        # Soot breaks up the old brush marks. The crack travels from centre
        # to shoulder on the snare, then runs inward in the answering bars.
        brow = u if n//8%2==0 else 1.36-u
        fault = (u<1.47) & (abs(brow-1.21*shove)<.36)
        bristle = (np.sin(16*u+side*.97+2.4*st["gait"])>-.19) & (u<.92)
        mark(rgb,i,c["ochre"],fault*heat*weight*(.61+.44*live))
        mark(rgb,i,c["rust"],bristle*(not walking)*weight*(.54+.47*low))
        if not walking:
            hearth = 3.81-.13*e.thump-.11*heat
            fire = (u>hearth) & (grain<.8+.19*np.sin(21*u-6*t))
            mark(rgb,i,c["ochre"],fire*weight*(.78+.35*note))
            mark(rgb,i,c["tip"],(u>3.85)*fire*weight*(.38+.31*e.air))
            sketch = ((u<.99+.24*side*lean) & (lane<.32)) | ((u>1.41) & (u<2.81) & (lane<.32))
            mark(rgb,i,c["soot"],sketch*(grain>.17)*weight*(.64+.38*low))
        else:
            # Fire snuffed out. A crescent of crushed embers escapes along
            # the floor, splitting at the second and fourth charges.
            centre = 3.09+.84*min(1.,k*1.4)
            coal = abs(u-centre)<.14+.06*low
            if turn%2==0:
                coal |= abs(u-(7.07-centre))<.15
            mark(rgb,i,c["rust"],coal*weight*(.53+.68*low))
    shade = .19+.81*min(1.,max(0.,s.togo/8))
    rgb *= s.light*shade
    # Tusks curl down and in, one foreshortened. The new growl accents
    # one cutting edge. In the charge both tips scoop through the corners.
    i,u,side,lane,grain = st["wall"]
    if walking and turn%2==0:
        u = 4-u
    root = 1.49+side*lean+.12*np.sin(t*1.65)
    reach = .31+.33*st["length"]+.2*note+.13*low
    if walking:
        root = 1.58+side*lean+.26*np.sin(st["gait"]*2)
        if act in (2,3):
            root += .44*np.cos(side*1.1+st["gait"]*1.86)
        reach = .91+.42*low+.36*rush+.31*note
    reach = np.minimum(3.88-root, reach*f.knob["curl"]+.08)
    along = (u-root)/np.maximum(.18,reach)
    ivory = (along>0) & (along<1) & (lane<.94-.66*along+(.33 if turn%2==0 else .08)*rush)
    if walking and act>=2 and age>=8:
        ivory &= (abs(along-.31)>.58) & (abs(along-.55)>.026)
    bright = (.43+.25*live+.17*rush+.26*note*(side==st["which"]))
    rgb[i[ivory]] = 0.
    mark(rgb,i,c["ivory"], ivory*bright*s.hero_light)
    tip = (abs(along-1)<.074+.038*st["pitch"])
    mark(rgb,i,c["tip"], tip*(.61+.54*note)*s.hero_light)
    rgb *= .55+.45*shade
    np.minimum(rgb,np.array([1.,.61,.51],np.float32),out=rgb)
    rgb *= min(1.,.14+f.energy*3)
