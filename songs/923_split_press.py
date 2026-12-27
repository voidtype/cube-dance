"""Dead Limit, rebuilt with a split hydraulic ram. Two black jaws shear past
each other, clicking down over cyan pellets to a red safety line. The kick
drives a piston, the snare slings the locking bolt, and each bass attack opens
a nozzle at the outer edge. At the first drop the crushed charge races up both
outside posts and curls over the roof. The second press works sideways, four
jaws meeting in the centre and spraying back towards all four corners."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Dead Limit (Noisia's 'Outer Edges' Remix)", "artist": "Noisia/The Upbeats", "bpm": 172.0, "seconds": 263}
SWATCHES = {"limit": "#ff0019", "metal": "#008ca8", "arc": "#00e9ff", "hot": "#d2ffff", "hose": "#8e0015"}
KNOBS = {"stroke": Knob(1., .5, 1.25), "nozzle": Knob(1., .55, 1.55)}
PADS = {"squirt": Pad("fire", "arc"), "clamp": Pad("hold", "limit")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    front = z>.75
    face = cube.edges & front & (cube.posts | (abs(x)<.77))
    # Route from the centre of the footplate, up the two outside edges,
    # then inwards along the lintel. The corner couplings are separate.
    across = cube.rails & (abs(x)<.77)
    out = np.where(cube.posts, 1.54+y, np.where(y<0,abs(x),3.08-abs(x)))
    return dict(score=Score(), hero=Hero("bass",43,245), x=x, y=y, z=z,
                front=front, face=face, outer=(z>.95), posts=cube.posts,
                across=across, pipes=cube.rails & ~across, out=out,
                rim=cube.corners & ~cube.diagonals, cross=cube.diagonals,
                time=0., start=0, drop=0, kick=9., snap=9., spit=9., side=1,
                cut=1, jaw=np.array([.7,.7],np.float32), pressure=0., flow=0., pitch=0.)


def render(f,rgb):
    st,c = f.state, f.colour
    if f.discontinuity:
        st.update(hero=Hero("bass",43,245), start=0, drop=0, kick=9., snap=9.,
                  spit=9., side=1, pressure=0., flow=0., time=0.)
        st["jaw"][:] = .7
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        st.update(start=e.beats,drop=s.drops,flow=0.)
        if f.track and f.track.phrase:
            st["drop"] = max(s.drops,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                         for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)))
    st["time"] += b
    n = e.beats-st["start"]
    fan = min(1.,max(0.,(10-s.since)/2))
    drive = max(s.drive,fan)
    blown = st["drop"]>0 and (s.since<20 or s.storm>.63)
    double = blown and st["drop"]>=2
    flip, swap = n//8%2, n//16%2
    horizontal = (double and s.scene%2==0) or (not blown and s.scene%4==3)
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["snap"] = 0. if e.snap else st["snap"]+b
    if e.snap:
        st["cut"] *= -1
    st["spit"] += b
    if h.note or s.drop or f.pad["squirt"].pressed or (h.on and abs(h.pitch-st["pitch"])>.19 and st["spit"]>.24):
        st.update(spit=0., side=-st["side"], pitch=h.pitch)
    k,a,jet = st["kick"],st["snap"],st["spit"]
    weight = max(h.level, .75*e.rumble)
    st["pressure"] += (weight-st["pressure"])*(1-np.exp(-b/(.065 if weight>st["pressure"] else .24)))
    pressure = st["pressure"]
    st["flow"] += b*(.47+1.85*pressure)
    # Independent return springs. During the last eight beats both teeth
    # line up and the remaining charge is squeezed against the red datum.
    lift = max(0.,1-s.togo/32)
    travel = f.knob["stroke"]
    for j in range(2):
        late = .26 if j==flip else 0.
        tooth = ((n//2 + j*(3 if swap else 5))%16)/16
        strike = max(0., 1-abs(k-.12-late)*1.42)
        closed = max(lift, .58*tooth+.4*strike*drive)
        if blown:
            closed = max(fan*max(0.,1-s.since*.44), .16+.84*strike, .28*pressure)
        if f.pad["clamp"].held:
            closed = 1.
        goal = .72-1.42*min(1.,travel*closed)
        st["jaw"][j] += (goal-st["jaw"][j])*(1-np.exp(-b/(.055 if goal<st["jaw"][j] else .32)))
    x,y,z = st["x"],st["y"],st["z"]
    front,face = st["front"],st["face"]
    u,v = (x,y) if horizontal else (y,x)
    beam = st["across"] if horizontal else st["posts"]
    other = st["posts"] if horizontal else st["across"]
    head = np.where(v>0,*st["jaw"])
    pos = 2*abs(u)-.77 if double else u
    below = (head-pos)/np.maximum(.08,head+.77)
    # Densely packed pellets have a dark gap between each pair.
    teeth = 4.5*below+.09*st["flow"]+.17*(abs(v)>.91)
    chips = (below>0) & (abs(teeth-np.rint(teeth))<.19+.065*pressure)
    def add(mask,name,level):
        i = np.flatnonzero(mask)
        rgb[i] += c[name]*level
    add(beam & chips & (front | ((v>0)==bool(flip))), "metal", .45+.52*drive)
    add(beam & (abs(head-pos)<.092), "limit", 1.1)
    add(beam & (abs(head-pos-.108)<.032), "hot", .9)
    add(beam & (pos<-.625) & front, "limit", .9)
    add(st["rim"] & front & (u<0) & st["outer"], "limit", .72+.28*pressure)
    # The kick folds a pair of red pressure waves down the hoses.
    hose = st["pipes"]
    phase = .85-1.65*k
    add(hose & (abs(z-phase)<.21), "limit", drive)
    add(hose & (abs(z+.6-.87*pressure)<.18) & (u<0), "hose", .9)
    if k<1.1:
        add(beam & (abs(pos-phase)<.19) & front, "limit", drive)
    # Snare unlocks a bolt on the other axis. On alternate phrases both
    # ends fly outwards, leaving the middle black.
    if a<1.1:
        shear = abs(v)*2 if swap else v*st["cut"]+.77
        add(other & (abs(shear-1.64*a)<.275), "arc", drive)
        add(st["cross"] & front & ((v*st["cut"])>0), "limit", drive*e.crack)
    if fan:
        coupling = (x*y>0)==bool(st["cut"]>0)
        add(st["cross"] & front & (coupling | (not double)), "arc", fan)
        add(st["rim"] & front & ~st["outer"] & (u<0), "limit", fan)
        add(hose & (abs(z)>.35) & (u<0 if not double else v>0), "metal", fan)
    rgb *= s.light*(.22+.78*max(0.,min(1.,s.togo/8)))*(1-.22*h.shine)
    # The growl is the jet. Its envelope sets the reach and each attack
    # launches a separate white tip which overtakes the red liquid.
    if double:
        out = np.where(beam,abs(u),1.54-abs(v))
    else:
        out = st["out"]
    length = (.25+pressure*(1.25+.55*h.pitch))*(1.45 if blown else .78)
    length = max(length,fan*(1.54 if double else 2.68))
    if fan and double:
        # Each downstroke sends two short jets towards the corner couplings.
        length = .55+.74*min(1.,k*1.62)+.18*pressure
    length *= f.knob["nozzle"]
    focus = face & ((x*st["side"]>0) | (y<0) | (fan>.1) | (double and flip==1))
    trail = out*(2.35 if flip else 1.74)-st["flow"]
    liquid = focus & (out<length) & (abs(trail-np.rint(trail))<.32)
    add(liquid, "limit", s.hero_light*(.62+.57*pressure))
    add(focus & (abs(out-length)<.107), "hot", s.hero_light)
    if jet<1.6:
        pulse = (1.67 if double else 3.24)*(1-np.exp(-jet/.6))
        add(face & (abs(out-pulse)<.18), "arc", s.hero_light*min(1.,1.6-jet))
        add(focus & (abs(out-pulse)<.08), "hot", s.hero_light)
    if fan:
        if double:
            # Hold a black slot between the jaws. Arc tips mark the cut edges.
            slot = .13+.31*(1-min(1.,k))+.09*h.pitch
            rgb[face & beam & (abs(u)<slot)] *= .015
            add(face & beam & (abs(abs(u)-slot-.07)<.07), "hot", fan)
            add(face & other & (abs(v)<.34) & st["outer"], "limit", fan)
        else:
            # Keep the red liquid on the outer chord, blue on the return.
            add(face & (out<length) & ~st["outer"] & ~liquid, "arc", .87*fan)
    rgb *= .24+.76*min(1.,f.energy*4)
