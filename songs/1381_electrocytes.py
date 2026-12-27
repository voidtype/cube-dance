"""An electric eel curls round the sill in black water. Every bass attack sends a
packet of yellow sparks down its flank, the kick contracts its muscles and the snare
strikes a branching arc from the jaws. Lead notes reverse the polarity. At the drop
both ends rear up and weld the roof with white fire. On its return the eel hangs
upside down and the discharge forks through the side of the cube."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Impuls - Original Mix", "artist": "Mefjus/Phace", "bpm": 172, "seconds": 295}
SWATCHES = {"bottle": "#008442", "scale": "#24ed48", "charge": "#fafa09",
            "arc": "#f8fff7", "ion": "#9670ff"}


def span(cube, corners):
    """A path with no repeated joints."""
    parts, dist = [], []
    for n,k in enumerate(corners):
        parts.append(cube.corner[k])
        dist.append(n + .18*(cube.xyz01[parts[-1],1]-.5) + .13*(cube.xyz01[parts[-1],0]-.5))
        if n+1==len(corners):
            break
        i,u = cube.route(k,corners[n+1])
        parts.append(i[cube.edges[i]])
        dist.append(n+u[cube.edges[i]])
    return np.concatenate(parts), np.concatenate(dist), len(corners)-1


def setup(cube):
    at = Place(cube)
    # Each posture has a conducting path between the two ends and a stray branch.
    poses = [
        ((0,1,5,4), (0,2,3,7,6,4), (3,1)),
        ((3,1,5,7), (3,7), (7,6,2,3)),
        ((2,3,1,5,7), (2,6,7), (7,3)),
        ((3,1,5,7,6), (3,2,6), (3,7)),
        ((1,3,7,5), (1,5), (1,0,4,5)),
        ((0,1,3,7,5), (0,4,5), (5,1)),
        ((1,3,7,5,4), (1,0,4), (1,5))]
    paths = []
    for body, wire, fork in poses:
        i,u,length = span(cube,body)
        # Thin luminous ridges with a darker space between the rows of scales.
        skin = np.where(cube.diagonals[i],.1,np.where(at.lane[i]<.53,1.,.14))
        paths.append(((i,u,length,skin),span(cube,wire),span(cube,fork)))
    return dict(score=Score(), bass=Hero("bass",40,260), whistle=Hero("lead",325,935),
                paths=paths, corner=cube.corners, lane=at.lane.astype(np.float32), t=0.,
                kick=9., snap=9.,  call=9., head=0, muscle=0, roll=0.,
                pulse=0., pitch=.5, start=0, pose=0, jaw=0., pre=0., armed=False, packs=[])


def add(rgb,i,tone,power):
    k = np.flatnonzero(power>.005)
    bright = power[k].astype(np.float32)
    where = i[k]
    for col in range(3):
        rgb[where,col] += tone[col]*bright


def render(f,rgb):
    st,c = f.state,f.colour
    b,h = st["bass"],st["whistle"]
    s = st["score"].follow(f,b)
    e,dt = s.ear,f.dt/s.span
    h.hear(f.audio,e,f.dt,s.span)
    if f.discontinuity:
        st.update(t=0.,kick=9.,snap=9.,call=9.,start=0,pose=0,packs=[],pulse=0.,armed=False,pre=0.,roll=0.)
    chorus = bool(f.track and f.track.phrase and f.track.phrase.kind=="chorus")
    if st["armed"] and chorus and f.energy>.15:
        st["pre"] = .74
    st["armed"] = 0 <= s.togo < 1
    st["pre"] = max(0.,st["pre"]-dt)
    contact = st["pre"]>0 and s.since>20
    if s.drop:
        st.update(start=e.beats,kick=0.,packs=[],head=s.drops%2)
    st["t"] += dt
    t = st["t"]
    opening = 1. if contact else np.clip((12-s.since)/3,0,1)
    go = max(s.drive,opening)
    alive = min(1.,3.5*f.energy)
    block = (e.beats-st["start"])//8
    invert = s.drops>=2
    scene = s.scene%4
    # The ends lift as soon as the chorus lands, even before the next kick.
    if e.beat or s.drop or contact:
        if opening or s.storm>.61 and go>.45:
            a = ((0,1,2,0),(2,0,1,2),(1,2,0,1),(0,2,0,1))[scene][block%4]
            st["pose"] = (4 if invert or (contact and s.drops) else 1) + (0 if contact else a)
        elif go>.5 and block%4 in (1,3):
            st["pose"] = 2 if block%4==1 else 3
        else:
            st["pose"] = 0
    for key,hit in (("kick",e.kick),("snap",e.snap),("call",h.note)):
        st[key] = 0. if hit else st[key]+dt
    if e.kick:
        st["muscle"] ^= 1
    if h.note:
        st["head"] ^= 1
        st["pitch"] = h.pitch
    if b.note or s.drop:
        st["packs"] = st["packs"][-2:] + [(t,st["head"],1.4+1.9*b.pitch)]
    st["pulse"] += (max(b.level,e.rumble)-st["pulse"])*(1-np.exp(-dt/.17))
    low = st["pulse"]
    st["roll"] += dt*(.4+1.15*low+1.4*b.pitch)*(-1 if block%2 else 1)
    st["jaw"] += (h.level-st["jaw"])*(1-np.exp(-dt/.13))
    (i,u,length,skin),wire,fork = st["paths"][st["pose"]]
    d = length-u if st["head"] else u
    # In the shallows both tips keep sliding in and out of cover.
    retract = .5+.41*np.sin(t*.72)+.15*np.sin(t*1.35)
    hide = (1-go)*retract+.24*(1-opening)*(1-low)
    under = np.clip((np.minimum(u,length-u)-hide)*9+1,0,1)
    pitch = .29-.054*low-.072*e.lift
    flank = (u/pitch+st["roll"]+.19*st["lane"][i])%1
    dark = (flank>.34)*(flank<.80)
    power = (.54+.41*low+.25*opening)*under
    add(rgb,i,c["bottle"],power*skin*(.08+.92*dark))
    # One row of dots becomes several rows as the charge builds.
    ticks = (flank<.102+.074*low)*(st["lane"][i]<.46+.43*go)
    add(rgb,i,c["charge"],ticks*under*(.44+.23*low))
    # A longitudinal contraction, followed by a weaker knot.
    kick = st["kick"]
    if kick<1.18:
        v = length-u if st["muscle"] else u
        r = v-kick*length+.07
        knot = np.maximum(np.clip((.26-np.abs(r))*13,0,1),
                          np.clip((.16-np.abs(r+.67))*16,0,1)*.63)
        add(rgb,i,c["scale"],knot*(.36+.36*go)*(1-.51*kick))
    charge = np.zeros_like(u)
    for born,reverse,speed in st["packs"]:
        v = length-u if reverse else u
        trail = (t-born)*speed-v
        band = np.clip((.17-np.abs(trail))*13,0,1)
        charge = np.maximum(charge,band*(.38+.62*(flank<.64)))
    add(rgb,i,c["charge"],charge*(.41+.29*low))
    # The snare chooses a new serrated route over the insulators. The secondary
    # fork runs backwards, only at full power or on the answer in each pair.
    for j,(idx,r,long) in enumerate((wire,fork)):
        if j and not (opening or go>.53 and block%2):
            continue
        q = r/long
        if st["head"] ^ j:
            q = 1-q
        age = st["snap"]-.12*j
        serration = (q*9+st["lane"][idx]*.8+.25*np.sin(11*t))%1
        if 0<=age<1.12:
            cut = np.clip((age*2.25+.19-q)*9,0,1)*np.clip((q+.43-age)*6,0,1)
            broken = .057+.943*(serration<.43)
            add(rgb,idx,c["ion"],cut*broken*(.42+.54*go)*(1-.63*age))
        if opening:
            flow = (q+.29*t)%1
            add(rgb,idx,c["ion"],opening*(.067+.55*(flow<.43)))
            add(rgb,idx,c["arc"],opening*(serration<.47)*(flow<.63)*(.73-.27*j))
    rgb *= alive*(1-.19*h.shine)*(1. if contact else s.light*min(1.,.15+.1*max(0.,s.togo)))
    # A note switches ends instantly. A white jaw is followed by yellow gill marks.
    new = max(h.level,1-3*st["call"])
    jaw = .125+.15*st["jaw"]+.093*go
    centre = hide+.06+.23*st["pitch"]*(1-opening)
    # On the bent paths the tip disappears down a side beam. Keep the
    # bright gills at the front joint where the crowd can see the change.
    pose = st["pose"]
    hidden = (pose in (2,5) and not st["head"]) or (pose in (3,6) and st["head"])
    if hidden or pose==0:
        centre = 1+.21*st["pitch"]
    head = np.abs(d-centre)
    add(rgb,i,c["arc"],np.clip((jaw-head)*17,0,1)*(.40+.34*new)*(1. if contact else s.hero_light)*alive)
    gill = np.abs(d-centre-jaw-.11)
    add(rgb,i,c["charge"],(gill<.065)*(.64+.31*new)*s.hero_light*alive)
    if opening:
        add(rgb,i,c["arc"],(length-d<.32)*opening*.8*alive)
    rgb[st["corner"]] *= .72
    np.minimum(rgb,.83,out=rgb)
