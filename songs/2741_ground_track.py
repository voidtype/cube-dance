"""Satellite Type 2. One cold beacon goes over the roof, dives under the
horizon, then climbs the far side. Its ground track stays on the front map.
Every high tone fixes a new latitude. Bass bends the grid and a snare sends
a ranging pulse from the opposite station. At the drop a day's worth of
crossing tracks appears in seconds. An amber satellite flies retrograde,
and on the last pass they trade orbits and leave only the slow map behind."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Satellite Type 2", "artist":"Commix", "bpm":174.0, "seconds":336}
SWATCHES = {"track":"#00bcf5","sea":"#0048ad","beacon":"#acffff","sun":"#ff8708","glint":"#ffe5a3"}
KNOBS = {"orbit":Knob(1,.35,2.2),"incline":Knob(1,.42,1.38)}
PADS = {"echo":Pad("fire","beacon"),"retrograde":Pad("toggle","sun")}


def circuit(cube,seq):
    # Linear distance along each pass. Collapse the many crossed pieces
    # at a node to its actual location in the orbit.
    idx,at = [],[]
    for n,a in enumerate(seq):
        j,u = cube.route(a,seq[(n+1)%len(seq)])
        mask = cube.edges[j]
        idx.extend((j[mask],cube.corner[a]))
        at.extend((n+u[mask],np.full(len(cube.corner[a]),n,np.float32)))
    return np.concatenate(idx),np.concatenate(at).astype(np.float32)


def setup(cube):
    x,y,z = cube.xyz.T/1.3
    post = np.flatnonzero(cube.posts)
    flat = np.where(abs(x)<abs(z),x,z)
    # Coordinates in the map. A layer of the truss closer to the viewer
    # intersects a sloping line at a different height.
    angle = np.arctan2(x[post],z[post])
    offset = abs(x[post])-.915+.62*(abs(z[post])-.915)
    return dict(score=Score(), tone=Hero("lead",265,670),
                path=circuit(cube,(3,7,5,4,6,2,0,1)), map=circuit(cube,(3,7,5,1)),
                p=post,y=y[post],near=z[post]>0,side=np.sign(x[post]),angle=angle,offset=offset,
                flat=flat,z=z,top=np.flatnonzero(cube.rails & (y>0)),
                base=np.flatnonzero(cube.rails & (y<0)),lace=np.flatnonzero(cube.diagonals & (z>0)),
                x=x,up=y>0,orbit=0.,phase=0.,t=0.,ping=9.,pitch=.48,echo=9.,kick=9.,
                start=0,station=1,low=0.,second=False,fix=0.,boost=0.)


def put(rgb,i,c,a):
    k = np.flatnonzero(a>.01)
    j,w = i[k],a[k]
    for channel in range(3):
        rgb[j,channel] += c[channel]*w


def pass_over(rgb,path,pos,length,way,trail,colour,hot,power):
    i,u = path
    gap = way*(pos-u)+.072
    d = gap-length*np.floor(gap/length)
    tail = np.clip(1-d/trail,0,1)
    put(rgb,i,colour,tail*(.46+.46*tail)*power)
    put(rgb,i,hot,(d<.158)*power)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(tone=Hero("lead",265,670),orbit=0.,phase=0.,t=0.,ping=9.,echo=9.,
                 pitch=.48,kick=9.,start=0,low=0.,second=False,fix=0.,boost=0.)
    h = v["tone"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        later = s.drops>1
        if f.track and f.track.elapsed is not None and f.track.phrases:
            later |= any(p.kind=="chorus" and p.time<f.track.elapsed-16*s.span for p in f.track.phrases)
        v.update(start=e.beats,orbit=0.,phase=0.,t=0.,second=later,boost=0.)
    v["t"] += b
    t,n = v["t"],e.beats-v["start"]
    sign = -1 if v["second"] else 1
    swap,flip = n//8%2,n//16%2
    frame = (s.scene+int(v["second"]))%4
    burst = min(1.,max(0.,(13-s.since)/4))
    drive = max(burst,s.drive)
    woven = max(burst,s.storm if s.drops else 0.)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["echo"] = 0. if e.snap or f.pad["echo"].pressed else v["echo"]+b
    if v["echo"]==0:
        v["station"] *= -1
    v["ping"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.145 and v["ping"]>.22):
        v.update(ping=0.,pitch=h.pitch)
        v["boost"] += .075+.2*h.pitch
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.16))
    low,k,snap = v["low"],v["kick"],v["echo"]
    # The orbit advances continuously. Extra velocity from each note
    # is spent in a short arc, so repeated tones are separate burns.
    burn = v["boost"]*(1-np.exp(-b/.15))
    v["boost"] -= burn
    v["orbit"] += (b*(.19+.24*drive+.61*burst)+burn)*f.knob["orbit"]
    v["phase"] += b*(.053+.08*low+.45*burst)
    q,theta = v["orbit"],v["phase"]
    v["fix"] += ((1.37*v["pitch"]-.69)-v["fix"])*(1-np.exp(-b/.085))
    ping = max(np.exp(-v["ping"]/.38),h.level)
    # Ground tracks at different longitudes. One rising and one falling
    # strand, meeting in a bead of ice where the two satellites cross.
    i,y = v["p"],v["y"]
    angle = v["angle"]+theta*sign
    lift = .61*np.sin(angle*(1 if frame<2 else 2)) * f.knob["incline"]
    lean = v["offset"]*(1.12+.47*low)
    incline = .27*v["side"]*np.cos(theta*2.6)
    grid = 1.2+.4*flip+.52*woven
    a = (y+lean-lift)*grid
    d = (y-lean+incline+lift)*grid
    east = abs(a-np.rint(a))
    west = abs(d-np.rint(d))
    thick = .067+.06*low
    face = np.where(v["near"],1.,.37*burst)
    warp = (east<thick)*face*(.43+.45*drive)
    count = min(1.,.18+.44*s.since) if s.since<3 else 1.
    weft = (west<.103+.035*low)*face*(.8*woven*count)
    put(rgb,i,c["track"],warp)
    put(rgb,i,c["sun"] if v["second"] else c["track"],weft)
    put(rgb,i,c["beacon"],np.minimum(warp,weft)*.85)
    # Bass draws a deep blue wave under the map. A kick launches two
    # ranging fronts down the floor rails, separated by a dark trough.
    i = v["base"]
    x,z = v["flat"][i],v["z"][i]
    wave = .47*np.cos(theta*3.7+np.sign(x)*1.4)
    bands = abs(x-wave)
    foot = np.where(z>.72,1.,np.where(z>-.79,.63*(z>-.14),.27*burst))
    put(rgb,i,c["sea"],(bands<.095+.33*low)*foot*(.44+.56*drive))
    radius = abs(x) if not flip else 1-abs(x)
    gap = radius-1.36*k
    put(rgb,i,c["track"],(abs(gap)<.16)*foot*drive)
    put(rgb,i,c["beacon"],(abs(gap+.32)<.055)*foot*drive)
    # Return echoes from the upper tracking stations. Hats pick out
    # paired short ticks on either side of the moving signal.
    i = v["top"]
    x,z = v["flat"][i],v["z"][i]
    dist = x*v["station"]+1
    lag = 2.14*snap-dist
    top = np.where(z>.65,1.,.59*(z>-.18))
    put(rgb,i,c["track"],(abs(lag)<.36)*top*(.27+.73*drive))
    put(rgb,i,c["beacon"],(abs(lag-.42)<.063)*top)
    ticks = abs(abs(lag)-.62)
    put(rgb,i,c["beacon"],(ticks<.09)*top*min(1.,e.air*2.35))
    if woven>.2:
        i = v["lace"]
        gate = (v["x"][i]>0) ^ v["up"][i] ^ bool(swap)
        put(rgb,i,c["sun"],gate*woven*(.51+.44*e.crack))
        put(rgb,i,c["track"],(~gate)*woven*(.53+.4*low))
    rgb *= s.light*(.13+.87*min(1.,max(0.,s.togo/8)))*(1-.23*h.shine)
    # The point and its projection. In the break they coast together.
    # On the last drop the amber point takes the long orbit instead.
    sky,ground = (("sun","glint"),("track","beacon")) if v["second"] else (("track","beacon"),("sun","glint"))
    strength = s.hero_light*(.74+.34*ping)*(.2+.8*min(1.,max(0.,s.togo/5)))
    pos = sign*q
    pass_over(rgb,v["path"],pos,8,sign,.68+.28*drive,c[sky[0]],c[sky[1]],strength)
    pass_over(rgb,v["map"],pos*.71+.26*np.sin(theta),4,sign,.47+.23*low,c[sky[0]],c[sky[1]],strength)
    partner = max(woven if s.drops and woven>.32 else 0.,float(f.pad["retrograde"].active))
    if partner>.18:
        pass_over(rgb,v["map"],2.-pos*.91,4,-sign,.68+.26*burst,c[ground[0]],c[ground[1]],partner*s.hero_light)
    i = v["p"]
    target = v["fix"]*(v["side"] if swap else 1.)
    cross = abs(y-target)
    put(rgb,i,c["beacon"],(cross<.064+.128*ping)*ping*v["near"]*s.hero_light)
    rgb *= min(1.,.16+3.4*f.energy)
