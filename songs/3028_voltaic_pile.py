"""Tom's home-made battery. A press squashes stacks of copper and wet violet
felt as the bass bends. Each growl springs a green leak at a different level.
The kick rams the footplate, the snare bites down with a toothed screw.
Four overloads spit luminous brine out of the top, invert the pile, buckle
opposite sides and finally tear both ends loose."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Tom's Battery", "artist": "Frequent/COPYCATT", "bpm": 174.0, "seconds": 303}
SWATCHES = {"copper": "#ff620b", "felt": "#8706fb", "juice": "#92ff00", "salt": "#efffb2"}
KNOBS = {"pressure": Knob(1., .25, 1.45), "leak": Knob(1., .25, 1.65)}
PADS = {"rupture": Pad("fire", "juice"), "invert": Pad("toggle", "felt")}


def setup(cube):
    g = Place(cube)
    p = np.flatnonzero(cube.posts)
    r = np.flatnonzero(~cube.posts)
    flat = np.where(abs(g.x)<abs(g.z),g.x,g.z)
    return dict(score=Score(), hero=Hero("bass",52,238), p=p, r=r,
                y=g.y[p], right=g.x[p]>0, face=g.z[p]>0, lane=g.lane[p].astype(np.float32),
                u=flat[r], top=g.y[r]>0, front=g.z[r]>.68, side=abs(g.x[r])>.74,
                wire=g.lane[r].astype(np.float32), cross=cube.diagonals[r],
                count=0, origin=0, clock=0., press=0., kick=9., snap=9., time=99., note=9.,
                leak=1, row=2, pitch=.5, twist=1, stored=0.)


def cut(x,w):
    return np.clip(.5+32*(w-np.abs(x)),0,1)


def render(f, rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("bass",52,238), time=99., kick=9., snap=9., note=9., count=0,
                 origin=0, press=0., stored=0.)
    h = a["hero"]
    s = a["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        a["count"] = s.drops
        if f.track and f.track.phrase and f.track.phrase.kind=="chorus":
            phrases = f.track.phrases
            a["count"] = sum(p.kind=="chorus" and (i==0 or phrases[i-1].kind!="chorus")
                             for i,p in enumerate(phrases) if p.time<=(f.track.elapsed or 0))
        a["origin"] = e.beats
    if s.drop or f.pad["rupture"].pressed:
        a["time"], a["stored"] = 0., 1.
    age = a["time"]
    a["time"] += dt
    a["clock"] += dt
    a["kick"] = 0. if e.kick or s.drop else a["kick"]+dt
    a["snap"] = 0. if e.snap else a["snap"]+dt
    a["note"] += dt
    if e.snap:
        a["twist"] *= -1
    if h.note or (h.on and abs(h.pitch-a["pitch"])>.145 and a["note"]>.24):
        a.update(note=0., pitch=h.pitch, leak=1-a["leak"], row=(a["row"]+1+int(3*h.pitch))%5)
    a["press"] += (h.level-a["press"])*(1-np.exp(-dt/.16))
    a["stored"] = max(a["stored"]*np.exp(-dt/2.7),a["press"])
    k,sn,t = a["kick"],a["snap"],a["clock"]
    mode = max(0,a["count"]-1)%4
    n = max(0,e.beats-a["origin"])
    act = (n//32+mode)%3
    upside = bool(mode==1 or (mode==2 and n//8%2)) ^ f.pad["invert"].active
    blast = min(1.,max(0.,(10-age)/2))
    priming = min(1.,t/29) if not a["count"] else 1.
    go = max(s.drive*(.34+.66*priming),blast)
    lift = min(1.,max(0.,1-s.togo/12))
    pressure = min(1.,f.knob["pressure"]*(.72*a["press"]+.28*e.rumble+.23*blast))
    # Five disc pairs on each front post. The base rebounds from the ram,
    # while the top responds to the screw. A tilted pile flexes in the middle.
    y = -a["y"] if upside else a["y"]
    face,right = a["face"],a["right"]
    if mode==2 or act==2:
        y = np.where(right,-y,y)
    kick = np.exp(-k/.49)*go
    shift = (right==bool(n//8%2))
    pad = .19*kick+.13*np.exp(-sn/.32)*go
    pitch = .337-.094*pressure-.043*lift-.035*pad
    foot = -.73+.24*kick+.08*np.sin(.41*t)*shift
    v = (y-foot)/pitch
    if act==1:
        v += .42*(~shift)*np.sin(t*.92)
    if mode==3 and blast:
        v -= np.sign(y)*min(.65,age*.66)*blast
    row = np.rint(v)
    dy = v-row
    many = min(2+int(3.99*priming),3+int(2.99*min(1.,max(go,a["stored"],lift))))
    show = (row>=0)&(row<many)
    behind = (~face)&shift&(go>.59)&(row%2==n//8%2)
    solid = show*(face+.46*behind)*(.53+.42*go)
    metal = cut(dy+.11,.099+.033*pressure)
    felt = cut(dy-.20,.077+.032*e.rumble)

    # One leaking washer moves with the voice of the bass. A bright bead
    # falls away from that exact washer and leaves a smaller thread behind.
    dribble = a["note"]
    which = (a["row"]%many)
    near = face & (right==bool(a["leak"]))
    juice = max(.26*h.level,np.exp(-dribble/.57))
    shine = cut(v-which-.11,.32*f.knob["leak"])*near*juice
    fall = cut(v-which+3.4*dribble**2-.2,.22)*near*max(0.,1-dribble/1.3)
    if blast:
        jet = cut(dy-.17,.158)*show*face*blast
        shine = np.maximum(shine,jet)
        fall += cut(y-.76+.49*(age%3),.108)*face*blast
    solid *= 1-.75*shine
    ram = cut(y-foot+.12,.105)*(.22+.78*kick)
    def blend(indices, copper, violet, juice, salt):
        for j in range(3):
            rgb[indices,j] = (c["copper"][j]*copper+c["felt"][j]*violet+
                              c["juice"][j]*juice+c["salt"][j]*salt)

    blend(a["p"], metal*solid+ram*(face+.33*behind),felt*solid*(.68+.32*e.rumble),shine*1.3,fall)

    # Twisting screw from above, opposed pressure shoes below.
    u,wire = a["u"],a["wire"]
    lid = ~a["top"] if upside else a["top"]
    front = a["front"]
    far = np.where(front,1.,.40).astype(np.float32)
    advance = min(1.,sn*2.3)
    screw = 2.8*u+.54*wire+a["twist"]*(advance+.33*lift)
    thread = cut(screw-np.rint(screw),.146)
    strike = max(0.,1-sn/1.23)
    bite = cut(u-a["twist"]*(1.7*advance-.86),.26)
    bars = lid*far*thread*(.34+.66*go)*(front | ((strike>.1)&a["side"]))
    copper = lid*far*bite*strike
    reach = .74-.65*min(1.,2.45*k)
    shoes = cut(abs(u)-reach,.12+.09*kick)*(~lid)*far*(front | a["side"])
    copper += shoes*(.32+.68*go)
    green = cut(abs(u)-reach,.057)*shoes*kick
    # Contact pads jump between the two ends with each change of timbre.
    contact = cut(u-1.46*(a["pitch"]-.5),.12+.17*juice)*front*lid
    green += contact*(.44+.56*juice)
    seals = a["cross"] & front & ((u>0)==bool(n//4%2))
    bars += seals*(.41+.5*pressure)
    salt = 0.
    if blast:
        # The first pressure wave leaves the ends in two arcs. With both
        # caps gone a second pair comes inwards along the other rail.
        jets = lid if mode<2 else np.ones_like(lid)
        dist = np.where(a["side"],1-u,1-abs(u))
        if mode==3:
            dist = np.where(lid,dist,2-dist)
        slug = dist+.33*wire-.74*age
        gap = slug-1.28*np.rint(slug/1.28)
        fan = jets*cut(gap,.23)*blast*(.32+.56*far)*(front | a["side"])
        green += fan
        salt = fan*cut(gap+.17,.075)
    blend(a["r"], copper,bars,green,salt)
    rgb *= s.light*(1-.82*lift**2)*(.15+.85*min(1.,4*f.energy))
