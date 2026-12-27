"""Broken Eyes. The catchlights look up together but the right glass eye
lags on its wire. A violet mainspring tightens below. When the sockets
break, the two eyes fall, bounce and roll along the chin. The wires wind
them back with different gears. On the second break gravity turns over
and the loose eyes strike the ceiling from below."""
import numpy as np
from cube_dance.songkit import Score, Hero
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Broken Eyes", "artist": "Concord Dawn", "bpm": 172.0, "seconds": 408}
SWATCHES = {"china": "#ba92ff", "glaze": "#6713ff", "wire": "#3715c8",
            "iris": "#8aff00", "glint": "#f6ffca"}
KNOBS = {"elastic": Knob(1., .45, 1.35), "gaze": Knob(1., .25, 1.6)}
PADS = {"release": Pad("fire","iris"), "upside down": Pad("toggle","glaze")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T/1.3
    lane = np.zeros(cube.n,np.float32)
    for run in cube.runs:
        lane[run] = cube.rng.uniform(-1,1)
    # Each half of the face is one wire from forehead to chin, over
    # the outer corner. Extend fragments down the temple towards the back.
    axis = np.argmin(abs(cube.xyz),axis=1)
    face = (z>.77) & ((axis!=2)|cube.corners)
    path = np.where(abs(y)>abs(x),np.where(y>0,abs(x),4-abs(x)),2-y)
    eyes = []
    for sign in (-1,1):
        i = np.flatnonzero(face & (x*sign>=0))
        eyes.append((i,path[i],lane[i],cube.diagonals[i]))
    d = np.flatnonzero((axis==2)&~face)
    r = np.flatnonzero((y<-.79)&(axis==0))
    p = np.flatnonzero(cube.posts & (z<0))
    return dict(score=Score(),lead=Hero("lead",340,1040),eyes=eyes,
                sides=d, depth=z[d], upper=y[d]>0, right=x[d]>0,
                jaw=r, front=z[r]>0, x=x[r], turns=lane[r], back=p, y=y[p],
                rear=x[p]>0, age=99., loose=99., kick=9., snap=9., look=0.,
                pupil=np.zeros(2), place=np.ones(2), velocity=np.zeros(2),
                impact=np.zeros(2), time=0., gear=0., base=0, note=0,
                low=0., start=0., act=0, tension=0.)


def paint(rgb,i,tone,m):
    j = np.flatnonzero(m>.01)
    rgb[i[j]] += m[j,None]*tone


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(lead=Hero("lead",340,1040),age=99.,loose=99.,kick=9.,snap=9.,
                 low=0.,base=0,act=0,look=0.,tension=0.)
        v["velocity"][:],v["impact"][:],v["pupil"][:],v["place"][:] = 0.,0.,0.,1.
    h = v["lead"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    v["age"] += b
    v["loose"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap or s.drop else v["snap"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.22))
    if h.note or (h.on and abs(h.pitch-v["start"])>.15 and v["age"]>.24):
        v.update(look=(.5-h.pitch)*.84, age=0., note=1-v["note"], start=h.pitch)
    if s.drop:
        v.update(base=e.beats,act=s.drops)
        if f.track and f.track.phrase:
            v["act"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    upside = (v["act"]>=2) ^ f.pad["upside down"].active
    if s.drop or f.pad["release"].pressed:
        v["loose"] = 0.
        v["place"][:] = (3.,2.74) if upside else (1.,1.23)
        v["velocity"][:] = (-1.5,-.52) if upside else (1.5,.52)
        v["impact"][:] = 1.
    age = v["loose"]
    rush = np.clip((12-age)/3,0,1)
    go = max(s.drive,rush)
    n = e.beats-v["base"]
    mode = (n//32)%5
    swap = n//8%2
    t,k,sn,low = v["time"],v["kick"],v["snap"],v["low"]
    v["gear"] += b*(.12+.62*low+.31*go)
    release = max(rush, min(1.,1.5*s.storm)*go if v["act"] else 0.)
    v["tension"] += (release-v["tension"])*(1-np.exp(-b/.6))
    loose = v["tension"]
    # The spring winds around the key below the chin. Kick closes the
    # two lobes, bass bends the coils. In reverse the key splits in half.
    i,x,l = v["jaw"],v["x"],v["turns"]
    squeeze = np.exp(-k/.44)
    a = abs(x)-.16*l
    center = (.65-.45*squeeze) if n//16%2 else (.22+.43*squeeze)
    coils = np.cos((12+6*low)*a-5*v["gear"]+l*3)
    band = (coils>.19)&(abs(x)<.51+.49*low)
    focus = np.where(v["front"],1.,.34*go)
    paint(rgb,i,c["wire"],band*focus*(.55+.48*low))
    paint(rgb,i,c["glaze"],(abs(a-center)<.22)*focus*(.41+.55*go))
    paint(rgb,i,c["china"],(abs(a-center)<.06)*focus*go*.64)
    # Temple fractures starred by the snare. A second set grows back
    # towards the sockets when both eyes have come free.
    i,z = v["sides"],v["depth"]
    temple = v["upper"]!=upside
    travel = np.where(temple,1-z,1+z)
    crack = abs(travel-1.82*sn)
    active = np.where(temple,1.,.1+.8*loose)
    paint(rgb,i,c["china"],(crack<.29)*active*max(0.,1-sn*.71)*(.36+.52*go))
    branch = np.sin(z*9+2.4*v["gear"]+3*v["right"])
    paint(rgb,i,c["glaze"],(branch>.36)*active*(.22+.48*go+.26*rush))
    if rush:
        paint(rgb,i,c["iris"],(branch<-.56)*rush*.55)
    # Released gears turn independently. Only the far shadows of
    # the two broken wires fall on the rear posts.
    i,y = v["back"],v["y"]
    after = np.cos(8*y+np.where(v["rear"],1.,-1.)*v["gear"]*3.4)
    paint(rgb,i,c["wire"],(after>.48)*loose*.62)
    rgb *= s.light*(.13+.87*min(1.,max(0.,s.togo/8)))
    # Drop motion is integrated in beats. One short stiff wire, one
    # long slack one. Vary where the catches are as the break mutates.
    v["impact"] *= np.exp(-b/.53)
    for j,(i,d,l,diag) in enumerate(v["eyes"]):
        tilt = 1 if j else -1
        target = v["look"]*f.knob["gaze"]+.09*np.sin(.51*t)
        v["pupil"][j] += (target-v["pupil"][j])*(1-np.exp(-b/(.36 if j else .066)))
        gaze = v["pupil"][j]
        pos,speed = v["place"][j],v["velocity"][j]
        gravity = -1 if upside else 1
        if mode==3 and j==swap:
            gravity *= -1
        home = 1. + .15*j + .095*np.sin(t*.81+2*j) + .12*low
        home += (.26*go+.09)*np.sin(t*.41+j*1.9) + .39*gaze
        home += .32*e.thump*go*(j==swap)
        if (s.drops==1 and s.calm>6) or (s.togo<32 and f.track and f.track.phrase and any(
                p.kind=="chorus" and p.time < (f.track.elapsed or 0) for p in f.track.phrases)):
            home += (4-2*home)*min(1.,max(0.,(32-s.togo)/14))
        if release>.33:
            # A blow to the case lifts one eye from its seat. The
            # lead can pluck the other wire between two kicks.
            if age>1.6 and ((e.kick and j==swap) or (e.snap and j!=swap)):
                speed = -gravity*(1.45+.66*low)*f.knob["elastic"]
            if h.note and age>2 and j==v["note"]:
                speed -= gravity*.49
            limit = 3.05+.32*low+.25*j
            if mode==1:
                limit -= .76*(1+np.sin(t*.77+j))
            elif mode==2:
                limit = 3.68-.53*abs(np.cos(t*1.29+j))
            elif mode==4:
                limit = 2.73+.78*np.cos(t*.62+tilt)
            q = pos if gravity>0 else 4-pos
            speed *= gravity
            speed += b*(2.7-.66*j)
            q += speed*b
            if q>=limit:
                q = limit
                if speed>.53:
                    v["impact"][j] = 1.
                speed = -abs(speed)*(.56+.11*j)
            if q<.38:
                q,speed = .38,abs(speed)*.45
            pos,speed = (q,speed) if gravity>0 else (4-q,-speed)
        else:
            pos += (home-pos)*(1-np.exp(-b/.65))
            speed = 0.
        v["place"][j],v["velocity"][j] = pos,speed
        # A hollow iris with a tiny, independently moving catchlight.
        # Each impact knocks chips out to BOTH sides of its socket.
        impact = v["impact"][j]
        flare = max(h.level,np.exp(-v["age"]/.48))
        chip = abs(d-(3 if upside else 1))
        glass = d-pos+.035*l
        iris = abs(glass-gaze*.57)
        size = .48+.20*low+.13*go+.1*rush
        hollow = .078+.102*low
        lid = np.clip((size-abs(glass))*22,0,1)
        colour = np.clip((.34+.14*go-iris)*22,0,1)*(iris>hollow)
        white = (abs(glass)>size-.145)&(abs(glass)<size)
        power = (.52+.25*go+.2*impact)*s.light
        if not v["act"] and s.opened<16 and j:
            power *= .4+.6*s.opened/16
        rgb[i[lid>.1]] *= .18
        paint(rgb,i,c["glaze"],lid*(iris>hollow)*(1-colour)*power)
        paint(rgb,i,c["china"],white*power*.49*(1-colour))
        
        broken = (chip<.64+.28*e.crack)&((np.sin(22*d+l*6+t*3)>.25)|diag)
        paint(rgb,i,c["glaze"],broken*loose*(.45+.48*rush)*s.light)
        shards = abs(abs(glass)-(.38+1.3*(1-impact)))<.135
        paint(rgb,i,c["china"],shards*impact*.75*s.light)
        thread = (d>min(pos,home))&(d<max(pos,home))&(l>.24)
        paint(rgb,i,c["wire"],thread*loose*s.light)
        rgb[i[colour>.45]] *= .08
        paint(rgb,i,c["iris"],colour*power*.89)
        spark = abs(glass-gaze*.57-tilt*.041)
        paint(rgb,i,c["glint"],(spark<.045+.054*flare)*(.45+.51*flare)*s.hero_light)
    rgb *= min(1.,.14+3.7*f.energy)
