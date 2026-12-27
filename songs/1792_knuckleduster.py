"""Ringshifter. Four hollow brass knuckles welded side by side on the front truss.
The growl shunts the fist, each metal squeal strikes one knuckle pink. Kicks
clench the gaps and the snare throws the shadow fist back off the opposite rail.
In the break only the rims hang there. The drop drives the fist right through
the cube leaving four square dents. Next time the far fist punches back, then
the two collide and rebound on the centre line."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Ringshifter", "artist": "Mefjus", "bpm": 172.0, "seconds": 270}
SWATCHES = {"brass":"#ffae19", "oil":"#b24a06", "nick":"#fff1ab", "bruise":"#fa007d"}
KNOBS = {"grip":Knob(1,.65,1.42), "slide":Knob(1,.3,1.8)}
PADS = {"punch":Pad("fire","brass"), "southpaw":Pad("toggle","bruise")}


def setup(cube):
    x,y,z = cube.xyz.T.astype(np.float32)
    # Distance along the square, with the centre of the upper beam at zero.
    u = np.where(abs(x)>abs(y), np.where(x>0,1-y/2.3,3+y/2.3),
                 np.where(y>0,x/2.3,2-x/2.3))
    face = np.flatnonzero(abs(z)>.99)
    sides = np.flatnonzero(abs(z)<=.99)
    return dict(hero=Hero("lead",315,1020), growl=Hero("bass",65,295), score=Score(),
                face=face, u=u[face], back=z[face]<0, outer=(abs(z[face])>1.16),
                corner=cube.corners[face], lace=cube.diagonals[face],
                jaw=np.sign(x[face]*y[face]), sides=sides, deep=(1-z[sides])*.5,
                edition=0, shift=0., aim=0., count=0,
                k=9., sn=9., age=9., pitch=.5, finger=0, punch=99., start=0,
                flip=1, time=0., bass=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(k=9.,sn=9.,age=9.,punch=99.,shift=0.,aim=0.,start=0,edition=0,
                 hero=Hero("lead",315,1020), growl=Hero("bass",65,295))
    h,g = v["hero"],v["growl"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    g.hear(f.audio,e,f.dt,s.span)
    v["time"] += b
    v["punch"] += b
    if s.drop or f.pad["punch"].pressed:
        v["punch"] = 0.
    if s.drop:
        v.update(start=e.beats,shift=0.,aim=0.,count=0,edition=s.drops)
        if f.track and f.track.phrase:
            v["edition"] = max(s.drops,sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                                      for k,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)))
    edition = v["edition"]
    n = e.beats-v["start"]
    act = (n//32+edition)%4
    way = -1 if (n//8%2) ^ f.pad["southpaw"].active else 1
    v["k"] = 0. if e.kick or s.drop else v["k"]+b
    v["sn"] = 0. if e.snap else v["sn"]+b
    if e.snap:
        v["flip"] *= -1
    v["age"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.21 and v["age"]>.27):
        v.update(pitch=h.pitch,age=0.,finger=(v["finger"]+way*(1+2*int(h.pitch>.56)))%4)
    if g.note or (e.beat and g.level>.24 and n%4==0):
        v["count"] += 1
        # Squared-off shifts, stopping on either post to wind up again.
        v["aim"] = (0,1,0,-1,-1,0,1,1)[v["count"]%8]*way
    v["shift"] += (v["aim"]-v["shift"])*(1-np.exp(-b*f.knob["slide"]/.22))
    v["bass"] += (max(e.rumble,g.level)-v["bass"])*(1-np.exp(-b/.12))
    bass = v["bass"]
    punch = v["punch"]
    dent = min(1.,max(0.,(10-punch)*.5))
    go = max(s.drive,dent)
    snap,kick = np.exp(-v["sn"]/.48), np.exp(-v["k"]/.43)
    hit = max(h.level*.74,np.exp(-v["age"]/.46))
    alive = min(1.,.27+3*f.energy)
    wind = min(1.,max(0.,s.togo/8))
    brass,oil,pink,hot = c["brass"],c["oil"],c["bruise"],c["nick"]
    i,u,rear = v["face"],v["u"],v["back"]
    rock = .14*np.sin(v["time"]*.48)
    centre = (v["shift"]*go+rock*(1-go)+way*.21*(bass-.45))*(1-.86*e.lift)
    if act==2:
        centre += .42*np.sin(v["time"]*1.57)*go
    elif act==3:
        centre += (n//4%2)*go
    step = (.236+.036*(1-go)-.051*kick)*f.knob["grip"]
    light = np.zeros((len(i),3),np.float32)
    for hand in range(2):
        q = centre if not hand else 2+(-centre if n//16%2 else centre)+.44*snap*v["flip"]
        off = u-q+rear*(.34-.58*bass)
        t = (off-4*np.rint(off*.25))/step+1.5
        finger = np.rint(t)
        d = abs(t-finger)
        valid = (finger>=0)&(finger<4)
        rim = valid & (d<.36) & ((d>.184-.14*kick) | v["outer"])
        power = (.67+.22*bass+.28*kick) if not hand else (.39+.74*snap)*go
        gain = power*np.where(rear, (.12+.39*bass)*go*(not hand or snap>.38),1.).astype(np.float32)
        light += (rim*gain)[:,None]*(brass if not hand else oil)
        lip = valid & (d>.26) & (d<.36)
        light += (lip*gain*(.45+.43*kick))[:,None]*(hot if not hand else pink)
        if not hand:
            mark = (finger==v["finger"]) & ~rear & (d<.36)
            light[mark] = pink*(.6+.54*hit)
            light[mark & (d<.18)] += hot*hit
        elif snap>.03:
            light += (rim*snap*go)[:,None]*pink
    # The square ends of the truss take the imprint. The cross stays black.
    corners = v["corner"] & ~v["lace"]
    biting = (v["jaw"]==v["flip"])
    force = go*(.33+.54*bass+.32*kick)
    light += (corners*biting*force*np.where(rear,.08,.85))[:,None]*oil
    if dent:
        stamp = corners & (~rear | (punch>.7))
        light[stamp] = (pink if edition!=2 else brass)*dent*(.85+.25*kick)
        light[v["lace"]] *= .08
    rgb[i] += light
    # Four parallel throws, each with a flat nose and a shorter rebounding heel.
    j,z = v["sides"],v["deep"]
    r = 1-z if edition==2 else z
    if edition>=3:
        r = 2*np.minimum(z,1-z)
    if act==3 and punch>8:
        r = np.where(f.cube.xyz[j,0]<0,1-r,r)
    reach = .12+.52*bass+.21*kick
    track = abs(r-reach)
    rail = (track<.105+.066*go)*go
    rgb[j] += (rail*(.43+.44*bass))[:,None]*brass
    rgb[j] += ((abs(z-min(1.,v["sn"]*1.24))<.15)*snap*go)[:,None]*pink
    if punch<10:
        p = (punch%2)*.5
        nose = 1-(2*p-1)**2
        cut = abs(r-nose)
        rgb[j] += ((cut<.19)*dent)[:,None]*brass
        rgb[j] += ((cut<.066)*dent)[:,None]*hot
    rgb *= alive*s.light*(.22+.78*wind)*(1+.25*dent)
