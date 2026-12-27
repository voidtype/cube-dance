"""Cirrus. Two walnut carding brushes work opposite strokes on the front posts.
The bass packs fleece between their teeth, kicks pound the bales and snaps shed
short fibres. Each bell plucks out a long hooked thread. In the lull the threads
hang separately. At the drop the cards fly apart and the hooks all catch one wind,
leaving a single turning tuft below. A return blows the clouds down the posts."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Cirrus", "artist": "Bonobo", "bpm": 119.0, "seconds": 352}
SWATCHES = {"walnut":"#b64213", "flax":"#ffae55", "sky":"#157bff",
            "ice":"#64cdff", "milk":"#fff8de"}
KNOBS = {"stroke": Knob(1., .25, 1.45), "wind": Knob(1., .28, 2.)}
PADS = {"pluck": Pad("fire","milk"), "gale": Pad("hold","sky")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    r = np.maximum(abs(x),abs(z))
    a,b = x/r,z/r
    path = np.where(b>=abs(a), a, np.where(a>=abs(b), 2-b,
                    np.where(-b>=abs(a), 4-a, 6+b)))
    lane = ((r>.90)*1. + (abs(y)>.90)*2.).astype(np.float32)
    roof = cube.rails & (y>0) | cube.corners & (y>0)
    foot = cube.rails & (y<0) | cube.corners & (y<0)
    return dict(score=Score(), hero=Hero("lead",295,570),
                post=np.flatnonzero(cube.posts), roof=np.flatnonzero(roof),
                foot=np.flatnonzero(foot), x=x,y=y,z=z,path=path,lane=lane,
                outside=abs(x)>.9, diag=cube.diagonals, grain=cube.rng.random(cube.n).astype(np.float32),
                clock=0., travel=0., comb=0., strike=9., fall=9., pull=0.,
                curls=[], note=0, pitch=.4, age=9., wind=0., start=0)


def ink(rgb,i,col,a):
    j = np.flatnonzero(a>.01)
    rgb[i[j]] += col*a[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(curls=[],hero=Hero("lead",295,570),strike=9.,fall=9.,pull=0.,
                 travel=0.,wind=0.,start=0,age=9.,note=0,clock=0.,comb=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,travel=0.,wind=1.,curls=[])
    count = e.beats-v["start"]
    act = s.scene%4
    gust = max(0.,min(1.,(12-s.since)/3))
    want = max(gust,float(f.pad["gale"].held),s.storm if s.drops else 0.)
    v["wind"] += (want-v["wind"])*(1-np.exp(-dt/.68))
    wind = v["wind"]
    quiet = bool(s.drops and f.track and f.track.phrase and f.track.phrase.kind != "chorus")
    busy = .28 if quiet else 1.
    go = max(gust,s.drive,.55*e.drive)*busy
    power = .27+.73*go
    v["strike"] = 0. if e.kick or s.drop else v["strike"]+dt
    v["fall"] = 0. if e.snap else v["fall"]+dt
    v["clock"] += dt
    v["age"] += dt
    v["comb"] += dt*(.38+.78*go+.32*e.rumble)
    v["pull"] += (e.rumble-v["pull"])*(1-np.exp(-dt/.16))
    t,bass,k,shed = v["clock"],v["pull"],v["strike"],v["fall"]
    way = -1 if (s.drops+count//16)%2 else 1
    v["travel"] += way*dt*(.12+.2*go+.64*wind)*f.knob["wind"]
    pluck = h.note or (h.on and abs(h.pitch-v["pitch"])>.18 and v["age"]>.28)
    if pluck or f.pad["pluck"].pressed or s.drop:
        v.update(age=0.,pitch=h.pitch,note=v["note"]+1)
        side = 1 if v["note"]%2 else -1
        v["curls"] = v["curls"][-2:]+[[0.,side*(.86-.54*h.pitch),-side,h.pitch]]

    # Each brush has a solid wooden back and a row of separated wire teeth.
    i = v["post"]
    y,side = v["y"][i],np.sign(v["x"][i])
    front = v["z"][i]>0
    depth = np.where(front,1.,.08*go+.23*wind)
    stroke = np.sin(v["comb"]*np.pi/(2 if act!=2 else 1)+.55*(~front))
    opposite = side if count//8%2==0 else np.where(front,1.,-1.)
    centre = (.15+.38*opposite*stroke*f.knob["stroke"])*(1-wind)+wind*side*.68
    d = y-centre
    length = (.285+.115*bass+.10*e.thump)*(.67+.33*busy)
    tooth = np.abs(d*5.6-np.rint(d*5.6))
    wood = (abs(d)<length) & v["outside"][i]
    ink(rgb,i,c["walnut"],wood*depth*(.56+.44*power))
    ink(rgb,i,c["flax"],(abs(d)<length)*(tooth<.21)*depth*(.66+.32*e.thump))
    wool = (abs(d)<length*.79)*(tooth>.25)*(v["grain"][i]<.42+.54*bass)
    ink(rgb,i,c["milk"],wool*depth*(.24+.55*bass)*(1-wind))
    # A snare shakes short fibres loose. The wind catches the next ones.
    if shed<1.45:
        fall = y-(.78-1.32*shed**1.5)*(1-2*wind)
        ink(rgb,i,c["ice"],(abs(fall)<.22)*(v["grain"][i]>.23)*depth*(1-shed/1.5)*power)
    if wind>.1:
        stream = y*1.45 + v["travel"]*side*(1 if s.drops==1 else -1)
        ink(rgb,i,c["sky"],(abs(stream-np.rint(stream))<.155)*depth*wind)

    # Bales on the low rails. Each kick rolls the outer layer off both ends.
    i = v["foot"]
    p = v["path"][i]
    near = np.where(v["z"][i]>.45,1.,.075)
    end = abs(p-2*np.rint(p/2))
    roll = abs(end-(.88-1.12*min(k,.83)))
    pack = (end<.12+.40*bass)*(~v["diag"][i])
    ink(rgb,i,c["walnut"],pack*near*power*busy*(1-wind))
    ink(rgb,i,c["flax"],(roll<.157+.065*e.thump)*near*power*max(0.,1-k)*1.25)
    tuft = abs(p-.76*np.sin(1.6*t)-.10*v["lane"][i])
    ink(rgb,i,c["milk"],(tuft<.22+.12*bass)*(.26+.64*wind)*(.45+.55*v["grain"][i]))

    # Four offsets of each thread slide independently, then comb straight.
    i = v["roof"]
    lane,p = v["lane"][i],v["path"][i]
    near = np.where(v["z"][i]>.48,1.,.085+.31*wind)
    bend = .21*np.sin(lane*1.89+t*.71)*(1-wind)+.062*lane
    u = (p-bend-v["travel"])*(1. if act in (0,3) else .75)
    dist = abs(u-np.rint(u))
    ink(rgb,i,c["sky"],(dist<.116+.089*wind+.048*bass)*near*(.36+.52*power))
    ink(rgb,i,c["ice"],(dist<.045+.061*wind)*near*(.32+.46*wind+.20*e.air))
    lift = max(0.,min(1.,s.togo/8))
    rgb *= s.light*(.21+.79*lift)*(1-.23*h.shine)
    for curl in v["curls"]:
        age,pos,sign,pitch = curl
        curl[0] += dt
        speed = sign*(.24+.34*pitch)*(1-wind)+way*wind
        curl[1] += speed*dt*f.knob["wind"]
        lag = (pos-p)*np.sign(speed)+.07*(lane-1.5)**2
        tail = np.clip(1-lag/(.34+.36*wind),0,1)*(lag>0)
        tip = abs(lag)<.108
        hot = max(0.,1-age/3.8)
        ink(rgb,i,c["milk"],(tip+tail*.66)*near*hot**1.5*s.hero_light)
    v["curls"] = [q for q in v["curls"] if q[0]<3.8]
    rgb *= (.42+.58*min(1.,3.6*f.energy))*(.68 if quiet else 1.)
