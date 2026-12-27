"""Social Disorder. Olive ranks drill left and right. On a stab one
figure on the front post faces the wrong way, orange shoulder forward.
The next file copies him. On the whistle the ranks should dress again,
but instead the front breaks and the files pitch into one another.
The second drop starts a stampede up from the boots. The third brings
the two sides charging across the roof and floor at once."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Social Disorder", "artist": "The Clamps", "bpm": 172.0, "seconds": 334}
SWATCHES = {"olive":"#a0af28", "boot":"#596315", "flare":"#ff4600", "brass":"#ffca80"}
KNOBS = {"stride": Knob(1.,.3,1.55), "mutiny": Knob(1.,0.,1.6)}
PADS = {"rebel": Pad("fire","flare"), "halt": Pad("hold","olive")}


def setup(cube):
    # Three figures on each edge. Project a slant across all four strips
    # of a truss as a soldier turns sideways and then pitches forward.
    xyz = cube.xyz.astype(np.float32)/1.30
    i = np.flatnonzero(cube.edges)
    x,y,z = xyz[i].T
    a = np.argmin(abs(xyz[i]),axis=1)
    along = xyz[i,a]
    u = xyz[i,(a+1)%3]
    w = xyz[i,(a+2)%3]
    cord = (np.where(abs(u)>.9,1.,-1.)+np.where(abs(w)>.9,.5,-.5)).astype(np.float32)
    file = a*4 + (u>0)*2 + (w>0)
    cell = np.clip((1.5+along*1.85).astype(int),0,2)
    rank = file*3+cell
    j = np.flatnonzero(cube.corners)
    idn = np.arange(36)
    line = idn//3
    # Front posts are lines 6,7 and the front rails are lines 1,3.
    leaders = np.array([19,22,9,11,23,20,5,3,18,21,4,10])
    sign = np.where((line+idn%3)%2,1.,-1.)
    pace = cube.rng.uniform(.48,1.32,36)
    neighbours = [np.minimum(file*3+2,np.maximum(file*3,rank+k)) for k in (-1,1)]
    return dict(score=Score(), stab=Hero("stab",315,1160), whistle=Hero("lead",675,963),
                neighbours=neighbours,
                i=i, rank=rank, local=1.85*along+1-cell, cord=cord, line=line,
                front=np.isin(line,[1,3,6,7]), post=(line//4==1), floor=np.isin(line,[0,1,8,10]),
                right=np.isin(line,[5,7,10,11]), leaders=leaders, sign=sign,
                phase=cube.rng.uniform(0.,6.28,36), pace=pace, index=idn,
                j=j, diag=cube.diagonals[j], near=xyz[j,2]>0,
                pair=(xyz[j,0]*xyz[j,1])>0, bottom=xyz[j,1]<0,
                clock=0., start=0, drop=0, step=0., ankle=0., riot=0., struck=0,
                turn=np.zeros(36), hot=np.zeros(36), rogue=np.zeros(36),
                kick=9., clap=9., call=9., panic=9., foot=1, arm=1)


def paint(rgb,i,c,v):
    k = np.flatnonzero(v>.012)
    if k.size:
        rgb[i[k]] += v[k,None]*c


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(stab=Hero("stab",315,1160), whistle=Hero("lead",675,963),
                 clock=0.,start=0,drop=0,step=0.,ankle=0.,riot=0.,struck=0,
                 kick=9.,clap=9.,call=9.,panic=9.,foot=1,arm=1)
        for key in ("turn","hot","rogue"):
            v[key].fill(0.)
    h = v["stab"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    whistle = v["whistle"].hear(f.audio,e,f.dt,s.span)
    if s.drop:
        v.update(start=e.beats,drop=s.drops,riot=1.,struck=0,clock=0.)
        if f.track and f.track.phrases:
            ph = f.track.phrases
            v["drop"] = max(s.drops,sum(p.kind=="chorus" and (k==0 or ph[k-1].kind!="chorus")
                for k,p in enumerate(ph) if p.time <= (f.track.elapsed or 0)+s.span*.25))
    n = e.beats-v["start"]
    act = (s.scene+v["drop"])%4
    way = 1-2*(n//8%2)
    slam = min(1.,max(0.,(11-s.since)/3))
    go = max(s.drive,slam)
    v["clock"] += b
    v["kick"] += b
    v["clap"] += b
    v["panic"] += b
    v["call"] += b
    if e.kick or s.drop:
        v["foot"] *= -1
        v["kick"] = 0.
    if e.snap or s.drop:
        v["arm"] *= -1
        v["clap"] = 0.
    if e.beat:
        v["step"] = way*(1-2*(n%2))
    v["ankle"] += (v["step"]-v["ankle"])*(1-np.exp(-b/.12))
    if whistle.note:
        v["call"] = 0.
    if f.pad["rebel"].pressed:
        v["panic"] = 0.
    v["hot"] *= np.exp(-b/.73)
    v["rogue"] *= np.exp(-b/(22 if s.calm<6 else 4))
    if h.note or f.pad["rebel"].pressed or s.drop:
        v["struck"] += 1
        k = v["leaders"][(v["struck"]*way+(3 if h.pitch>.48 else 0))%12]
        v["hot"][k] = v["rogue"][k] = 1.
        # Copy the wrong turn into the next file, then to its opposite.
        if n>15 or s.drops:
            v["rogue"][k//3*3+(k+1)%3] = .76
        if go>.6:
            v["hot"][k+3 if k//3 in (1,6) else k-3] = .75
    excite = max(s.storm if s.drops else 0., .76*e.lift, slam, max(0.,1-v["panic"]/5))
    v["riot"] += (excite-v["riot"])*(1-np.exp(-b/.92))
    riot = min(1.,v["riot"]*f.knob["mutiny"])
    if f.pad["halt"].held:
        riot = 0.
    kick = np.exp(-v["kick"]/.44)
    clap = np.exp(-v["clap"]/.48)
    call = np.exp(-v["call"]/.33)
    # A kick stamps the lower files forward and a snare wheels the
    # upper files out. In the drill each column follows its neighbour.
    r = v["index"]
    row = r%3
    floor = v["floor"]
    front = v["front"]
    low = floor | (v["post"] & (row==0))
    high = ~floor & (~v["post"] | (row==2))
    hands = v["arm"]*clap*high
    feet = v["foot"]*kick*low
    bass = e.rumble
    t = v["clock"]
    v["turn"] += b*v["pace"]*(.48+1.21*go+1.28*bass)
    angle = v["turn"]+v["phase"]
    if act==0:
        angle = t*1.37+row*1.48+v["sign"]*bass
    elif act==2:
        angle += 2.3*hands+v["right"]*np.pi
    elif act==3:
        angle = angle*.46+v["sign"]*(row+1)*.64
    if slam:
        # On successive downbeats break from the front, from below,
        # then from the flanks. Each man falls on a different count.
        delay = (np.where(front,0.,1.7)+row*.27 if v["drop"]==1 else
                 np.where(low,0.,np.where(high,1.7,.8)) if v["drop"]==2 else
                 np.where(v["post"],1.15,abs(row-1)*.36))
        angle = (t-delay)*2.03+v["phase"]*.35
    revolt = np.maximum(riot, v["rogue"]*f.knob["mutiny"]).clip(0,1)
    if f.pad["halt"].held:
        revolt[:] = 0.
    march = v["ankle"]*.14*(1-revolt)
    shear = np.sin(angle)*revolt
    stride = march+(.27+.39*go)*shear+.24*(feet-hands)
    lean = (.035*v["ankle"]+.11*(feet+hands)+.133*revolt*np.cos(angle))
    lean += v["hot"]*.12*way
    if n//16%2:
        lean *= v["sign"]
    # Draw solid bodies and a small contrasting shoulder at one end.
    i,g = v["i"],v["rank"]
    stride = stride.astype(np.float32)*f.knob["stride"]
    lean = lean.astype(np.float32)
    size = (.102+.036*go+.042*bass+.039*slam+.083*v["hot"]).astype(np.float32)
    offset = v["local"]-stride[g]-v["cord"]*lean[g]
    crash = np.zeros(len(i),bool)
    if riot>.30:
        # Follow a boot right over the old parade square boundary.
        # At a collision an instant of brass shows through the orange.
        for other in v["neighbours"]:
            delta = v["local"]+(v["rank"]-other)-stride[other]-v["cord"]*lean[other]
            crash |= (g!=other)&(abs(delta)<size[other])&(abs(offset)<size[g])
            closer = abs(delta)-size[other] < abs(offset)-size[g]
            offset = np.where(closer,delta,offset)
            g = np.where(closer,other,g)
    shape = np.clip((size[g]-abs(offset))*35,0,1)
    active = np.where(front,1.,np.where(v["post"],.61,.49))
    active *= np.where(front | (row==1) | ((row==n//8%3)&(go>.48)) | (slam>.2),1.,.09)
    power = active*(.53+.3*go+.22*slam+.28*(abs(feet)+abs(hands)))
    fire = (revolt*(.55+.5*np.sin(angle))+v["hot"]).clip(0,1)
    if slam:
        fire = np.maximum(fire,.64*slam)
    weight = shape*power[g]
    paint(rgb,i,c["olive"],weight*(1-fire[g]))
    paint(rgb,i,c["flare"],weight*fire[g]*1.32)
    shoulder = (offset*np.sign(lean[g])>size[g]-.065)
    paint(rgb,i,c["brass"],weight*shoulder*(.16+.46*clap+.33*call))
    paint(rgb,i,c["brass"],crash*go*.78)
    # Boots strike lower corner irons, snare opens the crossed braces.
    j = v["j"]
    select = (v["pair"]==(v["arm"]>0))
    boots = v["bottom"] & ~v["diag"]
    paint(rgb,j,c["flare"],boots*(.06+.86*kick)*go*v["near"])
    paint(rgb,j,c["olive"],(~v["bottom"])*v["diag"]*clap*(.3+.56*go))
    paint(rgb,j,c["flare"],select*v["near"]*(.20+.55*bass)*riot)
    if slam:
        paint(rgb,j,c["brass"],(~select)*v["diag"]*slam*.62)
    rgb *= s.light*(.19+.81*max(0.,min(1.,s.togo/8)))
    # A struck file stands out for the entire note, with a white badge.
    hot = v["hot"][g]
    paint(rgb,i,c["flare"],shape*hot*1.25*s.hero_light)
    paint(rgb,i,c["brass"],(abs(offset)<.10)*hot*s.hero_light)
    rgb *= min(1.,.22+3.4*f.energy)
    np.minimum(rgb[:,0],.98,out=rgb[:,0])
    np.minimum(rgb[:,1:],.65,out=rgb[:,1:])
