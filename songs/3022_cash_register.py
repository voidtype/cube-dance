"""Moneymaker. The front footrail is a bank of brass keys. Each riff note
punches one in and throws up a matching pink price flag. On the first drop
the entire cash drawer flies out. On the second the bell rings out in nested
gold arcs. On the third the register tips over and spills its change upwards."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Moneymaker", "artist": "Far Too Loud", "bpm": 172.0, "seconds": 247}
SWATCHES = {"brass": "#ff8300", "gold": "#ffcc16", "price": "#ff0060", "ivory": "#fff2ad"}
KNOBS = {"spring": Knob(1,.48,1.65), "change": Knob(1,.35,1.5)}
PADS = {"drawer": Pad("fire","gold"), "bell": Pad("fire","price")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Along one jaw of the register, including the two bent ends.
    across = cube.rails & (abs(x)<abs(z))
    bank = np.flatnonzero((across | cube.corners) & (z>0))
    side = np.flatnonzero(cube.rails & ~across)
    post = np.flatnonzero(cube.posts)
    k = np.clip((x[bank]+1)*4.5,0,8.999)
    # Bell measured along both front posts, over the corners and down
    # the returns of the till.
    d = np.where(cube.posts,2-y,np.where(y>0,abs(x),4-abs(x)))
    bell = np.where(cube.rails & ~across,2-y+1-z,d)
    return dict(score=Score(),hero=Hero("lead",390,1120),x=x,y=y,z=z,
                bank=bank,key=k.astype(int),local=abs(k-k.astype(int)-.5),
                side=side,post=post,bell=bell,tap=np.zeros(9),
                flag=np.zeros(9),which=4,pitch=.4,age=9.,bass=0.,
                ring=9.,kick=9.,snap=9.,travel=0.,open_for=99.,
                start=0,act=0,roll=0.)


def paint(rgb,i,c,v):
    j = np.flatnonzero(v>.009)
    if j.size:
        idx,amount = i[j],v[j].astype(np.float32,copy=False)
        for k in range(3):
            rgb[idx,k] += c[k]*amount


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("lead",390,1120),which=4,age=9.,bass=0.,ring=9.,
                 kick=9.,snap=9.,travel=0.,open_for=99.,start=0,act=0,roll=0.)
        a["flag"].fill(0)
        a["tap"].fill(0)
    h = a["hero"]
    s = a["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    a["bass"] += (e.rumble-a["bass"])*(1-np.exp(-b/.115))
    a["kick"] = 0. if e.kick or s.drop else a["kick"]+b
    a["snap"] = 0. if e.snap or s.drop else a["snap"]+b
    a["open_for"] += b
    a["age"] += b
    a["ring"] += b
    if s.drop:
        a["act"] = s.drops
        if f.track and f.track.phrases:
            a["act"] = max(s.drops,sum(p.kind=="chorus" and
                (j==0 or f.track.phrases[j-1].kind!="chorus")
                for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.2*s.span))
        a.update(start=e.beats,notes=0,travel=0.,roll=0.)
    act = a["act"]
    n = e.beats-a["start"]
    mirror = n//8%2
    scene = (n//32+act)%4
    if s.drop or f.pad["drawer"].pressed:
        a["open_for"] = 0.
    if s.drop or f.pad["bell"].pressed or (e.snap and n%8 in (3,7) and s.drive>.48):
        a["ring"] = 0.
    # Discrete key impressions, including slides up to another pitch.
    a["tap"] *= np.exp(-b/.41)
    a["flag"] *= np.exp(-b/1.34)
    if h.note or (h.on and abs(h.pitch-a["pitch"])>.15 and a["age"]>.24) or s.drop:
        key = int(np.clip(h.pitch*9,0,8))
        if mirror:
            key = 8-key
        a.update(age=0.,pitch=h.pitch,which=key)
        a["tap"][key] = 1.
        a["flag"][key] = 1.
    kick,snap,age = a["kick"],a["snap"],a["open_for"]
    low = a["bass"]
    paid = min(1.,max(0.,(10-age)/2))
    go = max(s.drive,paid)
    up = act>=3 and (n//16%2==0 or paid)
    spring = f.knob["spring"]
    k = min(1.,kick*spring)
    # The drawer recoils on its runners. Opening on the first beat throws
    # the tray well past its stop before the spring hauls it back.
    launch = 1-(1-min(1.,age*1.6))**3
    target = (.08+.32*low+.40*np.sin(np.pi*k)) if not paid else (.76+.2*low)*launch
    a["travel"] += (target-a["travel"])*(1-np.exp(-b*spring/.105))
    nose = 1.82*a["travel"]-.9
    j = a["side"]
    z = a["z"][j]
    floor = (a["y"][j]>0)==bool(up)
    face = abs(z-nose)
    paint(rgb,j,c["brass"],(face<.29)*floor*(.17+.78*go))
    paint(rgb,j,c["ivory"],(face<.075)*floor*go)
    # Snare slams the ratchet across the opposite rails, opening two
    # black gaps in the serrated rack. Hats pick out the individual teeth.
    tooth = np.cos(z*26+np.sign(a["x"][j])*np.pi*mirror)>.46
    slit = abs(z-.85+1.9*snap)
    paint(rgb,j,c["price"],(~floor)*tooth*(slit>.23)*go*(.25+.64*e.air))
    paint(rgb,j,c["gold"],(~floor)*(slit<.30)*max(0.,1-snap)*go)
    # The coin tubes. Each bass swell piles up another stack of change.
    # A kick throws it loose. The snare pops the top coin off the other tube.
    i = a["post"]
    front = a["z"][i]>0
    right = a["x"][i]>0
    y = a["y"][i]*(-1 if up else 1)
    swap = (right==bool(mirror)) ^ (~front)
    height = -.78+1.02*low+np.where(swap,.33,-.09)+.25*paid
    height += .68*(4*k*(1-k))*np.where(swap,1.,.52)
    lift = max(0,1-snap)*np.where(swap,.1,.83)
    dollar = abs(y-height-lift)
    stack = (height-y)*4.45
    rim = stack-np.floor(stack)
    shine = np.where(front,1.,.42)
    if scene in (1,3) or not paid:
        shine *= np.where(front | swap,1.,.06)
    coins = (stack>.68)*(rim<.50*f.knob["change"])*shine
    paint(rgb,i,c["brass"],coins*(.21+.54*go))
    paint(rgb,i,c["gold"],coins*(rim<.19)*(.29+.51*low))
    paint(rgb,i,c["price"],(dollar<.158)*shine*(.5+.5*go))
    paint(rgb,i,c["ivory"],(dollar<.05)*shine*(.45+.54*e.crack))

    # A payout. Rolls of coins tumble in opposing directions, slow to a
    # stop, then the last coins bounce individually on the next bass note.
    a["roll"] += b*(.32+.86*low)*spring
    if paid or (s.storm>.7 and scene in (0,2)):
        w = a["roll"]
        spill = y+np.where(right,1.,.63)*w
        if act==2:
            spill = abs(y)+w
        clink = np.cos(spill*10)>.69
        paint(rgb,i,c["gold"],clink*(.52+.35*paid)*shine)
        paint(rgb,j,c["price"],(np.cos(10*(z-w))>.42)*paid*.71)
    if a["ring"]<2.7:
        p = np.flatnonzero(a["z"]>.55)
        d = a["bell"][p]
        if up:
            d = 4-d
        r = a["ring"]
        arc = abs(d-r*1.82)
        if act==2:
            arc = np.minimum(abs(arc-.84),arc)
        paint(rgb,p,c["gold"],(arc<.34)*min(1.,2.7-r)*.86)
    rgb *= s.light*(.16+.84*np.clip(s.togo/8,0,1))

    # Keys are concave with a brass lip. The last price hangs above
    # its key until the next one is struck. Punch a black gap on either side.
    i,key,gap = a["bank"],a["key"],a["local"]
    lower = (a["y"][i]>0)==bool(up)
    hit = a["tap"][key]
    tag = a["flag"][key]
    here = key==a["which"]
    press = (.255+.08*e.thump)-hit*.12
    # Space around the selected key makes the punch visible at the back
    # of the room. The adjacent keys dip as its hammer goes down.
    near = abs(key-a["which"])==1
    press -= near*.18*np.exp(-a["age"]/.36)
    brass = (gap<press)*lower*(.39+.31*go+.21*low)
    paint(rgb,i,c["brass"],brass)
    paint(rgb,i,c["gold"],brass*(gap>press-.095))
    flag = (~lower)*(gap<.37)*(np.maximum(tag,.62*here))
    if paid:
        flag = np.maximum(flag,(~lower)*(gap<.36)*(.54+.31*np.cos(2*key-3*a["roll"])))
    paint(rgb,i,c["price"],flag*1.17)
    rgb[i] *= s.light*(.28+.72*np.clip(s.togo/8,0,1))
    selected = here*(gap<.45)
    rgb[i[near & lower]] *= .33
    rgb[i[here]] *= .09
    hot = .69+.27*max(h.level,np.exp(-a["age"]/.5))
    hot *= 1.16
    paint(rgb,i,c["ivory"],selected*lower*(gap<.42-.21*hit)*hot*s.hero_light)
    paint(rgb,i,c["price"],selected*~lower*hot*s.hero_light)
    paint(rgb,i,c["ivory"],selected*~lower*(gap<.12+.15*hit)*hot*s.hero_light)
    rgb *= min(1.,.24+3.2*f.energy)
