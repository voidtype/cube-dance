"""The Doomsday Clock has only the last quarter of an hour. Four ivory
marks run up the near post and over the lintel. The committee below
argues in grey, and the hand edges in and back on the stabs. At midnight
only one amber lamp remains. Two teams haul the hand away from twelve,
then take the vote again from the other side."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Justice - † - 12 - One Minute To Midnight", "artist": "",
        "bpm": 121.98, "seconds": 220}
SWATCHES = {"ivory": "#fff1bb", "alarm": "#ff4600", "rust": "#b72402",
            "grey": "#858184", "coal": "#533a2e"}
KNOBS = {"debate": Knob(1., .25, 1.8), "haul": Knob(1., .55, 1.6)}
PADS = {"midnight": Pad("fire","alarm"), "reprieve": Pad("fire","ivory")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Unwrap the two possible quadrants. A hand on the inner rods can
    # slide under the four fixed marks on the outside without erasing them.
    dial = []
    for hand in (-1,1):
        i = np.flatnonzero((z>.8)&(x*hand>-.08)&(y>-.12))
        d = (2/np.pi)*np.arctan2(y[i],x[i]*hand)
        outer = (np.maximum(abs(x[i]),y[i])+z[i])>1.91
        mark = np.minimum.reduce([abs(d-p) for p in (.012,.245,.5,.747)])
        dial.append((i,d,outer,mark))
    rail = np.where(abs(x)<abs(z), x,z)
    lamp = np.argmin(np.square(x)+np.square(y-1)+np.square(z-1))
    return dict(score=Score(), hit=Hero("stab",240,1450), dial=dial, lamp=lamp,
                x=x,y=y,z=z, rail=rail, posts=np.flatnonzero(cube.posts),
                floor=np.flatnonzero(cube.rails & (y<0)), joints=np.flatnonzero(cube.corners),
                roof=np.flatnonzero(cube.rails & (y>0)),
                time=0., hand=.09, target=.1, vote=0, period=0., move=99., pull=99.,
                kick=9., snap=9., jab=9., bass=0., start=0, count=0, side=0, cut=0,
                argue=0., address=1., blows=0, grant=0.)


def put(rgb,i,tone,weight):
    j = np.flatnonzero(weight>.012)
    if j.size:
        p, a = i[j], weight[j].astype(np.float32)
        for channel in range(3):
            rgb[p,channel] += a*tone[channel]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hit=Hero("stab",240,1450), hand=.09, target=.1, vote=0, period=0.,
                 move=99., pull=99., kick=9., snap=9., jab=9., bass=0., start=0,
                 count=0, side=0, cut=0, argue=0., blows=0, grant=0.)
    h = v["hit"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    v["period"] += b
    v["move"] += b
    v["pull"] += b*f.knob["haul"]
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["jab"] += b
    v["grant"] *= np.exp(-b/7)
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.18))
    if e.kick:
        v["blows"] += 1
    if f.pad["reprieve"].pressed:
        v.update(grant=1.,target=.16,period=0.,start=e.beats)
    # This mix may have no deck phrases. A full committee sits for at
    # least sixteen bars. Wait for a real impact before crossing twelve.
    length = (64,96,64,64)[v["count"]%4]
    passed = max(e.beats-v["start"],v["period"]*.92)
    ready = passed>=length and (e.kick or (e.beat and h.on) or e.snap)
    if s.drop or f.pad["midnight"].pressed or (ready and f.energy>.14 and s.togo>12):
        v.update(move=0.,pull=0.,start=e.beats,period=0.,count=v["count"]+1,
                 hand=1.,target=1.,vote=0,grant=0.)
    age = v["move"]
    if age < 1.36:
        rgb[v["lamp"]] = c["alarm"]
        return
    release = min(1.,max(0.,(11-age)/2))
    pull = max(0.,v["pull"]-1.36*f.knob["haul"])
    if v["count"] and v["cut"]!=v["count"] and age>10:
        v.update(side=1-v["side"],cut=v["count"])
    n = e.beats-v["start"]
    part = n//8
    t,k,snap = v["time"],v["kick"],v["snap"]
    go = max(s.drive,release)
    bass = v["bass"]
    soon = max(0.,1-s.togo/24, min(1.,max(n,v["period"]*.92)/length))
    if h.note or (e.snap and v["jab"]>.64) or (e.beat and soon>.85):
        v.update(vote=v["vote"]+1, jab=0., address=1. if h.pitch>.42 else -1.)
        # Rare dissenting votes, but ever less room to back away.
        dissent = -.145 if v["vote"]%5 in (2,4) else .045
        v["target"] = min(.979,max(.025,.075+.88*soon+dissent*(1-soon)*f.knob["debate"]-.4*v["grant"]))
    if soon>.89 and pull>=8.:
        v["target"] = max(v["target"],.84+1.28*(soon-.89))
    if pull<8.:
        # A kick takes another purchase on the rope. Each new purchase
        # sticks while the hands slide back to the next knot.
        step = min(8.,int(pull)+min(1.,(pull%1)*3.5))
        v["hand"] = max(.06,.985-.114*step)
    else:
        v["hand"] += (v["target"]-v["hand"])*(1-np.exp(-b/.145))
    hand = v["hand"]
    side = v["side"]
    sign = 1 if side else -1
    speak = np.exp(-v["jab"]/.36)
    v["argue"] += (v["address"]-v["argue"])*(1-np.exp(-b/.32))
    # Committee below. Suits approach one another on the kick, the
    # current speaker steps forward. Bass stretches their long shadows.
    i = v["floor"]
    u,z = v["rail"][i], v["z"][i]
    front = np.where(z>.76,1.,.41*(z>0))
    point = .64-.43*np.exp(-k*2.5)
    row = abs(u-.14*v["argue"]*f.knob["debate"])
    gap = abs(row-point)
    suit = (gap<.128+.056*bass) | (abs(gap-.36)<.054)
    put(rgb,i,c["grey"],suit*front*(.48+.43*go+.18*e.thump))
    put(rgb,i,c["ivory"],(gap<.088)*front*(u*v["address"]>0)*(.45+.67*speak))
    shadow = ((u*3.35+.38*bass+.12*np.sin(t))%1 < .25+.27*bass)
    put(rgb,i,c["rust"],shadow*(z<.8)*(z>-.14)*(.16+.68*go))
    # Counterweight in the opposite post. The brass collar slams
    # down on the bass. Snap yanks the two lengths of rope apart.
    i = v["posts"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    free = x*sign<0
    height = .64-1.3*bass+.16*np.sin(t*.79)
    if (part//2)%2:
        height *= -1
    block = abs(y-height)
    near = (z>0)
    put(rgb,i,c["rust"],(block<.33)*near*free*(.38+.61*go))
    put(rgb,i,c["alarm"],(abs(block-.29)<.058)*near*free*(.56+.4*go))
    split = abs(abs(y)-min(.91,.11+1.45*snap))
    put(rgb,i,c["ivory"],(split<.147)*near*max(0.,1-snap)*(.4+.62*go))
    twist = y*np.sign(x)*(-1 if part%2 else 1)
    knot = (twist*2.6+.23*np.sin(t*1.57)+pull*release)%1
    rope = (knot<.30)*np.where(near,1.,.54*release)*((y<-.12)|free|bool(release))
    put(rgb,i,c["grey"],rope*(.26+.44*go+.35*release))
    if release:
        put(rgb,i,c["alarm"],(knot>.75)*release*near*.92)
    # Hands gripping the rope at the lower corners.
    i = v["joints"]
    lower = (v["y"][i]<0)&(v["z"][i]>0)
    grip = ((v["x"][i]>0)==bool((v["blows"]//2+part)%2)) | bool(release)
    put(rgb,i,c["rust"],lower*grip*(.38+.51*bass))
    put(rgb,i,c["ivory"],lower*f.cube.diagonals[i]*grip*(.18+.78*e.thump))
    i = v["roof"]
    u,z = v["rail"][i],v["z"][i]
    recoil = abs(abs(u)-min(1.,snap*1.3))
    put(rgb,i,c["alarm"],(recoil<.23)*(z>0)*max(0.,1-snap)*go)
    if release:
        put(rgb,i,c["ivory"],((u*2+pull*.8)%1<.39)*release*.88)
    dim = .24+.76*min(1.,max(0.,min(s.togo,length-max(n,.92*v["period"]))/8))
    rgb *= dim*s.light
    # A black cut behind the hand. The luminous gap contracts to one
    # actual LED at twelve. The other half of the face stays unmarked.
    i,d,outer,mark = v["dial"][side]
    clear = np.where(abs(d-hand)<.245,0.,.22).astype(np.float32)
    for channel in range(3):
        rgb[i,channel] *= clear
    window = (d>hand+.066)&(d<.99)
    put(rgb,i,c["alarm"],window*~outer*(.52+.37*bass))
    put(rgb,i,c["ivory"],(mark<.056)*outer*(.76+.22*e.thump))
    put(rgb,i,c["coal"],(d<hand-.215)*~outer*.54)
    needle = ((d<=hand+.032)&(d>hand-.097)) | ((d>hand-.19)&(d<hand-.097)&~outer)
    put(rgb,i,c["ivory"],needle*(.71+.44*h.level+.3*speak))
    put(rgb,i,c["alarm"],(abs(d-hand-.038)<.021)*1.1)
    rgb *= s.hero_light*min(1.,f.energy*3.6)
    rgb[v["lamp"]] = c["alarm"]
