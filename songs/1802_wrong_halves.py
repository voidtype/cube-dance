"""Split. Two torn halves of a violet banknote, trying to match across
a black gap. The whistle checks a gold security thread against the other
half. The bass shoves the print out of register. On the drop the gold joins,
the teeth mesh, then the snare tears it apart again. Second time they try
top to bottom and rip through both layers of the folded paper."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Split", "artist": "Missin", "bpm": 174.0, "seconds": 253}
SWATCHES = {"print": "#6304ff", "back": "#4208dc", "torn": "#df8fff",
            "foil": "#ff9100", "match": "#fff1a1"}
KNOBS = {"tear": Knob(1., .35, 1.6), "serration": Knob(1., .15, 1.8)}
PADS = {"fit": Pad("hold","match"), "rip": Pad("fire","torn")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    portrait = cube.posts
    depth = cube.rails & (abs(z)<abs(x))
    across = cube.rails & ~depth
    # The jagged edge of the same tear, seen across adjacent strips.
    sides = []
    for mask,u,v in ((across,x,y),(portrait,y,x)):
        i = np.flatnonzero(mask)
        lane = np.rint((abs(z[i])-abs(v[i]))*9)
        sides.append((i,u[i],np.sign(v[i]),lane,z[i]>0))
    j = np.flatnonzero(depth)
    corners = np.flatnonzero(cube.corners)
    return dict(score=Score(), hero=Hero("lead",340,810), sheets=sides, ends=j,
                depth=z[j], high=y[j]>0, right=x[j]>0, corners=corners,
                cross=cube.diagonals[corners], pair=x[corners]*y[corners]>0,
                front=z[corners]>0, age=9., blow=9., breakage=9., stamp=9.,
                register=0., target=0., low=0., start=0, count=0, cut=1, cycle=0.,
                ink=np.zeros((cube.n,3),np.float32))


def lay(rgb,i,shade,level):
    j = np.flatnonzero(level>.015)
    rgb[i[j]] += level[j,None]*shade


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(age=9., blow=9., breakage=9., stamp=9., start=0, count=0,
                 register=0., target=0., low=0., cycle=0., hero=Hero("lead",340,810))
        v["ink"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats, count=s.drops, cut=1)
        if f.track and f.track.phrase:
            seq = f.track.phrases
            v["count"] = max(s.drops,sum(p.kind=="chorus" and
                (not j or seq[j-1].kind!="chorus") for j,p in enumerate(seq)
                if p.time <= (f.track.elapsed or 0)))
    n = e.beats-v["start"]
    second = v["count"]>=2
    v["cycle"] += b
    v["blow"] = 0. if e.kick or s.drop else v["blow"]+b
    rip = f.pad["rip"].pressed or e.snap
    if rip:
        v["cut"] *= -1
    v["breakage"] = 0. if rip else v["breakage"]+b
    v["age"] = 0. if f.pad["rip"].pressed else v["age"]+b
    v["stamp"] += b
    if h.note or (h.on and abs(v["target"]-h.pitch)>.25 and v["stamp"]>.36):
        v.update(stamp=0., target=h.pitch)
    v["register"] += (v["target"]-v["register"])*(1-np.exp(-b/.09))
    v["low"] += (min(1.,e.rumble)-v["low"])*(1-np.exp(-b/.16))
    low,k,r = v["low"], v["blow"], v["breakage"]
    open_up = min(1.,max(0.,(10-s.since)/2))
    go = max(s.drive,open_up)
    press = max(0.,1-k/.72)**2
    slash = max(0.,1-r/1.15)
    time = v["cycle"]
    # The first eight beats weld the halves. Every second bar the backs
    # turn out. Every four bars one half is inverted, every eight a new cut.
    weld = max(float(f.pad["fit"].held),min(1.,max(0.,(7.8-s.since)/4)))
    main = (int(second)+n//32)%2 if go>.42 else 0
    mirror = n//8%2
    folded = n//16%2
    tremor = .5-.5*np.cos(time*np.pi/4)
    apart = (.19+.26*tremor)*(1-go)+(.235+.19*slash-.158*press)*go
    apart = max(apart,.68*max(0.,1-v["age"]/2))
    apart *= f.knob["tear"]*(1-weld)
    # Teeth slide into the opposing notches. Under the torn lip is a band
    # of engraved ink with darker gaps cut across it like a serial number.
    for axis,(i,u,side,lane,front) in enumerate(v["sheets"]):
        gain = np.where(front,1.,.39*open_up*(side==1-2*mirror)).astype(np.float32)
        if axis==main:
            tooth = (lane*side*(1-2*folded)*.095 + .11*side*v["cut"])*f.knob["serration"]
            seam = tooth+.32*(low-.35)*(1-2*mirror)
            if second:
                seam += .24*np.sin(time*1.57)*side
            edge = u-seam
            dist = abs(edge)-apart*(1+.24*lane*v["cut"])
            width = .22+.11*go+.06*press+.15*open_up
            stripes = np.cos(38*dist+lane*2+side*3+time*.9)
            ink = (dist>0)*(dist<width)*(.65+.35*(stripes>0))
            lay(rgb,i,c["print"],ink*gain*(.53+.44*go))
            lay(rgb,i,c["torn"],(abs(dist)<.062)*gain*(.52+.36*go))
            metal = abs(dist-.15)<(.035+.041*open_up)
            lay(rgb,i,c["foil"],metal*gain*(.4+.54*low))
            lay(rgb,i,c["match"],(abs(edge)<.1)*gain*weld)
            # Split the picture cleanly, even while the ink is still wet.
            gap = i[(dist<-.075)&front]
            v["ink"][gap] = 0
            rgb[gap] = 0
        else:
            # The registration marks are deliberately misaligned until
            # the joint closes. Snare peels them away from opposite ends.
            offset = (.24+.27*tremor)*side*(1-weld)*(1-2*mirror)
            row = (u-offset)*(.98+.53*folded)+.115*lane+.19*low
            teeth = abs(row-np.rint(row))<(.09+.067*go+.045*open_up)
            peel = abs(u*side*v["cut"]-1.02+2.55*r)
            lay(rgb,i,c["print"],teeth*gain*(.55+.32*go))
            lay(rgb,i,c["torn"],(peel<.21)*gain*go*(.51+.39*slash))
            lay(rgb,i,c["back"],(abs(u)>.55)*gain*.84*press*go)
    # The kick crumples the short edges towards the audience. A clap
    # sends the top pair back through the fold, hats catch their ridges.
    j,z = v["ends"],v["depth"]
    high = v["high"] ^ bool(mirror)
    wave = np.where(high, z-.91+r*2.22, z+.95-k*2.36)
    body = np.clip((.34-abs(wave))*7,0,1)
    veins = abs(np.sin(7*z+3.1*low))<.47
    lay(rgb,j,c["print"],(body+.57*veins*(v["right"]==bool(folded))*open_up)*go)
    hat = min(1.,e.air*3)*max(0.,1-abs(f.audio.beat-.5)*5)
    lay(rgb,j,c["foil"],(abs(wave)<.104)*go*(.6+.4*hat))
    lay(rgb,j,c["torn"],veins*high*hat*.53)
    i = v["corners"]
    match = v["pair"]==bool(mirror)
    paper = (match ^ v["cross"]) & v["front"]
    lay(rgb,i,c["print"],paper*(.35+.56*low+.27*press))
    lay(rgb,i,c["foil"],(~paper)*v["front"]*open_up*.78)
    lay(rgb,i,c["back"],(~v["front"])*match*open_up*.47)
    # Short persistence in the ink only. The gold thread moves instantly.
    ink = v["ink"]
    ink += (rgb-ink)*(1-np.exp(-b/(.025 if s.since<.3 else .106)))
    rgb[:] = ink
    rgb *= s.light*(.17+.83*min(1.,s.togo/9))*(1-.18*h.shine)
    i,u,side,lane,front = v["sheets"][1-main]
    pos = (v["register"]-.5)*1.04
    thread = abs(u-pos*(1 if weld>.4 else side)-.055*lane)
    hot = max(np.exp(-v["stamp"]/.46),h.level)
    gold = front*(thread<.115+.105*hot)*s.hero_light
    rgb[i[gold>.5]] *= .10
    lay(rgb,i,c["foil"],gold*(.68+.32*hot))
    lay(rgb,i,c["match"],gold*(thread<.041)*hot*.68)
    rgb *= min(1.,.13+3.5*f.energy)
