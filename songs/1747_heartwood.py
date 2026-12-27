"""Remember When. Ten summers to a phrase, read backwards through an oak.
A narrow line of spring wood and a band of honey travel together, skipping
a burnt notch. The tune finds pairs of matching green buds on the cut face.
Only the oldest rings move in the break. At the drop the acorn splits and
the years grow out again, then from two hearts after the next break."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Remember When", "artist":"High Contrast", "bpm":172.99, "seconds":438}
SWATCHES = {"sap":"#90ff21", "spring":"#ffe599", "honey":"#fe880d", "bark":"#a43403", "bud":"#edffbe"}
KNOBS = {"growth":Knob(1,.25,2), "rain":Knob(1,.45,1.55)}
PADS = {"acorn":Pad("fire","sap"), "twins":Pad("toggle","spring")}
SUMMERS = np.array([.42,.20,.33,.55,.27,.36,.17,.48,.22,.31],np.float32)


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    # A knot at the foot, then at either shoulder, then halfway up a post.
    # The radii carry right through the timber to the far edges.
    rings = []
    for a,b in ((0,-.96),(-.94,.88),(.95,.04),(.16,.94),(-.94,-.22),(.88,-.93)):
        dx,dy = x-a,y-b
        r = np.sqrt(dx*dx+dy*dy+.79*(z-.94)**2)
        grain = np.arctan2(dy,dx)
        k = (.046*np.sin(4*grain+3*r)+.024*np.sin(9*grain-2*r))*np.minimum(r,1.)
        rings.append(((r+k)*1.52,r))
    j = np.flatnonzero(z>.78)
    # Unroll from the bottom centre in both directions to the crown.
    path = np.where(y<=-np.abs(x),np.abs(x),np.where(y>=np.abs(x),4-np.abs(x),2+y))
    return dict(score=Score(),hero=Hero("lead",278,890), rings=rings, front=j,path=path[j],
                branch=np.sign(x[j]), depth=np.where(z>.68,1.,np.where(z>-.52,.61,.3)).astype(np.float32),
                foot=np.flatnonzero(y<-.77), roots=np.hypot(x,z-.91)[y<-.77],
                crown=np.flatnonzero(y>.77), limb=np.hypot(x,z-.91)[y>.77],
                scar=(x*y>.25)&(z>.72), outer=cube.diagonals,
                t=0.,year=0.,push=0.,pulse=9.,crack=9.,age=9.,bud=0.,
                pitch=.4,base=0.,side=1,first=0,wake=99.,knot=0,low=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",278,890),t=0.,year=0.,push=0.,age=9.,
                 pulse=9.,crack=9.,wake=99.,bud=0.,base=0.,first=0,knot=0,low=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(first=e.beats,year=0.,push=0.,knot=(s.drops-1)%6)
    v["wake"] = 0. if s.drop or f.pad["acorn"].pressed else v["wake"]+b
    v["pulse"] = 0. if e.kick or s.drop else v["pulse"]+b
    v["crack"] = 0. if e.snap else v["crack"]+b
    v["age"] += b
    v["t"] += b
    n = e.beats-v["first"]
    if e.beat and n and n%32==0:
        v["knot"] = (v["knot"]+(1 if s.scene%2 else 2))%6
    twin = ((s.drops>=2 and s.scene%2==0) or (s.scene%3==2 and n%32>=16)) ^ f.pad["twins"].active
    age = v["wake"]
    grow = min(1.,max(0.,(10-age)/2))
    go = max(grow,s.drive)
    out = grow>0 or (s.drops and s.storm>.56)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.16))
    low = v["low"]
    if h.note or (h.on and v["age"]>.34 and abs(h.pitch-v["pitch"])>.15):
        v.update(age=0.,pitch=h.pitch,side=-v["side"],base=v["bud"])
        v["bud"] = .26+3.43*h.pitch
        if abs(v["base"]-v["bud"])<.46:
            v["bud"] = (v["bud"]+1.04)%3.85
    if e.kick:
        v["push"] += .18*go
    kick = v["push"]*(1-np.exp(-b/.13))
    v["push"] -= kick
    v["year"] += (1 if out else -1)*f.knob["growth"]*(kick+b*(.105+.075*go+.46*grow))
    # Each successive spring varies in width. A snare tears a charcoal
    # wedge into two rings. The following bar lets them grow together.
    d,r = v["rings"][v["knot"]]
    if twin:
        d2,r2 = v["rings"][(v["knot"]+3)%6]
        d,r = np.minimum(d,d2),np.minimum(r,r2)
    depth = v["depth"]
    u = d-v["year"]+.12*np.sin(v["t"]*.55+d*3)
    whole = np.floor(u)
    gap = u-whole
    wet = SUMMERS[(whole.astype(np.int32)+s.scene*3)%10]
    width = (.083+wet*(.29+.24*go)+.116*low+.115*grow)*f.knob["rain"]
    width *= (.32+.68*depth)
    scar = v["scar"] & (np.abs(gap-.35)<.14+.24*e.crack) & (n//8%2==1)
    ring = (gap<width)&~scar
    if s.calm>5 and grow==0:
        ring &= (r<1.55+.31*np.sin(v["t"]*.34)) | ((gap<.063)&(depth>.7))
    # Darkness between the rings stays crisp even on a heavy bass note.
    power = depth*(.55+.29*go+.29*grow)
    rim = ring&(gap<.071+.055*grow)
    heart = ring&~rim&(gap<width*.74)
    late = ring&~rim&~heart
    rgb[late] = power[late,None]*c["bark"]
    rgb[heart] = power[heart,None]*c["honey"]
    rgb[rim] = power[rim,None]*c["spring"]
    if grow:
        # A pushed-out first year with a green heart left inside it.
        shell = np.abs(r-(age*.95+.12))
        i = np.flatnonzero(shell<.25)
        rgb[i] = c["spring"] if age>.6 else c["sap"]
        rgb[r<.21+.07*e.thump] = c["sap"]*grow
    # Root pressure from the kick and a crack along the high branches.
    k,a = v["pulse"],v["crack"]
    if k<.92:
        cut = v["roots"]-2.5*k
        i = v["foot"][(cut<.22)&(cut>-.4)]
        rgb[i] = c["honey"]*(.27+.82*go)
    if a<.85:
        split = np.abs(v["limb"]-(2.1-2.65*a))
        i = v["crown"][split<.22]
        rgb[i] = c["spring"]*(.18+.73*go)
        rgb[v["outer"]&v["scar"]] = c["bark"]*(.26+e.crack)
    draw = min(1.,max(0.,s.togo/8))
    rgb *= s.light*(.19+.81*draw)*(.97-.18*h.shine)
    # Paired buds at the same height. On the answer the second sprout
    # is the reflection through the heartwood instead.
    path = v["path"]
    if n//16%2:
        path = np.where(v["branch"]<0,4-path,path)
    j = v["front"]
    opening = max(h.level,np.exp(-v["age"]/.53))
    p = v["bud"]+.17*np.sin(.77*v["t"])
    gap = np.abs(path-p)
    main = v["branch"]==v["side"]
    bud = gap<(.12+.155*opening)*np.where(main,1.,.74)
    rgb[j[gap<.19+.17*opening]] *= .11
    rgb[j[bud]] = c["sap"]*(.35+.8*opening)*s.hero_light
    rgb[j[(gap<.093)&main]] = c["bud"]*(.32+.87*opening)*s.hero_light
    if v["age"]<1.5:
        old = np.abs(path-v["base"])<.13
        rgb[j[old&~bud]] = c["honey"]*(1-v["age"]/1.5)*s.hero_light
    # For the first two beats keep the splitting seed in front of the buds.
    if age<2.35:
        seed = np.abs(r-(.1+.88*age))
        rgb[(seed<.48)&(depth>.7)] *= .07
        rgb[(seed<.30)&(depth>.7)] = c["sap"]*s.hero_light
        rgb[(seed<.075)&(depth>.7)] = c["bud"]*s.hero_light
    rgb *= min(1.,.16+3*f.energy)
