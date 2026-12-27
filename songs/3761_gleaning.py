"""Pearls by the road. The singer takes a single pale grain at a time from
under the shadow of her hand. Count them back into the hem at the near corner.
Tyres kick up ochre dust, claps shake out the pleats, headlights pass behind.
The cloth comes up at each refrain, first against one post, then over the
lintel and finally shared between the two sides like a lit window."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Pearls (Timo Jahns Remix)", "artist": "Sade", "bpm": 119.0, "seconds": 489}
SWATCHES = {"earth": "#923507", "fold": "#f58421", "rice": "#fff0c6",
            "lamps": "#a8dfff", "dust": "#c9550b"}
KNOBS = {"Pleats": Knob(1,.55,1.6), "Hand": Knob(1,.4,1.7)}
PADS = {"Gather": Pad("fire","rice"), "Lift cloth": Pad("hold","fold")}
GRAINS = 12


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    face = (z>.84)&(cube.posts | cube.corners | (abs(x)<abs(z)))
    road = np.flatnonzero(face & cube.rails & (y<0))
    i = np.flatnonzero(face & ~(cube.rails & (y<0)))
    # The hem climbs a post, folds across the lintel and falls at the far side.
    u = np.where(cube.rails,3+x,np.where(x<0,1+y,5-y))
    lane = ((z>1)*.45+(np.maximum(abs(x),abs(y))>1)*.55).astype(np.float32)
    # Twelve pockets in the cloth and twelve matching grains along the road.
    r = x[road]/.86
    cell = (r+1)*GRAINS/2
    at = np.clip(cell.astype(int),0,GRAINS-1)
    return dict(score=Score(), h=Hero("voice",285,980), x=x, y=y, z=z, lane=lane[i],
                hem=i, u=u[i], lace=cube.diagonals[i], road=road, r=r, at=at,
                seed=abs(cell-at-.5)<.118, edge=z[road]>1,
                verges=np.flatnonzero(cube.rails & (abs(z)<abs(x))),
                rear=np.flatnonzero((z<-.84)&~face & (cube.posts|cube.corners|(abs(x)<abs(z)))),
                grain=cube.rng.random(cube.n).astype(np.float32),
                beat=0., stamp=99., shake=99., since=99., picked=0, hand=-1., aim=-1.,
                side=1, turn=0, start=0, age=99., sag=0., breeze=0., traffic=99., direction=1, falling=[])


def band(d,w):
    return np.clip(.5+32*(w-abs(d)),0,1)


def add(rgb,i,colour,a):
    j = np.flatnonzero(a>.008)
    rgb[i[j]] += colour*a[j,None]


def render(f,rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v["falling"].clear()
        v.update(beat=0.,stamp=99.,shake=99.,since=99.,picked=0,hand=-1.,aim=-1.,side=1,
                 turn=0,start=0,age=99.,sag=0.,traffic=99.,h=Hero("voice",285,980))
    h = v["h"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    for name in ("beat","stamp","shake","since","age","traffic"):
        v[name] += b
    if e.kick or s.drop:
        v["stamp"] = 0.
    if e.snap:
        v["shake"] = 0.
    if s.drop:
        v.update(age=0.,turn=s.drops,start=e.beats,picked=GRAINS)
        if f.track and f.track.phrase:
            ph = f.track.phrases
            v["turn"] = max(s.drops,sum(p.kind=="chorus" and (not k or ph[k-1].kind!="chorus")
                                        for k,p in enumerate(ph) if p.time <= (f.track.elapsed or 0)+.2*s.span))
        v["side"] = (-1,1,-1,1,1,-1)[(v["turn"]-1)%6]
    n, age, t = e.beats-v["start"],v["age"],v["beat"]
    act = (n//32+v["turn"])%4
    k, a = v["stamp"],v["shake"]
    if e.beat and n%16==(6 if act%2 else 11) and v["traffic"]>8:
        v.update(traffic=0.,direction=-v["direction"])
    # The hand advances a grain on a syllable. Between lines, a slower pick by ear.
    take = h.note or f.pad["Gather"].pressed or (e.beat and v["since"]>2.6 and e.rumble>.18)
    if take:
        if v["picked"]>=GRAINS and age>8:
            v["picked"] = 0
            v["side"] *= -1
        v["picked"] = min(GRAINS,v["picked"]+1)
        v["aim"] = -1+(2*v["picked"]-1)/GRAINS
        v["since"] = 0.
        if age>8:
            v["falling"] = v["falling"][-3:] + [[0.,v["aim"],v["side"]]]
    v["hand"] += (v["aim"]-v["hand"])*(1-np.exp(-b/.16))
    lift = max(float(f.pad["Lift cloth"].held),min(1.,max(0.,(15-age)/5)))
    go = max(s.drive,lift)
    shade = .19+.81*max(0.,min(1.,s.togo/9))
    breathe = max(h.level,np.exp(-v["since"]/.45))
    v["breeze"] += b*(.65+.78*go)
    v["sag"] += (e.rumble-v["sag"])*(1-np.exp(-b/.22))
    low = v["sag"]
    # Wheels throw fans of dust down both verges. At night one beam catches
    # the tops of the posts and two smaller ones slide past behind.
    i = v["verges"]
    z, y, x = v["z"][i],v["y"][i],v["x"][i]
    spread = 1-z-2.43*k
    cloud = band(spread,.26+.26*low)*max(0.,1.-k*.84)
    grit = v["grain"][i]
    near = (z>.64-low*.94) & (y<0)
    add(rgb,i,c["earth"],near*(.38+.61*go)*(grit>.27))
    add(rgb,i,c["dust"],cloud*(y<0)*(.27+.82*go)*(.45+.55*grit))
    snap = band(z-1+2.7*a,.29)*max(0.,1.-a)
    add(rgb,i,c["fold"],snap*(y>0)*go)
    if lift:
        add(rgb,i,c["fold"],(y>0)*(x*v["side"]<0)*(z>-.25)*lift)
    i = v["rear"]
    x,y = v["x"][i],v["y"][i]
    lamps = x*v["direction"]+1.5-.64*v["traffic"]
    if v["traffic"]<5:
        add(rgb,i,c["lamps"],band(abs(lamps)-.21,.059)*(y<-.83)*.85)
        add(rgb,i,c["earth"],band(lamps,.48)*(y<-.27)*.52)
    # A dim second edge of dust hangs in the air after the kick.
    edge = .45*np.sin(t*.67+x)+.18*x
    add(rgb,i,c["earth"],band(y-edge,.15+.24*low)*go*(.54+.44*e.thump))
    rgb *= shade*s.light
    # Collect grains in the corner the singer is facing. Her fingers leave
    # gaps in the road, which the next kick briefly fills with copper.
    i,side = v["road"],v["side"]
    r = v["r"]*side
    index = v["at"] if side==1 else GRAINS-1-v["at"]
    count = v["picked"]
    shadow = band(r-v["hand"],(.12+.11*breathe)*f.knob["Hand"])
    track = (1-.98*shadow)*(.30+.27*go)
    add(rgb,i,c["dust"],track*(~v["edge"])*shade*s.light)
    add(rgb,i,c["earth"],track*v["edge"]*.50*shade*s.light)
    shock = band(r+1-2.45*k,.36)*max(0.,1.-k)
    add(rgb,i,c["fold"],shock*go*shade*s.light)
    grain = (index>=count) & v["seed"]
    add(rgb,i,c["rice"],grain*(.89+.47*breathe)*(1-shadow)*s.hero_light)
    arrival = 0.
    for one in v["falling"]:
        one[0] += b
        q = min(1.,one[0]/.70)
        delta = v["r"]*one[2]-one[1]+(1+one[1])*q*q
        add(rgb,i,c["rice"],band(delta,.062)*s.hero_light*(q<1))
        arrival = max(arrival, max(0.,1-abs(one[0]-.71)*4))
    v["falling"] = [one for one in v["falling"] if one[0]<1]
    bright = s.hero_light*(.45+.55*shade)
    add(rgb,i,c["rice"],band(r-v["hand"]-.14,.052)*breathe*bright)
    # Each refrain raises the hem in a different way. The second lifts
    # it across the lintel. The last two unfurl both ends at once.
    i, lane = v["hem"],v["lane"]
    u = v["u"] if side==1 else 6-v["u"]
    twin = v["turn"]>=5 and lift>0
    if twin:
        u = np.minimum(u,6-u)
    flutter = .095*np.sin(5*u+lane*2-v["breeze"]*1.9)
    extension = (2.22,3.54,2.82,4.3,2.38,3.05)[(v["turn"]-1)%6]
    raised = lift*min(1.,.32+age*.68)*extension
    if f.pad["Lift cloth"].held:
        raised = max(raised,2.9)
    quiet = min(1.,.34+s.opened/22) if not v["turn"] else 1.
    long = (.66+.49*count/GRAINS+.68*go+.34*low)*quiet
    if n//8%2:
        long += .28*np.sin(np.pi*t/2)
    top = long+(extension-long)*lift
    top = max(raised, top)
    cut = u+flutter+.15*lane
    pleat = np.cos((u*12+2.6*lane)*f.knob["Pleats"]-v["breeze"]-3*low)
    cloth = (cut<top)&(pleat>-.48-.36*lift)
    body = shade*s.light*(.43+.43*go+.22*lift)
    add(rgb,i,c["earth"],cloth*body)
    add(rgb,i,c["fold"],cloth*(.19+.44*lift+.24*low)*body)
    seam = band(cut-top,.093)+band(cut-.18-2.85*a,.22)*max(0.,1.-a)
    add(rgb,i,c["fold"],seam*body)
    # The far fold takes the backbeat in the opposite direction.
    far = 6-u
    fringe = (far<.5+.8*low+.45*go)&(np.sin(13*far+2*lane+v["breeze"])>.08)
    add(rgb,i,c["earth"],fringe*body*.83*quiet)
    add(rgb,i,c["fold"],band(far-1.94+2.4*a,.24)*max(0.,1.-a)*body)
    if act in (1,3) or lift:
        add(rgb,i,c["dust"],band(u-3-.46*np.sin(t*.8),.20+.25*low)*body*(lane>.4))
    # The pocket of pearls rises as a body, with a separate glint per syllable.
    pocket = .06+max(0.,raised-.32)+.12*low
    dist = abs(u-pocket)
    pearls = (dist<.15+.46*count/GRAINS)&((np.cos(38*u+lane*3)>.1)|v["lace"])
    add(rgb,i,c["rice"],pearls*bright*(.56+.28*breathe+.26*lift))
    flash = band(dist-.14-v["since"]*1.1,.10)*max(0.,1.-v["since"])
    add(rgb,i,c["rice"],flash*bright)
    add(rgb,i,c["rice"],band(u-.38*arrival,.21)*bright*arrival)
    rgb *= min(1.,.18+3*f.energy)
