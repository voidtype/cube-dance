"""Delta Heavy's Oscillator as an electric hedge trimmer. Two sliding
combs grind across the front sill, driven by the bass growl. Each pitched
stab catches one tooth, each snare lops a bite out of the hedge.
The motor tears free at the drop, shaving both uprights in a single
stroke with a fountain of leaves over the roof. It comes back inverted."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Oscillator", "artist": "Delta Heavy", "bpm": 174.0, "seconds": 251}
SWATCHES = {"leaf": "#4af600", "yew": "#00853e", "blade": "#ffcc00",
            "edge": "#fffda6", "motor": "#ff4900"}
KNOBS = {"stroke": Knob(1,.28,1.6), "shavings": Knob(1,.1,1.65)}
PADS = {"shear": Pad("fire","blade"), "invert": Pad("toggle","leaf")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T
    # Separate rods of each truss carry the two halves of the cutter.
    rail = cube.rails & (abs(z)>1.01)
    row = np.where(cube.posts,abs(x)>1.15,abs(y)>1.15)
    leaf = cube.rng.random(cube.n).astype(np.float32)
    return dict(score=Score(),h=Hero("lead",305,630),bass=Hero("bass",55,245),
                x=x,y=y,z=z,row=np.where(row,1.,-1.).astype(np.float32),leaf=leaf,
                sill=np.flatnonzero(rail & (z>0)),stem=np.flatnonzero(cube.posts & (z>0)),
                roof=np.flatnonzero(cube.rails & ~rail),
                corner=np.flatnonzero(cube.corners & (z>0)),
                rear=np.flatnonzero(cube.posts & (z<0)), trim=np.zeros((2,8),np.float32),
                time=0.,cut=9.,kick=9.,run=99.,start=0,turn=0,stroke=0.,step=1,
                slug=0.,bite=0.,pick=0.,strike=9.,flick=0,clouds=[])


def dye(rgb,i,tone,a):
    j = np.flatnonzero(a>.015)
    rgb[i[j]] += a[j,None]*tone


def comb(u, jaw, motion, count):
    # Flat back, short bevel, black clearance. Alternate rows cross.
    d = abs(u*count+.5*jaw*motion)
    tip = d-np.floor(d)
    return np.clip((.52-tip)*16,0,1),tip<.135


def render(f,rgb):
    v,c = f.state, f.colour
    if f.discontinuity:
        v.update(h=Hero("lead",305,630),bass=Hero("bass",55,245),
                 time=0.,cut=9.,kick=9.,run=99.,start=0,turn=0,stroke=0.,step=1,
                 slug=0.,bite=0.,pick=0.,strike=9.,flick=0,clouds=[])
        v["trim"].fill(0.)
    h, bass = v["h"],v["bass"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    bass.hear(f.audio,e,f.dt,s.span)
    v["time"] += b
    v["run"] += b
    if s.drop or f.pad["shear"].pressed:
        v.update(run=0.,start=e.beats,turn=s.drops,step=1,stroke=0.)
        v["trim"].fill(0.)
        if f.track and f.track.phrase:
            v["turn"] = 1+int(any(p.kind=="chorus" and p.end is not None and
                               p.end<(f.track.elapsed or 0)-16*s.span for p in f.track.phrases))
    n = e.beats-v["start"]
    t,age = v["time"],v["run"]
    rush = min(1.,max(0.,(11-age)/3))
    go = max(s.drive,rush)
    act = n//32%4
    invert = (v["turn"]>=2) != f.pad["invert"].active
    sign = -1 if invert else 1
    v["strike"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    if h.note or (h.on and abs(h.pitch-v["pick"])>.19 and v["strike"]>.28):
        v.update(pick=h.pitch,strike=0.,flick=1-v["flick"])
    accent = max(h.level,np.exp(-v["strike"]/.44))
    here = 1.6*v["pick"]-.8
    # On each bass attack the eccentric changes ends. A held growl
    # keeps the motor running, opening its travel as the timbre opens.
    if bass.note or e.kick:
        v["step"] *= -1
    v["slug"] += b*(.16+(.48+1.13*bass.pitch)*bass.level)*(.35+.65*go)
    dest = v["step"]*(.22+.62*bass.level)+.45*np.sin(6.283*v["slug"])
    v["stroke"] += (dest-v["stroke"])*(1-np.exp(-b/.096))
    move = v["stroke"]*f.knob["stroke"]
    k = v["kick"]
    i = v["sill"]
    x = v["x"][i]
    bottom = v["y"][i]*sign<0
    teeth,lip = comb(x,v["row"][i],move,3.5+(n//8%2))
    # Kick drives the motor block from its stop into the blade.
    way = -1 if n//16%2 else 1
    motor = abs(x*way+.78-.58*e.thump)<.18+.17*e.thump
    rail = bottom | ((age<10 or (act==2 and s.drops>0 and go>.45 and s.togo>16)) & ~bottom)
    # A spray climbs off the moving teeth, crosses the front lip,
    # then tumbles over the roof in broken curls.
    spray = np.zeros_like(x)
    for plume in v["clouds"]:
        slip = 1.1 - 2.25*plume[0]
        spray = np.maximum(spray,np.clip(1.5-abs(x-(1-2*plume[1])*slip)*3.5,0,1))
    if age<2.3:
        spray = np.maximum(spray,np.clip(1.4-abs(abs(x)-1.55+age*1.25)*2.8,0,1))
    grass = spray*(~bottom)*(v["leaf"][i]>.24)*(.12+.85*go)*f.knob["shavings"]
    dye(rgb,i,c["leaf"],grass)
    teeth *= 1-.78*np.minimum(grass,1)
    dye(rgb,i,c["blade"],teeth*rail*(.77+.22*bass.level)*(~motor))
    dye(rgb,i,c["motor"],motor*rail*(.62+.45*e.thump))
    dye(rgb,i,c["edge"],lip*rail*(.34+.51*e.air))
    # The note jams a specific tooth. A cut sends its twin up the post.
    jam = abs(x-here)<.16+.11*accent
    dye(rgb,i,c["edge"],jam*bottom*accent*1.25)
    dye(rgb,i,c["yew"],(~rail)*(abs(x)<.28+.56*e.rumble)*(.58+.39*go))
    dye(rgb,i,c["leaf"],(~rail)*jam*(.51+.47*accent))
    v["cut"] += b
    v["trim"] *= np.exp(-b/(4.6 if go>.5 else 2.3))
    if e.snap or f.pad["shear"].pressed:
        v["cut"] = 0.
        v["bite"] = here
        a = int(np.clip((here+1)*4,1,6))
        v["trim"][v["flick"],a-1:a+2] = 1.
        v["clouds"] = v["clouds"][-2:]+[[0.,v["flick"]]]
    j = v["stem"]
    u = v["y"][j]*sign
    side = (v["x"][j]>0).astype(int)
    removed = v["trim"][side,np.clip(((u+1)*4).astype(int),0,7)]
    # Each stalk has different whorls of leaves. The blade climbs in
    # one cut at the drop, then trades sides and doubles back on itself.
    live = age<10 or (s.drops>0 and s.storm>.49 and go>.42 and s.togo>16)
    if age<2:
        high = -1.+min(2.,age*1.58)
    elif live:
        high = .77*np.cos((age-2)*np.pi/(2 if act==1 else 4)+side*(np.pi if n//8%2 else 0))
    else:
        high = -.64+.34*np.sin(.57*t+side*2.5)+.27*e.thump
    delta = u-high
    leaves = np.sin(15*u+3*side+v["row"][j]*1.2+move*.68)>.03
    width = .15+.11*go+.31*bass.level+.21*rush
    metal = abs(delta)<width
    hedge = (delta>width)&(removed<.52)&leaves
    dye(rgb,j,c["yew"],hedge*(.83+.32*go))
    dye(rgb,j,c["leaf"],hedge*(v["leaf"][j]>.56)*(.56+.44*e.rumble))
    blade,tip = comb(delta,v["row"][j],move,4.6 if act!=3 else 3.)
    dye(rgb,j,c["blade"],metal*blade*(.69+.35*go))
    dye(rgb,j,c["motor"],(abs(delta+width)<.105)*(.52+.4*e.thump))
    dye(rgb,j,c["edge"],metal*tip*(.36+.65*accent))
    sever = abs(u-v["bite"]-v["cut"]*.8)<.24
    dye(rgb,j,c["edge"],sever*(side==v["flick"])*max(0.,1-v["cut"])*go)
    dye(rgb,j,c["leaf"],(abs(u+1-1.74*k)<.34)*max(0.,1-k)*go)
    # Shredded green ribbons pour over the roof and down the far side.
    q = v["roof"]
    z = v["z"][q]
    top = v["y"][q]*sign>0
    shreds = np.zeros_like(z)
    for plume in v["clouds"]:
        plume[0] += b
        trail = z-1+1.42*plume[0]
        right = (v["x"][q]>0)==plume[1]
        shreds = np.maximum(shreds,np.clip(1-abs(trail)*1.55,0,1)*right)
    v["clouds"] = [p for p in v["clouds"] if p[0]<2.]
    shard = v["leaf"][q]>.62-.26*rush
    dye(rgb,q,c["leaf"],shreds*shard*top*(.39+.76*go)*f.knob["shavings"])
    dye(rgb,q,c["motor"],(~top)*(abs(z-1+2*k)<.4)*go)
    if live:
        r = v["rear"]
        fall = (v["y"][r]*sign+age*1.16+.3*np.sign(v["x"][r]))%2
        dye(rgb,r,c["leaf"],(fall<.54)*(v["leaf"][r]>.36)*(.52+.32*rush)*f.knob["shavings"])
    q = v["corner"]
    top = v["y"][q]*sign>0
    pair = (v["x"][q]>0)==bool(v["flick"])
    cross = f.cube.diagonals[q]
    dye(rgb,q,c["leaf"],top*(pair!=cross)*(.47+.49*e.crack))
    dye(rgb,q,c["motor"],(~top)*(cross | (e.thump>.45))*(.43+.56*e.thump))
    dye(rgb,q,c["blade"],(pair==top)*rush*(~cross)*.82)
    rgb *= s.light*(.17+.83*min(1.,s.togo/8))*(.82+.4*rush)
    dye(rgb,j,c["edge"],(abs(u-here)<.135)*(side==v["flick"])*accent*s.hero_light)
    rgb *= min(1.,.24+3*f.energy)
