"""Flashdance. A bucket tips on the front lintel with each sung syllable.
Staggered copies of one parabola fall down the truss and rebound from a
steel blue pool. A dark crouch cuts into the pool, rimmed in stage amber.
At the chorus the splash hangs suspended while the shadow arches and turns
through it. Later choruses catch the rebound and spin it back the other way."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Flashdance - Radio Version", "artist": "Deep Dish", "bpm": 126.0, "seconds": 281}
SWATCHES = {"pool": "#005cbe", "water": "#199df2", "ice": "#d0faff", "stage": "#ff7909"}
KNOBS = {"gravity": Knob(1, .4, 1.8), "arch": Knob(1, .5, 1.45)}
PADS = {"bucket": Pad("fire", "ice"), "suspend": Pad("hold", "water")}


def setup(cube):
    at = Place(cube)
    active = np.flatnonzero(cube.xyz[:,2]>-.67)
    x,y,z = (cube.xyz[active]/1.3).astype(np.float32).T
    lane = at.lane[active].astype(np.float32)
    # Height and horizontal distance in the plane of the proscenium.
    # The crossing strips catch the splash from slightly different angles.
    return dict(score=Score(),hero=Hero("voice",320,880),x=x,y=y,z=z,grain=at.grain[active],active=active,buf=np.zeros((len(active),3),np.float32),
                back=np.where(z>.64,1.,np.where(z>-.5,.45,.095)).astype(np.float32),
                lace=cube.diagonals[active], lane=lane,fall=y+.24*lane,
                floor=np.flatnonzero(y<-.74),lip=np.flatnonzero((y>.75)&(z>.62)),
                spill=0.,clock=0.,turn=0.,kick=9.,snap=9.,call=9.,side=1,
                bass=0.,base=0,cast=[],caught=0.,heel=-1)


def add(rgb,c,amount,idx=None):
    if idx is None:
        amount = amount.astype(np.float32,copy=False)
        for j in range(3):
            rgb[:,j] += c[j]*amount
        return
    a = np.flatnonzero(amount>.008)
    if len(a):
        i = idx[a]
        for j in range(3):
            rgb[i,j] += c[j]*amount[a]


def render(f,out):
    v,c = f.state,f.colour
    rgb = v['buf']
    rgb.fill(0)
    if f.discontinuity:
        v.update(hero=Hero("voice",320,880),kick=9.,snap=9.,call=9.,cast=[],caught=0.,
                 base=0,spill=0.,bass=0.,turn=0.,side=1)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    x,y,z,lane = v["x"],v["y"],v["z"],v["lane"]
    if s.drop:
        v.update(base=e.beats,caught=1.,turn=0.,spill=.0 if s.drops%2 else .97)
    n = e.beats-v["base"]
    scene = (s.scene+s.drops)%4
    flip = 1 if n//8%2 else -1
    snap = v["snap"] = 0. if e.snap else v["snap"]+b
    kick = v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    if e.kick:
        v["heel"] *= -1
    v["call"] += b
    if h.note or f.pad["bucket"].pressed:
        v["call"] = 0.
        v["side"] *= -1
        v["cast"] = v["cast"][-2:]+[[0.,v["side"],.22+.46*h.pitch]]
    held = f.pad["suspend"].held or f.freeze or s.since<3.6
    fan = max(0.,min(1.,(12-s.since)/3))
    go = max(s.drive,fan)
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.16))
    bass = v["bass"]
    v["caught"] += (float(held)-v["caught"])*(1-np.exp(-b/.46))
    frozen = v["caught"]
    v["clock"] += b
    v["turn"] += b*(.23+go*.54+frozen*.85)*(-1 if s.drops%2==0 else 1)
    speed = (.34+.47*go+.24*bass)*f.knob["gravity"]*(not held)
    v["spill"] += b*speed*(-1 if f.reverse else 1)
    t = v["turn"]
    # The moving silhouette is a dark cut through the lit water. Change
    # from a shallow crouch to a long backbend and twist around the waist.
    rise = (.17+.16*h.shine+.52*frozen+.27*fan)*f.knob["arch"]
    centre = -.76+rise+.18*np.sin(t)
    tilt = .42*np.cos(t)*x+.26*np.sin(t)*(z-.6)
    edge = abs(y-centre-tilt-.19*x*x)-(.18+.17*bass+.09*frozen)
    shadow = np.clip(10*edge,0,1)
    rim = (abs(edge)<.078+.04*e.thump)*(z>.61)*(abs(y)<.83)
    # Identical arcs with a time slip between strips. At impact the
    # returned sheet peels up blue, carrying white beads on its outer edge.
    drift = -.56 if scene==0 else .57 if scene==2 else 0.
    if n//16%2:
        drift += .43*flip
    plane = x+.38*z if scene!=3 else x-.46*z
    u = v["spill"]+.39*(plane-drift)**2+.45*lane+.13*z
    phase = u-2*np.floor(.5*u)
    down = phase<1.
    p = 1-abs(1-phase)
    height = 1.-1.96*p*p
    gap = v["fall"]-height
    spread = .12+.105*go+.077*bass+.10*fan
    sheet = np.clip((spread-abs(gap))*14,0,1)
    beads = (abs(gap)<.051+.04*fan) | ((v["grain"]>.82)&(abs(gap)<spread+.07))
    wet = v["back"]*(.55+.34*go+.11*fan)
    add(rgb,c["water"],sheet*wet*np.where(down,.64,.99))
    add(rgb,c["ice"],beads*wet*(.27+.38*down+.19*frozen))
    if fan:
        suspended = (v["grain"]>.79) & (abs(y)<.79) & (z>.63)
        add(rgb,c["ice"],suspended*fan*(.48+.4*frozen))
    if fan or (go>.35 and n//8%2):
        # A second curve breaks free of the first one on a hard impact.
        other = abs(y+height+.21*(lane-.5))
        add(rgb,c["pool"],(other<.092+.11*fan)*wet*(.74+.26*bass))
    # A heel strikes alternately left and right. The bass controls the
    # width of the pool and the kick sends a curl out from that foot.
    i = v["floor"]
    foot = .45*v["heel"] if n//8%2 else 0.
    r = np.hypot(x[i]-foot,.83*(1-z[i]))
    pool = abs(r-(.71+.30*np.sin(t)))<.14+.17*bass
    wave = r-min(2.7,2.15*kick)
    add(rgb,c["pool"],pool*(.33+.55*bass)*v["back"][i],i)
    add(rgb,c["water"],(abs(wave)<.19)*max(0.,1-.72*kick)*(.45+.55*go),i)
    add(rgb,c["stage"],(abs(wave)<.06)*(z[i]>.42)*max(0.,1-kick)*go,i)
    # Snare breaks the surface upwards, alternating slant every eight beats.
    high = abs(y+1-2.23*min(1.,snap)+flip*.24*x)
    add(rgb,c["water"],(high<.16)*(z>.35)*max(0.,1-snap)*go)
    add(rgb,c["ice"],(high<.12)*v["lace"]*(z>0)*go*max(0.,1-snap))
    rgb *= shadow[:,None]
    add(rgb,c["stage"],rim*(.68+.33*bass+.22*fan))
    rgb *= s.light*(.21+.79*max(0.,min(1.,s.togo/8)))
    # The bucket lip tilts to the singer. The last line of droplets
    # stays in sight while the whole stage darkens underneath.
    i = v["lip"]
    call = max(h.level,np.exp(-v["call"]/.52))
    lip = abs(x[i]-.58*v["side"]*(.68+.32*np.sin(t)))
    add(rgb,c["stage"],(lip<.22+.18*call)*(.41+.57*call)*s.hero_light,i)
    for cast in v["cast"]:
        cast[0] += b*f.knob["gravity"]*(not held)
        age,side,offset = cast
        lag = age-.29*lane-.13*(x-side*offset)**2
        dy = abs(y-1+1.95*lag**2)
        plume = (dy<.13)*(lag>-.22)*(x*side>0)*(z>.42)
        add(rgb,c["ice"],plume*(.49+.48*call)*s.hero_light)
    v["cast"] = [a for a in v["cast"] if a[0]<1.7]
    out[v['active']] += rgb*(.18+.82*min(1.,3.6*f.energy))
