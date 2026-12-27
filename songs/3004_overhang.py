"""Watch Out. Snow creeps over a gutter above a yellow pavement with moving gaps
for pedestrians. Every growl takes a bite out of the cornice and sends a chip down
a post. The warning pole goes up just as the last crack unzips the roof.
The slab falls whole, bounces off the pavement and breaks up into volleys of ice.
Next time one end gives first, then the roof behind it comes down as well."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Watch Out - Enei Remix", "artist": "Eastcolors", "bpm": 170.0, "seconds": 350}
SWATCHES = {"ice": "#007aff", "snow": "#91ecff", "shard": "#efffff",
            "sodium": "#ffad0c", "danger": "#ff1906"}
KNOBS = {"drift": Knob(1., .45, 1.6), "weight": Knob(1., .6, 1.45)}
PADS = {"collapse": Pad("fire","snow"), "cordon": Pad("hold","danger")}


def setup(cube):
    a = Place(cube)
    x, y, z = (cube.xyz/1.3).astype(np.float32).T
    side = cube.rails & (abs(z)<abs(x))
    slab = (cube.rails | cube.corners) & (y>0)
    street = (cube.rails | cube.corners) & (y<0)
    return dict(score=Score(), hero=Hero("bass",55,240), x=x, y=y, z=z,
                top=np.flatnonzero(slab), base=np.flatnonzero(street),
                posts=np.flatnonzero(cube.posts), side=side, grain=a.grain,
                shade=np.where(z<0, .68, 1.).astype(np.float32), lane=a.lane.astype(np.float32), diag=cube.diagonals,
                run=np.where(side, z, x), clock=0., fall=99., kick=9., snap=9.,
                chip=9., turn=1, darts=[], start=0, count=0, step=0., pressure=0.)


def put(rgb, i, tone, power):
    j = np.flatnonzero(power>.008)
    rgb[i[j]] += tone*power[j,None]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",55,240), fall=99., darts=[], kick=9., snap=9.,
                 chip=9., count=0, start=0, pressure=0., step=0., clock=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["clock"] += b
    v["pressure"] += (e.rumble-v["pressure"])*(1-np.exp(-b/.13))
    if s.drop or f.pad["collapse"].pressed:
        v.update(fall=0., start=e.beats, count=v["count"]+1, darts=[])
    else:
        v["fall"] += b
    n = e.beats-v["start"]
    age = v["fall"]
    slam = np.clip((11-age)/3,0.,1.)
    go = max(s.drive, slam)
    second = v["count"]%2 == 0
    act = (n//32+v["count"])%4
    wild = age<12 or (v["count"] and s.calm<5 and s.togo>24 and s.storm>.36)
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["chip"] += b
    if h.note or (h.on and v["chip"]>.38 and abs(h.pitch-v.get("pitch",0))>.16):
        v.update(chip=0., turn=-v["turn"], pitch=h.pitch)
        v["darts"] = v["darts"][-4:]+[[0.,v["turn"],.65+.54*h.pitch, bool(wild or n//8%2)]]
    if wild and e.snap:
        v["darts"].append([0.,-v["turn"],1.4,True])
    v["step"] += b*(.09+.13*go+.14*e.thump)*f.knob["drift"]
    low = v["pressure"]
    tension = np.clip(1-s.togo/24,0,1)
    ready = min(1., .48+v["clock"]/40)
    if s.calm>8:
        ready = .56+.44*tension
    # The black fault grows across the roof. Snow at the lip curls down
    # the posts while the snare opens a second, much faster fracture.
    i = v["top"]
    u, z = v["run"][i], v["z"][i]
    lane = v["lane"][i]
    front = (z>.68) & ~v["side"][i]
    deep = v["side"][i]
    direction = -1 if n//16%2 else 1
    lip = .22+.46*ready+.18*low
    roof = front | (deep & (z>1-lip*.76))
    fault = abs(u*direction+1-2*tension+.18*(lane-.5))
    tooth = np.cos(15*u+3*lane+.6*v["clock"])
    broken = tooth > .32-.46*low
    frozen = roof & (fault>.04+.16*tension) & (broken if wild else ((lane<lip) | (front & (v["y"][i]>.86))))
    shine = (.40+.28*low+.13*go)*np.where(front,1.,.61)
    put(rgb,i,c["ice"],frozen*shine)
    put(rgb,i,c["snow"],frozen*(v["y"][i]>.91)*shine*(.68 if wild else .75))
    cut = abs(u*direction+1.04-3.5*v["snap"]+.28*(lane-.5))
    put(rgb,i,c["shard"],(cut<.23)*(z>-.7)*(.35+.65*go))
    put(rgb,i,c["shard"],(fault<.035)*front*(.3+.7*tension))
    if wild:
        put(rgb,i,c["ice"],(~broken)*deep*(z>0)*(.4+.45*e.air)*go)
    if age<1.25:
        rgb[i] *= .24
    # Pedestrians disappear into the side streets. The bass ploughs them
    # apart, the kick fires twin ridges out from the middle of the kerb.
    i = v["base"]
    u,z = v["run"][i],v["z"][i]
    front = (z>.7)&~v["side"][i]
    pavement = (front | (v["side"][i] & (z>.06))) & ~v["diag"][i]
    walkers = ((u*1.9-v["step"])%1>.22) & ((u*1.2+.68*v["step"])%1>.14)
    put(rgb,i,c["sodium"],pavement*walkers*(.32+.23*low)*(1-.86*slam))
    k = v["kick"]
    d = abs(u) if act!=2 else abs(u-.36*direction)
    wave = abs(d-1.66*k)
    put(rgb,i,c["snow"],(wave<.19)*(z>-.44)*(.20+.52*go))
    bank = (d<.10+.50*low+.17*slam)&(front|(v["side"][i]&(z>0)))
    put(rgb,i,c["ice"],bank*go*(.45+.52*low))
    if age<8:
        spray = (v["grain"][i]<.48)&(np.cos(11*u+age*3)>-.58)
        put(rgb,i,c["snow"],spray*(.58+.42*e.thump)*min(1.,max(0.,(age-.55)*4)))
    # Fall under gravity. On alternate falls the roof shears in two
    # and the rear eaves follow the front a beat later.
    i = v["posts"]
    y, x, z = v["y"][i], v["x"][i], v["z"][i]
    strip = v["lane"][i]
    near = z>0
    pole = f.pad["cordon"].held
    height = 1.55 if pole else 1.43*np.clip(4*tension-1.4,0,1)
    if wild and age>9 and n//8%2:
        height = max(height,.4+.57*low)
    warning = (x*direction>0)&near&(y<height-1)
    red = (y*3.2+.32*strip)%1 < .63
    put(rgb,i,c["danger"],warning*red*.98)
    put(rgb,i,c["shard"],warning*~red*.72)
    sag = (.12+.36*low+.36*tension+.32*h.level)*f.knob["weight"]
    frost = (1-y<sag*(.52+.68*strip)) & (near | ((go>.58)&(x*direction>0))) & (age>1.3)
    put(rgb,i,c["ice"],frost*(.55+.32*go))
    put(rgb,i,c["snow"],frost*(1-y<sag*.55)*near*.62)
    if age<10:
        t = age-((x>0)*.48+(z<0)*1.05 if second else (z<0)*.21)
        a = t-.82
        gap = abs(y-1+2.95*np.maximum(t,0)**2)
        put(rgb,i,c["shard"],(gap<.48)*(.9+.1*strip))
        for delay in (0.,2.,4.,6.):
            p = a-delay
            crest = 2.05*(1-(p-1)**2)-.25*strip
            behind = crest-1-y
            fan = (behind>-.07)&(behind<.56+.26*low)&(p>0)&(p<2)
            put(rgb,i,c["snow"],fan*(.43+.26*near))
            put(rgb,i,c["shard"],fan*(behind<.12)*.56)
    # Icicles part on a snare. The bass chooses which of the two front
    # corners sheds the long, bright spear and how fast it falls.
    crack = abs(y*x-1+2.55*v["snap"])
    put(rgb,i,c["snow"],(crack<.22)*go*(.25+.46*near)*(age>1.5))
    rgb *= s.light*(1-.66*np.clip(1-s.togo/8,0,1))
    for dart in v["darts"]:
        dart[0] += b
        t, side, speed, pair = dart
        head = 1.02-2.35*(t*speed)**2
        delta = y-head
        show = ((x*side>0)|pair)&(near|((act!=0)&(go>.6)))
        length = (.37+.46*go)*f.knob["weight"]
        width = np.clip(1-delta/length,0,1)*(delta>-.06)
        power = show*width*(.34+.56*near)*(age>1.35)*s.hero_light
        put(rgb,i,c["snow"],power)
        put(rgb,i,c["shard"],power*(delta<.11)*.70)
    v["darts"] = [d for d in v["darts"] if d[0]*d[2]<1.23]
    # Keep snow detail where a dart crosses a sheet of spray.
    np.minimum(rgb,.82,out=rgb)
    rgb *= (v["shade"]*(.13+.87*min(1.,3.4*f.energy)))[:,None]
