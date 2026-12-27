"""Against the grain. One luminous seed fights the falling millet, climbing
a step on each growl and slipping back in the gaps. The snare cracks the
sluice, the kick lofts the heap. At the drop gravity reverses and the heap
hits the roof. On the return the two silos empty into each other."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title":"Against The Grain - Original Mix", "artist":"Mind Vortex", "bpm":174.0, "seconds":293}
SWATCHES = {"millet":"#ff3005","husk":"#b10b03","seed":"#acff00","pith":"#f7ffac"}
KNOBS = {"gravity":Knob(1.,.2,1.9), "kernel":Knob(1.,.55,1.55)}
PADS = {"invert":Pad("toggle","millet"), "sprout":Pad("fire","seed")}


def setup(cube):
    a = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    # Columns of kernels fall at different speeds on the separate strips.
    i = np.flatnonzero(cube.posts)
    j = np.flatnonzero(cube.rails & ((z>.8)|(abs(x)>abs(z))))
    u = np.where(abs(x[j])>abs(z[j]),np.sign(x[j])*(1.80-z[j]),x[j])
    k = np.flatnonzero(cube.corners & (z>0))
    # Straighten the two halves of the front, from the feed to the heap.
    front = np.flatnonzero((z>.75)&(cube.edges|cube.corners))
    path = np.where(cube.posts[front], y[front],
                    np.sign(y[front])*(1.8-abs(x[front])))
    return dict(hero=Hero("bass",65,254),score=Score(),post=i,y=y[i],side=np.sign(x[i]),
                front=z[i]>0, lane=a.lane[i].astype(np.float32), husk=a.grain[i],
                rail=j,u=u,high=y[j]>0,spread=a.lane[j].astype(np.float32), fleck=a.grain[j],
                corner=k,up=y[k]>0,west=x[k]<0,diag=cube.diagonals[k],grain=a.grain[k],
                face=front,path=path,left=x[front]<0,skin=z[front]>.9,
                time=0.,fall=0.,low=0.,step=0.,spot=0.,heat=0.,jump=0.,count=0,
                kick=9.,snap=9.,start=0,second=False,mirror=9.,pitch=.5)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",65,254),time=0.,fall=0.,low=0.,step=0.,spot=0.,
                 heat=0.,jump=0.,count=0,kick=9.,snap=9.,start=0,second=False,mirror=9.,pitch=.5)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(step=0.,spot=0.,heat=1.,start=e.beats,second=s.drops%2==0)
        if f.track and f.track.phrase and f.track.elapsed is not None:
            v["second"] = any(p.kind=="chorus" and p.time<f.track.elapsed-32*s.span
                              for p in f.track.phrases)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap or s.drop else v["snap"]+b
    v["mirror"] = 0. if f.pad["sprout"].pressed else v["mirror"]+b
    v["time"] += b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.16))
    low,t = v["low"],v["time"]
    n = e.beats-v["start"]
    act = s.scene%4
    burst = min(1.,max(0.,(11-s.since)/3))
    intro = min(1.,.24+t/43) if not s.drops else 1.
    go = max(s.drive*intro,burst)
    reverse = (s.drops>0 and s.storm>.64) ^ f.pad["invert"].active ^ f.reverse
    split = (v["second"] ^ (act==2)) and go>.55 and s.storm>.6
    direction = -1 if reverse else 1
    if act==3 and n//8%2:
        direction *= -1
    v["fall"] += (0. if f.freeze else b*(.15+.39*go+.44*low+.47*burst)*direction*f.knob["gravity"])
    # A separate, weighted stream in every chute. Some grains can be
    # picked out individually, others stretch into streaks under load.
    i,y,lane = v["post"],v["y"],v["lane"]
    right = v["side"]>0
    sign = np.where(right & split,-1.,1.).astype(np.float32)
    phase = y*sign + v["fall"]*(.65+.65*lane) + lane*5
    size = 2.5+lane*3.5
    d = phase*size
    pack = abs(d-np.rint(d))
    bunch = np.sin(phase*3.5+lane*6)>.32-.65*low
    stream = (pack<.065+.10*go+.10*low+.055*burst) & (bunch | (v["husk"]>.78))
    flood = (1.-y*direction*sign)-2.02*v["snap"]
    spill = np.clip((.55-abs(flood))*4,0,1)*(.38+.62*v["husk"])
    pressure = (.29+.71*go)*np.where(v["front"],1.,.47 if (act%2 or burst) else .22)
    red = np.maximum(stream*(.54+.46*bunch),spill)*pressure
    # Watch the entire pile take flight.
    if s.since<2.1:
        height = -1.+2.*min(1.,(s.since/1.7)**2)
        band = abs(y*sign-height)
        red = np.maximum(red,(band<.31)*(.68+.32*v["husk"]))
    rgb[i] = c["millet"]*red[:,None]

    # The heap widens with the sub. The kick stamps a hollow in its middle
    # and sends two red ridges outwards. The overhead gate parts on the crack.
    j,u = v["rail"],v["u"]
    high = v["high"] ^ (split & (u>0))
    heap = high==bool(direction<0)
    if burst and s.since<1.5:
        heap = ~heap
    r = abs(u+.15*np.sin(t*.39)+.19*(v["spread"]-.5))
    front = abs(u)<.88
    reach = .22+.58*low+.68*burst+.19*np.sin(t*.45+v["spread"]*5)
    ridge = abs(r-1.81*v["kick"])
    spray = np.clip((.48-ridge)*7,0,1)
    grains = (r<reach)&(v["fleck"]>.45-.21*go)&((r>.18)|(burst>.1))
    if n//16%2:
        grains &= abs(r-.42)>.12
    aperture = .10+.60*e.crack+.13*np.sin(t*.74)
    door = (r>aperture)&(r<aperture+.21+.36*go)
    teeth = np.sin(24*u+6*v["spread"]+v["fall"]*4)>.12
    bed = heap*grains*(.47+.36*low+.24*burst)*intro
    gate = (~heap)*door*(.29+.64*e.crack+.15*burst)*(teeth | (v["fleck"]>.74))
    hit = spray*(.35+.59*go)*(heap | split)*intro
    red = np.maximum(np.maximum(bed,gate),hit)*np.where(front,1.,.38+.55*go)
    rgb[j] = c["millet"]*red[:,None]
    # The valves knock across the front in alternating pairs.
    k = v["corner"]
    sunken = (v["up"] ^ (v["west"] & split))==bool(direction<0)
    selected = v["west"]==bool(n//8%2)
    hit = np.where(sunken,e.thump,e.crack)
    grain = (v["grain"]>.42-.33*low)&(selected | sunken | (hit>.45))
    valve = grain*(.34+.78*go)*intro
    knock = (v["diag"]|selected)*(.67*hit+.57*burst)*intro
    for ch in range(3):
        rgb[k,ch] = c["husk"][ch]*valve+c["millet"][ch]*knock
    rgb *= s.light*min(1.,max(.11,s.togo/8))

    # The single stubborn kernel. Each bass articulation jumps it across
    # several rows. Its dark moat clears the grain above and below it.
    v["jump"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.21 and v["jump"]>.32):
        v.update(heat=1.,jump=0.,pitch=h.pitch,count=v["count"]+1)
        v["step"] += .37+.39*h.pitch
    if s.since<1.7:
        v["step"] = 2.9*(s.since/1.7)**2
    else:
        v["step"] = max(0.,v["step"]-b*(.11 if h.on else .31))
    v["spot"] += (v["step"]-v["spot"])*(1-np.exp(-b/.105))
    v["heat"] = max(h.level*.82,v["heat"]*np.exp(-b/.61))
    hot = v["heat"]
    side = bool(int(v["spot"]/3.02)%2)
    at = (v["spot"]%3.02-1.51)+.12*np.sin(.85*t)
    i = v["face"]
    other = v["left"]!=side
    trail = at - v["path"]*direction*np.where(split & ~v["left"],-1.,1.)
    double = max(burst, min(1.,max(0.,4-v["mirror"])), go*.76*(n//16%2)*(s.storm>.62))
    strength = np.where(other,double,1.)
    if split:
        strength = np.maximum(strength,.84)
    size = (.19+.106*hot+.09*burst)*f.knob["kernel"]
    dist = abs(trail)/size
    body = (dist<1.) & ((dist<.63)|v["skin"])
    core = (dist<.34)&~v["skin"]
    tail = (trail>size+.09)&(trail<size+.17+.24*hot)
    bright = strength*(.64+.36*hot)*s.hero_light
    mask = (dist<1.31)*strength
    lit = np.flatnonzero((mask>0)|tail)
    seed = (body[lit]+.46*tail[lit])*bright[lit]
    pith = core[lit]*bright[lit]*hot
    face = i[lit]
    for ch in range(3):
        rgb[face,ch] = rgb[face,ch]*(1-mask[lit])+c["seed"][ch]*seed+c["pith"][ch]*pith
    rgb *= min(1.,.14+3.4*f.energy)
