"""Prince Rupert's drop. A bulb of blue glass survives every blow, the orange
stress contours squeezing closer inside. Each pitched attack leaves an icy nick
in the fine tail. When the very tip lets go, a fracture runs back into the bulb
and it explodes into chips. Second take from above, last take from both ends."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Tension and Release Director's Cut", "artist": "", "bpm": 124.34, "seconds": 469}
SWATCHES = {"glass": "#0055ff", "ice": "#b6efff", "stress": "#ff610b", "core": "#0827ac"}
KNOBS = {"strain": Knob(1., .3, 1.8), "shards": Knob(1., .35, 1.65)}
PADS = {"strike": Pad("fire", "stress"), "break": Pad("fire", "ice")}


def setup(cube):
    g = Place(cube)
    x, y, z = (cube.xyz/1.3).T
    # Distance round the front square. The head can settle into any corner
    # and its tail wraps over two more edges, getting thinner on each.
    m = np.maximum(abs(x), abs(y))
    a, b = x/np.maximum(.01,m), y/np.maximum(.01,m)
    loop = np.where(b>=abs(a), 3+a, np.where(a>=abs(b), 5-b,
                    np.where(b<=-abs(a), 7-a, 1+b))).astype(np.float32)
    face = np.flatnonzero(z>.78)
    cuts = []
    for corner in (1,3,7,5):
        r = 2*g.gaps[:,corner]
        i = np.flatnonzero(r<1.36)
        cuts.append((i,r[i], (abs(x[i])+abs(y[i])+abs(z[i])-2.5)*.22))
    # One family of chips for each rod, with different spin and momentum.
    axis = np.argmin(abs(cube.xyz), axis=1)
    along = np.choose(axis,[x,y,z])
    return dict(score=Score(), lead=Hero("lead", 274, 610), x=x, y=y, z=z, face=face,
                loop=loop[face], outer=(m[face]+z[face]), bulbs=cuts,
                post=np.flatnonzero(cube.posts), roof=np.flatnonzero(cube.rails & (y>0)),
                floor=np.flatnonzero(cube.rails & (y<0)), along=along,
                grain=g.grain, 
                drift=[(q*(.68+.51*g.lane)).astype(np.float32) for q in (1,np.sign(x),np.sign(y))],
                chips=[(along*(1.65+.44*m)+g.lane*5).astype(np.float32) for m in range(3)],
                brightness=np.where(z>.68,1.,.58).astype(np.float32), time=0., kick=9., snap=9.,
                nick=9., pitch=.4, scars=[], burst=99., start=0, act=0, base=0,
                stress=0., spin=0., hold=0., flow=0., winding=1)


def light(rgb, i, c, level):
    j = np.flatnonzero(level>.012)
    if j.size:
        where, power = i[j], level[j].astype(np.float32)
        for channel in range(3):
            rgb[where,channel] += power*c[channel]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(lead=Hero("lead",274,610), kick=9., snap=9., nick=9., scars=[],
                 burst=99., start=0, act=0, base=0, stress=0., hold=0.)
    h = v["lead"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    v["time"] += dt
    v["nick"] += dt
    v["kick"] = 0. if e.kick or f.pad["strike"].pressed else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    v["burst"] += dt
    if s.drop:
        v.update(act=s.drops, start=e.beats)
        if f.track and f.track.phrase:
            v["act"] = max(1,sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                                 for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)))
    count = e.beats-v["start"]
    act = v["act"]
    # After the first fracture the glass reforms, ready for another take
    # at each 32 beat cut if there's a hard enough attack.
    cut = s.storm>.62 and s.since>24 and count%32==0 and e.beat and e.rumble>.32
    if s.drop or cut or f.pad["break"].pressed:
        v.update(burst=0., kick=0., scars=[])
    burst, t = v["burst"], v["time"]
    if 8 <= burst < 8+dt:
        v["base"] = (v["base"] + (1 if act!=2 else 3))%4
    go = max(s.drive, min(1.,max(0.,10-s.since)))
    k, clap = v["kick"], v["snap"]
    v["stress"] += (e.rumble-v["stress"])*(1-np.exp(-dt/.11))
    bass = v["stress"]
    v["spin"] += dt*(.22+go*.51+bass*.72)
    v["flow"] += dt*(.46+.58*go)
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.17 and v["nick"]>.28):
        v.update(nick=0., pitch=h.pitch)
        v["scars"] = v["scars"][-3:]+[[0., 1.12+h.pitch*3.37]]
    for scar in v["scars"]:
        scar[0] += dt
    v["scars"] = [scar for scar in v["scars"] if scar[0]<1.6]
    v["hold"] += (h.level-v["hold"])*(1-np.exp(-dt/.21))
    mode = (s.scene+act)%4
    base = v["base"]
    if burst>=8.:
        v["winding"] = -1 if (count//16+act)%2 else 1
    mirror = v["winding"]
    load = min(1.,max(0.,(24-s.togo)/19))
    power = .23+.77*min(1.,max(0.,s.togo/8))
    smash = max(0.,min(1.,(burst-.72)*4,(9-burst)/3))
    paired = act>=3 or (mode==2 and s.storm>.6)
    # Glass viewed between crossed polarisers. Stress bands close in on
    # the core while a reflected impact expands away from the surface.
    for j in range(1+int(paired)):
        which = (base+2*j)%4
        i,r,tilt = v["bulbs"][which]
        force = (bass*.26 + .19*np.exp(-k*3))*f.knob["strain"]
        size = .75+.15*go+.13*v["hold"]+.11*np.sin(.68*t+j)-.21*force
        u = r + tilt*np.sin(v["spin"]+j)
        band = (u*(2.1+force+load)+.32*np.sin(t*1.57)+.24*j)%1
        body = np.clip((size-u)*22,0,1)*(1-smash)
        level = (1-.22*j)*(.57+.3*go+.18*load)
        light(rgb,i,c["glass"],body*(band>.5)*level)
        light(rgb,i,c["stress"],body*(band<.35)*(.71+.48*bass+.29*load))
        light(rgb,i,c["ice"],(abs(u-size)<.046)*(1-smash)*(.5+.48*e.thump))
        shock = abs(r-(.28+1.55*k))
        light(rgb,i,c["stress"],(shock<.18)*max(0.,1-k)*1.12)
        if burst<2.6:
            light(rgb,i,c["ice"],(abs(r-(burst-.81)*1.72)<.25)*(.45+.48*v["grain"][i]))

    # The hammer strikes from the opposite end of both posts, rebounds,
    # then settles. Every eight beats one hammer lags behind the other.
    i = v["post"]
    side = v["x"][i]>0
    high = base in (1,2)
    y = v["y"][i]*(-1 if high else 1)
    lag = k-.17*(side == bool(count//8%2))
    pos = -.69+1.48*np.maximum(0.,1-lag/.78)**2
    gap = abs(y-pos)
    depth = (v["z"][i]>0)
    hammer = (lag>=0)*np.clip((1.04-lag)*3,0,1)*depth*(.25+.75*go)
    light(rgb,i,c["stress"],(gap<.24)*hammer)
    light(rgb,i,c["ice"],(gap<.065)*hammer*.75)
    # Bass loads two opposed anvils. Claps split the roof from the
    # centre. Hats catch the small teeth on the outer edges of the cut.
    i = v["floor"] if not high else v["roof"]
    u = v["along"][i]
    front = (v["z"][i]>.58)
    stop = .18+.47*bass
    jaw = abs(abs(u)-stop) if mode%2==0 else abs(u-mirror*(2*stop-.76))
    light(rgb,i,c["core"],(jaw<.24)*front*(.32+.91*go))
    light(rgb,i,c["stress"],(jaw<.092)*front*(.28+.64*bass))
    i = v["roof"] if not high else v["floor"]
    u = v["along"][i]
    cutline = abs(u) if count//8%2 else .5+.5*u*mirror
    slice_ = np.clip((.22-abs(cutline-clap*1.65))*18,0,1)
    light(rgb,i,c["glass"],slice_*(v["z"][i]>0)*max(0.,1-clap)*(.3+.82*go))
    hat = min(1.,e.air*3)*max(0.,1-abs(f.audio.beat-.51)*5)
    light(rgb,i,c["ice"],((u*3.7)%1<.22)*hat*.8)

    # Fracture front runs from the finest point to the bulb. Glass
    # flies along the rods, splitting into opposite spins on later takes.
    i = v["face"]
    path = ((v["loop"]-base*2)*mirror)%8
    outer = v["outer"]
    tail = 4.95+.26*np.sin(v["flow"])+.45*load
    fine = outer > np.minimum(1.93,1.68+.071*path)
    if burst<.94:
        end = tail*(1-burst/.94)
        light(rgb,i,c["ice"],(abs(path-end)<.48)*1.24)
        light(rgb,i,c["stress"],(path>end)*(path<tail)*.82)
    else:
        end = tail
    taper = (path>.73)*(path<end)*fine*(1-.85*smash)
    light(rgb,i,c["glass"],taper*(.55+.35*go+.14*np.cos(path*4-v["spin"])))
    light(rgb,i,c["stress"],taper*((path*1.9-.42*v["spin"])%1<.23)*(.54+.46*bass))
    if burst<10:
        age = max(0.,burst-.58)
        speed = v["drift"][min(2,max(0,act-1))]
        distance = np.float32(2.5*age/(1+.18*age)+.22*np.sin(age*3))
        chip = v["chips"][act%3]-speed*distance
        chip -= np.floor(chip)
        j = np.flatnonzero(chip < (.215+.094*bass)*f.knob["shards"])
        rain = v["brightness"][j]*min(1.,burst*3,(10-burst)*.62)
        blue = (chip[j]<.174)*rain*(.7+.26*e.thump)
        ice = (chip[j]<.049)*rain
        orange = (chip[j]>=.174)*rain
        for ch in range(3):
            rgb[j,ch] += blue*c["glass"][ch]+ice*c["ice"][ch]+orange*c["stress"][ch]
    rgb *= s.light*power
    # The little diamond point always faces the crowd.
    for age, at in v["scars"]:
        gap = abs(path-at-.26*age)
        light(rgb,i,c["ice"],(gap<.18)*np.exp(-age*2)*1.15*s.hero_light)
    tip = abs(path-tail)
    light(rgb,i,c["ice"],(tip<.13+.12*v["hold"])*(.46+.54*h.level)*s.hero_light)
    rgb *= min(1.,3.6*f.energy)
