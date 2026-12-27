"""A ship's engine telegraph. A red lever knocks from brass sector to
sector with the growl. A snare rings the answering bell, the kick pumps
the con rods and the propeller shaft turns faster with each order. Full
ahead bends the lever against its stop and the fire doors open. The second
order is full astern. At overload the rivets come loose in pairs."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Engine Room", "artist":"Metrik", "bpm":174.0, "seconds":267}
SWATCHES = {"lever":"#ff001f", "brass":"#cf780c", "ivory":"#fff1ab",
            "steel":"#8ba5b3", "fire":"#ff4100"}
KNOBS = {"rpm":Knob(1.,.2,1.85), "stoke":Knob(1.,.10,1.55)}
PADS = {"astern":Pad("toggle","lever"), "bell":Pad("fire","ivory")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Zero at twelve o'clock. Four sectors each way and a stop at each end.
    i = np.flatnonzero((z>.74)&((cube.edges & (cube.posts | (y>0))) | (cube.corners & (y>0))))
    dial = (np.arctan2(x[i],y[i])*2.04).astype(np.float32)
    rim = np.maximum(abs(x[i]),abs(y[i]))>.92
    sector = np.floor(dial+.5)
    gap = abs(dial-sector)
    k = np.flatnonzero(cube.rails & (y<0) & (z>.8))
    # Cylindrical coordinates of the four separate rods of the front shaft.
    lathe = np.arctan2(y[k]+.882,z[k]-.882).astype(np.float32)
    j = np.flatnonzero(cube.rails & (abs(x)>abs(z)))
    door = np.flatnonzero(cube.corners & (z>0) & (y<0))
    return dict(score=Score(), hero=Hero("bass",78,293), dial=i, angle=dial, rim=rim,
                outer=z[i]>.91, sector=sector, gap=gap, diag=cube.diagonals[i],
                foot=1+y[i],port=x[i]<0,
                shaft=k, screw=lathe+x[k]*7, x=x[k], rods=j, z=z[j],
                bank=np.sign(x[j]), high=y[j]>0, door=door, left=x[door]<0,
                vent=abs(x[door])-.765, grate=cube.diagonals[door],
                clock=0.,turn=0.,order=0.,target=0.,pitch=.5,note=9.,
                ring=9.,kick=9.,snap=9.,speed=0.,low=0.,hit=0.,start=0,trip=0,swung=0)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",78,293),clock=0.,turn=0.,order=0.,target=0.,pitch=.5,note=9.,
                 ring=9.,kick=9.,snap=9.,speed=0.,low=0.,hit=0.,start=0,trip=0,swung=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,trip=s.drops,swung=0,ring=0.,hit=1.)
        if f.track and f.track.phrase and f.track.elapsed is not None:
            p = f.track.phrases
            v["trip"] = max(1,sum(a.kind=="chorus" and (not k or p[k-1].kind!="chorus")
                                 for k,a in enumerate(p) if a.time<=f.track.elapsed+.35*s.span))
    v["clock"] += b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.18))
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["ring"] = 0. if e.snap or f.pad["bell"].pressed else v["ring"]+b
    v["hit"] *= np.exp(-b/.68)
    v["note"] += b
    t,low = v["clock"],v["low"]
    launch = min(1.,max(0.,(13-s.since)/5))
    n = e.beats-v["start"]
    act = (s.scene+v["trip"])%4
    flip = n//8%2
    sign = -1 if (v["trip"]==2)^f.pad["astern"].active else 1
    # The long driven sections carry on past the brief telegraph orders.
    run = max(launch,s.drive*min(1.,.23+2.3*f.energy))
    if not v["trip"]:
        run *= min(.83,.27+t/89)
    strain = min(1.,max(0.,(s.togo-1)/9))
    power = run*strain
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["note"]>.27):
        v.update(pitch=h.pitch,note=0.,hit=1.,swung=v["swung"]+1)
        # Advance the handle on a call. Echoes alternate between two detents.
        teeth = 1+int(min(3.,3.42*h.pitch))
        if not v["trip"]:
            teeth = min(teeth,1+int(t//32))
        dest = teeth if v["swung"]%2 else max(0,teeth-1-flip)
        if act==0 and v["swung"]%3==0:
            dest *= -1
        if dest==v["target"]:
            dest = (dest+1)%5
        v["target"] = dest
    if s.calm>6 and not h.on:
        v["target"] = 0.
    if launch:
        v["target"] = 4.15 if s.since<1. or not flip else 3.
        if s.since>1.:
            v["target"] -= .84*v["hit"]*(.48+.52*v["pitch"])
    was = v["order"]
    v["order"] += (v["target"]*sign-was)*(1-np.exp(-b/(.063 if launch else .115)))
    if round(was)!=round(v["order"]) and v["ring"]>.48:
        v["ring"] = 0.
    notch = abs(v["order"])/4.15
    v["speed"] += ((.10+notch*.46+.49*low+.40*run)-v["speed"])*(1-np.exp(-b/.86))
    if not f.freeze:
        v["turn"] += sign*b*v["speed"]*3.7*f.knob["rpm"]*(-1 if f.reverse else 1)
    # A silver helix spun to a solid bar. On the kick the coupling collars
    # slide towards the centre. At the second order they slam outwards.
    k,x = v["shaft"],v["x"]
    helix = np.cos(v["screw"]-v["turn"])
    collar = abs(abs(x)-(.19+.45*(1-e.thump if sign>0 else e.thump)))
    shaft = np.clip((helix+.05+.37*power)*2,0,1)*(.29+.46*run)
    shaft = np.maximum(shaft,launch*(.82+.14*helix))
    rgb[k] = c["steel"]*shaft[:,None]
    rgb[k] += c["ivory"]*((collar<.085+.05*e.thump)*(.37+.45*run))[:,None]

    # Opposed pistons and a pair of push rods from the bell. The rear
    # stroke can be heard in the bass even between the two kicks.
    i,z,bank = v["rods"],v["z"],v["bank"]
    offset = bank if act in (1,3) else 1
    crank = np.cos(v["turn"]*.56)*offset*(.39+.22*low)
    stroke = np.where(v["high"],1-2.15*v["snap"],crank+.62*e.thump)
    piston = np.clip((.29+.19*low-abs(z-stroke))*12,0,1)
    rod = (z>stroke+.12)&(z<stroke+.65)
    rgb[i] = c["brass"]*(rod*(.19+.49*power))[:,None]
    rgb[i] += c["steel"]*(piston*(.19+.77*power))[:,None]

    # Each furnace lights from the inside out, one bank taking the bass
    # and the other taking the kick. On overload the doors come off.
    j = v["door"]
    lead = v["left"]==bool(flip)
    fuel = np.where(lead,low,e.thump)
    heat = np.maximum(launch,(.24+.76*fuel)*power)*f.knob["stoke"]
    hot = heat*(v["vent"]<.045+.21*heat)
    rgb[j] = c["fire"]*hot[:,None]
    rgb[j] += c["ivory"]*(v["grate"]*heat*(.16+.27*e.thump))[:,None]
    rgb *= s.light*(.28+.72*strain)

    # The bell runs both ways through nine engraved sectors. Its rim and
    # lettering occupy different chords of the truss. On the last order
    # each snare tears a pair of rivets away from the plate.
    i,d,a,gap = v["dial"],v["angle"],v["sector"],v["gap"]
    ring = v["ring"]
    distance = abs(d-v["order"])
    clang = np.clip((.48-abs(distance-ring*3.4))*7,0,1)*max(0.,1-ring*.52)
    active = (abs(a)<=min(4.,1+t/15)) | (run>.78)
    plate = (gap<.295+.04*launch)&active&(abs(a)<5)
    if act in (1,3) and not launch:
        plate &= ((a%2)==flip) | (distance<1.35) | (clang>.1)
    brass = .32+.30*run+.23*launch
    metal = plate*(v["rim"]|v["outer"])*(brass+.18*low)
    legend = (gap<.10)&~v["rim"]&active
    rivet = v["diag"]&((d>0)==bool(flip))
    if v["trip"]>=3 or act==2:
        rivet = (abs(gap-.37+.28*e.crack)<.045)&v["outer"]
    bell = (legend*.67+rivet*.52+clang*.87)*(.66+.34*run)
    bell += (abs(a)==(2+flip))*plate*.57*e.crack*run
    needle = v["order"]+.09*np.sin(13*t)*launch
    # The outer brass stop is fixed. The inner end bows on impact.
    diff = abs(d-needle+sign*(~v["rim"])*(.32*launch+.18*v["hit"]))
    arm = np.clip((.52+.25*v["hit"]+.18*launch-diff)*10,0,1)
    # The fire climbs past the bottom scale marks on each kick.
    blast = max(0.,1-v["kick"]*1.27)
    tongue = .16+.24*low+.57*blast+.13*launch
    reach = tongue*np.where(v["port"]==bool(flip),1.,.63)+.14*v["outer"]
    fire = np.clip((reach-v["foot"])*12,0,1)*power*f.knob["stoke"]
    fire *= (1-.80*arm*v["rim"])
    bright = (.21+.79*strain)*s.light
    for ch in range(3):
        face = c["brass"][ch]*metal+c["ivory"][ch]*bell
        gauge = face*(1-arm)*bright+c["lever"][ch]*arm*s.hero_light*(.81+.31*v["hit"])
        rgb[i,ch] = gauge*(1-.90*np.minimum(1.,fire))+c["fire"][ch]*fire
    rgb *= min(1.,.14+3.8*f.energy)
