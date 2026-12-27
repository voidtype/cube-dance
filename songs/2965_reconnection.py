"""The Flux. Opposing solar prominences pour hot beads over the crown.
The sub drags their footpoints apart. A snare kinks a field line, and
the kick punches two craters in the violet photosphere. At reconnection
the short loop dives under the stage and the long arc tears off the roof.
Next the severed ends rejoin around the sides and eject twin flares."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"The Flux","artist":"Break","bpm":174., "seconds":266}
SWATCHES = {"umbra":"#6916ef","copper":"#fa4109","corona":"#ffce05","core":"#ffffc1"}
KNOBS = {"flow":Knob(1.,.35,2.),"shear":Knob(1.,.2,1.85)}
PADS = {"eject":Pad("fire","core"),"reverse flux":Pad("toggle","corona")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Measure around the front arch from its apex, in units of edges.
    # Its outer and inner skins travel at slightly different radii.
    face = np.flatnonzero(z>.75)
    wings = np.flatnonzero((abs(x)>.75)&(z<=.75))
    floor = np.flatnonzero(y<-.76)
    def field(i,u):
        return (i, (np.arctan2(u[i],y[i])*(2/np.pi)).astype(np.float32),
                (np.hypot(u[i],y[i])-.98).astype(np.float32),
                np.where(cube.diagonals[i],.28,0.).astype(np.float32))
    return dict(score=Score(),hero=Hero("bass",42,185), x=x,y=y,z=z,
                main=field(face,x), sides=field(wings,-z), floor=floor,
                grain=cube.rng.random(len(floor)).astype(np.float32),
                distance=np.hypot(abs(x[floor])-.46,z[floor]-.88),
                time=0., bass=0., shift=0., pulse=9., kink=9., note=9.,
                plasma=.5, spark=99., side=1, pole=1, start=0, event=0)


def emit(rgb, i, colour, light):
    j = np.flatnonzero(light>.009)
    if len(j):
        rgb[i[j]] += light[j,None]*colour


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",42,185),time=0.,bass=0.,shift=0.,pulse=9.,kink=9.,
                 note=9.,plasma=.5,spark=99.,side=1,pole=1,start=0,event=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(event=s.drops,start=e.beats,plasma=0.,side=1)
        if f.track and f.track.phrase:
            ps = f.track.phrases
            v["event"] = max(s.drops,sum(p.kind=="chorus" and (not j or ps[j-1].kind!="chorus")
                                         for j,p in enumerate(ps) if p.time <= (f.track.elapsed or 0)+.3*s.span))
    n = e.beats-v["start"]
    act = (s.scene+v["event"])%4
    peak = min(1.,max(0.,(11-s.since)/3))
    go = max(s.drive,peak)
    v["time"] += b
    v["pulse"] = 0. if e.kick or s.drop else v["pulse"]+b
    v["kink"] += b
    if e.snap:
        v["kink"],v["side"] = 0.,-v["side"]
    v["note"] += b
    if h.note:
        v["note"],v["pole"] = 0.,-v["pole"]
    v["spark"] += b
    if s.drop or f.pad["eject"].pressed or (n%16==0 and e.beat and s.storm>.69 and s.since>14):
        v["spark"] = 0.
    age = v["spark"]
    t = v["time"]
    v["bass"] += (max(h.level,e.rumble)-v["bass"])*(1-np.exp(-b/.11))
    bass = v["bass"]
    kick = v["pulse"]
    slap = v["kink"]
    hit = np.exp(-v["note"]/.45)
    v["shift"] += ((.69*bass+.31*hit)*v["pole"]-v["shift"])*(1-np.exp(-b/.32))
    wind = v["shift"]*f.knob["shear"]
    direction = (-1 if f.pad["reverse flux"].active else 1)*(1 if n//16%2 else -1)
    v["plasma"] += b*direction*f.knob["flow"]*(.13+.39*go+.25*hit+.12*bass)
    # Convection on the floor. The dark core of a sunspot swells on
    # each kick and its hard ultraviolet rim runs all the way to the back.
    i = v["floor"]
    r = v["distance"]
    granule = v["grain"]
    fizz = .5+.5*np.sin(17*r+6.28*granule-2.4*t)
    crust = (granule>.64)*(r<1.12)*(.21+.52*fizz)*(.49+.51*go)
    wave = r-1.45*kick
    emit(rgb,i,c["umbra"],crust*(abs(wave)>.22))
    emit(rgb,i,c["umbra"],(abs(wave)<.23)*(.4+.66*go))
    emit(rgb,i,c["corona"],(abs(wave)<.061)*(.25+.72*go)*(r<1.58))
    x,y,z = v["x"],v["y"],v["z"]
    # The two legs slide against each other, pressing a bright ridge
    # where oppositely charged particles occupy the same field line.
    for lateral,(i,a,radius,lace) in enumerate((v["main"],v["sides"])):
        outside = np.sign(x[i])
        if lateral:
            if go<.15 and age>4:
                continue
            strength = (.13+.52*go+.19*peak)*np.where(x[i]*v["side"]>0,1.,.10)
            a = a*outside+.36*outside
        else:
            strength = 1.
        shear = wind*(.19+.26*abs(a))+.14*np.sin(t*.68+2*a)
        if act==2 or (v["event"]>1 and age<7):
            shear *= outside
        # Opposite helicity. One tube travels in each direction.
        u = a+shear+radius*.68+lace
        w = a-shear-radius*.84-lace
        if act==3:
            w = abs(w)*1.23-.45
        phase = v["plasma"]
        space = 1.85 if act in (1,3) else 2.44
        p = (phase-u)/space
        q = (phase+w+.35*np.cos(t*.39))/space
        p = abs(p-np.rint(p))*space
        q = abs(q-np.rint(q))*space
        # In the build the filaments gather towards the same seam.
        d = np.minimum(p,q)
        thick = (.15+.075*go+.065*bass+.06*peak)*(.74 if lateral else 1.)
        strand = np.clip((thick-d)*24,0,1)
        seam = (radius>.07)&(radius<.16)&(abs(a)<1.46)
        if lateral:
            strand *= (z[i]>-.72)&(x[i]*v["side"]>0)
            seam &= z[i]>0
        level = (.43+.36*go+.21*peak)*strength
        emit(rgb,i,c["copper"],np.maximum(.43*seam,strand)*level)
        emit(rgb,i,c["corona"],(p<.08+.045*bass)*strand*level)
        emit(rgb,i,c["core"],(p<.15)*(q<.21)*level)
        # A snare throws a fast bend through the arch, curling back
        # along the side. Hi-hats scatter tiny chips at the apex.
        bend = abs(a*v["side"]+1.34-3.45*slap+.62*radius)
        emit(rgb,i,c["umbra"],(bend<.30)*(.33+.73*go)*strength)
        emit(rgb,i,c["core"],(bend<.076)*(.19+.59*go)*strength)
        if not lateral:
            emit(rgb,i,c["core"],(abs(a)<.55)*(lace>0)*e.air*.78)
        # The broken ends recoil in opposite directions and cross
        # over the top before the shorter loop slams into the floor.
        if age<4:
            path = abs(a+.18*outside*np.sin(t*2.4))
            if v["event"]%2==0:
                path = abs(path-.76)*1.66
            reach = 1.82*(1-np.exp(-age/.84))
            jet = abs(path-reach+.35*radius)
            expelled = np.clip((.40-jet)*7,0,1)*min(1.,4-age)
            emit(rgb,i,c["corona"],expelled*strength)
            emit(rgb,i,c["core"],(jet<.09)*expelled*strength)
    build = .19+.81*min(1.,max(0.,s.togo/8))
    rgb *= s.light*build*(1-.19*hit)*(1+.07*peak)
    # Bass throws a much hotter bead across the front. Its tail is
    # folded over the nearest corner on each new attack.
    i,a,radius,lace = v["main"]
    gap = abs(a-v["pole"]*(.95-1.65*min(1.3,v["note"]))+.42*radius)
    flash = max(hit,.44*h.level)
    emit(rgb,i,c["corona"],(gap<.19+.22*hit)*flash*s.hero_light)
    emit(rgb,i,c["core"],(gap<.094)*flash*s.hero_light)
    # A soft shoulder keeps crossing filaments coloured, even where
    # a snare and a low hit coincide at the same corner.
    np.minimum(rgb, .55+.21*rgb, out=rgb)
    rgb *= min(1.,.16+3.5*f.energy)
