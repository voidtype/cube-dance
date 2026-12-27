"""Pineapple upside-down cake. Eprom's bass drops thick pineapple slices into
a black tin, with a cherry in each hole. Cake batter bulges up over the fruit.
The drop flips the tin over, but the cake sticks. Each snare jars it until the
fruit comes free and long caramel threads stretch and snap down the posts.
The next flip is backwards, then one half comes away before the other."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Pineapple", "artist": "Eprom", "bpm": 126.0, "seconds": 216}
SWATCHES = {"fruit": "#dbff13", "cherry": "#ff0050", "crust": "#ff9307",
            "oven": "#fa2400", "cream": "#fff2b9"}
KNOBS = {"syrup": Knob(1.,.25,1.6), "slices": Knob(1.,.65,1.3)}
PADS = {"flip": Pad("fire","fruit"), "stuck": Pad("hold","cherry")}


def setup(cube):
    p = (cube.xyz/1.3).astype(np.float32)
    x,y,z = p.T
    # Measure the icing and fruit in the two planes of the cake. On the
    # turn, the centres run up the outside of the tin rather than through air.
    halves = []
    for side in (-1,1):
        i = np.flatnonzero((side*x>0)&(z>.20))
        halves.append((i,1-side*x[i],y[i],1-z[i]))
    lane = np.zeros(cube.n,np.float32)
    for run in cube.runs:
        lane[run] = cube.rng.uniform(-1,1)
    return dict(score=Score(),hero=Hero("bass",52,240),half=halves, x=x,y=y,z=z,lane=lane,
                racks=np.flatnonzero(cube.rails), posts=np.flatnonzero(cube.posts),
                cross=cube.diagonals,
                along=np.where(abs(x)<abs(z),x,z),time=0.,phase=0.,low=0.,
                kick=9.,slap=9.,stab=9.,age=99.,side=1,start=0,drop=0,loose=0.,
                fill=np.zeros(2),hit=np.zeros(2),taps=0,wet=np.full(4,99.))


def add(rgb,i,c,a):
    j = np.flatnonzero(a>.006)
    rgb[i[j]] += c*a[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",52,240),kick=9.,slap=9.,stab=9.,age=99.,start=0,
                 drop=0,loose=0.,low=0.,taps=0,last=0.)
        v["fill"][:],v["hit"][:],v["wet"][:] = 0.,0.,99.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    x,y,z = v["x"],v["y"],v["z"]
    v["time"] += b
    v["wet"] += b
    v["age"] += b
    v["stab"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["slap"] = 0. if e.snap else v["slap"]+b
    if s.drop:
        v.update(start=e.beats,drop=s.drops)
        if f.track and getattr(f.track,"phrases",None):
            ps = f.track.phrases
            v["drop"] = max(s.drops,sum(p.kind=="chorus" and (not j or ps[j-1].kind!="chorus")
                                         for j,p in enumerate(ps) if p.time<=(f.track.elapsed or 0)+.3*s.span))
    if s.drop or f.pad["flip"].pressed:
        v.update(age=0.,taps=0,loose=0.)
        v["fill"][:] = 1.
        v["hit"][:] = 1.
    age,k,r = v["age"],v["kick"],v["slap"]
    reveal = np.clip((11-age)/3,0,1)
    go = max(reveal,s.drive)
    n = e.beats-v["start"]
    act = (s.scene+v["drop"])%4
    sign = -1 if n//8%2 else 1
    v["low"] += (max(h.level,e.rumble)-v["low"])*(1-np.exp(-b/.13))
    low = v["low"]
    v["phase"] += b*(.37+.98*low+.66*h.pitch)
    w = v["phase"]
    # The bass changes shape even when it never falls silent. Catch each
    # opening of the filter, and use it to drop a slice or pull out a drip.
    stab = h.note or h.on and v["stab"]>.28 and h.pitch>v.get("last",0.)+.11
    if stab or (e.kick and v["stab"]>.85):
        v["side"] = 1-v["side"]
        j = v["side"]
        v["fill"][j] = 1.
        v["hit"][j] = 1.
        v["wet"][j] = 0.
        v.update(stab=0.,last=h.pitch)
    elif v["stab"]>.2:
        v["last"] = min(h.pitch,v.get("last",h.pitch))
    if e.snap:
        v["taps"] += 1
        v["wet"][2+v["taps"]%2] = 0.
    if s.calm>6 and age>12:
        v["fill"] *= np.exp(-b/9)
    v["hit"] *= np.exp(-b/.57)
    free = age>1.3 and (v["taps"]>=2 or age>3.8) and not f.pad["stuck"].held
    served = max(reveal,float(s.storm>.58 and v["drop"]>0))
    v["loose"] += (float(free)*served-v["loose"])*(1-np.exp(-b/(.18 if free else 1.3)))
    loose = v["loose"]
    # A black tin defined by a thin rolled lip. Turn the whole plane about
    # the depth axis, then overshoot and settle against the plate.
    progress = min(1.,age/1.32)
    # Snap over onto the plate, hang there, then peel the pan back up.
    lift = np.clip((age-8)/2.6,0,1)
    angle = np.pi*(progress*progress*(3-2*progress)-lift)*(1 if v["drop"]!=2 else -1)
    tilt = angle+.095*np.sin(w)+.21*np.sin(r*10)*np.exp(-r*2)
    d = y*np.cos(tilt)+x*np.sin(tilt)
    lip = abs(d-(.91-.10*low-.13*e.crack))
    i = np.flatnonzero((lip<.060+.025*reveal)&(z>.66))
    add(rgb,i,c["cream"],(.32+.49*go+.24*reveal)*np.where(z[i]>.68,1.,.54))
    # Batter swells between the foil and the fruit. Holes open and shut
    # on different beats, leaving a ragged edge on the top of each post.
    i = v["posts"]
    sv = np.sign(x[i])
    face = z[i]>0
    pool = .61-.39*low+.10*np.sin(2*w+sv)+.12*v["lane"][i]
    thick = d[i]-pool
    holes = np.sin(12*d[i]+v["lane"][i]*2+sv*w)>-.38
    add(rgb,i,c["crust"],(thick>0)*(thick<.39)*holes*face*(1-loose)*(.4+.51*go))
    add(rgb,i,c["cream"],(abs(thick)<.068)*face*(1-loose)*.76)
    # Independent caramel filaments. The drop stretches faster than the
    # thread, breaks off and lands in the hot tray, one post at a time.
    which = (sv>0).astype(int)+2*(~face)
    ages = v["wet"][which]
    travel = np.clip((ages-.17+.12*v["lane"][i])*f.knob["syrup"],0,2.)
    tip = .72-.43*travel-.64*travel**2
    if act==3:
        tip = np.where(sv>0,-tip,tip)
    height = y[i]-tip
    drip = max(loose,.39*go)*np.where(face,1.,.31)
    add(rgb,i,c["crust"],(height>0)*(height<.19+.48*low)*(travel<1.45)*drip*.9)
    add(rgb,i,c["oven"],(abs(height)<.125)*drip)
    add(rgb,i,c["cream"],(abs(height)<.06)*drip*.8)
    # The oven floor is two banks of heating coils. Kick dents the tray
    # and snare slaps it from the opposite side, leaving a cherry skid.
    i = v["racks"]
    u = v["along"][i]
    base = y[i]<0
    front = z[i]>.75
    dist = abs(u)
    coil = (dist*(2.35+.46*low)+sign*.25*np.sin(w))%1
    level = (.28+.62*go)*np.where(front,1.,.10)
    add(rgb,i,c["oven"],base*(coil<.24+.20*low)*level)
    heel = abs(dist-.82*min(1.,k*1.72))
    add(rgb,i,c["crust"],base*(heel<.185)*(z[i]>.04)*max(0.,1-k)*(.32+.9*go))
    slap = abs(u-sign*(1-2.42*r))
    add(rgb,i,c["cherry"],(~base)*(slap<.33)*(z[i]>0)*(.32+.78*go)*max(0.,1-r))
    add(rgb,i,c["cream"],(~base)*(slap<.09)*front*max(0.,1-r)*go)
    if reveal:
        add(rgb,i,c["fruit"],(abs(d[i]+.88)<.19)*(coil>.43)*(z[i]>.12)*reveal*.78)
    build = np.clip(s.togo/8,0,1) if s.since>10 else 1.
    rgb *= s.light*(.18+.82*build)
    # Pineapple cross sections, with the dark hole cut all the way through.
    # In the third turn the second half sticks to the tin for a beat.
    for j,(i,dx,yy,dz) in enumerate(v["half"]):
        hit = v["hit"][j]
        fill = max(v["fill"][j],.54*go,.37)
        wait = j*.91 if v["drop"]>=3 else (1-j)*.34 if v["drop"]==2 else 0.
        q = min(1.,max(0.,(age-wait)/1.28))
        top = np.cos(np.pi*(q-lift))
        if age>11 and s.drops:
            # Uneven release. On the backbeat a slice detaches and
            # rebounds to its own spot, the next bar the other one goes.
            if act==0 or j==n//8%2:
                top -= .86*go*np.sin(np.pi*min(1.,r/1.5))**2
            if n//16%2 and act!=3:
                top *= -1
        bounce = .19*e.crack+.09*np.sin(w+j*2.1)+.13*e.thump
        centre = top*(.92-bounce*(.38+.62*loose))
        radius = np.sqrt(dx*dx+(yy-centre)**2+dz*dz)
        size = (.40+.135*low+.17*hit+.085*reveal)*f.knob["slices"]
        ring = (radius<size)&(radius>.49*size)
        hole = radius<=.49*size
        rgb[i[hole|ring]] *= .1
        light = (.46+.37*go+.32*hit+.35*reveal)*fill
        add(rgb,i,c["fruit"],ring*light)
        add(rgb,i,c["crust"],(abs(radius-size)<.055)*light)
        add(rgb,i,c["cherry"],(radius<.36*size)*(.66+.51*hit+.39*reveal)*fill)
        add(rgb,i,c["cream"],(radius<.17*size)*v["cross"][i]*hit)
    rgb *= s.hero_light*(.32+.68*build)*min(1.,.15+3*f.energy)
