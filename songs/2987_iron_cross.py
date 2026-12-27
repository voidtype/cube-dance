"""Hold. Two boxwood rings on silver straps refuse to move, even when
the strain ripples right up to the ceiling. Each syllable sheds chalk
from the hands and the footlights catch it. Then the cross lets go.
Two long rose-gold swings cut the side frames from front to back, tuck,
split and stop dead. In the second flight the giants turn against one another."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Hold", "artist": "Dabin, Daniela Andrade", "bpm": 174.0, "seconds": 299}
SWATCHES = {"plum": "#991056", "wood": "#ffbd60", "rose": "#ff5174",
            "chalk": "#fff0e6", "silver": "#c5b4ec"}
KNOBS = {"tremor": Knob(1.,0.,2.), "reach": Knob(1.,.48,1.5)}
PADS = {"release": Pad("fire","rose"), "cross": Pad("hold","wood")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T
    sides = np.flatnonzero((abs(x)>.99) & ~((abs(x)<=1.) & cube.rails & (abs(z)>1.01)))
    # Two parallel vertical circles. Zero is halfway up the front post.
    arc = np.arctan2(-y[sides],z[sides])*(2/np.pi)
    return dict(s=Score(),h=Hero("voice",361,995),x=x,y=y,z=z,
                side=sides, arc=arc, sign=np.sign(x[sides]),
                outer=(abs(x)>1.17), grain=cube.rng.random(cube.n).astype(np.float32),
                post=np.flatnonzero(cube.posts & (z>0)),
                latch=np.flatnonzero(cube.corners & (z>0)),
                bar=np.flatnonzero(cube.rails & (z>1.01)),
                time=0., kick=9., slap=9., dust=[], speed=0.,
                release=99., pulse=0., turn=0, start=0, phase=0., grab=1.)


def light(rgb,i,dye,weight):
    j = np.flatnonzero(weight>.012)
    rgb[i[j]] += dye*weight[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(h=Hero("voice",361,995),time=0.,kick=9.,slap=9.,dust=[],
                 speed=0.,release=99.,pulse=0.,turn=0,start=0,phase=0.,grab=1.)
    h = v["h"]
    s = v["s"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["time"] += b
    t = v["time"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["slap"] = 0. if e.snap else v["slap"]+b
    v["release"] += b
    if (s.drop and v["release"]>48) or f.pad["release"].pressed:
        v.update(release=0.,phase=0.,start=e.beats,grab=0.,turn=s.drops)
        if f.track and f.track.phrase:
            v["turn"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                   for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.3*s.span))
    age = v["release"]
    n = e.beats-v["start"]
    burst = min(1., max(0.,(12-age)/3))
    go = max(burst,s.drive)
    split = v["turn"]>=2
    act = n//32%4
    # Stop on the last bar of each figure, and as the track lets go.
    hold = (age>10 and (age>90 and not s.drops or n%32>=28 or s.storm<.38 or s.calm>7)) or f.pad["cross"].held
    v["grab"] += (hold-v["grab"])*(1-np.exp(-b/(.07 if hold else .19)))
    lock = v["grab"]
    flying = 1-lock
    if h.note:
        v["dust"] = v["dust"][-3:]+[[0.,h.pitch]]
        v["pulse"] = 1.
    v["pulse"] *= np.exp(-b/.47)
    voice = max(v["pulse"],h.level)
    v["speed"] += (e.rumble-v["speed"])*(1-np.exp(-b/.18))
    low = v["speed"]
    # The loaded, still position. The rims have a hole between their
    # upper and lower lips. Tremor travels up just one cord on each side.
    i = v["post"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    strain = (.21+.42*go+.36*e.lift)*f.knob["tremor"]
    centre = .08+.29*flying*np.sin(v["phase"]*1.57+np.sign(x))
    d = y-centre
    a = abs(d)
    rim = (a<.235) & ((a>.155) | (z>1.16))
    cord = np.sin(18*d-5*t+np.sign(x)*.23)
    strand = (d>.22)&(z>1.16)&(v["outer"][i]==(strain*cord>.54))
    light(rgb,i,c["silver"],strand*(.06+.79*lock))
    wave = np.clip(1-abs(d-.21-1.17*v["slap"])*3.7,0,1)
    light(rgb,i,c["chalk"],wave*(.3+.6*go))
    light(rgb,i,c["plum"],(a<.14)*(z<1.16)*(.92*lock))
    light(rgb,i,c["wood"],rim*(.94-.74*flying))
    light(rgb,i,c["rose"],(d<-.25)*(d>-.36-.58*low)*v["outer"][i]*(.5+.44*go))
    j = v["bar"]
    u,top = v["x"][j],v["y"][j]>0
    arms = (abs(u)<.93-.27*flying)*(abs(u)>.11)
    light(rgb,j,c["plum"],top*arms*(.87*lock))
    light(rgb,j,c["wood"],top*(abs(u)<.12+.18*voice)*(.56+.4*voice)*lock)
    # A kick compresses the mat and rebounds up both shins.
    k = v["kick"]
    heel = abs(abs(u)-(.16+.79*min(k,1.)**2))
    light(rgb,j,c["rose"],(~top)*(heel<.18+.29*low)*(.46+.54*e.thump))
    light(rgb,j,c["plum"],(~top)*(abs(u)<.19+.68*low)*(.46+.34*go)*lock)
    light(rgb,i,c["wood"],(abs(y+1-1.25*k)<.23)*go*max(0.,1-k))
    j = v["latch"]
    upper,diag = v["y"][j]>0,f.cube.diagonals[j]
    light(rgb,j,c["plum"],(upper!=diag)*(.63+.32*low)*lock*(upper | (low>.53)))
    light(rgb,j,c["silver"],upper*diag*(.72+.25*e.crack)*lock*(e.crack>.24))
    light(rgb,j,c["wood"],(~upper)*(~diag)*go*e.thump)
    # Giant circles accelerate through the bottom. As the figure develops
    # the two sides scissors apart, pendulum back, then turn a full twist.
    if flying>.015:
        j = v["side"]
        side = v["sign"]
        v["phase"] += b*(.76+.39*low+.24*e.thump+.28*(n//8%2))
        phase = v["phase"]
        theta = phase-.23*np.cos(phase*np.pi/2)+.2
        if act==1:
            theta = 1.65*np.sin(phase*.84)
        elif act==2:
            theta = -phase*1.26
        opposite = split != (n//16%2==1)
        direction = side if opposite else 1.
        shift = .47*np.sin(phase*.95) if act==3 or n//8%2 else 0.
        if split:
            shift += .44
        # During flight the toes sweep through the two front crossbars.
        toe = .81*np.sin(1.57*theta)
        path = abs(u-np.where(top,toe,-toe)) if split else abs(u-toe)
        light(rgb,v["bar"],c["rose"],(path<.36+.22*low)*flying)
        light(rgb,v["bar"],c["wood"],(path<.13)*flying)
        lag = (theta+shift*side-direction*v["arc"]+.09)%4
        length = (.61+.31*low+.36*burst+.25*e.crack)*f.knob["reach"]
        strength = np.where(v["z"][j]>.67,1.,.69)*flying
        trail = np.clip(1-lag/length,0,1)
        light(rgb,j,c["rose"],trail**.61*strength)
        light(rgb,j,c["wood"],(lag<.26)*strength)
        light(rgb,j,c["chalk"],(lag<.125)*strength*.86)
        # A shorter counterweight opposite the toes keeps the front alive.
        other = (lag+2.)%4
        light(rgb,j,c["plum"],(other<.56+.25*low)*strength)
        light(rgb,j,c["rose"],(other<.18)*strength)
    rgb *= s.light*(.24+.76*min(1.,s.togo/8))*(1-.18*voice)
    # Each sung onset leaves a pair of falling chalk prints. Powder
    # follows the hands down and sprays across the mat on landing.
    chalk = np.zeros_like(y)
    powder = np.zeros_like(u)
    for puff in v["dust"]:
        puff[0] += b
        time,pitch = puff
        depth = .27*time*time*(.86+.42*pitch)
        gap = d+depth+.085*np.sin(x*8+time*4)*time
        chalk = np.maximum(chalk,np.clip(1-abs(gap)/(.115+.082*time),0,1))
        powder = np.maximum(powder,np.clip(1-abs(abs(u)-2+depth)*3,0,1))
    v["dust"] = [p for p in v["dust"] if p[0]<3.3]
    grain = v["grain"][i]
    light(rgb,i,c["chalk"],chalk*(.08+.90*(grain>.47))*s.hero_light)
    light(rgb,i,c["chalk"],(abs(a-.195)<.04)*voice*s.hero_light)
    light(rgb,v["bar"],c["chalk"],powder*(~top)*lock*(v["grain"][v["bar"]]>.36)*s.hero_light)
    rgb *= min(1.,.22+3*f.energy)*(.88+.48*burst)
