"""Gutterpunk. An eye glowers through a black gargoyle on the front cornice.
Bass backs up in its throat. Each snarling note coughs out a green clot that
falls faster and faster, splashing into the kick drain. On the drop it spits
sideways and knocks the facing wall into sulphur bricks. Next time the jet
ricochets along the floor, then two mouths face each other and the jets collide."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Gutterpunk - Original", "artist": "Noisia", "bpm": 127.98, "seconds": 471}
SWATCHES = {"oil": "#008544", "bile": "#68f000", "sulphur": "#ffe012",
            "eye": "#feffab", "stone": "#415452"}
KNOBS = {"pressure": Knob(1., .4, 1.6), "mortar": Knob(.24,.08,.63)}
PADS = {"spit": Pad("fire","bile"), "crumble": Pad("hold","sulphur")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Two reflected elevations. In each, measure down from the lip, then
    # turn the two lower corners into a continuous channel for the runoff.
    faces = []
    for sign in (1,-1):
        a = x*sign
        gutter = np.flatnonzero(cube.rails & (y>0)&(z>.76))
        jaw = np.flatnonzero(cube.corners & (a<0)&(y>0)&(z>0))
        throat = np.flatnonzero(cube.rails & (a<-.76)&(y>0)&(abs(z)<.76))
        debris = np.flatnonzero(cube.rails & (a>.76)&(abs(z)<.76))
        col = np.flatnonzero(cube.posts & (a<0)&(z>0))
        wall = np.flatnonzero((a>.76)&(cube.posts | cube.corners)&(z>0))
        drain = np.flatnonzero((y<-.76)&~cube.posts&((z>.76)|(abs(z)<.76)))
        run = np.where(z>.76, a+1, np.where(a>0,3-z,z-1))
        brick = (1-y[wall])*4+.28*(z[wall]>.92)
        faces.append(dict(debris=debris, away=.76-z[debris], lower=y[debris]<0, roof=gutter, along=(1+a[gutter])*.5, jaw=jaw,
                          eye=cube.diagonals[jaw] & (z[jaw]>.86), throat=throat, infeed=z[throat],
                          col=col, down=(1-y[col])*.5, wall=wall, brick=brick,
                          course=brick.astype(int).clip(0,8), drain=drain, run=run[drain],
                          near=(z[drain]>.76), grain=cube.rng.random(len(gutter)).astype(np.float32)))
    return dict(score=Score(), hero=Hero("lead",300,1090), faces=faces, clock=0., hit=9.,
                kick=9., clap=9., blast=99., start=0, pitch=.5, feed=0., drops=[], note=0,
                pressure=0., breakage=np.zeros(9,np.float32), drift=0.)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",300,1090), clock=0., hit=9., kick=9., clap=9., blast=99.,
                 start=0, pitch=.5, feed=0., drops=[], note=0, pressure=0., drift=0.)
        v["breakage"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, clock=0., drops=[])
    n = e.beats-v["start"]
    mode = (s.scene+max(0,s.drops-1))%4
    g = v["faces"][(s.scene//2+max(0,s.drops-1))%2]
    v["blast"] = 0. if s.drop or f.pad["spit"].pressed else v["blast"]+b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["clock"] += b
    v["hit"] += b
    k, clap, age, t = v["kick"], v["clap"], v["blast"], v["clock"]
    blast = np.clip((12-age)/4,0,1)
    go = max(s.drive,blast)
    v["feed"] += (e.rumble-v["feed"])*(1-np.exp(-b/.12))
    low = v["feed"]
    v["drift"] += (.12+go*.38+.58*low)*b
    new = h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["hit"]>.25)
    if new or age==0:
        v.update(hit=0.,pitch=h.pitch,note=v["note"]+1)
        v["drops"] = v["drops"][-3:]+[[0.,h.pitch]]
    bite = max(np.exp(-v["hit"]/.38), .64*h.level)
    v["pressure"] += (low+.39*bite-v["pressure"])*(1-np.exp(-b/.36))
    back = min(1.,v["pressure"]*f.knob["pressure"])
    jet = max(blast, s.storm*go*(.42+.58*back) if s.drops else 0.)
    double = (mode==2 or (s.drops>=2 and blast>.1)) and jet>.3
    # Inlet chokes: the bass backs a solid plug up the side of the roof.
    z = g["infeed"]
    plug = z>.47-1.29*back
    leaves = np.sin(14*z-4*v["drift"])>.32
    rgb[g["throat"]] = c["oil"]*(plug*(.58+.42*go))[:,None]+c["bile"]*(leaves*plug*low*.55)[:,None]
    u = g["along"]
    clogs = (u<.17+.55*back)&(np.sin(23*u+2*v["drift"])>-.52)
    stream = np.clip((.13+3.3*age-u)*16,0,1)
    if double:
        stream = np.maximum(stream, np.clip((3.3*age+u-.87)*16,0,1))
    ripple = np.cos((abs(u-.5) if double else u)*22-10*v["drift"]+g["grain"]*1.6)
    roof = c["oil"]*(clogs*(.6+.43*low)*(1-jet))[:,None]
    roof += c["bile"]*(jet*stream*(.69+.29*ripple))[:,None]
    # Every note has its own projectile, even while the jet is running.
    d = g["down"]
    falls = np.zeros_like(d)
    spit = np.zeros_like(u)
    for drop in v["drops"]:
        dt,pitch = drop
        fall = .09+(.48+.42*pitch)*dt*dt
        falls = np.maximum(falls,np.clip((.094+.075*pitch-abs(d-fall))*41,0,1))
        head = .08+dt*(1.5+.66*pitch)
        spit = np.maximum(spit, np.clip((.14-abs(u-head))*40,0,1))
        drop[0] += b
    v["drops"] = [a for a in v["drops"] if a[0]<1.53]
    if double:
        center = abs(u-.5)
        # The jets meet, stutter and break into beads outwards.
        spoke = np.cos(32*center-7*v["drift"])>.03
        roof *= (.16+.84*spoke)[:,None]
        spit = np.maximum(spit,np.clip((.07+.17*bite-center)*28,0,1))
        roof += c["sulphur"]*((center<.10+.1*low)*jet)[:,None]
    roof += c["eye"]*(spit*max(.24*go,jet))[:,None]
    rgb[g["roof"]] = roof
    upper = d<.15+.28*back
    lip = abs(d-.145-.24*back)<.048+.063*bite
    drip = np.cos(21*d-7*v["drift"])>.33
    shaft = c["oil"]*((upper|drip)*(.49+.44*go))[:,None]
    shaft += c["bile"]*(lip*(.63+.47*bite))[:,None]
    # Low pounding drain. Two unequal ripples fold round the front feet.
    x = g["run"]
    a = abs(x-(2 if n//8%2 else 0))
    wave = abs(a-min(k*3.4,2.6))
    bars = np.cos(x*(6.5 if n//16%2 else 9)+4*v["drift"])>.41-.48*low
    bed = c["oil"]*(bars*(.35+.62*go)*(.47+.53*g["near"]))[:,None]
    bed += c["bile"]*((wave<.37)*max(0.,1-k)*go)[:,None]
    shaft += c["bile"]*((abs(d-1+1.25*k)<.17)*max(0.,1-k)*go)[:,None]
    if mode in (1,3) and jet>.18:
        rebound = abs(x-2+min(3.,max(0.,age-.48)*2.5))<.37
        bed += c["sulphur"]*((rebound | (np.cos(6*x-6*t)>.57))*jet*.86)[:,None]
    rgb[g["drain"]] += bed
    # A clap dislodges alternate courses. The first impact unzips them
    # down the wall. Later the shock runs back up the masonry.
    bricks = v["breakage"]
    bricks *= np.exp(-b/.84)
    if e.snap:
        bricks[(n//2)%2::2] = 1.
    if new and jet>.2:
        bricks[int(8*v["pitch"])] = 1.
    row, ix = g["brick"], g["course"]
    mortar = row%1>f.knob["mortar"]
    travel = (8-ix if mode==3 else ix)
    impact = np.clip((age-.19-.084*travel)*9,0,1)*blast
    flick = np.cos(ix*1.76-t*3.14)>.0
    hot = np.maximum(bricks[ix]*go,impact*(.67+.33*flick))
    hot = np.maximum(hot, float(f.pad["crumble"].held))
    if double:
        hot *= .41
    chipped = (ix%3==(n//4)%3) | (ix<1+4*low)
    wall = c["stone"]*(mortar*chipped*(.42+.46*go)*(1-hot))[:,None]
    wall += c["sulphur"]*(mortar*hot)[:,None]
    wall += c["bile"]*((abs(row-8*clap)<1.3)*max(0.,1-clap)*go)[:,None]
    if double:
        wall += c["bile"]*((row<2.4)*jet*.85)[:,None]
        wall += c["eye"]*((row<1.25)*jet*.8)[:,None]
    rgb[g["wall"]] += wall
    # Dislodged bricks tumble away along the two right-angle returns.
    offset = g["away"]-.46*g["lower"]
    flight = (offset-2.1*min(age,clap))%1.04
    rubble = (flight<.39)&(flight>.06)
    throw = max(jet,go*max(0.,1-clap))
    rgb[g["debris"]] += c["sulphur"]*(rubble*throw*.86)[:,None]
    build = .15+.85*np.clip(s.togo/8,0,1)
    rgb[g["col"]] = shaft
    rgb *= s.light*build
    # A dark cutout surrounded by sick green. A single yellow slit looks
    # out of the corner. The falling lump wins over the water beneath it.
    eye = g["eye"]
    rgb[g["jaw"]] = (c["eye"]*(eye*(.62+.5*bite))[:,None]+c["stone"]*((~eye)*.19)[:,None])*s.hero_light
    rgb[g["col"]] += (c["bile"]+.35*c["eye"])*(falls*s.hero_light*(.45+.55*build))[:,None]
    rgb *= min(1.,.19+3*f.energy)
