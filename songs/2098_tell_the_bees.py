"""Telling the bees. The visitor knocks out the synth line on four straw skeps.
A black cloth steals over the combs one by one, leaving a little buzzing at the lip.
On the drop the cloth flies up and the bees tie a striped rope round the visitor.
Next time two ends knot together, then the knots roll over the roof and underfoot."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Buzzin'", "artist": "OVERWERK", "bpm": 130.0, "seconds": 314}
SWATCHES = {"wax": "#ffae09", "amber": "#ee4500", "pollen": "#fff4a5",
            "mourning": "#6412b2", "wing": "#dab5ff"}
KNOBS = {"hive size": Knob(1., .6, 1.35), "twist": Knob(1., .2, 2.)}
PADS = {"knock": Pad("fire", "pollen"), "swarm": Pad("hold", "wax")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    rim = np.maximum(abs(x),abs(y))
    # Clockwise from bottom left, one unit per side, including the corner lacing.
    loop = (np.arctan2(y,-x)*2/np.pi+.5)%4
    face = np.flatnonzero(z>.74)
    d = np.sqrt((1-abs(x))**2+(1-abs(y))**2+(1-z)**2)
    hive = np.flatnonzero(d<1.1)
    sides = np.flatnonzero((abs(x)>.74)&(abs(y)>.74)&(abs(z)<.76))
    return dict(score=Score(), hero=Hero("lead",365,910), face=face, loop=loop[face],
                strand=(z[face]>.9) ^ (rim[face]>.9), hive=hive, r=d[hive],
                which=np.rint(loop[hive]).astype(int)%4, y=y[hive], sides=sides,
                back=1-z[sides], roof=y[sides]>0, right=x[sides]>0,
                grain=cube.rng.random(len(hive)).astype(np.float32),
                age=np.full(4,10.), place=0, clock=0., turn=0., kick=9., snap=9.,
                start=0, drop=0, buzz=0., push=0., flip=1, pitch=.5)


def paint(rgb, i, tone, amount):
    j = np.flatnonzero(amount>.008)
    rgb[i[j]] += tone*amount[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",365,910), clock=0., kick=9., snap=9., start=0,
                 drop=0, turn=0., push=0., buzz=0.)
        v["age"].fill(10.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats, turn=0., drop=s.drops)
        if f.track and f.track.phrase:
            v["drop"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0))
    n = e.beats-v["start"]
    double = v["drop"]%2==0
    act = (s.scene+v["drop"])%3
    go = s.drive
    open_ = max(float(f.pad["swarm"].held), min(1.,max(0.,(s.storm-.49)*2.6)) if s.drops else 0.)
    burst = min(1.,max(0.,(10-s.since)/2))
    go = max(go,burst)
    v["clock"] += dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    if e.snap:
        v["flip"] *= -1
    v["buzz"] += (e.rumble-v["buzz"])*(1-np.exp(-dt/.15))
    low = v["buzz"]
    v["age"] += dt
    if h.note or f.pad["knock"].pressed or s.drop or (h.on and abs(h.pitch-v["pitch"])>.2 and min(v["age"])>.27):
        v["pitch"] = h.pitch
        v["place"] = (v["place"]+(1 if h.pitch<.52 else -1))%4
        v["age"][v["place"]] = 0.
        v["push"] += .19
    lunge = v["push"]*(1-np.exp(-dt/.12))
    v["push"] -= lunge
    v["turn"] += (-1 if n//8%2 else 1)*((.11+.27*go+.21*low)*dt+lunge)*f.knob["twist"]
    t = v["clock"]
    # Bands of plaited straw. The unlit cloth has a narrow violet selvedge.
    i,r,q = v["hive"],v["r"],v["which"]
    grain = v["grain"]
    radius = (.42+.085*go+.135*low+.07*np.sin(t*2+q))*f.knob["hive size"]
    if s.togo<16:
        cover = np.clip((16-s.togo)/4-(q+1)%4,0,1)
    else:
        cover = (.5+.5*np.cos(.39*t-q*1.57))*(.74-.43*go)
    hem = radius*cover*(1-open_)
    layer = (r>.04+hem)&(r<radius)&((np.cos(25*r-1.5*t+q)<.36)|(r<.26))
    straw = np.sin(25*r-1.5*t+q)
    hum = np.sin(7*t+grain*47+q)
    paint(rgb,i,c["amber"],layer*(straw>-.38)*(.48+.36*low+.15*hum))
    paint(rgb,i,c["wax"],layer*(grain<.27+.21*hum)*(.58+.28*e.air))
    paint(rgb,i,c["mourning"],(abs(r-hem-.052)<.048)*(.77-.58*open_))
    # Kick sends the lower bees down both side beams. The clap calls the upper
    # ones home. Between hits, the bass pushes three striped cells in and out.
    j,d = v["sides"],v["back"]
    top = v["roof"]
    k = v["kick"]
    a = v["snap"]
    gap = np.where(top, d-1.68+2.09*a, d-.29-2.2*k)
    pulse = np.clip(1.4-abs(gap)*4.4,0,1)
    comb = (np.cos(12*d-4*low+np.pi*(v["right"]^(n//16%2==1)))>.54)
    paint(rgb,j,c["amber"],comb*go*(.36+.5*low))
    paint(rgb,j,c["wax"],pulse*go*(~top))
    paint(rgb,j,c["wing"],pulse*go*top*.89)
    # The bees lift the crape, bottom first. The leading edge stays whole
    # for a beat, then opens into a black and gold twist with two loose ends.
    if s.since<2:
        lift = v["y"]+1.1-1.32*s.since
        paint(rgb,i,c["pollen"],np.clip(1-abs(lift)*2.5,0,1)*.9)
    j,u = v["face"],v["loop"]
    w = v["turn"]
    fork = double ^ (n//16%2==1)
    pos = (np.abs(u-1.5) if fork else u)
    lag = (w-pos)% (2. if fork else 4.)
    braid = np.sin(19*pos-6*w+v["strand"]*2.6)
    length = (.54 if fork else 1.23)+.31*low+.24*e.thump+.28*burst
    rope = np.clip((length-lag)*6,0,1)*open_*(.27+.73*go)
    if act==2:
        rope *= .31+.69*(np.cos(6.28*u+2*w)>.0)
    paint(rgb,j,c["wax"],rope*(braid>-.38)*.94)
    paint(rgb,j,c["amber"],rope*((braid<=-.38)&(braid>-.65))*.68)
    paint(rgb,j,c["pollen"],(lag<.13)*rope)
    # A snap splits open the knot on one front post, then the other.
    wing = abs(u-(.5 if v["flip"]>0 else 2.5))
    paint(rgb,j,c["wing"],(abs(wing-.51*a)<.115)*max(0.,1-a)*go)
    rgb *= s.light*(.24+.76*min(1.,max(0.,s.togo/8)))*(.94-.19*h.shine+.23*burst)
    # Each synth attack leaves a hollow knock spreading from a single hive.
    age = v["age"][q]
    strike = np.clip(1.44-abs(r-.15-.91*age)*8.7,0,1)*np.clip(1.13-age,0,1)
    paint(rgb,i,c["pollen"],strike*s.hero_light)
    rgb *= min(1.,.16+3.6*f.energy)
