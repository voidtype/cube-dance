"""Like It. A slick pink tongue rolls hard little sweets between the front molars.
Each syllable cracks one, throwing it up in a parabola with a white ring at the
bite. Kick rolls the tongue, bass curls its edges and snare brings the teeth down.
The jaws close to a slit before the chorus. A mouthful of candy detonates, then
ricochets between both jaws. A second bite turns the shower upside down."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "01. Nvrsoft & Sofia - Like It", "artist": "", "bpm": 174.0, "seconds": 223}
SWATCHES = {"tongue": "#ff1264", "cherry": "#ec0121", "soda": "#00ffdc",
            "orange": "#ff7606", "sugar": "#ffefe1"}
KNOBS = {"bounce": Knob(1, .45, 1.5), "teeth": Knob(1, .5, 1.4)}
PADS = {"pop": Pad("fire", "soda"), "bite": Pad("hold", "tongue")}


def setup(cube):
    x, y, z = (cube.xyz/1.3).astype(np.float32).T
    # Unfold the front and two cheeks into one continuous row.
    row = np.where(np.abs(x) < z, x, np.sign(x)*(1.84-z))
    jaw = cube.rails | cube.corners
    return dict(score=Score(), hero=Hero("voice", 280, 785), x=x, y=y, z=z,
                row=row, low=np.flatnonzero(jaw & (y<0)), high=np.flatnonzero(jaw & (y>0)),
                posts=np.flatnonzero(cube.posts), grain=cube.rng.random(cube.n).astype(np.float32),
                pops=[], number=0, roll=0., kick=9., snap=9., chew=1, burst=99., close=0.,
                base=0, bass=0.)


def add(rgb, i, colour, amount):
    j = np.flatnonzero(amount > .008)
    rgb[i[j]] += colour*amount[j,None]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",280,785), pops=[], number=0, burst=99., kick=9.,
                 snap=9., close=0., base=0, bass=0., roll=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if s.drop:
        v.update(base=e.beats, pops=[])
    n = e.beats-v["base"]
    flip = -1 if n//8%2 else 1
    double = n//16%2
    act = (s.scene+s.drops)%3
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    if e.snap:
        v["chew"] *= -1
    v["burst"] = 0. if s.drop or f.pad["pop"].pressed else v["burst"]+dt
    burst = max(0., min(1., (10-v["burst"])/2))
    play = max(s.drive, burst)
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-dt/.19))
    bass = min(1.,v["bass"])
    v["roll"] += dt*(.23+play*(.5+1.24*bass))*(-1 if f.reverse else 1)
    tuck = max(float(f.pad["bite"].held), np.clip(1-s.togo/8,0,1))
    v["close"] += (tuck-v["close"])*(1-np.exp(-dt/.24))
    close = v["close"]
    kick = max(0., 1-v["kick"]/1.12)
    bite = max(0., 1-v["snap"]/.95)
    spit = (s.drops%2 == 0 and s.drops>0) or (act==2 and double)
    invert = bool(spit or (s.drops and double))
    tone = (c["soda"],c["orange"],c["cherry"])
    # The tongue slides from cheek to cheek. A kick makes a crease which
    # travels from the centre towards both corners, scooping up the sweets.
    i = v["high" if invert else "low"]
    u, z = v["row"][i], v["z"][i]
    roll = .36*np.sin(v["roll"])*flip
    d = np.abs(u-roll)
    wet = np.abs(d-1.9*(1-kick))
    tongue = (d<.48+.81*bass+.48*kick+.38*burst)*(z>.26-.5*burst)*(1-.82*close)
    add(rgb,i,c["tongue"],tongue*(.35+.25*bass+.32*kick))
    add(rgb,i,c["sugar"],(wet<.19)*kick*(.44+.5*play))
    chips = (u-roll)*3.6+.4*np.sin(v["roll"]*2)
    for j,col in enumerate(tone):
        sweet = (np.abs((chips-j+1.5)%3-1.5)<.26+.11*burst) & (z>.42-.7*burst)
        rgb[i[sweet]] = col*(.61+.38*play)*(1-close)
    # Alternating incisors, rimmed in cherry. The gaps show the flying chips.
    i = v["low" if invert else "high"]
    u, z = v["row"][i], v["z"][i]
    tooth = (u*(3.6 if act!=1 else 5.2)+.5*double+.32*bite*v["chew"])
    edge = np.abs(tooth-np.rint(tooth))
    teeth = (edge<(.14+.13*bite)*f.knob["teeth"])*(z>.76-.47*play-.81*burst)
    strength = (.24+.31*play+.41*bite+.28*burst)*(1-close)
    if act==0 and not burst:
        teeth &= u*v["chew"]<.20+1.7*bite
    add(rgb,i,c["cherry"],teeth*strength)
    add(rgb,i,c["sugar"],teeth*(np.abs(v["y"][i])<.91)*strength)
    add(rgb,i,c["soda"],(edge>.35)*(z>.22)*min(1.,2*e.air)*(.36+.6*burst))
    # On the upright edges the lower lip curls up, upper fangs bite down.
    i = v["posts"]
    x,y,z = v["x"][i], v["y"][i], v["z"][i]
    if invert:
        y = -y
    side = np.sign(x)
    front = z>0
    weight = np.where(front,1.,.085*play+.45*burst)
    lip = -.74+(.59*bass+.30*kick+.13*side*roll)*play
    fang = .74-(.52+.21*v["chew"]*side)*bite
    lip = lip*(1-close)-.12*close
    fang = fang*(1-close)+.12*close
    add(rgb,i,c["tongue"],(y<lip)*(y>lip-.33-.17*play)*weight*(.46+.47*kick))
    add(rgb,i,c["sugar"],(y>fang)*(y<fang+.16+.23*bite)*weight*(.34+.55*bite))
    add(rgb,i,c["cherry"],(y>fang+.19)*(y<fang+.47)*weight*.62)
    if burst:
        # Fragments leave the slit in opposite directions and bounce off the teeth.
        a = v["burst"]
        for j in range(3):
            height = .76*min(1.,.18+2.6*a)*np.sin((2.4+.35*j)*a+.91*j+.34*side+1.5*(~front))
            band = np.abs(y-height*(-1 if spit else 1))
            add(rgb,i,tone[j],(band<.14+.06*bass)*burst*weight)
        i2 = v["low" if invert else "high"]
        crumbs = (v["grain"][i2]>.50) & (v["z"][i2]>.05)
        add(rgb,i2,c["orange"],crumbs*burst*.73)
    rgb *= s.light*(1-.76*close)*(1-.16*h.shine)

    # Each syllable launches one whole chip. Its white edge splits into
    # two thin rings moving away from the point of fracture.
    if h.note or s.drop or f.pad["pop"].pressed:
        v["number"] += 1
        j = v["number"]
        v["pops"] = v["pops"][-4:]+[[0.,flip*(-1 if j%2 else 1),
                      min(1.52,(.66+1.05*h.pitch)*f.knob["bounce"]),j%3,invert]]
    for pop in v["pops"]:
        age, hand, apex, flavour, down = pop
        pop[0] += dt
        p = min(1.,age/(1.85+.5*apex))
        height = -.68+4*p*(1-p)*apex
        gap = np.abs(y-(-height if down!=invert else height))
        mask = front & ((side==hand) | (burst>.2) | (double and play>.65))
        power = min(1.,(1-p)*3)*s.hero_light*(1-.63*close)
        add(rgb,i,tone[flavour],mask*(gap<.13+.07*h.level)*power*1.15)
        add(rgb,i,c["sugar"],mask*(np.abs(gap-.08-.45*p)<.046)*power)
    v["pops"] = [q for q in v["pops"] if q[0]<1.85+.5*q[2]]
    rgb *= min(1.,.13+3*f.energy)
