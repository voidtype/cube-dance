"""Too much snow on one bough. The voice puts a hot amber bend in the wood
and loosens a clump. Bass weighs the ends down until one last flake tips it.
The whole cap falls, hits the ground and spreads. Bare green whips back up.
Next time the two halves break separately, then the trees shake in sympathy."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Too Much - Extended Mix", "artist": "nocapz., Coppola", "bpm": 128.0, "seconds": 276}
SWATCHES = {"frost": "#82bcff", "snow": "#e6faff", "bark": "#d84506",
            "creak": "#ffac22", "fir": "#00e960", "pine": "#008a48"}
KNOBS = {"snowpack": Knob(1., .45, 1.5), "spring": Knob(1., .45, 1.8)}
PADS = {"shake": Pad("fire", "snow"), "thaw": Pad("hold", "fir")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    roof = (y>.73) & (z>.73) & ~cube.posts
    shafts = cube.posts
    floor = (y<-.73) & ~shafts
    twigs = (y>.73) & ~roof & ~shafts
    return dict(score=Score(), hero=Hero("voice",290,650), time=0., origin=0, fall=99.,
                roof=np.flatnonzero(roof), u=x[roof], high=y[roof]>.88,
                grain=cube.rng.random(cube.n).astype(np.float32),
                posts=np.flatnonzero(shafts), down=(.77-y[shafts])/1.54,
                right=x[shafts]>0, front=z[shafts]>0, outer=np.abs(x[shafts])>.88,
                floor=np.flatnonzero(floor), drift=np.abs(x[floor]) + .9-z[floor],
                feet=(z[floor]>.74) & (np.abs(x[floor])<.77), wood=cube.diagonals[floor],
                tips=np.flatnonzero(twigs), depth=1-z[twigs], side=x[twigs]>0,
                kick=9., clap=9., split=0, mass=.15, notes=[], focus=0., count=0, bass=0.)


def paint(rgb, i, c, w):
    j = np.flatnonzero(w>.01)
    rgb[i[j]] += c*w[j,None]


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(time=0.,fall=99.,kick=9.,clap=9.,mass=.15,notes=[],origin=0,bass=0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["time"]+=b
    v["fall"]+=b
    v["kick"]=0. if e.kick else v["kick"]+b
    v["clap"]=0. if e.snap else v["clap"]+b
    v["bass"]+=(e.rumble-v["bass"])*(1-np.exp(-b/.18))
    if s.drop or f.pad["shake"].pressed:
        v.update(fall=0.,origin=e.beats,mass=0.,split=(s.drops-1)%3,notes=[])
    t,a=v["time"],v["fall"]
    n=e.beats-v["origin"]
    mode=(n//32+s.drops)%3
    burst=min(1.,max(0.,(10-a)/2))
    go=max(s.drive,burst)
    bass=v["bass"]
    # Each bar hangs a longer cap over the centre. The underside shows through at the bend.
    v["mass"]=min(1.,v["mass"]+b*(.023+.021*bass)) if a>9 else 0.
    mass=min(1.,max(e.lift,v["mass"])*f.knob["snowpack"])
    green=max(float(f.pad["thaw"].held),min(1.,max(0.,(17-a)/5)))
    if h.note:
        v["count"]+=1
        v["focus"]=1.35*(h.pitch-.46)
        v["notes"]=v["notes"][-3:]+[[0.,v["count"]%2,h.pitch]]
    u,i=v["u"],v["roof"]
    high=v["high"]
    knot=np.abs(u-v["focus"])
    voice=max(h.level,np.exp(-h.since/s.span*2.7))
    kink=(np.abs(u)<.13+.55*mass+.07*e.thump)
    wood=(high!=kink)
    bend=(np.abs(u)<.85)*wood*(.34+.18*bass)
    paint(rgb,i,c["bark"],bend*(1-green))
    rim=(np.abs(u)<.14+.89*mass+.055*np.sin(16*u+t)) & (~wood | ((mass>.79) & (np.abs(u)<.38)))
    fluff=.53+.36*v["grain"][i]
    paint(rgb,i,c["snow"],rim*fluff*(1-green)*(.48+.45*mass))
    # Released needles run from the fracture to the tips. The join rings like a spring.
    spring=f.knob["spring"]
    recoil=np.sin(10*a*spring)*np.exp(-a/2.3)
    shoot=np.abs(u+.26*recoil)
    sprig=(np.cos(23*shoot-4*t)>.05) | high
    paint(rgb,i,c["fir"],green*sprig*(.46+.4*e.thump+.22*burst)*(shoot<.35+2.5*a))
    paint(rgb,i,c["snow"],(np.abs(u)<.115)*(a<.24)*.95)

    # Bass bends the limbs. A snare shakes one side bare, the next answers from the other.
    j,d=v["posts"],v["down"]
    right,front=v["right"],v["front"]
    accent=right==bool((n//8)%2)
    active=np.where(front,1.,.07*go+.25*burst)
    length=.07+.29*bass+.1*mass+.12*np.sin(t*1.5+right*2.8)
    limb=(d<length)*np.where(v["outer"],1.,.42)
    paint(rgb,j,c["pine"] if green or mode==2 else c["bark"],limb*active*(.42+.5*go))
    snap=v["clap"]
    shake=np.abs(d-.08-.93*snap)<.105
    paint(rgb,j,c["frost"],shake*active*(accent | (n//16%2==1))*max(0.,1.2-snap)*go)
    # Snow clumps accelerate and break into smaller pieces at the heel.
    for note in v["notes"]:
        note[0]+=b
        age,side,pitch=note
        gap=d-((age*(.68+.55*pitch))**2-.04)
        clump=np.clip((.115-np.abs(gap))*24,0,1)
        paint(rgb,j,c["snow"],clump*front*(right==side)*.85)
    v["notes"]=[x for x in v["notes"] if x[0]<1.65]
    flurry=(d*3.1+.3*right+.5*v["outer"]-t*(.21+.17*go))%1
    paint(rgb,j,c["frost"],(flurry<.09+.055*e.air)*active*(.4+.34*e.air))
    if burst:
        delay=(.56*right if v["split"]==1 else .42*(~front) if v["split"]==2 else 0.)
        fall=np.maximum(0,a-delay)
        pos=np.minimum(1.5,fall**2*.63)
        paint(rgb,j,c["snow"],(np.abs(d-pos)<.28)*(.56+.39*front))
        wave=(1-d-((fall-1.15)*spring*1.24))%1.4
        paint(rgb,j,c["fir"],(wave<.34)*(fall>1.12)*burst*(.31+.61*front))

    # Thud, then a scalloped bank of snow. Kicks punch two holes outward through the bank.
    k,r=v["floor"],v["drift"]
    hit=v["kick"]
    bank=.85+.25*np.sin(6*r-.9*t)+.65*bass
    edge=np.abs(r-(.18+hit*1.96))
    snow=(r<bank)*v['feet']*(np.cos(9*r+t)>.05)*(edge>.16)
    paint(rgb,k,c["frost"],snow*(.18+.30*go+.16*burst)*(.55+.45*v["grain"][k]))
    paint(rgb,k,c["fir"] if green else c["creak"],(edge<.19)*(v['feet'] | v['wood'] | (r>1.26))*go*max(0.,1.28-hit*.86))
    if burst:
        spray=np.abs(r-1.02-(a-1.24)*1.85)
        paint(rgb,k,c["snow"],(spray<.45)*.85*(a>1.1))
        paint(rgb,k,c["pine"],v["wood"]*burst*.85)

    k,d=v["tips"],v["depth"]
    curl=np.abs(d-.26-1.6*snap)
    buds=(np.cos(12*d-2.8*t+v["side"]*2)>.1)&(d<.46+.88*bass)
    paint(rgb,k,c["fir"] if green else c["pine"],buds*go*(.43+.35*burst))
    paint(rgb,k,c["frost"],(curl<.22)*go*max(0.,1.-snap*.74))
    rgb*=s.light*(.32+.68*min(1.,max(0.,s.togo/8)))
    paint(rgb,i,c["creak"],(knot<.10+.20*voice)*wood*(.36+1.1*voice)*s.hero_light)
    rgb*=min(1.,.15+3*f.energy)
