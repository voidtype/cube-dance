"""Never Walk Alone. Small red bicycle, two hollow ice-blue tyres and a
runner in ochre reaching from the post. The voice stretches a hand to the
saddle, then the hand quietly falls away. The bicycle rides up the wall.
The runner sprints below it. On the second release they turn a loop together."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Never Walk Alone", "artist": "BLOND:ISH, Stevie Appleton", "bpm": 130.0, "seconds": 188}
SWATCHES = {"bike": "#ff0b17", "tyre": "#119aff", "spoke": "#dcfcff",
            "coat": "#ff870a", "palm": "#ffdf70", "road": "#0064cb"}
KNOBS = {"wobble": Knob(1,0,2), "stride": Knob(1,.45,1.55)}
PADS = {"wheelie": Pad("fire","tyre"), "let go": Pad("hold","palm")}


def setup(cube):
    x,y,z = (cube.xyz/1.30).astype('f').T
    # Distance around the front in edge lengths, zero at the bottom left.
    u,v = x/np.maximum(abs(x),abs(y)), y/np.maximum(abs(x),abs(y))
    lap = np.where(-v>=abs(u),1+u,np.where(u>=abs(v),3+v,np.where(v>=abs(u),5-u,7-v)))*.5
    front = np.flatnonzero((z>.76) & (cube.posts | cube.corners | (abs(y)>.76)))
    depth = np.flatnonzero(cube.rails & (abs(x)>.78) & (abs(z)<.79))
    rear = np.flatnonzero((z<-.8) & (cube.posts|cube.corners))
    return dict(score=Score(),hero=Hero("voice",270,860),front=front,lap=lap[front],
                depth=depth,road=(1-z[depth])*.5, high=y[depth]>0, left=x[depth]<0,
                rear=rear,rise=(1+y[rear])*.5,back=x[rear]>0,
                outer=z[front]>1.17, diagonal=cube.diagonals[front], t=0.,
                step=0.,kick=9.,clap=9.,note=9.,throw=99.,start=0,lapno=0,
                low=0.,reach=0.,foot=1.,hand=1.,pitch=.5)


def put(rgb, i, colour, value):
    j = np.flatnonzero(value>.01)
    rgb[i[j]] += colour*value[j,None]


def gap(a,b):
    d = a-b
    return d-4*np.rint(d*.25)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",270,860),t=0.,step=0.,kick=9.,clap=9.,note=9.,
                 throw=99.,start=0,lapno=0,low=0.,reach=0.,foot=1.,hand=1.,pitch=.5)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["t"] += dt
    v["kick"] += dt
    v["clap"] = 0. if e.snap else v["clap"]+dt
    v["note"] += dt
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.18 and v["note"]>.35):
        v.update(note=0.,hand=-v["hand"],pitch=h.pitch)
    if e.kick or s.drop:
        v.update(kick=0.,foot=-v["foot"])
    if s.drop:
        v.update(start=e.beats, lapno=s.drops,step=0.)
        if f.track and f.track.phrase:
            v["lapno"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed)
    v["throw"] = 0. if s.drop or f.pad["wheelie"].pressed else v["throw"]+dt
    t,k,slap,age = v["t"],v["kick"],v["clap"],v["throw"]
    n = e.beats-v["start"]
    second = v["lapno"]>1
    free = age<8 or (v["lapno"] and s.drive>.5 and s.togo>16)
    fly = min(1.,max(0.,9-age))
    go = max(fly,s.drive)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.16))
    low = v["low"]
    v["step"] += dt*(.42+.56*go+.42*low)*f.knob["stride"]
    stride = np.sin(np.pi*v["step"])
    syllable = max(h.level,np.exp(-v["note"]/.48))
    # Hold the saddle from one post. With each syllable the sleeve runs
    # to the palm. In the last phrase the rider gets ahead of the hand.
    letgo = max(float(f.pad["let go"].held),min(1.,max(0.,(18-s.togo)/12)))
    hold = (1-letgo)*(.52+.48*syllable)
    v["reach"] += (hold-v["reach"])*(1-np.exp(-dt/.24))
    i,u = v["front"],v["lap"]
    mirror = second if age<8 else bool((n//16 + v["lapno"])%2)
    if mirror:
        u = 1-u
    approach = min(1.,(s.opened+t)/40)
    wobble = (.125-.075*approach)*f.knob["wobble"]*np.sin(2.7*t+.6*stride)
    wheel = 0.55+.16*np.sin(.76*t)+wobble+.09*letgo
    if free:
        if age<8:
            # Same point of departure on either hand. Two beats to climb,
            # then pendulum along the roof, or continue over the far lip.
            wheel = .64+1.86*min(1.,age/2)
            if age>=2:
                wheel = 2.5+((age-2)*.50 if second else .46*np.sin((age-2)*np.pi*.5))
        elif n//8%2:
            wheel = 2.5+.5*np.sin(.5*np.pi*v["step"])
        else:
            wheel = .5+v["step"]*(.50 if s.scene%2 else .36)
        wobble *= .15
    # Runner. An ochre head, a body with a black waist and two scissoring
    # shoes. After launch the outstretched arm follows the rider underneath.
    run = .18
    # Leave a whole upright to the runner when the bicycle climbs.
    right = abs(float(gap(wheel,1.5)))>1. if free else False
    shoulder = (1.50 if right else -.50)+.11*stride
    if free:
        run = (.74 if right else .26)+.14*stride
    side = -1 if shoulder>1 else 1
    body = gap(u,shoulder)*side
    put(rgb,i,c["coat"],(body>-.08)*(body<.26+.09*low)*(.52+.28*go))
    put(rgb,i,c["palm"],(abs(body+.17)<.059+.025*syllable)*(.52+.33*syllable))
    kick = max(0.,1-k*1.36)
    leg = gap(u,run)
    shoe = abs(leg-(.10+.14*kick)*v["foot"]-.105*stride)
    put(rgb,i,c["coat"],(abs(leg)<.21+.13*low)*(abs(leg)>.052)*(.38+.52*go))
    put(rgb,i,c["palm"],(shoe<.074+.042*kick)*(.42+.58*kick))
    # Call and answer, palm on the opposite side once the two run free.
    reach = v["reach"]
    palm = -.34+(wheel-.10)*reach if not free else shoulder+side*(.35+.36*syllable)
    if free and v["hand"]<0:
        palm = shoulder-side*(.24+.2*syllable)
    sleeve = gap(u,palm)*side*v["hand"] if free else gap(u,palm)
    put(rgb,i,c["coat"],(sleeve<-.09)*(sleeve>-.34)*v["outer"]*(.48+.46*syllable))
    put(rgb,i,c["palm"],(abs(sleeve)<.065+.052*syllable)*(.5+.65*syllable))
    # The back foot kicks off the floor and up the other side.
    if free and k<.78:
        toe = (1. if right else 0.) + side*(.63*k-.15)
        put(rgb,i,c["coat"],(abs(gap(u,toe))<.14)*min(1.,(.78-k)*3))
    # Blue slipstream down the side rails. Each clap sends the near pair
    # backwards and the far pair towards the crowd. Hats tick the reflectors.
    j,r = v["depth"],v["road"]
    select = v["high"] == bool(free)
    slip = np.where(v["left"] ^ bool(n//8%2),r,1-r)
    flank = np.clip(1.12-1.2*slap,0,1)
    put(rgb,j,c["tyre"],(abs(slip-1.23*slap)<.2)*flank*(.4+.58*go))
    put(rgb,j,c["road"],select*(r<.28+.38*low+.22*fly)*(.35+.5*go))
    off = max(0.,1-abs(f.audio.beat-.5)*5)*min(1.,4*e.air)
    put(rgb,j,c["spoke"],(~select)*(abs(r-.5)<.105)*off)
    # A trailing skid follows the raised pedal on each rear strut.
    j,r = v["rear"],v["rise"]
    trail = np.where(v["back"],r,1-r)
    put(rgb,j,c["road"],(abs(trail-(.47+.35*stride))<.11+.14*low)*go*.76)
    put(rgb,j,c["bike"],(abs(trail-1.24*k)<.16)*kick*go)
    rgb *= s.light*(.28+.72*min(1.,max(0.,s.togo/8)))
    # Preserve the two tyre holes even when the runner catches up.
    a = gap(u,wheel)
    hub = abs(abs(a)-.238-.04*wobble)
    cut = abs(a)<.4
    rgb[i[cut]] *= .04
    rim = (hub>.046)&(hub<.128+.016*low)
    put(rgb,i,c["tyre"],rim*(.83+.21*go)*s.hero_light)
    put(rgb,i,c["spoke"],rim*(v["outer"] ^ (stride>0))*(.14+.31*syllable)*s.hero_light)
    frame = (abs(a)<.148) | ((a>.35+wobble)&(a<.43+wobble))
    put(rgb,i,c["bike"],frame*(.78+.32*syllable)*s.hero_light)
    put(rgb,i,c["spoke"],(abs(a-.09*stride)<.029)*s.hero_light*.85)
    if fly:
        d = -a
        put(rgb,i,c["bike"],(d>.46)*(d<1.33)*(~v["diagonal"])*fly*.75)
        put(rgb,i,c["tyre"],(d>1.39)*(d<1.73)*fly*.85)
    rgb *= min(1.,.08+3.6*f.energy)
