"""An empty pinstripe suit with a low black hat. Chalk seams crease in
time with the bass, one shoulder rolling up while the other falls.
At the first drop the jacket flies open to expose blood-red silk.
Next the stripes turn horizontal like slashed vents, then the whole
lining flips inside out, one lapel at a time."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Gangsta - Radio Edit", "artist": "MOGUAI/Benny Benassi",
        "bpm": 130., "seconds": 200}
SWATCHES = {"chalk":"#e0eeff", "slate":"#607191", "blood":"#ff031f", "satin":"#ff4253"}
KNOBS = {"brim":Knob(.46,.1,.85), "pleats":Knob(1.,.55,1.7)}
PADS = {"shrug":Pad("fire","chalk"), "lining":Pad("hold","blood")}


def setup(cube):
    x,y,z = (cube.xyz/1.30).T
    # Pick a single long rail out of the four on each upright.
    seam = (abs(x)>.92).astype(np.float32)+2*(abs(z)>.92)
    return dict(hero=Hero("bass",55,255), score=Score(), x=x, y=y, z=z,
                seam=seam, lace=cube.diagonals, line=np.where(abs(x)<abs(z),x,z),
                post=np.flatnonzero(cube.posts), corners=np.flatnonzero(cube.corners),
                hat=np.flatnonzero(cube.rails & (y>0)), hem=np.flatnonzero(cube.rails & (y<0)),
                tick=0., accent=9., step=9., clap=9., side=1, roll=0., fold=0.,
                pitch=.5, cut=0, start=0, open=0., skew=0., pin=3, bar=0.)


def cloth(rgb, idx, tone, w):
    lit = np.flatnonzero(w>.01)
    rgb[idx[lit]] += tone*w[lit,None]


def render(f, rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",55,255),accent=9.,step=9.,clap=9.,start=0,cut=0,
                 fold=0.,open=0.,roll=0.,skew=0.,tick=0.,bar=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats,cut=s.drops,open=1.,bar=0.)
        if f.track and f.track.phrase:
            ps = f.track.phrases
            v["cut"] = max(s.drops,sum(p.kind=="chorus" and (not j or ps[j-1].kind!="chorus")
                                      for j,p in enumerate(ps) if p.time<=(f.track.elapsed or 0)+s.span*.35))
    n = e.beats-v["start"]
    if e.beat:
        v["bar"] = 0.
    v["bar"] += b
    v["tick"] += b
    rush = min(1.,max(0.,(10-s.since)*.5))
    go = max(s.drive,rush)
    aim = max(rush,float(f.pad["lining"].held),s.storm**2 if v["cut"] else 0.)
    v["open"] += (aim-v["open"])*(1-np.exp(-b/.6))
    opened = v["open"]
    act = (max(0,v["cut"]-1)+s.scene)%3
    v["step"] = 0. if e.kick or s.drop else v["step"]+b
    if e.snap or f.pad["shrug"].pressed:
        v["side"] *= -1
        v["clap"] = 0.
    v["clap"] += b
    v["accent"] += b
    if h.note or s.drop:
        v.update(pitch=h.pitch,accent=0.,pin=(v["pin"]+(1 if n//8%2 else -1))%4)
    thrust = np.exp(-v["accent"]/.44)
    shoulder = v["side"]*np.exp(-v["clap"]/.61)
    v["roll"] += (shoulder-v["roll"])*(1-np.exp(-b/.105))
    roll = v["roll"]+.24*np.sin(v["tick"]*.76)
    v["fold"] += (max(e.rumble,h.level)-v["fold"])*(1-np.exp(-b/.095))
    bass = v["fold"]
    v["skew"] += (v["pitch"]-v["skew"])*(1-np.exp(-b/.11))
    x,y,z = v["x"],v["y"],v["z"]
    # Black brim. Two exposed slivers slide against the tilt and the
    # top line vanishes into the brim each time the hat tips.
    i = v["hat"]
    d = v["line"][i]
    front = np.where(z[i]>.7,1.,np.where(z[i]<-.7,0.,.37*go*(x[i]*v["side"]<0)))
    shadow = abs(d-.39*roll)-f.knob["brim"]+.16*thrust
    edge = (y[i]>.92) ^ (roll*d>0)
    cloth(rgb,i,c["slate"],(shadow>0)*edge*front*(.6+.29*go))
    cloth(rgb,i,c["chalk"],(shadow>0)*(shadow<.12+.16*e.crack)*front)
    if opened>.15:
        cloth(rgb,i,c["blood"],(shadow<-.06)*(~edge)*front*opened*(.55+.44*bass))
    # Kick snaps the tails apart from a pair of buttons. On alternate
    # eights the tails close in over them. Hats glint on the button rims.
    i = v["hem"]
    d = abs(v["line"][i])
    front = np.where(z[i]>.66,1.,.46*(z[i]>-.62)*go*(x[i]*v["side"]>0))
    step = min(1.,v["step"]*1.55)
    gap = d-(.74*(step if n//8%2==0 else 1-step))
    kick = np.clip((.255-abs(gap))*28,0,1)*max(0.,1-v["step"]**2)
    cloth(rgb,i,c["blood"] if opened>.48 else c["chalk"],kick*front*(.26+.74*go))
    cloth(rgb,i,c["chalk"],(abs(d-.21)<.056)*front*(.42+.55*e.air))
    cloth(rgb,i,c["slate"],(y[i]<-.92)*(d>.33)*(d<.51+.3*bass)*front*.77)

    # Shoulder pads alternate between a chalk outline and red cross-stitch.
    i = v["corners"]
    raised = x[i]*roll>0
    near = z[i]>0
    top = y[i]>0
    outline = ~v["lace"][i]
    cloth(rgb,i,c["slate"],near*outline*(raised==top)*(.49+.46*go))
    cloth(rgb,i,c["chalk"],near*top*raised*v["lace"][i]*min(1.,abs(shoulder)*1.52))
    cloth(rgb,i,c["blood"],near*(raised!=top)*opened*(.53+.46*e.thump))

    # Pinstripes lengthen on the high shoulder. A snare sends the cuff
    # up one sleeve and down its mate, carrying a narrow black gap.
    i = v["post"]
    side = np.sign(x[i])
    seam = v["seam"][i]
    near = z[i]>0
    d = y[i]-.22*side*roll
    trim = abs(d)<.55+.25*go
    stripe = (seam==v["pin"])
    cuff = abs(d-side*v["side"]*(.76-min(1.6,v["clap"]*2.2)))
    back = np.where(near,1.,.09*go)
    cloth(rgb,i,c["chalk"],stripe*trim*(cuff>.24)*back*(.38+.29*go+.29*thrust)*(1-.97*opened))
    cloth(rgb,i,c["slate"],(seam==3-v["pin"])*trim*back*.67*(1-.9*opened))
    cloth(rgb,i,c["chalk"],(cuff<.13)*back*(.13+.84*max(0.,1-v["clap"]))*(1-.56*opened))
    build = .16+.84*min(1.,max(0.,s.togo/8))
    rgb *= s.light*build*(1-.23*thrust)

    # Silk turns the chalk lines sideways. Broad lapels open from the
    # button, concertina into parallel vents, then scissor past each other.
    u = d*(side if n//16%2 else 1.)
    skew = .12*seam+.22*roll*side
    bend = .14*np.sin(4*u+skew*6+v["tick"]*.8)
    place = .51*np.sin((n%4+min(1.,v["bar"]))*np.pi*.5)
    if act == 0:
        cut = abs(u+.18+skew*.46)-(.22+.42*bass+.18*thrust)
        silk = (cut<0)&(cut>-.38-.16*rush)
    elif act == 1:
        q = (1.55*u+skew+bend+.42*bass)*f.knob["pleats"]
        cut = abs(q-np.rint(q))-.16-.10*bass
        silk = cut<0
    else:
        cut = abs(side*u+place+.38*skew)-(.33+.27*bass)
        silk = cut<0
    if s.since < 1.2:
        # The two lapels tear apart, exposing a black wedge between them.
        split = .67*min(1.,s.since)**.6
        cut = abs(d+.11*(seam-1.5)*side)-split
        silk = (cut>-.10)&(cut<.58)
    sheen = .56+.34*np.cos((d+bend)*9*f.knob["pleats"]+skew*5-4*bass)
    power = opened*(.79+.26*rush)*np.where(near,1.,.36*go*(x[i]*v["side"]>0))
    cloth(rgb,i,c["blood"],silk*power*(.7+.57*sheen))
    cloth(rgb,i,c["satin"],(abs(cut)<.057)*power*(.43+.51*bass))
    # A separate knife-bright crease for each bass attack.
    slash = abs(u-.83*(v["skew"]-.5)-.12*(seam-1.5)-.35*side*thrust)
    cloth(rgb,i,c["chalk"],(slash<.057+.105*thrust)*near*(.23+.84*thrust+.28*h.level)*(1-.52*opened))
    rgb *= s.hero_light*(.44+.56*build)*min(1.,.18+3.8*f.energy)
