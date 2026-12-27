"""Three roof leaks over an empty dance floor. Each syllable shakes a blue
drop loose. The pails catch them in different rhythms until they all spill
together. A pair of coral heels steps into the puddle, first in a box step,
then crossing and turning, leaving a wet print that takes a beat to fade."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Teardrops - Single Version", "artist": "Womack & Womack", "bpm": 130.49, "seconds": 229}
SWATCHES = {"rain": "#1261ff", "glint": "#bbfaff", "pool": "#03dacc",
            "shoe": "#ff2406", "toe": "#ff750b"}
KNOBS = {"Gravity": Knob(1.,.56,1.65), "Stride": Knob(1.,.5,1.32)}
PADS = {"Drip": Pad("fire","glint"), "Dance": Pad("hold","shoe")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T
    pots = []
    for a,b in ((-1,1),(1,1),(-1,-1)):
        i = np.flatnonzero((a*x>.96)&(b*z>.96))
        j = np.flatnonzero((y<-.96)&((a*x>.96)|(b*z>.96)))
        radius = np.hypot(x[j]-1.14*a,z[j]-1.14*b)
        pots.append((i, 1.20-y[i], (abs(x[i])>1.17), j, radius))
    roof = np.flatnonzero(cube.rails & (y>0))
    floor = np.flatnonzero(cube.rails & (y<0))
    foot = np.flatnonzero((y<-.64)&(z>.97))
    return dict(hero=Hero("voice",315,930), score=Score(), pots=pots,
                roof=roof, gutter=np.where(abs(x[roof])<abs(z[roof]), x[roof],z[roof]),
                front=z[roof]>.97, floor=floor, foot=foot, x=x[foot], y=y[foot],
                dist=np.minimum(abs(x[floor]),abs(z[floor])),
                t=0., rain=[], rings=[], feet=[], voice=0, clap=9., kick=9.,
                tilt=1, start=0, dance=0, bass=0., step=0, singer=0, drip=0)


def paint(rgb,i,col,val):
    m = np.flatnonzero(val>.006)
    rgb[i[m]] += col*val[m,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",315,930), rain=[], rings=[], feet=[], voice=0, clap=9.,
                 kick=9., t=0., start=0, dance=0, bass=0., step=0, singer=0, drip=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    t = v["t"]
    if s.drop:
        v.update(start=e.beats, dance=s.drops, feet=[], step=0)
        if f.track and f.track.phrase:
            v["dance"] = max(s.drops,sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                              for k,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.08))
    n = e.beats-v["start"]
    turn = (s.scene+v["dance"])%3
    mirror = n//8%2
    spill = min(1.,max(0.,(12-s.since)/4))
    go = max(s.drive,spill)
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.19))
    bass = v["bass"]
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    if e.snap:
        v["tilt"] *= -1
    a,k = v["clap"],v["kick"]
    # Shaking the gutter. The clap sends a bulge to one lip, while
    # offbeat hats bounce beads off the depth rails.
    i,x = v["roof"],v["gutter"]
    side = v["tilt"]
    shake = abs(side*x+.97-1.97*min(1.,a*1.4))
    bead = abs(x-.71*np.sin(.81*t))
    paint(rgb,i,c["rain"],(bead<.19+.14*h.level)*(.37+.45*go)*v["front"])
    paint(rgb,i,c["glint"],(shake<.24)*max(0.,1-a)*(.33+.67*go))
    hat = max(0.,1-5*abs(f.audio.beat-.52))*min(1.,3*e.air)
    paint(rgb,i,c["pool"],(np.cos(x*16)>.46)*hat)
    # Long and short leaks. The voice chooses a front post by pitch,
    # while other leaks come loose on the backbeat or a bass accent.
    def drop(pot,pace,voice=False):
        v["rain"] = v["rain"][-6:]+[[pot,0.,pace,voice]]
    if h.note or f.pad["Drip"].pressed:
        v["singer"] = (1-v["singer"]) if .22<h.pitch<.59 else int(h.pitch>=.59)
        drop(v["singer"], .91+.34*h.pitch, True)
        v["voice"] = 1.
    v["voice"] *= np.exp(-b/.62)
    if e.snap and go>.25 and (n%2 or turn==1):
        drop(2 if n%3 else mirror, .78)
    if e.beat and (go>.3 or h.held<.18):
        v["drip"] += 1
        drop((0,1,0,2,1,0,1,2)[(v["drip"]+turn)%8], 1. if spill else .74+.22*mirror)
    if s.drop:
        v["rain"] = []
        for p in range(3):
            v["rings"].append([p,0.,1.])
            drop(p,1.,True)
    for rain in v["rain"]:
        p,age,pace,voice = rain
        rain[1] += b*pace*f.knob["Gravity"]
        if rain[1]>=1.:
            v["rings"].append([p,0.,1. if voice else .77])
            continue
        i,d,outer = v["pots"][p][:3]
        trail = 2.12*rain[1]**2+.08-d
        radius = .114+.073*voice-.048*outer
        tail = np.clip(1.-(trail-.1)/(.27+.26*rain[1]),0,1)*(trail>.08)
        paint(rgb,i,c["rain"],tail*(.49+.30*go))
        paint(rgb,i,c["glint"] if voice else c["pool"],(abs(trail)<radius)*(.86+.32*voice))
    v["rain"] = [d for d in v["rain"] if d[1]<1.]
    # Each pail fills with the bass. Water hangs on its rim, spills
    # in three broad sheets at the chorus and runs away across the floor.
    for p,(i,d,outer,j,r) in enumerate(v["pots"]):
        fill = 2.29-.39*bass-.23*spill+.06*np.sin(t*2+p)
        paint(rgb,i,c["pool"],(d>fill)*(d<fill+.215)*(.48+.34*go))
        paint(rgb,i,c["rain"],(d<.19+.14*v["voice"])*(p==v["singer"])*.45)
        if spill:
            wave = (d+.51*t+.38*p*(v["dance"]-1))%1.25
            paint(rgb,i,c["rain"],(wave<.43)*spill*.89)
            paint(rgb,j,c["pool"],(r<.49+.18*bass)*spill*.78)
    for ring in v["rings"][-6:]:
        p,age,weight = ring
        ring[1] += b
        j,r = v["pots"][p][3:]
        wave = abs(r-.18-1.23*age)
        paint(rgb,j,c["pool"],(wave<.14)*max(0.,1-age*.64)*weight)
    v["rings"] = [r for r in v["rings"][-6:] if r[1]<1.5]
    i = v["floor"]
    ripple = abs(v["dist"]-.12-1.23*k)
    paint(rgb,i,c["rain"],(ripple<.19)*max(0.,1.14-k)*go)
    rgb *= s.light*(.22+.78*min(1.,max(0.,s.togo/8)))
    # Shoes use different strips for the heel and ball of the foot.
    # On the third chorus they meet in the middle and turn out.
    dance = s.since<24 or (s.drops and n//16%2 and go>.5) or f.pad["Dance"].held
    if (e.beat or s.drop) and dance:
        m = v["step"]%8
        moves = ((-.57,.26,-.23,.59,-.57,.59,-.22,.22),
                 (-.64,-.21,.27,.63,.28,-.22,-.64,.64),
                 (-.24,.24,-.61,.61,-.37,.37,.16,-.16))
        pos = moves[turn][m]*(-1 if mirror else 1)
        v["feet"] = v["feet"][-2:]+[[pos,0.,1 if m%2 else -1]]
        v["step"] += 1
    i = v["foot"]
    if dance:
        # The wet floor goes dark under the dancers. One shoe stamps on
        # the downbeat, kicking a warm splash up the matching front post.
        rgb[i] *= .17
        if v["feet"]:
            latest,age,_ = v["feet"][-1]
            up = v["y"]+1.18
            splash = (v["x"]*np.sign(latest)>.97)&(abs(up-.45*age)<.24)
            paint(rgb,i,c["shoe"],splash*max(0.,1-age)*s.hero_light)
    for foot in v["feet"]:
        pos,age,leg = foot
        foot[1] += b
        u = (v["x"]-pos*f.knob["Stride"])*leg
        heel = (abs(u+.255)<.096)&(v["y"]<-.96)
        toe = abs(u-.095)<.18+.041*(v["y"]>-1.14)
        power = min(1.,max(0.,1.68-age*.80))*s.hero_light
        rgb[i[heel|toe]] *= 1-.99*power
        paint(rgb,i,c["shoe"],(toe|heel)*power*1.2)
        paint(rgb,i,c["toe"],toe*power*max(0.,.55-age))
    v["feet"] = [p for p in v["feet"] if p[1]<2.1]
    rgb *= min(1.,.1+3*f.energy)
