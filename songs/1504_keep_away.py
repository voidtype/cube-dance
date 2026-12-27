"""A copper colossus turning to look at you. Seven sharp rays pivot about
her temple. A guitar stroke catches the gilt edge of just one of them.
Little amber suitors approach in the gaps and jump back at each stomp.
She faces front on the chorus. The rays drop like railings on the guitar,
first one by one, then in opposing pairs. In the last chorus they rebound
from the base and knit the crown back together from the ends in.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "American Woman", "artist": "Lenny Kravitz", "bpm": 168.0, "seconds": 261}
SWATCHES = {"patina": "#00b984", "copper": "#087459", "edge": "#acffc6",
            "gilt": "#ffb632", "suitor": "#ff5704"}
KNOBS = {"fan": Knob(1., .65, 1.45), "stomp": Knob(1., .35, 1.45)}
PADS = {"strike": Pad("fire", "gilt"), "face me": Pad("hold", "patina")}
ORDER = (3, 1, 5, 0, 6, 2, 4)


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Develop the top square into one continuous strip, zero at the brow.
    side = abs(x)>abs(z)
    arc = np.where(side,np.sign(x)*(2-z),np.where(z>0,x,4-x))
    top = np.flatnonzero(~cube.posts & (y>0))
    base = np.flatnonzero(~cube.posts & (y<0))
    p = np.flatnonzero(cube.posts)
    lane = np.where(y[top]>.94,1.,np.where(y[top]>.87,.5,0.)).astype(np.float32)
    return dict(score=Score(), hero=Hero("stab",365,1240), top=top, arc=arc[top],
                lane=lane, base=base, path=abs(arc[base]), left=x[base]<0, lace=cube.diagonals[base],
                p=p, down=(.82-y[p])/1.64, sign=np.sign(x[p]), near=z[p]>0,
                outer=(abs(x[p])+abs(z[p])>1.86), time=0., face=-.9, start=0,
                stroke=9., ray=3, index=0, railing=[], foot=9., snap=9., low=0., visit=0, gaze=0.)


def paint(rgb, i, c, a):
    k = np.flatnonzero(a>.012)
    rgb[i[k]] += c*a[k,None]


def render(f, rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("stab",365,1240), time=0., face=-.9, start=0, stroke=9.,
                 ray=3, index=0, railing=[], foot=9., snap=9., low=0., visit=0, gaze=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, db = s.ear,f.dt/s.span
    v["time"] += db*(0 if f.freeze else -1 if f.reverse else 1)
    t = v["time"]
    if s.drop:
        v.update(start=e.beats, visit=s.drops, index=0, railing=[], face=0., gaze=1.)
        if f.track and f.track.phrase and f.track.elapsed is not None:
            seq = f.track.phrases
            v["visit"] = sum(p.kind=="chorus" and (not j or seq[j-1].kind!="chorus")
                             for j,p in enumerate(seq) if p.time<=f.track.elapsed) or s.drops
    n = e.beats-v["start"]
    swap, side = n//8%2, 1-2*(n//16%2)
    scene = (s.scene+v["visit"])%4
    v["foot"] = 0. if e.kick else v["foot"]+db
    v["snap"] = 0. if e.snap else v["snap"]+db
    v["stroke"] += db
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-db/.23))
    bass = v["low"]
    kick = max(0.,1-v["foot"]*.9)
    slap = max(0.,1-v["snap"]*1.38)
    landing = max(0.,min(1.,(11-s.since)/3))
    go = max(s.drive,landing,.7*bass)
    eyes = float(f.pad["face me"].held or (s.storm>.64 and s.drops and s.togo>10))
    v["gaze"] += (max(eyes,landing)-v["gaze"])*(1-np.exp(-db/.84))
    gaze = v["gaze"]
    level = s.light*min(1.,.16+.105*max(0.,s.togo))
    # Slow turn with the half-time guitar. The snare snaps her chin back.
    away = .84+.22*np.sin(t*np.pi/8)+.17*slap
    # Turn into profile and stack the rays just before facing front.
    profile = max(0.,1-s.togo/12)
    aim = side*(away+.21*profile)*(1-gaze)
    v["face"] += (aim-v["face"])*(1-np.exp(-db/(.22 if gaze>.5 else 1.7)))
    strike = h.note or f.pad["strike"].pressed or s.drop
    if strike:
        ray = ORDER[v["index"]%7]
        if swap:
            ray = 6-ray
        v.update(stroke=0., ray=ray, index=v["index"]+1)
        if gaze>.45 or f.pad["strike"].pressed:
            right = (ray>3) if ray!=3 else bool(v["index"]%2)
            both = s.drop or v["visit"] in (2,4) or f.pad["strike"].pressed
            v["railing"] = v["railing"][-4:]+[[0., 1 if right else -1, both, abs(ray-3)]]
    hit = max(np.exp(-v["stroke"]/.63),h.level*.78)
    # Seven tapered rays. The outer rod extends farthest, and a black
    # gap remains between every two even at the widest part of the fan.
    i,u,lane = v["top"],v["arc"],v["lane"]
    pitch = (.327+.11*go+.105*gaze+.07*slap)*f.knob["fan"]*(1-.43*profile)
    r = ((u-v["face"]+4)%8-4)/pitch
    tooth = np.rint(r).astype(int)
    offset = abs(r-tooth)
    width = .17+.15*lane+.05*bass+.062*landing
    crown = (abs(tooth)<=3)&(offset<width)
    highlight = (tooth==v["ray"]-3)&(offset<width+.064)
    fold = np.where(tooth%2==0,1.,.66)
    paint(rgb,i,c["patina"],crown*fold*(.54+.31*go+.22*gaze)*level)
    paint(rgb,i,c["edge"],crown*(offset>width-.07)*(.25+.47*slap)*level)
    paint(rgb,i,c["gilt"],highlight*hit*1.15*s.hero_light)
    paint(rgb,i,c["edge"],highlight*(offset<.105)*hit*s.hero_light)
    # Patinated folds reach down from each temple. The bass changes the
    # weight of the drape. A snare opens a black cut through both folds.
    i,d,sign,near = v["p"],v["down"],v["sign"],v["near"]
    near_side = sign*side>0
    shoulder = .23+.28*bass+.15*go+.16*gaze+.13*near_side
    fold = d+.14*sign*np.sin(.39*t)+.19*kick
    pleat = abs((fold*(2+scene%2)+.22*v["outer"])%1-.5)
    front = np.where(near,1.,.44*go)
    slit = abs(d-(1-slap)*.91)
    drape = (d<shoulder)&(pleat<.28)&((slit>.10)|(slap<.05))
    paint(rgb,i,c["copper"],drape*front*(.53+.48*go)*level)
    paint(rgb,i,c["patina"],(abs(d-shoulder)<.057)*front*(.36+.58*bass)*level)
    paint(rgb,i,c["edge"],(slit<.072)*front*slap*level)
    # Suits come as far as the plinth, pause, then recoil on the kick.
    j,q = v["base"],v["path"]
    push = min(1.,v["foot"]*1.45)
    back = (1-(1-push)**3)*max(0.,1-v["foot"]/2.3)
    far = (.19+.67*back*f.knob["stomp"]+.14*np.sin(t*.48+v["left"]*2))
    gap = q-far
    size = .07+.052*go+.055*kick
    paint(rgb,j,c["suitor"],(abs(gap)<size)*(.57+.57*kick)*level)
    paint(rgb,j,c["gilt"],(abs(gap)<size*.44)*(.57+.5*kick)*level)
    paint(rgb,j,c["suitor"],(abs(gap-.54)<size*.76)*go*level)
    paint(rgb,j,c["copper"],(abs(q-1)<.22+.34*bass)*(~v["lace"])*go*level)
    paint(rgb,j,c["gilt"],v["lace"]*(q<1.36)*kick*level)
    # The whole crown comes down in the first beat. From there each bar
    # falls at its own speed and the last ones bounce off the plinth.
    for bar in v["railing"]:
        bar[0] += db
        age,way,both,rank = bar
        travel = age*(.84+.08*rank)
        rise = v["visit"]>=3 and travel>1
        point = 1-(travel-1)*.84 if rise else travel
        behind = (point-d)*(-1 if rise else 1)
        length = .39+.23*landing+.12*bass
        fall = np.clip(1-behind/length,0,1)*(behind>0)
        power = front*(both | (sign==way))*min(1.,max(0.,2.36-travel))*s.hero_light
        paint(rgb,i,c["patina"],fall*power*.97)
        paint(rgb,i,c["edge"],(abs(behind)<.082)*power*.93)
        if abs(travel-1)<.31:
            flare = abs(q-1)
            paint(rgb,j,c["gilt"],(flare<.46)*(both | (v["left"]==(way<0)))*(1-abs(travel-1)/.31)*level)
    v["railing"] = [b for b in v["railing"] if b[0]<2.9]
    if landing:
        paint(rgb,i,c["patina"],(pleat>.36)*front*landing*level)
        paint(rgb,j,c["patina"],(q<1.9)*((q*3.3)%1<.47)*landing*level)
    rgb *= min(1.,.21+3.2*f.energy)
