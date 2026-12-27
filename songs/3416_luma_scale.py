"""The M Machine calibrates a screen. Five blue steps from shadow to ice on
the front glass. The synth punches out one step and puts a pair of brilliant
white pointers on it. Kick sets the black point, bass opens the scale and
claps knock the marks out of register. In the quiet just the two pointers
try to meet. Five overloads send the card into depth, reverse the print,
fold it, clip off the whites and finally line up all four scales.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Luma", "artist": "The M Machine", "bpm": 128.0, "seconds": 540}
SWATCHES = {"black": "#0043a8", "video": "#00bcff", "white": "#c2faff"}
KNOBS = {"gamma": Knob(1., .42, 2.2), "split": Knob(1., 0., 2.)}
PADS = {"negative": Pad("toggle", "video"), "overload": Pad("fire", "white")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    depth = cube.rails & (abs(z)<abs(x))
    glass = np.flatnonzero(~depth & (z>0))
    back = np.flatnonzero(~depth & (z<0))
    beam = np.flatnonzero(depth)

    def scale(i):
        # Four rulers read clockwise, each printed on three rods.
        post = abs(x[i])>abs(y[i])
        side = np.where(post, np.where(x[i]<0,0,2), np.where(y[i]>0,1,3))
        along = np.where(post,y[i],x[i])*np.where(side<2,1.,-1.).astype(np.float32)
        lane = np.where(post, abs(x[i]), abs(y[i]))>.93
        return i, side, .5+.5*along, lane

    return dict(score=Score(), hero=Hero("lead",315,846), front=scale(glass), back=scale(back),
                beam=beam, z=(1-z[beam])*.5, top=y[beam]>0, right=x[beam]>0,
                count=0, start=0, act=0, pitch=.5, key=2, age=9., shock=99., kick=9.,
                slap=9., ink=0., pointer=.5, charge=0.,  sign=1, time=0.)


def light(rgb, i, colour, a):
    k = np.flatnonzero(a>.01)
    rgb[i[k]] += colour*a[k,None]


def render(f, rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",315,846),count=0,start=0,act=0,pitch=.5,key=2,
                 age=9.,shock=99.,kick=9.,slap=9.,ink=0.,pointer=.5,charge=0.,sign=1,time=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, db = s.ear, f.dt/s.span
    if s.drop:
        v["start"] = e.beats
        v["act"] = s.drops
        if f.track and f.track.phrase and f.track.elapsed is not None:
            seq = f.track.phrases
            v["act"] = sum(p.kind=="chorus" and (not k or seq[k-1].kind!="chorus")
                           for k,p in enumerate(seq) if p.time<=f.track.elapsed) or s.drops
    if s.drop or f.pad["overload"].pressed:
        v.update(shock=0., count=0)
    else:
        v["shock"] += db
    age = v["shock"]
    burst = max(0.,min(1.,(10-age)*.5))
    drive = max(s.drive,burst)
    n = e.beats-v["start"]
    flip, swap = n//8%2, n//16%2
    act = (max(0,v["act"]-1)+s.scene)%5
    negative = (act==1) ^ f.pad["negative"].active
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+db
    v["slap"] = 0. if e.snap else v["slap"]+db
    if e.snap:
        v["sign"] *= -1
    k = min(1.,v["kick"]*1.48)
    kick = (1-k)**2
    clap = max(0.,1-1.15*v["slap"])
    low = min(1.,max(e.rumble,f.audio.bass))
    v["charge"] += (low-v["charge"])*(1-np.exp(-db/.12))
    bass = v["charge"]
    v["time"] += db*(0 if f.freeze else -1 if f.reverse else 1)
    t = v["time"]
    v["age"] += db
    # Even two connected notes produce separate readings if the tone moves.
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.15 and v["age"]>.23):
        v.update(count=v["count"]+1, age=0., pitch=h.pitch, key=min(4,int(5*h.pitch)))
    v["ink"] = max(h.level, np.exp(-v["age"]/.42), v["ink"]*np.exp(-db/.63))
    target = .1+.2*v["key"]
    converge = max(0.,1-s.togo/16)
    target += (.5-target)*converge
    v["pointer"] += (target-v["pointer"])*(1-np.exp(-db/.054))
    hit = v["ink"]
    pan = v["count"]%2
    shear = f.knob["split"]*v["sign"]*clap**2
    # The phase of the hat opens a second slot in each depth mark.
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else v["kick"]%1
    hat = max(0.,1-abs(phase-.5)*5)*min(1.,e.air*3)
    lift = min(1.,.24+3*f.energy)
    gain = s.light*min(1.,.18+.105*max(0.,s.togo))
    if act==0:
        offset = .13*np.sin(1.57*t)*drive
    elif act==1:
        offset = .10*np.cos(.785*t)+.18*kick
    elif act==2:
        offset = .055*np.sin(t*3.14)
    elif act==3:
        offset = .12*max(0.,1-2*abs(phase-.5))
    else:
        offset = (1-burst)*.17*np.sin(t*.39)
    # During overload the card separates from its reflection one field at a time.
    rear = max(burst*.87, drive*(.46+.11*swap)) if v["act"] or s.opened>=16 else 0.
    for mirror, (i,side,u,lane) in enumerate((v["front"],v["back"])):
        if mirror and rear<.05:
            continue
        posts = (side%2==0)
        floor = side==3
        cross = ((side<2) ^ bool(flip))
        direction = 1.-2.*cross.astype(np.float32)
        a = u if not swap else np.where(posts,1-u,u)
        if act==2:
            a = np.abs(2*a-1)
        elif act==4 and burst:
            a = np.where(side<2,u,1-u)
        # Bass stretches the lower scale. Snare displaces only one set of rods.
        scroll = direction*(offset+.13*shear*lane)*(1-2*mirror)
        pos = a + scroll + floor*(u-.5)*(.52-.89*bass)
        if mirror:
            pos = 1-pos+.19*min(1.,age/4)
        cell = (pos*5)%5
        index = cell.astype(np.int32)
        shade = (index if not negative else 4-index)*.19+.21
        if act==3:
            shade = np.where(shade>.75,.16,shade*1.32)
        aperture = abs(cell-index-.5)
        width = .195+.10*drive+.052*burst+.064*bass*floor
        marks = (aperture<width)*(shade**f.knob["gamma"])
        show = (posts | (side==1) | (drive>.3))
        if mirror:
            show &= ((posts if not swap else ~posts) | ((burst>.1) & lane))
        else:
            show &= (drive>.35) | (posts & lane) | ((side==1) & ((index==2) | (lift>.74)))
        # A front kick cuts a moving black interval edged in blue across the baseline.
        edge = abs(abs(u-.5)-.48*k)
        marks *= ~((edge<.14)&floor&(k<1))
        if not mirror:
            light(rgb,i,c["video"],floor*(edge<.094)*(.45+.54*kick)*drive*gain)
        power = gain*(rear if mirror else .56+.34*drive+.25*burst)
        # A negative patch under the note, with a matched pair of white index marks.
        cursor = np.where(cross,v["pointer"],1-v["pointer"])
        if act==4 and burst:
            cursor = np.where(side<2,target,1-target)
        gap = abs(u-cursor)
        selected = (posts | (burst>.1)) & (not mirror)
        marks *= ~(selected & (gap<.14))
        light(rgb,i,c["video"],show*marks*power)
        if not mirror:
            focus = .53+.47*((side//2)==pan)
            lens = selected*(abs(gap-(.041+.052*hit))<.033)
            light(rgb,i,c["white"],lens*focus*(.51+.62*hit)*s.hero_light)
            light(rgb,i,c["video"],selected*(gap<.047)*max(0.,1-v["age"]*3.3)*s.hero_light)
            light(rgb,i,c["black"],(side==1)*(abs(u-.5)<.43*bass)*(~lane)*drive*gain)
    # Four depth rails conduct the clap and offbeat separately. The chart
    # is pulled right down these rails on the first two beats of an overload.
    i,z = v["beam"],v["z"]
    rail = v["right"] ^ bool(flip)
    distance = np.where(rail,z,1-z) if act in (1,3) else z
    pull = min(1.,age*.55)
    echo = abs(distance-(.07+.8*(1-clap)))
    slot = abs((z*5)%1-.5)
    light(rgb,i,c["video"],(echo<.16)*clap*(.17+.83*drive)*gain)
    light(rgb,i,c["white"],(slot<.12)*v["top"]*hat*gain)
    light(rgb,i,c["black"],(abs(z-.8*bass)<.15)*(~v["top"])*drive*gain)
    if burst:
        light(rgb,i,c["video"],(distance<pull)*(slot<.25)*burst*gain*(.47+.43*rail))
        light(rgb,i,c["white"],(abs(distance-pull)<.11)*burst*gain*(age<2))
    rgb *= lift
