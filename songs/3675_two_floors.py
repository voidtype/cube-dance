"""Two dance floors reflected in one another. A sung pearl drops, its
reflection dances up the opposite way and both hang at the looking glass.
The bass rocks the glass. On the chorus the couple pass through, scattering
ripples onto each other's floor. Next the whole room tips a quarter turn."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": 'Teardrops (Flava 7" Mix)', "artist": "Lovestation", "bpm": 127.01, "seconds": 217}
SWATCHES = {"glass": "#3434ff", "iris": "#9424ff", "silk": "#ff389f",
            "pearl": "#d4fbff", "blue": "#009aff"}
KNOBS = {"gravity": Knob(1., .55, 1.7), "tilt": Knob(1., 0., 1.65)}
PADS = {"tear": Pad("fire","pearl"), "tip room": Pad("toggle","iris")}


def setup(cube):
    a = Place(cube)
    # Both pairs of facing beams work as floors. Unfold each corner
    # onto the two axes so a tear can turn and run along the floor.
    rooms = []
    for x,y in ((a.x,a.y),(a.y,-a.x)):
        axis = np.argmin(np.abs(np.stack((x,y,a.z))),axis=0)
        post = np.flatnonzero((axis==1)&(a.z>0)&cube.edges)
        floor = np.flatnonzero((axis==0)&(a.z>0)&cube.edges)
        depth = np.flatnonzero((axis==2)&cube.edges)
        i = np.flatnonzero(cube.corners & (a.z>0))
        rooms.append(((post,y[post],np.sign(x[post])),(floor,x[floor],np.sign(y[floor])),
                      (depth,a.z[depth],np.sign(x[depth]),np.sign(y[depth])),
                      (i,np.sign(x[i]),np.sign(y[i]))))
    return dict(rooms=rooms, hero=Hero("voice",365,1180), score=Score(), t=0.,
                notes=[], side=-1, kick=9., clap=9., low=0., start=0, dance=0,
                heel=-1, hand=1, angle=0., spill=9., contacts=np.zeros(2))


def light(rgb,i,tone,v):
    j = np.flatnonzero(v>.009)
    rgb[i[j]] += tone*v[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",365,1180), notes=[], kick=9., clap=9., start=0, dance=0,
                 t=0., low=0., angle=0., spill=9.)
        v["contacts"][:] = 0.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    if s.drop:
        v.update(start=e.beats, dance=s.drops, notes=[], spill=0.)
        if f.track and f.track.phrase:
            seq = f.track.phrases
            v["dance"] = max(s.drops,sum(p.kind=="chorus" and (not j or seq[j-1].kind!="chorus")
                                      for j,p in enumerate(seq) if p.time <= (f.track.elapsed or 0)+.12))
    v["spill"] += b
    n = e.beats-v["start"]
    step,reverse = (n//16+v["dance"])%3, n//8%2
    cross = max(0.,min(1.,11-s.since))
    go = max(s.drive,cross)
    turn = (v["dance"]==2 and s.since<16 or v["dance"]>=3 and n//8%2 and s.storm>.5)
    tip = bool(turn) ^ f.pad["tip room"].active
    (i,y,x),(j,u,pole),(d,z,sx,sy),(r,rx,ry) = v["rooms"][int(tip)]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap or s.drop else v["clap"]+b
    if e.kick:
        v["heel"] *= -1
    if e.snap:
        v["hand"] *= -1
    k,cl,t = v["kick"],v["clap"],v["t"]
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.16))
    low = v["low"]
    v["angle"] += b*(.23+.64*go+.32*low)
    swing = .31*np.sin(v["angle"])*f.knob["tilt"]*(.42+.74*low)*(1-cross)
    # The mirror line splits into two velvet bands, with a thread of silver.
    mid = y-x*swing
    split = .06+.24*low+.12*cross
    rim = abs(abs(mid)-split)
    light(rgb,i,c["glass"],(rim<.072+.024*go)*(.52+.34*go))
    light(rgb,i,c["silk"],(abs(mid)<.045)*(.41+.48*h.level))
    # A foot on the lower floor, a handclap on its twin. The two
    # impacts start at opposite ends, then change to mirrored ripples.
    lower = pole<0
    a = np.where(lower,k,cl)
    foot = np.where(lower,v["heel"],v["hand"])
    pos = -.65+1.52*np.minimum(1.,a*1.35)
    gap = abs(u*foot-pos)
    if step==1 or cross:
        gap = abs(abs(u)-abs(pos)*.94)
    elif step==2:
        gap = abs(u*foot-.53*np.cos(4.7*np.minimum(a,.8)))
    power = (.46+.5*go)*np.clip(1.33-a,0,1)
    light(rgb,j,c["blue"],(gap<.27)*lower*power)
    light(rgb,j,c["silk"],(gap<.25)*(~lower)*power)
    light(rgb,j,c["pearl"],(gap<.085)*power)
    # An upside-down parquet reflection in the gaps, shimmering on hats.
    hat = max(0.,1-5*abs(f.audio.beat-.52))*min(1.,4*e.air)
    tile = np.cos(12*u+pole*(v["angle"]+.7*reverse))
    light(rgb,j,c["iris"],(tile>.35)*(gap>.31)*(.37+.34*low+.25*hat))
    # Waves radiate along the side beams. Stagger the two floors.
    a = np.where(sy<0,k,cl)
    behind = 1-z-2.3*np.minimum(a,1.)
    active = ((sx==np.where(sy<0,v["heel"],v["hand"])) | bool(cross)) & ((z>-.56) | bool(cross))
    light(rgb,d,c["glass"],(abs(behind)<.32)*active*go*np.clip(1.4-a,0,1))
    light(rgb,d,c["blue"],(abs(behind)<.12)*active*np.clip(1.-a,0,1))
    light(rgb,d,c["pearl"],(np.cos(z*23+sx*3)>.72)*hat*active*.65)
    # The beat sends out reflected pairs even during instrumental passages.
    pair = s.drop or (cross and e.beat and n%2==0)
    if h.note or pair or f.pad["tear"].pressed or (e.beat and h.since>s.span*1.3):
        v["side"] *= -1
        for side in ((-1,1) if pair else (v["side"],)):
            v["notes"].append([side,0.,.79+.49*h.pitch,bool(cross or s.storm>.69),h.note or pair])
        v["notes"] = v["notes"][-5:]
    v["contacts"] *= np.exp(-b/.55)
    pearl = np.zeros_like(y)
    echo = np.zeros_like(y)
    tail = np.zeros_like(y)
    for note in v["notes"]:
        side,age,rate,through,solo = note
        note[1] += b*rate*f.knob["gravity"]
        # Free fall to contact, a tiny pause, then through the glass.
        q = min(1.,age/.79)
        at = .86*(1-q*q)
        if through:
            at -= 1.28*max(0.,age-.79)
        if age<.79<=note[1]:
            v["contacts"][int(side>0)] = 1.
        fade = max(0.,min(1.,(1.68-age)*4 if through else (1.24-age)*2.8))
        front = y-side*swing*(1-abs(at))
        mask = (x==side)*fade*(1. if solo else .76)
        radius = .107+.04*solo+.036*h.level
        pearl = np.maximum(pearl,mask*(abs(front-at)<radius))
        echo = np.maximum(echo,mask*(abs(front+at)<radius))
        trail = np.minimum(abs(front-at-.20),abs(front+at+.20))
        tail = np.maximum(tail,mask*np.clip(1-trail/.26,0,1))
    v["notes"] = [m for m in v["notes"] if m[1]<(1.68 if m[3] else 1.24)]
    # A contact spreads outward from the tilted axis, then into its corners.
    hit = v["contacts"][(x>0).astype(int)]
    wave = abs(abs(mid)-.94*(1-hit))
    light(rgb,i,c["blue"],(wave<.13)*hit)
    corner = (rx==np.where(ry<0,v["heel"],v["hand"]))
    val = np.where(ry<0,k,cl)
    light(rgb,r,c["iris"],corner*(.18+.33*go+.24*np.maximum(0.,1-val)))
    light(rgb,r,c["silk"],(~corner)*f.cube.diagonals[r]*max(cross,.76*h.shine))
    if cross:
        ripple = abs(abs(z)-.71*abs(np.cos(np.pi*v["spill"]*.5)))
        light(rgb,d,c["iris"],(ripple<.16)*cross*.78)
        light(rgb,j,c["blue"],(tile<-.66)*cross*.72)
    build = .19+.81*max(0.,min(1.,s.togo/9))
    rgb *= s.light*build*(1-.21*h.shine)
    weight = s.hero_light*(.45+.55*build)
    # One inside strip catches the reflection just below the pearl.
    # Keep a clean dark outline at the leading edge.
    rgb[i] *= (1-.84*np.maximum(pearl,echo))[:,None]
    light(rgb,i,c["iris"],tail*.6*weight)
    light(rgb,i,c["silk"],echo*weight)
    light(rgb,i,c["pearl"],pearl*weight)
    rgb *= min(1.,.17+3.6*f.energy)
