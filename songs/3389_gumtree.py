"""Drop Bear. Two torch beams nose around under a silver gum. High in
the leaves a lump of fur blinks on each call, hides and sidles over them.
The chorus drops it feet first down the trunk. Both torches spin away.
It waddles across the ground and climbs the other tree a paw at a time.
Later the growl can shake it loose again, with a mate on the other side.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Drop Bear", "artist":"Pedestrian", "bpm":125.0, "seconds":391}
SWATCHES = {"gum":"#88aea4", "leaf":"#739923", "fur":"#b5b0a7", "ear":"#fff5d5",
            "eye":"#ff3900", "torch":"#ffbf24"}
KNOBS = {"stride":Knob(1.,.4,1.7), "ears":Knob(1.,.55,1.6)}
PADS = {"pounce":Pad("fire","eye"), "mate":Pad("toggle","fur")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    i = np.flatnonzero(z>.76)
    scale = np.maximum(abs(x[i]),abs(y[i]))
    u,v = x[i]/scale,y[i]/scale
    # Signed route along the branch, down a trunk and back to the sill.
    road = np.where(abs(u)>=abs(v),np.sign(u)*(2-v),np.where(v>0,u,np.sign(u)*(4-abs(u))))
    j = np.flatnonzero(cube.rails & (abs(z)<.76))
    p = np.flatnonzero(cube.posts)
    return dict(score=Score(),call=Hero("lead",290,830),face=i,path=road,
                along=np.sign(road)*(4-abs(road)),tuft=cube.rng.random(len(i)).astype(np.float32),
                side=j, z=z[j], east=np.sign(x[j]), roof=y[j]>0,
                post=p, height=y[p], hand=np.sign(x[p]), near=z[p]>0,
                bark=(abs(x[p])+abs(z[p])>1.86), time=0.,travel=0., low=0.,
                kick=9., snap=9., blink=9.,pitch=.4, target=-.76, perch=-.76, fall=99.,
                from_side=-1, count=0, start=0, foot=1.,  breeze=0.)


def paint(rgb,i,col,a):
    j = np.flatnonzero(a>.012)
    rgb[i[j]] += col*a[j,None]


def bear(st,rgb,c,where,size,look,light,ears,step):
    # Two tufts of rough fur outside a charcoal mask. The lit line through
    # the middle of each eye blinks out when a torch is underneath.
    i = st["face"]
    gap = st["path"]-where
    gap -= 8*np.rint(gap/8)
    u = abs(gap)/size
    wool = st["tuft"]
    edge = .36+.068*wool
    body = u<edge
    fluff = abs(u-.45)<ears*(.066+.075*wool)
    paw = abs(u-.66-.09*np.sign(gap)*step)<.059
    cast = (body|fluff|paw)
    rgb[i[cast]] *= .06
    mask = (u>.22)&body
    paint(rgb,i,c["fur"],mask*(.56+.33*wool)*light)
    paint(rgb,i,c["ear"],fluff*(.46+.52*wool)*light)
    paint(rgb,i,c["gum"],paw*light*.86)
    eye = abs(u-.128)
    paint(rgb,i,c["eye"],(eye<.065+.036*look)*(.27+1.08*look)*light)
    paint(rgb,i,c["ear"],(eye<.017)*look*light*.44)


def render(f,rgb):
    w,c = f.state,f.colour
    if f.discontinuity:
        w.update(call=Hero("lead",290,830),fall=99.,count=0,start=0,kick=9.,snap=9.,
                 blink=9.,low=0.,perch=-.76,target=-.76,foot=1.)
    h = w["call"]
    s = w["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    for key in ("time","kick","snap","fall","blink"):
        w[key] += b
    if e.kick:
        w.update(kick=0.,foot=-w["foot"])
    if e.snap:
        w["snap"] = 0.
    if h.note or (h.on and w["blink"]>.32 and abs(h.pitch-w["pitch"])>.16):
        w.update(blink=0.,pitch=h.pitch)
        if w["fall"]>17 and s.togo>8:
            w["target"] = np.clip(.72*w["target"]+1.12*(h.pitch-.4),-1.02,1.02)
    # Once people know the trick, a strong low hit under a new call can
    # spring it again. Leave clear space between falls.
    encore = s.drops and w["fall"]>33 and s.drive>.66 and e.kick and w["blink"]<.38
    if s.drop or encore or f.pad["pounce"].pressed:
        w.update(fall=0.,from_side=1 if w["perch"]>=0 else -1,start=e.beats,
                 count=w["count"]+1,kick=0.)
    t,age = w["time"],w["fall"]
    n = e.beats-w["start"]
    reverse,pair,act = n//8%2,n//16%2,(s.scene+w["count"])%3
    panic = min(1.,max(0.,(10-age)/2))
    go = max(s.drive,panic)
    k,d = w["kick"],w["snap"]
    w["low"] += (min(1.,max(e.rumble,f.audio.bass))-w["low"])*(1-np.exp(-b/.136))
    low = w["low"]
    w["travel"] += b*(.24+.36*go+.28*low)*f.knob["stride"]
    w["breeze"] += b*(.26+.48*go+.35*e.air)
    pace = w["travel"]
    side = w["from_side"]
    if age<17:
        w["target"] = -side*.86
    elif s.togo<8:
        w["target"] = 1 if w["perch"]>=0 else -1
    elif e.beat and n%8==1:
        w["target"] = (.45,.92,.72)[act]*(1 if reverse else -1)
    w["perch"] += (w["target"]-w["perch"])*(1-np.exp(-b/(.45 if s.togo<8 else 1.3)))
    # The drop accelerates all the way to the ground. Then one short
    # bounce, a trudge along the sill, and a climb in eight uneven bounds.
    step = w["foot"]*np.exp(-k/.36)
    at = w["perch"]+.04*step
    if age<1.18:
        at = side*(1+2*(age/1.18)**2)
    elif age<3:
        at = side*(3-.25*abs(np.sin(5*(age-1.18)))*np.exp(1.18-age))
    elif age<9:
        at = side*(3+(age-3)/3+.085*step)
    elif age<17:
        climb = age-9
        at = -side*(3-.25*(int(climb)+min(1,(climb%1)*3.2)))
    # Trunk and strips of shedding bark. Bass pressure peels them apart,
    # then a snare sends whole handfuls of leaves tumbling down the posts.
    i,y = w["post"],w["height"]
    near,hand = w["near"],w["hand"]
    trunk = near & (hand==np.sign(at if abs(at)<=4 else -at))
    paint(rgb,i,c["gum"],trunk*w["bark"]*(.23+.09*np.sin(7*y+t*.53)))
    peel = abs(abs(y+.17*hand*np.sin(pace))-.12-.54*low)
    strip = (peel<.094+.097*go)&(~trunk)&(near|((hand>0)==bool(pair))&(go>.5))
    paint(rgb,i,c["gum"],strip*(.16+.64*go)*(.51+.56*low))
    down = y-1.02+1.45*d*d-.19*hand
    shower = (abs(down)<.27)|(abs(down-.4)<.078)
    paint(rgb,i,c["leaf"],shower*(near|(panic>.2))*(.32+.68*go))
    if age<2.45:
        # Broken branches follow the fall on both sides, a beat apart.
        debris = abs(y-1+1.68*(age-.48*(hand!=side)))
        paint(rgb,i,c["ear"],(debris<.34)*near*.86)
    # The canopy has little groups of paired leaves, dark between them.
    i,u = w["face"],w["path"]
    r = abs(u)
    wind = w["breeze"]
    cluster = np.sin(8*u+.82*np.sin(wind+3*u))
    leaf = (r<1.27)&(cluster>-.06)&(w["tuft"]>.14)
    paint(rgb,i,c["leaf"],leaf*(.36+.35*go+.21*low))
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else k%1
    cricket = max(0.,1-abs(phase-.5)*5)*min(1.,4*e.air)
    paint(rgb,i,c["ear"],(r<1.25)*(w["tuft"]>.89)*cricket)
    j,z,roof = w["side"],w["z"],w["roof"]
    crown = np.cos(9*z+1.1*w["east"]+np.sin(wind))>.44
    paint(rgb,j,c["leaf"],crown*roof*(.24+.43*go+.26*cricket))
    # Two distinct pools of torchlight. A kick kicks the spot ahead
    # of the walker. At impact both lamps roll end over end along the sides.
    ground = w["along"]
    nearest = 5.
    for direction in (1,-1):
        walk = (.64*np.sin(pace*direction+.95*direction+.2*t)+.28*direction)
        jump = (.63 if reverse else -.59)*direction*np.exp(-k/.29)*go
        waiting = min(1.,e.lift*1.32)
        below = np.sign(w["perch"])*.86+.135*direction
        centre = (walk+jump)*(1-waiting)+below*waiting
        if panic:
            roll = direction*(1.36*np.sin(age*2.25+direction*.54)+.51*direction)
            centre = (1-panic)*centre+panic*roll
        nearest = min(nearest,abs(centre-at))
        off = abs(ground-centre)
        beam = np.clip(1-off/(.31+.245*go+.155*low),0,1)
        paint(rgb,i,c["torch"],beam*(.56+.31*go+.29*panic))
        paint(rgb,i,c["ear"],(off<.083+.105*np.exp(-k/.35))*(.46+.41*go))
    hinge = abs(z-.69+1.77*k)
    paint(rgb,j,c["torch"],(~roof)*(hinge<.26)*go*.76)
    if panic:
        roll = abs(z-.58*np.cos(3.64*age+w["east"]))
        paint(rgb,j,c["ear"],(~roof)*(roll<.32)*panic*.85)
        paint(rgb,i,c["torch"],(r>3.04)*(np.cos(10*u-4*age)>.04)*panic*.93)
    rgb *= s.light*(.22+.78*min(1.,s.togo/8))
    # In the last bar all that can be seen is the pair of eyes.
    look = max(np.exp(-w["blink"]/.65),h.level*.87,panic)
    if nearest<.21 and not panic and s.togo>5:
        look *= .17
    size = .78+.14*look+.33*panic
    light = (.71+.28*look+.19*panic)*s.hero_light
    bear(w,rgb,c,at,size,look,light,f.knob["ears"],step)
    if f.pad["mate"].active or (w["count"]>=2 and age<16):
        other = -at if .74<abs(at)<3.42 else at+(1.55 if at<=0 else -1.55)
        bear(w,rgb,c,other,.72*size,look,light*.84,f.knob["ears"],-step)
    rgb *= .21+.79*min(1.,3.5*f.energy)
