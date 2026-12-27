"""A wolf under a sheepskin. Four little cream backs shuffle along the floor
and one slips past them. Two green eyes give it away on the guitar chops.
At the chorus the seam tears and the eyes leap to the roof, leaving a great
black face between them. The flock ricochets off the frame, one tuft still
caught on an ear. Later the jaws turn sideways to snap at the fleeing sheep."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Hungry Like the Wolf", "artist": "Duran Duran", "bpm": 127.16, "seconds": 220}
SWATCHES = {"wool": "#ffdda2", "shadow": "#825936", "eye": "#00ff5a",
            "leaf": "#009550", "fang": "#f5ffda"}
KNOBS = {"flock": Knob(1.,.48,1.65), "snarl": Knob(1.,.56,1.4)}
PADS = {"pounce": Pad("fire","eye"), "scatter": Pad("hold","wool")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    def part(mask,*coord):
        i = np.flatnonzero(mask)
        return (i,)+tuple(q[i] for q in coord)
    # Distances along each rail extend through its end caps. The posts
    # share the caps so that the sheep can jump the gap between rails.
    return dict(score=Score(),guitar=Hero("stab",520,1860),
                face=part((z>.79)&(abs(y)>.79),x,y>0,cube.diagonals),
                wall=part((abs(z)>.79)&(abs(x)>.79),(y+1)*.5,x>0,z>0,cube.diagonals),
                run=part((abs(z)<.79)&(abs(y)>.79),z,x>0,y>0),
                back=part((z<-.79)&(abs(x)<.79)&(abs(y)>.79),x,y>0),
                time=0., walk=0., sneaking=0., clap=9., kick=9., chop=9., blink=1,
                follow=0., leap=99., start=0, hunt=0, growl=0., pitch=.5)


def put(rgb,i,colour,a):
    lit = np.flatnonzero(a>.012)
    rgb[i[lit]] += colour*a[lit,None].astype(np.float32)


def wool(q,width):
    # Scalloped, with two tufts and a narrow valley at the neck.
    a = abs(q-np.rint(q))/width
    return np.clip((1-a)*12,0,1)*(.68+.32*np.cos(5*a)**2)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(guitar=Hero("stab",520,1860),time=0.,walk=0.,sneaking=0.,clap=9.,
                 kick=9.,chop=9.,follow=0.,leap=99.,start=0,hunt=0,growl=0.)
    h = v["guitar"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    v["leap"] += b
    if s.drop or f.pad["pounce"].pressed:
        v.update(leap=0.,start=e.beats)
    if s.drop:
        v["hunt"] = s.drops
        if f.track and f.track.phrase:
            parts = f.track.phrases
            v["hunt"] = max(1,sum(p.kind=="chorus" and (not j or parts[j-1].kind!="chorus")
                                  for j,p in enumerate(parts) if p.time<=(f.track.elapsed or 0)+.15*s.span))
    n = e.beats-v["start"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["chop"] += b
    if h.note:
        v.update(chop=0.,blink=-v["blink"],pitch=h.pitch)
    if e.kick:
        v["sneaking"] += .45 if n%4 else .9
    v["follow"] += (v["sneaking"]-v["follow"])*(1-np.exp(-b/.21))
    v["growl"] += (e.rumble-v["growl"])*(1-np.exp(-b/.14))
    t,age = v["time"],v["leap"]
    lift = min(1.,max(0.,(10-age)/2))
    loose = max(lift,float(f.pad["scatter"].held),s.storm if v["hunt"] and s.calm<4 else 0.)
    chase = loose>.6
    go = max(s.drive,lift)
    flip = n//8%2
    scene = (s.scene+v["hunt"])%3
    fold = n//16%2
    sideways = chase and ((scene==2 and fold==0) or (scene==0 and flip==1))
    paw = min(1.,v["kick"]*1.32)
    rake = min(1.,v["clap"]*1.51)
    glint = max(np.exp(-v["chop"]/.34), h.level*.49)
    low = v["growl"]
    stalk = .44*np.sin(v["follow"]+.23*np.sin(t*.72))
    v["walk"] += b*(.11+.31*go+.28*go+.35*loose)*(-1 if flip else 1)
    walk = v["walk"]
    jaws = chase and scene==0 and not sideways
    size = f.knob["flock"]
    # Low shuffling sheep. Each kick squashes the flock against a corner,
    # the bass prises it apart again. The disguised wolf cuts across it.
    i,x,top,lacing = v["face"]
    shove = .32*(1-paw)**2*(-1 if flip else 1)
    step = (x+shove)*(1.8+.33*low)+walk
    backs = wool(step,.30*size)*(~top)*(not jaws)
    put(rgb,i,c["wool"],backs*(.44+.37*go+.18*e.thump))
    put(rgb,i,c["shadow"],wool(step-.26,.085*size)*(~top)*(not jaws)*.71)
    # Overhanging leaves twitch in groups of three on a snare.
    leaf = (abs(x)>.46+.25*np.sin(1.6*t)) & top & ~lacing
    put(rgb,i,c["leaf"],leaf*(.31+.26*go)*(not chase))
    put(rgb,i,c["eye"],leaf*e.crack*.45*(not chase))
    # Behind him a straggler takes off late. The side rails carry the
    # running flock into depth, and the clap slashes through it.
    j,z,right,high = v["run"]
    front = (1-z)*.5
    q = z*1.64+right*.42+walk*np.where(high,-1.,1.)
    sheep = wool(q,.27*size)
    # The branches are behind the eyes. They part for the running flock.
    vine = ((z*1.43+.22*np.sin(t*1.3)+.33*right+.33*rake)%1<.55)
    put(rgb,j,c["leaf"],vine*high*(.36+.49*go)*(sheep*loose<.1))
    put(rgb,j,c["leaf"],(~vine)*(~high)*(.15+.49*low)*(sheep<.1))
    put(rgb,j,c["wool"],sheep*np.where(high,loose*.84,.32+.31*go)*(right | chase | (not flip) | (go>.4)))
    cuts = abs(front-rake+.06)<.28
    claw = (z*4.5-rake*2)%1<.55
    put(rgb,j,c["eye"],cuts*claw*(high | chase)*(1-rake**3)*(.38+.62*go))
    j,a,high = v["back"]
    put(rgb,j,c["shadow"],wool(a*2.3-walk+.6,.22*size)*(~high)*(.22+.68*go))
    put(rgb,j,c["wool"],wool(a*1.6+walk,.30*size)*high*loose*.61)
    put(rgb,j,c["leaf"],wool(a*1.6+walk+.5,.23)*high*(.33+.34*low))
    # Four different flights. The near pair start together on a kick
    # while the back pair trail them by half a beat.
    j,y,right,near,diag = v["wall"]
    phase = np.where(near, np.minimum(1.,v["kick"]*(1.28 if flip else .96)), (t*.74+.43*right)%1)
    if fold:
        phase = np.where(right,(phase+.33)%1,phase)
    jump = 4*phase*(1-phase)
    height = (.12+.25*go+.48*loose)*jump+.06
    puff = abs(y-height)
    fleck = np.clip((.129*size-puff)*48,0,1)
    put(rgb,j,c["wool"],fleck*np.where(near,.64+.36*go,.28*go+.35*loose))
    put(rgb,j,c["shadow"],(puff<.17*size)*(puff>.12*size)*(.31+.65*go))
    # The stretching seams unzip from the ground on the first beat.
    seam = abs(y-.08-.78*min(1.,age*1.35))
    buttons = (y*6+.21*right+.41*low)%1<.31
    put(rgb,j,c["leaf"],buttons*near*(y<.28+.48*low)*(.37+.53*go)*(not chase))
    put(rgb,j,c["fang"],near*(seam<.21)*(age<.84)*.89)
    # Long black legs rimmed in green, then the whiskers rake down.
    rim = (y<.32+.42*low) & (y>.13) & near & ~diag
    put(rgb,j,c["leaf"],rim*(right==bool(flip))*(not chase)*(.26+.45*go))
    swipe = abs(y-.91+.76*rake)<.23
    put(rgb,j,c["eye"],swipe*near*(.26+.74*go)*(1-rake**3)*(.38+.55*buttons))
    if chase:
        put(rgb,j,c["wool"],(puff>.34)*(puff<.48)*loose*(near | (not fold))*.76)
        put(rgb,j,c["leaf"],(~near)*buttons*(.36+.31*low))
        # Two bright canines hang down as the guitar bites. On the
        # last hunt the whole bottom rail bites back inwards.
        teeth = near & (y>.82-.23*glint) & (y<.94)
        put(rgb,j,c["fang"],teeth*(.54+.46*glint))
        if jaws:
            lower = abs(x)-.68+.44*glint
            put(rgb,i,c["eye"],(~top)*(lower>-.16)*.97)
            put(rgb,i,c["fang"],(~top)*(abs(lower)<.08))
    else:
        put(rgb,j,c["leaf"],(~near)*buttons*(y>.4)*go*.51)
    # Eyes in the fleece, then two bright irises with mobile slit pupils.
    # The whole muzzle turns a quarter turn on the second hunt.
    home = stalk if not chase else .15*np.sin(t*1.1)+.06*v["blink"]*glint
    if sideways:
        eye_side = bool(flip)
        coord = 2*y-1
        zone = near & (right==eye_side)
        target = j
    else:
        coord = x
        zone = top==chase
        target = i
    gap = coord-home
    span = (.34+.08*low if chase else .18+.045*low)*f.knob["snarl"]
    width = (.183 if chase else .097)+(.065 if chase else .044)*glint
    edge = abs(gap)-span
    head = zone & (abs(gap)<span+width+.05)
    rgb[target[head]] *= .035
    fur = zone & (abs(gap)>.85*span+width+.11) & (abs(gap)<span+width+.26)
    put(rgb,target,c["wool"],fur*(.85 if not chase else .55)*(gap*v["blink"]>0))
    rgb *= s.light*(.23+.77*min(1.,max(0.,s.togo/8)))
    iris = zone & (abs(edge)<width)
    pupil = abs(edge-.04*v["blink"]*np.sign(gap))<(.038 if chase else .021)
    put(rgb,target,c["eye"],iris*(~pupil)*(.75+.61*glint+.25*lift)*s.hero_light)
    shine = iris & (abs(edge+width*.6)<.032)
    put(rgb,target,c["fang"],shine*glint*s.hero_light)
    rgb *= min(1.,.18+f.energy*3.5)
