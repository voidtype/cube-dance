"""A bull alligator lies across the sill in tea water. His throat swells on
the sub, the kick flexes his scutes and the snare shakes silver off his back.
Watch the height of the water to see the notes. The big bellow sends the
whole fringe up to the roof. Three staggered replies become a duet, then
heavy drops run back down from the canopy between the rising jets."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero, Place

API = 1
SONG = {"title": "Subsonics", "artist": "Culprate", "bpm": 172.0, "seconds": 212}
SWATCHES = {"hide": "#8faa14", "tea": "#c05e0d", "water": "#189a9c",
            "silver": "#bcfaff", "eye": "#ffdc35"}
KNOBS = {"leap": Knob(1., .4, 1.42), "scutes": Knob(1., .6, 1.6)}
PADS = {"bellow": Pad("fire","silver"), "dive": Pad("hold","water")}


def setup(cube):
    a = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    p = np.flatnonzero(cube.posts)
    # Each spray has a separate launch time and muzzle velocity on each strip.
    line = a.lane[p].astype('f')
    bank = np.where(z[p]>0, x[p]<0, 2+(x[p]>0)).astype(int)
    lanes, index = np.unique(np.stack((line,bank.astype('f')),1),axis=0,return_inverse=True)
    return dict(lanes=lanes.T, idx=index.reshape(-1), score=Score(),hero=Hero("bass",42,185), x=x,y=y,z=z,
                beam=np.where(abs(x)<abs(z),x,z), rim=np.flatnonzero(cube.rails & (y<0)),
                roof=np.flatnonzero(cube.rails & (y>0)), corners=np.flatnonzero(cube.corners),
                p=p, height=cube.xyz01[p,1], bank=bank, line=line, grain=a.grain,
                t=0., bass=0., kick=9., snap=9., call=99., start=0, phase=0., side=1,
                jets=[], quiet=0., last=9., throat=0., ripple=0.)


def light(rgb, i, col, a):
    on = np.flatnonzero(a>.01)
    if on.size:
        rgb[i[on]] += col*a[on,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",42,185), t=0., jets=[], call=99., start=0, phase=0.,
                 kick=9., snap=9., throat=0., bass=0., quiet=0., last=9.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    v["t"] += dt
    v["last"] += dt
    t = v["t"]
    v["kick"] = k = 0. if e.kick else v["kick"]+dt
    v["snap"] = slap = 0. if e.snap else v["snap"]+dt
    v["bass"] += (max(h.level,e.rumble)-v["bass"])*(1-np.exp(-dt/.17))
    bass = v["bass"]
    call = s.drop or f.pad["bellow"].pressed
    if call:
        v.update(call=0., start=e.beats, jets=[])
    else:
        v["call"] += dt
    age = v["call"]
    n = e.beats-v["start"]
    swap, pair, act = n//8%2, n//16%2, s.scene%3
    choir = min(1.,max(0.,(13-age)/3))
    go = max(s.drive,choir)
    wet = np.clip(s.togo/8,0.,1.)
    dive = f.pad["dive"].held
    v["quiet"] += (float(dive)-v["quiet"])*(1-np.exp(-dt/.24))
    hide = (1-v["quiet"])*(1-.75*choir)
    if e.beat and n%16==0:
        v["side"] *= -1
    if h.note:
        v["throat"] = 1.
        v["ripple"] += .5
    v["phase"] += (v["ripple"]-v["phase"])*(1-np.exp(-dt/.23))
    v["throat"] *= np.exp(-dt/.71)
    throat = .29+.38*bass+.33*v["throat"]
    # The front sill has two distinct rows of scutes. A tail slap pushes
    # the bend from the tail all the way to the jaw, leaving a tea wake.
    i = v["rim"]
    u = v["beam"][i]*v["side"]
    z = v["z"][i]
    front = z>.78
    glide = np.sin(.45*t+3*u)*.09
    bend = abs(u+.77-1.65*min(k,1.))
    teeth = np.cos(22*f.knob["scutes"]*(u+glide)+v["phase"]*2.2)
    scales = front & (teeth>-.24) & (u<.59)
    light(rgb,i,c["hide"],scales*(.55+.42*e.thump)*hide)
    light(rgb,i,c["eye"],front*(bend<.24)*max(0.,1-k)*hide)
    wave = np.sin(11*u-2.1*t+.7*np.sin(4*z+t))
    light(rgb,i,c["tea"],(~front)*(wave>.27)*(z>-.21)*(.36+.51*go)*(.65+.35*bass))
    light(rgb,i,c["water"],(wave<-.62)*(~scales)*(z>-.24)*(.29+.55*go)*(.5+.5*e.thump))
    # Bronze cheek and the lid of a single stationary eye. The other
    # corners are reflections until a bull there starts to answer.
    i = v["corners"]
    below, front = v["y"][i]<0, v["z"][i]>0
    jaw = front & below & (v["x"][i]*v["side"]>0)
    mesh = f.cube.diagonals[i]
    light(rgb,i,c["hide"],jaw*(~mesh)*hide*throat)
    light(rgb,i,c["eye"],jaw*mesh*hide*(.91-.67*e.crack))
    light(rgb,i,c["tea"],below*(~jaw)*mesh*(front | (choir>.1))*(.25+.41*go)*(.63+.37*bass))
    # Compress the throat under the chin. A kick throws a low fast bow wave.
    p,y,b,line = v["p"],v["height"],v["bank"],v["line"]
    face = b<2
    lead = int(v["side"]<0)
    chin = b==lead
    depth = .115+.34*throat+.08*np.sin(5*t+line*3)
    light(rgb,p,c["hide"],chin*(y<depth)*hide*(.42+.54*throat))
    light(rgb,p,c["eye"],chin*(abs(y-depth)<.043)*hide*(.36+.64*v["throat"]))
    bow = abs(y-(.09+.56*min(1.,k)**.58))
    light(rgb,p,c["water"],(bow<.102)*face*max(0.,1.-k)*(.35+.65*go))
    # Individual low attacks launch little fountains. During the bellow,
    # separate banks answer in canon, then the opposing banks play together.
    if call or (age<10 and e.beat and n%2==0 and age>.5):
        v["jets"].append([.31 if call else 0.,1.09,lead if call else (n//2)%4,True])
    elif h.note or (e.kick and v["last"]>.38):
        home = (lead^swap) if not pair else int((n//2)%2)
        v["jets"].append([0.,.24+(.25+.28*go)*max(h.level,bass)+.19*s.storm,home,False])
        v["last"] = 0.
    v["jets"] = [j for j in v["jets"] if j[0]<(3.35 if j[3] else 2.35)][-4:]
    bead, veil = np.zeros_like(y), np.zeros_like(y)
    lane, bank = v["lanes"]
    index = v["idx"]
    for j in v["jets"]:
        elapsed, high, home, big = j
        j[0] += dt
        delay = ((bank-home)%4)*(.27 if big else .12)
        q = (elapsed-delay-.13*lane)/(2.42 if big else 1.35+.55*high)
        apex = high*f.knob["leap"]*(.83+.19*lane)
        rise = (apex*4*q*(1-q)).astype('f')[index]
        gap = rise-y
        power = np.where(bank==home,1.,np.where(bank<2,.78 if big or pair else .4,.66 if big else .08*go))
        if act==1 and s.drops and not big:
            gap = rise-np.where(b%2==swap,y,1-y)
        strength = (power*(q>=0)*(q<=1)*(.53+.47*go)).astype('f')[index]
        np.maximum(bead,(abs(gap)<(.049 if big else .032))*strength,out=bead)
        lace = (np.cos(48*gap+7*line)>.02) & (gap>0) & (gap<(.81 if big else .25))
        np.maximum(veil,lace*strength,out=veil)
    light(rgb,p,c["water"],veil*(.58+.42*bass))
    # Snare breaks the surface into a suspended arc, hats pick out spray.
    i = v["roof"]
    u,z = v["beam"][i],v["z"][i]
    crown = abs(abs(u)-.84*max(0.,1.-slap))
    light(rgb,i,c["water"],(crown<.20)*(z>.26)*max(0.,1.-slap)*go)
    light(rgb,i,c["silver"],(crown<.084)*(z>.77)*max(0.,1.-slap)*go)
    if choir or s.storm>.55:
        pearls = np.cos(32*u+4*t+3*z)>.03
        light(rgb,i,c["silver"],pearls*(z>.08)*max(choir,s.storm*.64)*(.64+.36*e.air))
        j = v["corners"]
        light(rgb,j,c["water"],(v["y"][j]>0)*(v['z'][j]>0)*f.cube.diagonals[j]*choir*(.48+.5*e.thump))
    rgb *= s.light*(.22+.78*wet)
    light(rgb,p,c["silver"],bead*s.hero_light*(.48+.52*wet))
    rgb *= min(1.,.18+3*f.energy)
