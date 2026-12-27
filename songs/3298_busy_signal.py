"""Telephone. Pink syllables and a persistent yellow caller share a black
undersea cable. Harp light steps down from the surface. A dark fin parts
the traffic before the shark bites the line at the drop. The calls pile up
at the break and the ends spit pink sparks. The second bite pulls the cable
overhead and tips the two queues down the sides like an hourglass."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title":"Lady Gaga, Beyoncé - Telephone", "artist":"", "bpm":122.0, "seconds":220}
SWATCHES = {"her":"#ff006d","him":"#ffcc09","deep":"#302399",
            "harp":"#71afff","spark":"#ffb1d1"}
KNOBS = {"bite":Knob(1.,.45,1.8), "redial":Knob(1.,.45,2.)}
PADS = {"hang up":Pad("fire","her"), "swap":Pad("toggle","him")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).T.astype(np.float32)
    front = z>.76
    j = np.flatnonzero(front)
    # Two U-shaped telephone lines. A packet travels two posts and one rail.
    lines = []
    for up in (1,-1):
        post = cube.posts[j]
        low = up*y[j]<0
        u = np.where(post, np.sign(x[j])*(2+up*y[j]),x[j])
        lines.append((u,post | low,~post & ~low,up*y[j]))
    k = np.flatnonzero(~front & ((abs(x)>.75) | cube.posts))
    return dict(score=Score(),hero=Hero("voice",340,1110), j=j, lines=lines,
                x=x[j], grain=g.grain[j], lane=g.lane[j].astype(np.float32),
                k=k, depth=z[k], high=y[k], side=x[k], post=cube.posts[k],
                trim=np.flatnonzero(cube.corners & ~cube.diagonals),
                call=[],t=0., phase=0., ocean=0., age=99., verse=0, pluck=9.,
                kick=9., snap=9., origin=0, tilt=1., bass=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",340,1110),call=[],t=0.,phase=0.,ocean=0.,
                 age=99.,verse=0,pluck=9.,kick=9.,snap=9.,origin=0,tilt=1.,bass=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    t = v["t"]
    v["age"] += b
    if s.drop or f.pad["hang up"].pressed:
        v.update(age=0.,origin=e.beats,verse=max(1,s.drops),call=[])
        if f.track and f.track.phrase:
            ps = f.track.phrases
            v["verse"] = max(1,sum(p.kind=="chorus" and (i==0 or ps[i-1].kind!="chorus")
                                  for i,p in enumerate(ps) if p.time <= (f.track.elapsed or 0)))
    n = e.beats-v["origin"]
    a = v["age"]
    strike = min(1.,max(0.,(10-a)/2))
    # Leave room for the exposed harp before the first line picks up.
    intro = min(1.,t/26) if not v["verse"] else 1.
    go = max(strike,s.drive*(.24+.76*intro))
    act = n//32%4
    inverted = (v["verse"]>=2 and (a<16 or act==2)) ^ f.pad["swap"].active
    j,x = v["j"],v["x"]
    u,cable,sky,y = v["lines"][int(inverted)]
    v["kick"] = 0. if e.kick or a==0 else v["kick"]+b
    v["snap"] += b
    if e.snap:
        v["tilt"] *= -1
        v["snap"] = 0.
    v["pluck"] += b
    v["bass"] += float((e.rumble-v["bass"])*(1-np.exp(-b/.13)))
    bass = v["bass"]
    v["phase"] += b*(.28+.46*go)*f.knob["redial"]
    v["ocean"] += b*(.09+.33*go+.09*e.air)
    if h.note:
        v["pluck"] = 0.
        v["call"] = v["call"][-6:]+[[0.,h.pitch]]
    # Six rungs of moonlight. The harp plucks one pair off the ladder
    # and a syllable rolls along the surface in the direction of its pitch.
    ripple = y*2.73+v["ocean"]+.21*x+.14*v["lane"]
    rung = abs(ripple-np.rint(ripple))
    ladder = (rung<.105+.057*e.air)*(abs(u)>1)*cable
    pluck = float(np.exp(-v["pluck"]/.59))
    surface = np.sin(7*x+.6*t+3*h.pitch)
    silver = ladder*(.51+.47*pluck)*(1-.58*strike)
    silver += sky*(surface>.51)*(.34+.55*h.level)
    blue = sky*(surface>-.28)*(.5+.31*bass)
    blue += cable*(rung<.24)*(abs(u)>1)*.45
    # The clean black length of line on either side of the break.
    # In the verse the shark shadows a passing packet, then closes in.
    hunt = max(0.,min(1.,1-s.togo/16))
    fin = 2.14*np.sin(.32*t)*(1-hunt)
    behind = u-fin
    shadow = abs(behind)<.39+.22*bass
    torn = max(strike, min(1.,s.storm*1.32)*go if v["verse"] and act!=2 else 0.)
    if a>16 and n//8%2:
        torn *= .58
    shove = float(np.exp(-v["kick"]/.38))*go
    slap = float(np.exp(-v["snap"]/.45))*go
    mid = .27*np.sin(t*.84)*torn if act!=1 else .71*np.sin(t*.62)*torn
    half = (.19+.21*bass+.16*shove)*torn*f.knob["bite"]
    # Lane offsets split the strands. One snapped end recoils, then the other.
    whip = .16*np.sin(7*t+6*v["lane"])*(.24+.76*slap)*torn
    d = u-mid+whip
    gap = abs(d)-half
    pace = v["phase"]
    # Every syllable lives on the line until the shark stops it.
    pink = np.zeros_like(u)
    for i,q in enumerate(v["call"]):
        q[0] += b*(.56+.51*go+.32*q[1])
        head = -2.86+q[0]
        if torn>.35:
            head = min(head,mid-half-.09-.29*(len(v["call"])-1-i))
        trail = head-u
        body = (abs(trail)<.086+.036*q[1])*(.48+.52*intro)*min(1.,6.-q[0])
        np.maximum(pink,body,out=pink)
    v["call"] = [q for q in v["call"] if q[0]<6.]
    call = u+.55*pace
    ring = abs(call-.79*np.rint(call/.79))
    yellow = (ring<.104+.032*bass)*(.34+.30*intro+.29*shove)
    if torn>.05:
        # His beads press together. Her words hit the cut end, spit and fall.
        step = .40+.07*(1-bass)
        line = gap-.15
        bead = abs(line-step*np.rint(line/step))<.105
        queue = (gap>=0)&bead&(gap<.94+.60*go+.61*strike)
        pink *= 1.-torn*(d>0)
        yellow *= 1.-torn
        pink = np.maximum(pink,queue*(d<0)*torn)
        yellow = np.maximum(yellow,queue*(d>0)*torn*.96)
        sparks = (v["grain"]>.47)*(abs(gap-.21-.84*min(1.,v["snap"]))<.38)
        pink += sparks*slap*1.3
        silver *= (gap>0)
        blue *= (gap>0)
    # Kick slams a pair of pressure fronts into the frayed ends. On
    # alternating bars the snare tears the opposite side of the roof.
    kick = abs(abs(u)-(.12+2.63*v["kick"]))
    pink += (kick<.25+.17*bass)*go*max(0.,1.13-v["kick"])
    rip = abs(x*v["tilt"]+.72-2.46*v["snap"])
    spark = sky*(rip<.33)*slap
    pink *= cable
    yellow *= cable*(pink<.24)
    if torn<.35:
        pink *= ~shadow
        yellow *= ~shadow
        silver *= ~shadow
        blue *= ~shadow
        # A cold leading edge and a wake behind the travelling blackout.
        silver += cable*(abs(behind+.44+.22*bass)<.070)*.86
        blue += cable*(abs(behind-.57-.22*bass)<.14)*.83
    else:
        # Keep a real hole at the bite even when a kick hits at once.
        hole = cable & (gap<-.053)
        pink[hole] = yellow[hole] = 0.
        pink *= 1.-.86*torn*(d>0)*(gap>.10)
        spark += cable*(abs(gap)<.065)*torn
        # The cut wires spit out along opposite posts on each syllable.
        spit = abs(abs(u)-(.68+2.73*v["pluck"]))
        spark += cable*(spit<.23)*(v["grain"]>.29)*torn*pluck
        pink += sky*(v["grain"]>.58)*(surface<.3)*strike
    pink *= 1-.80*max(0.,min(1.,1-s.togo/4))
    light = s.light*(.22+.78*min(1.,max(0.,s.togo/8)))
    for i in range(3):
        rgb[j,i] = (blue*c["deep"][i]+silver*c["harp"][i]+yellow*c["him"][i]
                    +spark*c["spark"][i])*light+pink*c["her"][i]*s.hero_light
    # Echoes along the depth rails. The low end sets how much cable
    # lifts off the bottom. The redial tone keeps its stubborn spacing.
    k,z = v["k"],v["depth"]
    high = v["high"]*(-1 if inverted else 1)>0
    r = v["high"]*2.73+v["ocean"]+.21*v["side"]
    glint = (abs(r-np.rint(r))<.10)*v["post"]*(.28+.36*pluck)
    swell = np.sin(8*z+pace*3+v["side"]*(1 if n//16%2 else -1))
    floor = (~high)&(~v["post"])&(swell>.72-.69*bass)
    hiss = high*(~v["post"])*(swell<-.62)*min(1.,.24+e.air)*go
    for i in range(3):
        rgb[k,i] = light*(glint*c["harp"][i]+floor*(.37+.42*go)*c["her"][i]
                          +hiss*c["him"][i]*(.5+.42*strike))
    rgb[v["trim"]] *= .075
    rgb *= min(1.,.22+3*f.energy)
