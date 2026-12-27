"""Dance With You. A brass compass walks the front drawing board, one ivory
point planted while the other describes an arc in chalk. Each sung note
turns the hinge and changes feet. The kick stamps the stationary point, the
snare flings the hinge open, and the bass sets the stride. A rose compass
takes the same point at the drop and eight petals bloom under their feet.
On the return they wheel together, then pass through each other."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Dance With You", "artist": "Tokyo Prose", "bpm": 130.53, "seconds": 207}
SWATCHES = {"brass":"#ffa916", "rose":"#ff3964", "chalk":"#228eff", "tip":"#fff1c1"}
KNOBS = {"stride":Knob(1.,.5,1.38), "petals":Knob(1.,.55,1.45)}
PADS = {"curtsy":Pad("fire","tip"), "duet":Pad("toggle","rose")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # A drawing board with four units of perimeter, zero at the hinge.
    def board(a,b):
        scale = np.maximum(.01,np.maximum(abs(a),abs(b)))
        u,v = a/scale,b/scale
        return np.where(abs(u)>abs(v),np.sign(u)*(1-.5*v),
                        np.where(v>0,.5*u,2-.5*u)).astype(np.float32)
    edge = cube.posts | cube.corners | (abs(x)<abs(z))
    i = np.flatnonzero(edge & (z>0))
    j = np.flatnonzero(~edge | (edge & (z<0)))
    line = (np.maximum(abs(x[i]),abs(y[i]))>.88) & (z[i]>.88) & ~cube.diagonals[i]
    return dict(score=Score(),hero=Hero("voice",290,610),front=i,paper=j,
                u=board(x[i],y[i]),hem=(y[i]<-.82),outer=line,trace=np.zeros(i.size,np.float32),
                angle=board(x[j],z[j]),upright=cube.posts[j],y=y[j],back=z[j]<-.78,
                petals=0.,turn=0.,step=0,age=9.,k=9.,snap=9.,note=9.,spin=9.,
                bass=0., pitch=.5, pair=0.,start=0,act=0,clock=0.,pivot=0.)


def wrap(u):
    return u-4*np.rint(u*.25)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v["trace"].fill(0.)
        v.update(hero=Hero("voice",290,610),age=9.,note=9.,k=9.,snap=9.,spin=9.,step=0,
                 petals=0.,turn=0.,bass=0.,pair=0.,start=0,act=0,clock=0.,pivot=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    if s.drop:
        v.update(start=e.beats,turn=0.,step=0,petals=0.,pair=1.,pivot=0.,act=s.drops)
        if f.track and f.track.phrase:
            v["act"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases)
                           if p.time <= (f.track.elapsed or 0)+.25*s.span)
    count = e.beats-v["start"]
    other = v["act"]>=2
    move = (s.scene+int(other))%3
    bow = f.pad["curtsy"].pressed
    v["snap"] = 0. if e.snap or bow else v["snap"]+b
    v["k"] = 0. if e.kick or s.drop else v["k"]+b
    v["spin"] = 0. if bow or s.drop else v["spin"]+b
    v["age"] += b
    v["note"] += b
    if h.note:
        v.update(note=0.,pitch=h.pitch)
    if h.note or bow or (e.beat and v["age"]>.93 and s.drive>.3):
        v.update(age=0.,step=v["step"]+1)
    fling = min(1.,max(0.,(10-v["spin"])/2))
    go = max(fling,s.drive)
    goal = max(float(f.pad["duet"].active),fling,float(s.drops>0 and (s.storm>.57 or count//16%2 and go>.5)))
    v["pair"] += (goal-v["pair"])*(1-np.exp(-b/.55))
    pair = v["pair"]
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.18))
    bass = v["bass"]
    v["petals"] = min(8.,v["petals"]+b*(.25 if s.drops else .105))
    t = v["clock"]
    way = (-1 if count//8%2 else 1)*(-1 if f.reverse else 1)
    pace = (.035+.085*go+.12*pair+.15*fling)*f.knob["stride"]
    v["turn"] += way*pace*b
    turn = v["turn"]
    k = np.exp(-v["k"]/.41)
    snap = np.exp(-v["snap"]/.48)
    note = max(np.exp(-v["note"]/.38),h.level)
    build = min(1.,max(0.,s.togo/9))
    # A rosette grows one petal per bar. On the kick its roots push up
    # the far posts. Lower lobes and upper lobes counter-rotate.
    j = v["paper"]
    y = v["y"]
    a = v["angle"]+np.sign(y)*turn*.58
    theta = np.pi*a
    r = .5+.5*np.cos(theta*(2 if move!=2 else 3))
    blade = abs(r-(.24+.45*bass+.22*k))
    extent = np.clip(v["petals"]-(2*a+4)%8,0,1)
    rose = np.clip((.135*f.knob["petals"]-blade)*14,0,1)
    ink = (.22+.52*go+.23*pair)*(.65+.35*extent)
    ink *= np.where(y<0,1.,.25+.7*pair)
    up = np.abs(y+1-2.3*min(1.2,v["k"]))
    lift = np.clip((.30-up)*10,0,1)*max(0.,1-v["k"]*.76)
    back = np.clip((.18-abs(y-.58*np.sin(t*.66+theta)))*15,0,1)
    chalk = np.where(v["upright"],back*.7,rose)*ink
    metal = np.where(v["upright"],lift,(blade<.08)*k)*(.32+.55*go)
    accent = (~v["upright"])*(abs(r-.88)<.072)*(.16+.6*e.air+.42*snap)*pair
    paper = ~v["back"] | (v["upright"] & ((y<.12) | (snap>.45))) | (fling>.15)
    for n in range(3):
        rgb[j,n] = (c["chalk"][n]*chalk+c["brass"][n]*metal+c["rose"][n]*accent)*paper

    # Walk a compass on the front. Its two legs meet at the hinge.
    # The second has its pivot a leg's length beyond the shared ivory toe.
    i,u = v["front"],v["u"]
    reach = (.49+.20*bass+.14*go+.10*snap)*f.knob["stride"]*(.44+.56*build)
    toe = -1 if v["step"]%2 else 1
    walk = min(1.,v["age"]*(.86+.56*go))
    stride = .28*np.sin(np.pi*walk)*f.knob["stride"]
    tilt = .34*np.sin(t*.42)+.34*(v["pitch"]-.5)
    v["pivot"] += (tilt-v["pivot"])*(1-np.exp(-b/.26))
    hinge = v["pivot"]+turn*pair if move!=2 else .8*np.sin(turn)+v["pivot"]
    if pair<.01:
        hinge = v["pivot"]
    opening = reach+stride
    point = hinge+toe*reach
    twin = point+toe*reach
    if other and move==1:
        twin += .74*np.sin(turn*1.55)
    elif move==2:
        twin = 2-hinge
    trace = v["trace"]
    trace *= np.exp(-b/(.44+.59*go))
    brass = np.zeros_like(u)
    pink = np.zeros_like(u)
    ivory = np.zeros_like(u)
    for centre,direction,colour,power in ((hinge,toe,brass,1.),(twin,-toe,pink,pair)):
        if power<.02:
            continue
        d = wrap(u-centre)*direction
        foot = np.minimum(abs(d-reach),abs(d+opening))
        knee = abs(d)
        # Keep the legs thin, with sockets and a black break just above each point.
        spine = (d<reach-.155)&(d>-opening+.155)&(knee>.147)
        glint = abs(knee-(.12+v["snap"]*1.5))
        leg = spine*(v["outer"] | (glint<.098) | ((fling>.4) & (d>0) & ~f.cube.corners[i]))*(.62+.33*go)
        joint = knee<.076+.053*note
        colour[:] = power*np.maximum(leg,np.maximum(joint,(foot<.069+.054*k)*(.82+.22*k)))
        ivory[:] = np.maximum(ivory,power*((foot<.035+.031*k)*(.7+.28*k)
                                          +(knee<.036+.026*note)*(.44+.72*note)
                                          +spine*(glint<.082)*snap))
        np.maximum(trace,(abs(d+opening)<.111)*power,out=trace)
    world = s.light*(.23+.77*build)
    rgb *= world
    blue = trace*(1-np.maximum(brass,pink))*(~v["outer"] & ~f.cube.diagonals[i])*(.54+.4*go)
    # The lip of each petal catches the chalk on its way past the crowd.
    scallop = np.cos(np.pi*(u*4+turn*1.16))
    rim = v["hem"] & (abs(scallop-.38*bass)<.41*f.knob["petals"]) & ~v["outer"]
    blue = np.maximum(blue, rim*(.54+.36*note)*min(1.,v["petals"]*.5)*(brass+pink<.5))
    for n in range(3):
        rgb[i,n] = ((c["brass"][n]*brass+c["rose"][n]*pink+c["chalk"][n]*blue)*world
                    +c["tip"][n]*ivory*s.hero_light)
    rgb *= min(1.,.18+3*f.energy)
