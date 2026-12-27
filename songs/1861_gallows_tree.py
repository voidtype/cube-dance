"""Crucify Me. A timber T folded round a corner, its two arms lying along the
front and side of the floor. The singing hauls on two ropes. The beam climbs in
jerks, slipping a little between pulls. Its ends come together on the post
before opening along the roof. In the break it comes all the way down.
The foot hits the socket on the drop and splits the floor. Four hot nails
go in on successive snares. The bass wrenches open a glowing split in the wood.
Next time two timbers land together and the blows go across them diagonally."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero, Place

API = 1
SONG = {"title": "Crucify Me", "artist": "ShockOne, Phetsta", "bpm": 175.0, "seconds": 326}
SWATCHES = {"oak": "#b93909", "hemp": "#ffac40", "iron": "#fff4da", "split": "#ff2605"}
KNOBS = {"haul": Knob(1, .35, 1.7), "fissure": Knob(1, .3, 1.65)}
PADS = {"hammer": Pad("fire", "iron"), "twin": Pad("toggle", "oak")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz / 1.3).astype(np.float32).T
    # A timber is unfolded onto three real edges. Both arms are measured
    # from the hinge. Keep the grain fixed in the wood as it turns over.
    front = z > .79
    frames = []
    for sign in (-1, 1):
        end = (sign*x > .79) & front
        rails = (front | (sign*x > .79)) & (abs(y)>.79)
        i = np.flatnonzero(end | rails)
        length = np.maximum(1-sign*x[i],1-z[i])*.5
        frames.append((i, (y[i]+1)*.5, length, end[i], rails[i],
                       (g.lane[i]*.12).astype(np.float32)))
    posts = np.flatnonzero(cube.posts)
    base = np.flatnonzero(y<-.80)
    nails = []
    for k in (3,7,1,5):
        d = g.gaps[:,k].astype(np.float32)
        idx = np.flatnonzero(d<.94)
        nails.append((idx,d[idx]))
    return dict(score=Score(), hero=Hero("voice",315,885), frames=frames, nails=nails,
                posts=posts, up=g.up[posts], twist=(x[posts]+z[posts])*3,
                outer=(abs(x[posts])+abs(z[posts])>1.85), front=front[posts],
                base=base, floor=(abs(x[base])+1-z[base])*.5, near=z[base]>.75,
                height=0., tug=0., clock=0., turn=0, sound=0., blow=0, hot=np.full(4,10.),
                bass=0., kick=9., start=0, count=0)


def paint(rgb, i, colour, strength):
    j = np.flatnonzero(strength > .005)
    if j.size:
        idx = i[j]
        a = strength[j].astype(np.float32,copy=False)
        for ch in range(3):
            rgb[idx,ch] += colour[ch]*a


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(height=0.,tug=0.,blow=0,kick=9.,bass=0.,sound=0.,start=0,count=0,
                 hero=Hero("voice",315,885))
        v["hot"][:] = 10
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats, height=1.,blow=0,count=s.drops)
        if f.track and f.track.phrase:
            v["count"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
        v["hot"][:] = 10
    n = e.beats-v["start"]
    second = v["count"] >= 2
    landed = s.since < 10
    stood = s.storm>.58 and s.drops>0
    twin = (stood and (second or n//16%2)) or f.pad["twin"].active
    go = max(s.drive, float(landed))
    v["clock"] += b
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.16))
    bass = min(1., v["bass"]*1.35)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    k,t = v["kick"],v["clock"]
    v["hot"] += b
    if e.snap or f.pad["hammer"].pressed:
        order = (0,3,1,2) if second else (0,1,2,3)
        v["hot"][order[v["blow"]%4]]=0
        v["blow"]+=1
    if h.note:
        v["turn"] ^= 1
        v["sound"] = 1.
        v["tug"] += .12*f.knob["haul"]
    v["sound"] *= np.exp(-b/.57)
    v["tug"] *= np.exp(-b/1.7)
    pull = min(1., max(h.level,v["sound"]))
    # Six purchases of the rope. Hold the last one shy of the socket.
    goal = .10 + .095*((n//8)%6) + min(.23,v["tug"])
    if s.calm>5:
        goal = .06+.23*h.held+min(.22,v["tug"])
    if s.togo<64:
        goal = .86-.09*int(s.togo//8)+min(.09,v["tug"])
    if stood:
        goal = 1. if landed or s.scene%3!=2 else .62+.38*(1-e.thump)
    v["height"] += (goal-v["height"])*(1-np.exp(-b/(.44 if goal>v["height"] else 2.4)))
    lift = v["height"]
    main = (n//32+int(second))%2
    if s.calm>6 and not stood:
        main = int(second)
    for j,(i,y,r,post,rail,grain) in enumerate(v["frames"]):
        strong = j==main or twin
        level = (1. if strong else .06+.12*go)*(.61+.29*go+.29*landed)
        high = lift if strong else min(.85,lift*.72+.14*pull)
        if twin and j!=main and not landed:
            high -= .19*e.crack
        stem = post & (y < high+.11) & (y>.055*min(1.,high*4)*(not stood))
        reach = max(.0,1-min(high,1-high)*3.3)
        arm = rail & ((y>.5)==(high>.5)) & (r<(.41 if twin else .83)*reach)
        head = post & (abs(y-high)<.115)
        wood = stem | arm | head
        # The cleft opens clear through the stem, edged in red. With two
        # timbers the two missing wedges travel in opposite directions.
        split_at = .23+.51*bass
        if twin and j:
            split_at = 1-split_at
        notch = abs(y-split_at)<(.058+.075*e.thump)*f.knob["fissure"]
        if stood:
            wood &= ~(post & notch)
        u = np.where(post, y, 1+r)
        wave = np.sin((u+grain)*9+(.7 if j else -.7)*t)
        fissure = abs(u-(.24+.98*bass+.17*wave)) < (.085+.29*bass)*f.knob["fissure"]
        paint(rgb,i,c["oak"],wood*level*(.81+.19*wave))
        paint(rgb,i,c["split"],wood*fissure*(.27+.72*go)*(.45+.66*bass))
        paint(rgb,i,c["hemp"],head*level*(.54+.47*pull))
        if stood and strong:
            # A shock runs back up the grain on every kick.
            shock = np.clip(1.1-abs(u-k*2.45)*3.1,0,1)
            paint(rgb,i,c["hemp"],wood*shock*go)
    # The floor joints separate from the centre. On the second drop
    # the two shock fronts instead come off the sockets and collide.
    i,d = v["base"],v["floor"]
    dist = abs(d-.5) if second else d
    gap = dist-1.52*k
    shock = np.clip((.33-abs(gap))*9,0,1)
    crack = abs(d-(.12+.95*bass))<(.08+.13*go)*f.knob["fissure"]
    paint(rgb,i,c["split"],crack*(.24+.70*go))
    paint(rgb,i,c["hemp"],shock*(.22+.74*go)*(.6+.4*v["near"]))
    if landed:
        cut = abs(dist-(s.since%2)*.84)
        paint(rgb,i,c["iron"],(cut<.12)*(.76-.043*s.since))
        paint(rgb,i,c["split"],(cut<.31)*.91)
    # Alternating diagonal impacts leave the heads behind in the timber.
    for j,age in enumerate(v["hot"]):
        i,d=v["nails"][j]
        if age < 1.45 and (stood or age < .72):
            ring = np.clip((.19-abs(d-.11-.72*age))*14,0,1)
            paint(rgb,i,c["hemp"],ring*(1-age/1.45)*(.45+.55*go))
        if age < (5 if stood else .68):
            pin = d < .10+.22*np.exp(-age/.4)
            rgb[i[pin]] += c["iron"]*(.95*np.exp(-age/.63)+.23*stood)
    rgb *= s.light*(.28+.72*min(1.,max(0.,s.togo/8)))*(1-.22*pull)
    # The voice pulls the ropes through the blocks, hand over hand.
    i,y = v["posts"],v["up"]
    side = (v["twist"]>3)==bool(v["turn"])
    rope = v["outer"] & (y>lift*.76-.08)
    strand = np.sin(33*y+v["twist"]-t*3-5*v["tug"])>.04
    weight = np.where(v["front"],1.,.16+.36*go)
    knot = abs(y-(.16+.64*h.pitch+.12*v["sound"])-.15*side)
    paint(rgb,i,c["hemp"],rope*strand*weight*(.45+.45*pull)*s.hero_light)
    paint(rgb,i,c["iron"],(knot<.085+.092*pull)*weight*(.19+.87*pull)*(.21+.79*side)*s.hero_light)
    rgb *= min(1.,.13+3.3*f.energy)
