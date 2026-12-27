"""Pull Up. A mustard roller blind that refuses to stay down. Kick by kick it
covers the window, snare by snare it slips. The voice jerks a bright brass ring
on a single cord. Let go and the hem slaps round the roller, throwing a moving
shadow into hard morning light. Next it jams on one side, tears into two halves
and finally winds itself onto the sill instead."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "01. Bare Up - Pull Up", "artist": "", "bpm": 175.0, "seconds": 265}
SWATCHES = {"cloth":"#eea300", "oak":"#ed4605", "brass":"#ffdc35",
            "sun":"#fff7da", "glass":"#68c8ff"}
KNOBS = {"tension": Knob(1.,.48,1.8), "shadow": Knob(1.,.3,1.55)}
PADS = {"release": Pad("fire","sun"), "jam": Pad("hold","oak")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T
    i,j,k = map(np.flatnonzero,(cube.posts,cube.rails,cube.corners))
    cross = abs(x[j])<1.01
    return dict(hero=Hero("voice",345,1100), score=Score(),
                post=i, down=(1-y[i])*.5, right=x[i]>0, front=z[i]>0,
                outside=abs(x[i])>1.15, pane=z[i]>1.15,
                rail=j, high=y[j]>0, cross=cross, near=z[j]>1,
                roll=np.arctan2(abs(y[j])-1.15,abs(z[j])-1.15),
                u=np.where(cross,x[j],z[j]), side=x[j]>0,
                end=k, top=y[k]>0, face=z[k]>0, east=x[k]>0, xbrace=cube.diagonals[k],
                start=0, act=0, step=0, length=.18, phase=0., kick=9., slip=9.,
                spin=9., voice=9., tug=.3, sidepull=False, hand=False, bass=0., t=0.)


def paint(out,colour,amount):
    a = amount.astype(np.float32,copy=False)
    for ch in range(3):
        out[:,ch] += a*colour[ch]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",345,1100),start=0,act=0,step=0,length=.18,phase=0.,kick=9.,
                 slip=9.,spin=9.,voice=9.,bass=0.,t=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v["start"] = e.beats
        v["act"] = s.drops
        if f.track and f.track.phrase:
            q = f.track.phrases
            v["act"] = max(1,sum(p.kind=="chorus" and (not a or q[a-1].kind!="chorus")
                              for a,p in enumerate(q) if p.time <= (f.track.elapsed or 0)+.2*s.span))
    launch = s.drop or f.pad["release"].pressed
    v["spin"] = 0 if launch else v["spin"]+dt
    v["kick"] = 0 if e.kick or launch else v["kick"]+dt
    v["slip"] = 0 if e.snap else v["slip"]+dt
    if e.snap:
        v["hand"] = not v["hand"]
    v["voice"] += dt
    if h.note or launch:
        v.update(voice=0.,tug=.12+.29*h.pitch,sidepull=not v["sidepull"] if launch else v["sidepull"])
    if e.kick and not f.pad["jam"].held:
        v["step"] = (v["step"]+1)%7
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-dt/.155))
    v["t"] += dt
    n = e.beats-v["start"]
    mode = (s.scene+v["act"])%4
    jam = f.pad["jam"].held
    t,low = v["t"],v["bass"]
    speed = f.knob["tension"]
    air = v["spin"]
    free = max(0.,min(1.,(11-air)/3))
    storm = max(free,s.storm if v["act"] else 0.)
    go = max(s.drive,free)
    beat = np.exp(-v["kick"]/.44)
    snap = np.exp(-v["slip"]/.34)
    sound = np.exp(-v["voice"]/.42)
    lift = max(0.,1-s.togo/14)
    # A pawl with seven teeth. It sticks on the last tooth through the build.
    goal = .12+.111*v["step"]
    if storm>.52:
        goal = (.09,.28,.43,.20)[(n//4)%4]+.17*low
    goal = goal*(1-lift)+.90*lift
    if not jam:
        v["length"] += (goal-v["length"])*(1-np.exp(-dt*speed/.25))
    length = v["length"]+.16*beat*go-.24*snap
    if air<2:
        length = .04+.90*max(0.,1-air*speed/1.65)**2
    elif free:
        length = .08+.24*beat+.085*np.sin(air*np.pi)
    v["phase"] += dt*speed*(.22+1.76*free+low*storm+.65*snap)
    turn = v["phase"]
    skew = .26*(v["act"]==2 or mode==3)*storm*(1 if v["hand"] else -1)
    twin = v["act"]==3 and storm>.54
    inverted = v["act"]>=4 and storm>.54
    # The window. A dark gap just below the wooden bar separates cloth
    # from the pool of sunlight. The far window only receives a reflection.
    i = v["post"]
    post = np.zeros((len(i),3),np.float32)
    right,front = v["right"],v["front"]
    y = 1-v["down"] if inverted else v["down"]
    if twin:
        y = np.where(right,1-y,y)
    bar = np.clip(length+np.where(right,skew,-skew),.035,.96)
    above = bar-y
    fabric = (above>.046)&front
    weave = (above*6.5)%1
    paint(post,c["cloth"],fabric*np.where(weave<.17,.12,.63+.20*low))
    paint(post,c["oak"],(abs(above)<.057)*front*1.08)
    paint(post,c["brass"],(abs(above+.037)<.013)*front*.94)
    # A hard parallelogram slides down one jamb and climbs its opposite.
    centre = .55+.23*np.sin(.78*t)*np.where(right,1,-1) if mode%2 else .46+.31*beat
    sun = abs(y-centre+.07*v["outside"]) < (.085+.15*low+.14*free)
    opening = sun & (above<-.085)
    paint(post,c["glass"],opening*front*.46*go)
    paint(post,c["sun"],opening*front*v["pane"]*(.23+.48*storm))
    # Snares jolt the ratchet, sending the bar's afterimage up both sides.
    catch = abs(y-bar-.18+v["slip"]*1.21)
    paint(post,c["brass"],(catch<.105)*front*(.22+.50*go))

    j = v["rail"]
    rail = np.zeros((len(j),3),np.float32)
    high = v["high"]!=inverted
    u,near,cross = v["u"],v["near"],v["cross"]
    # The batten spins on the actual rods of the truss. It catches at one
    # end, then unfurls with the snare down the length of the roller.
    angle = v["roll"]+turn*(1 if n//8%2 else -1)*np.pi
    angle += (.38+.74*(mode==2))*u
    wrap = np.cos(angle)
    roller = high & near
    paint(rail,c["cloth"],roller*(wrap>-.17)*(.52+.28*go))
    paint(rail,c["oak"],roller*(wrap<-.68)*(.22+.46*storm))
    strike = abs((u if v["hand"] else -u)+1-2.9*v["slip"])
    paint(rail,c["sun"],(strike<.48)*roller*(.38+.52*go))
    paint(rail,c["brass"],high*(~cross)*(v["side"]==v["hand"])*(abs(u-.84+1.72*v["slip"])<.35)*go)
    # A bass-controlled shadow cuts right through the daylight on the sill.
    # The kick throws the two halves apart and a reflection travels in depth.
    cut = (.17+.36*low)*f.knob["shadow"]
    shift = .34*np.sin(.62*t) if mode in (0,1) else .28*(1 if v["hand"] else -1)
    slit = abs(u-shift) - cut -.27*beat
    sill = (~high)&near
    paint(rail,c["sun"],sill*(slit>0)*(.13+.25*go+.42*storm))
    paint(rail,c["oak"],sill*(abs(slit)<.082)*(.68+.27*beat))
    track = abs(u-.87+1.82*v["kick"])
    echo = (~high)&(~cross)&((v["side"]!=v["hand"]) | (free>.15))
    paint(rail,c["glass"],echo*(track<.46)*go*.78)
    paint(rail,c["sun"],echo*(track<.24)*go*.67)
    if free:
        paint(rail,c["glass"],(~cross)*high*(u>-.46)*free*.47)
    # Wooden stops. On the third release one roller stays on the floor.
    k = v["end"]
    end = np.zeros((len(k),3),np.float32)
    wall = v["face"]
    mount = (v["top"]!=inverted) ^ (v["east"] & twin)
    active = v["east"]==v["hand"]
    paint(end,c["oak"],mount*wall*(~v["xbrace"])*(.54+.4*snap))
    paint(end,c["brass"],mount*wall*v["xbrace"]*(active | (free>.2))*(.38+.58*snap))
    paint(end,c["glass"],(~mount)*wall*(~v["xbrace"])*go*(.29+.46*beat)*(active | (storm>.53)))
    paint(end,c["sun"],(~mount)*wall*v["xbrace"]*(active | (free>.2))*storm*.71)
    rgb[i],rgb[j],rgb[k] = post,rail,end
    rgb *= s.light*(1-.77*lift)*(1-.23*h.shine)
    # Brass pull ring. Two parallel sides with bright caps and a hollow
    # centre. A new syllable yanks it down, then it swings back on the cord.
    cord = front & (right==(bool(n//16%2) != v["sidepull"]))
    centre = min(.9,.38+.19*np.sin(.63*t)+v["tug"]*sound+.10*h.level)
    dist = abs(y-centre)
    strand = cord & v["outside"] & v["pane"] & (y<centre-.063)
    loop = cord & (dist<.092)
    rim = loop & ((dist>.051) | v["pane"])
    post = rgb[i]
    post[cord & (dist<.139)] *= .025
    post[strand] = c["sun"]*.75*s.hero_light
    post[rim] = (c["brass"]+.68*c["sun"]*sound)*(.93+.30*h.level)*s.hero_light
    rgb[i] = post
    rgb *= .30+.70*min(1.,3*f.energy)
