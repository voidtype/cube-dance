"""Blue glass seeds trapped in a violet rainstick. Every pitched sound
plucks a thorn and frees a handful. A kick jars the pile loose and the
snare rattles the end caps. The first drop upends the stick, pouring
the seeds through its elbows. Later it turns on its side, and finally
splits into two crooked tubes with gravity pulling in opposite directions.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Raindrops", "artist": "B-complex", "bpm": 174.0, "seconds": 354}
SWATCHES = {"thorn": "#9f16ff", "shell": "#4c09c3", "glass": "#007aff", "rain": "#89eaff"}
KNOBS = {"gravity": Knob(1.,.4,1.85), "rattle": Knob(1.,.12,1.6)}
PADS = {"tip": Pad("fire","glass"), "open": Pad("hold","thorn")}
SIZE = 288
TEETH = 11


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    front = np.flatnonzero((z>.74)&(cube.posts|cube.corners|(abs(x)<.77)))
    rails = np.flatnonzero(cube.rails & (abs(z)<.77))
    # Two equal paths from top centre to bottom centre around the elbows.
    # A quarter turn makes them run from left to right instead.
    tubes = []
    for across in (False, True):
        u,w = (y,x) if across else (x,y)
        p = np.where(cube.posts if not across else cube.rails,1-w*.62,
                     np.where(w>0,abs(u)*.62,2-abs(u)*.62))
        p = np.where(cube.corners,np.where(w>0,.5,1.5),p)
        side = (u[front]>0).astype(int)
        cell = np.clip((p[front]*.5*(SIZE-1)).astype(int),0,SIZE-1)
        tubes.append((cell+side*SIZE, side))
    lane = np.zeros(cube.n,np.float32)
    for r in cube.runs:
        lane[r] = cube.rng.random()
    seed = cube.rng.random((2,56)).astype(np.float32)
    stick = np.tile(np.linspace(0,1,SIZE,dtype=np.float32),2)
    return dict(hero=Hero("lead",406,1160), score=Score(), front=front, tubes=tubes,
                depth=rails, z=z[rails], high=y[rails]>0, lane=lane[front],
                trim=np.flatnonzero(cube.corners & (z>0)), diag=cube.diagonals,
                upper=y>0, right=x>0, back=np.flatnonzero(cube.posts & (z<0)), y=y,
                seed=seed, home=seed.copy(), speed=np.zeros_like(seed),
                mass=cube.rng.uniform(.7,1.26,seed.shape).astype(np.float32),
                stick=stick, teeth=np.minimum((stick*TEETH).astype(int),TEETH-1),
                bank=np.repeat([0,1],SIZE), pegs=np.zeros((2,TEETH),np.float32),
                t=0., swing=0., pitch=.5, note=5., kick=5., slap=5., turn=99., hand=0,
                direction=1, start=0, trip=0, flip=0, cross=False, bass=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v["seed"][:] = v["home"]
        v["speed"][:] = v["pegs"][:] = 0.
        v.update(note=5.,kick=5.,slap=5.,turn=99.,trip=0,flip=0,direction=1,
                 start=0,cross=False,hero=Hero("lead",406,1160))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    v["turn"] += b
    v["note"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["slap"] = 0. if e.snap else v["slap"]+b
    if s.drop:
        v.update(start=e.beats,trip=s.drops,flip=0)
        if f.track and f.track.phrase:
            v["trip"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time<=f.track.phrase.time)
    n = e.beats-v["start"]
    burst = np.clip((11-s.since)/3,0,1)
    go = max(s.drive,burst)
    if f.track and f.track.phrase and (f.track.phrase.kind in ("intro","outro","down") or
            (f.track.phrase.kind=="up" and v["trip"]==0)):
        go *= .38
    t,k,a = v["t"],v["kick"],v["slap"]
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.17))
    bass = v["bass"]
    v["swing"] += b*(.36+go*(.61+.52*bass))
    # Turn end for end on the downbeat. In the long final break the
    # halves go their separate ways and exchange ends every other bar.
    interval = 8 if go>.54 else 16
    if s.drop or f.pad["tip"].pressed or (e.beat and n%interval==0 and v["turn"]>4 and s.togo>8):
        v["direction"] *= -1
        v["flip"] += 1
        v["turn"] = 0.
        v["cross"] = (v["trip"] in (2,3)) ^ (n//16%2==1 and go>.5)
    split = v["trip"]>=4 or (s.scene%3==2 and go>.5)
    direction = np.array([1,-1 if split else 1],np.float32)*v["direction"]
    seed, speed, pegs = v["seed"], v["speed"], v["pegs"]
    pegs *= np.exp(-b/.84)
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.165 and v["note"]>.29):
        v.update(note=0.,pitch=h.pitch,hand=1-v["hand"])
        pin = int(np.clip(h.pitch*TEETH,0,TEETH-1))
        j = v["hand"]
        pegs[j,pin] = 1.
        pegs[1-j,TEETH-1-pin] = .35+.54*go
        # Pull some seeds off the pile to follow the sound of this tooth.
        group = (v["mass"][j]>.91)&(v["mass"][j]<1.015)
        seed[j,group] = (pin+.5)/TEETH
        speed[j,group] = direction[j]*.12
    if s.drop:
        seed[:] = .5-.5*direction[:,None]+direction[:,None]*v["home"]*.22
        speed[:] = 0.
    # Elastic impacts. Each seed has its own drag and restitution, so
    # the cascade disperses instead of becoming a single moving bar.
    mass = v["mass"]
    sign = direction[:,None]
    if e.kick and v["turn"]>.68:
        pile = (seed-.5)*sign>.26
        speed[pile] = (-sign*(.09+.34*go)*mass*f.knob["rattle"])[pile]
    old = np.floor(seed*TEETH)
    speed += b*(sign*(.17+.46*go)*mass*f.knob["gravity"]-speed*1.57)
    seed += b*speed
    hit = old!=np.floor(seed*TEETH)
    if not f.pad["open"].held:
        bounce = hit & (np.sin(old*5.1+mass*65+v["swing"])>.42)
        speed[bounce] *= -.36
    outside = (seed<0)|(seed>1)
    speed[outside] *= -.56
    np.clip(seed,0,1,out=seed)
    # Cast the beads onto a pair of strips. Short blue trails point
    # back up the stick. Different rods catch different glints.
    loc = (seed*(SIZE-1)).astype(int)+np.array([[0],[SIZE]])
    dust = np.bincount(loc.ravel(),minlength=SIZE*2).astype(np.float32)
    kernel = np.array([.16,.55,1.,.55,.16],np.float32)
    sparkle = np.minimum(1.,np.convolve(dust,kernel,"same"))
    flow = np.minimum(1.,np.convolve(dust,np.ones(11,np.float32)*.23,"same"))
    bank,p = v["bank"],v["stick"]
    u = np.where(direction[bank]>0,1-p,p)
    tooth = p*TEETH-v["teeth"]-.5
    pluck = pegs[bank,v["teeth"]]
    # The ringing tines change length with the bass. The snare knocks
    # them sideways in sequence, all the way down the instrument.
    flex = .14*np.sin(14*p-v["swing"]*2+bank*2)+.19*pluck
    bar = abs(tooth-flex)<.058+.065*bass+.075*pluck
    jar = np.clip(1-abs(u-.51*k)/.115,0,1)*max(0.,1-k)
    sound = np.clip(1-abs(1-u-.85*a)/.102,0,1)*max(0.,1-a)
    heap = np.clip((.052+.116*bass+.043*burst-u)*38,0,1)
    # A cap fills only when grains have arrived at that end.
    filling = np.mean((seed-.5)*sign>.29,axis=1)
    heap *= np.minimum(1.,filling[bank]*2.8)
    dim = s.light*(.20+.8*np.clip(s.togo/8,0,1))
    i = v["front"]
    ix,side = v["tubes"][int(v["cross"])]
    lane = v["lane"]
    bright = .42+.31*go+.2*burst
    rod = (lane<.43+go*.24)
    violet = bar[ix]*(.11+.75*rod)+heap[ix]*(.36+.26*rod)
    glass = sparkle[ix]*(.23+.71*rod)+flow[ix]*.13+jar[ix]*go
    rgb[i] = (c["thorn"]*violet[:,None]+c["glass"]*glass[:,None])*bright*dim
    rgb[i] += c["rain"]*((sound[ix]*.61+jar[ix]*.33)*go*dim)[:,None]
    # Outside the tube, an answering shiver in the end caps and depth rails.
    m = v["depth"]
    q = .5-.64*v["z"]
    gap = abs(q-.64*a)
    edge = np.clip(1-gap/.20,0,1)*max(0.,1-.63*a)
    ripple = np.sin(q*18+v["swing"]*2+3*v["high"])>.64
    rgb[m] += c["thorn"]*((edge*.77+ripple*(.24+.42*e.air))*dim*go)[:,None]
    m = v["trim"]
    which = v["right"][m] if v["cross"] else v["upper"][m]
    cap = (which==(v["direction"]>0)) ^ (split & v["right"][m])
    rgb[m] += c["rain"]*(v["diag"][m]*cap*(.12+.49*e.crack)*dim)[:,None]
    m = v["back"]
    r = (.51+.63*v["y"][m]) if v["direction"]>0 else (.51-.63*v["y"][m])
    rgb[m] += c["shell"]*(((abs(r-.83*k)<.16) | (r<.24*bass))*go*dim*.77)[:,None]
    # Each plucked thorn has a bright glass head and a broad violet wake.
    note = pluck[ix]*s.hero_light
    rgb[i] += c["thorn"]*(note*.68)[:,None]
    rgb[i] += c["rain"]*((abs(tooth[ix]-flex[ix])<.27)*note)[:,None]
    rgb *= min(.88,.20+3*f.energy)
