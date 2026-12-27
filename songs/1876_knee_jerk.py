"""REACT, the short cut. The fainting goats are having their reflexes
tested. A red rubber hammer strikes just below the knee on the snare,
and the piebald goat jerks sideways a fraction of a beat late. Ella's
voice sends a lemon shock along the fence to tip the next one.
The first drop rattles all eight joints in pairs. The second hangs
the herd upside down, kicking up tufts of mint from the ceiling."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "React (Culture Shock Remix) (Dj Edit) 87",
        "artist": "Switch Disco Feat. Ella Henderson", "bpm": 174.04, "seconds": 145}
SWATCHES = {"wool": "#fff4cf", "hammer": "#fc3014", "hoof": "#e2ff24",
            "clover": "#00ed80", "hay": "#008453"}
KNOBS = {"reflex": Knob(.23,.08,.55), "leap": Knob(1.,.5,1.4)}
PADS = {"tap": Pad("fire","hammer"), "faint": Pad("hold","hoof")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # A folded track through each joint. Negative distances run along
    # the rail, positive ones along the post, zero is the knee.
    leg = np.where(cube.posts, .89-np.abs(y), np.abs(x)-.89)
    leg = np.where(cube.corners, .5*(np.abs(x)-np.abs(y)),leg)
    joint = (x>0).astype(int)+2*(y>0)+4*(z<0)
    field = cube.rails | cube.corners
    face = np.flatnonzero((np.abs(z)>.73)&(np.abs(x)<np.abs(z)+.25))
    front = np.flatnonzero(z>.73)
    return dict(hero=Hero("voice",310,940), score=Score(), x=x,y=y,z=z,
                legs=leg[face], face=face, front=front, joint=joint[face],
                field=np.flatnonzero(field), post=np.flatnonzero(cube.posts),
                tuft=cube.rng.random(cube.n).astype(np.float32),
                age=np.full(8,99.), jump=np.zeros(8), kick=9., slap=9., start=0,
                tally=0, flip=0, clock=0., waves=[], hit=0, bass=0., drum=99.)


def add(rgb,i,tone,strength):
    j = np.flatnonzero(strength>.009)
    rgb[i[j]] += tone*strength[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",310,940), kick=9., slap=9., start=0, tally=0, flip=0,
                 waves=[], drum=99., bass=0., clock=0., hit=0)
        v["age"][:] = 99.
        v["jump"][:] = 0.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["clock"] += dt
    v["age"] += dt
    v["drum"] += dt
    if s.drop:
        v.update(start=e.beats, drum=0., tally=0, waves=[])
        v["flip"] = s.drops%2==0
        if f.track and f.track.phrase:
            v["flip"] = any(p.kind=="chorus" and p.time<(f.track.elapsed or 0)-20*s.span
                            for p in f.track.phrases)
    n = e.beats-v["start"]
    mirror = n//8%2
    ceiling = bool(v["flip"]) ^ bool(n//16%2 and s.storm>.46)
    act = (s.scene+int(v["flip"]))%3
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["slap"] = 0. if e.snap else v["slap"]+dt
    v["bass"] += (min(1.,e.rumble)-v["bass"])*(1-np.exp(-dt/.15))
    bass = v["bass"]
    if f.pad["tap"].pressed:
        v["drum"] = 0.
    roll = v["drum"]
    rattle = min(1.,max(0.,(10-roll)*.5))
    play = max(s.drive,rattle)
    tension = np.clip(1-s.togo/8,0,1)
    kick = max(0.,1-v["kick"]/1.14)
    snap = max(0.,1-v["slap"]/1.12)
    home = 2 if ceiling else 0
    if h.note or s.drop:
        v["tally"] += 1
        who = (v["tally"]%2)^mirror
        v["waves"] = v["waves"][-2:]+[[0.,(h.pitch-.5)*1.32,ceiling]]
        if not rattle:
            v["age"][home+who] = 0.
    if e.snap:
        v["hit"] ^= 1
        if not rattle:
            v["age"][home+v["hit"]] = 0.
            if play>.51:
                v["age"][(home+v["hit"])^3] = 0.
    if rattle:
        # Alternate diagonal pairs, then let the back row follow late.
        step = (0,3,1,2) if not v["flip"] else (2,0,3,1)
        for j,q in enumerate(step):
            age = (roll-j*.5)%2
            v["age"][q] = age
            v["age"][q+4] = (age-.24)%2
    # Short involuntary kick, hold rigid, then spring back to grazing.
    a = v["age"]-f.knob["reflex"]
    target = np.clip(a*6,0,1)*np.clip((1.46-a)*2.4,0,1)
    if f.pad["faint"].held:
        target[:] = 1.
    v["jump"] += (target-v["jump"])*(1-np.exp(-dt/.11))

    # The pasture folds up on the bass. A hoofprint travels out from the
    # front centre with every kick and turns the corner onto both sides.
    i = v["field"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    ground = (y>0)==ceiling
    u = np.where(np.abs(x)<z,np.abs(x),1.79-z)
    ridge = u-1.97*(1-kick)
    wet = (z>-.46)&(ground | ((rattle>.2)&(z<.73)))
    tuft = np.sin(10*u+2.9*v["tuft"][i]+v["clock"]*1.7)
    turf = wet*(tuft>.53-.51*bass)*(u<1.05+.74*play)
    add(rgb,i,c["hay"],turf*(.64+.32*play))
    add(rgb,i,c["clover"],wet*(np.abs(ridge)<.22+.23*bass)*kick*(.57+.52*play))
    if rattle:
        add(rgb,i,c["clover"],wet*(tuft<-.51)*rattle*.81)
    i = v["post"]
    y,x,z = v["y"][i],v["x"][i],v["z"][i]
    height = -y if ceiling else y
    step = .15*np.sign(x)*(1-2*mirror)
    fence = height+.68-.84*bass+step
    if act==2:
        fence = np.abs(y)-.57+.44*bass+step
    depth = np.where(z>0,1.,.15*play+.21*rattle)
    add(rgb,i,c["clover"],(np.abs(fence)<.11+.082*bass)*depth*(.33+.64*play))
    add(rgb,i,c["hoof"],(np.abs(height-.74+1.75*(1-snap))<.19)*snap*depth*play)
    rgb *= (1-.37*h.shine)*s.light*(1-.79*tension)

    # Unroll the L: the centre of the coat rounds the elbow and the
    # legs end up sticking horizontally out of the post. Leave the black
    # saddle dark, even when a kick is passing underneath.
    i,q,d = v["face"],v["joint"],v["legs"]
    up = v["jump"][q]
    age = v["age"][q]
    near = q<4
    on_grass = (q%4)//2==int(ceiling)
    active = on_grass | (age<1.32) | ((rattle>.12)&(age<1.54)) | f.pad["faint"].held
    bright = np.where(near,1.,.09*rattle+.225*rattle*(age<.83))*active
    bob = .079*np.sin(v["clock"]*(1.7+play)+q*2.7)
    centre = -.43+(.77*up*f.knob["leap"])+bob*(1-up)
    coat = d-centre
    size = .215+.047*play+.042*rattle
    gap = np.abs(coat+.04)<.074
    body = np.abs(coat)<size
    legs = (np.abs(np.abs(coat)-.18)<.046)&(np.abs(v["y"][i])>.9)
    horn = np.abs(coat-size-.065)<.049
    power = bright*s.light*(1-.65*tension)
    rgb[i[body & (bright>.19)]] *= .10
    add(rgb,i,c["wool"],body*(~gap)*power*(.67-.45*up))
    add(rgb,i,c["hoof"],((body & ~gap)*up+legs*.64+horn*.78)*power)
    # A broad red wedge hits the joint, recoils, then leaves two lemon
    # hoof marks on the shin a fraction later.
    swing = np.clip(age/.62,0,1)
    head = np.abs(d-.055-.57*swing*swing)
    rubber = head < (.16+.106*(np.abs(v["x"][i])>.9))
    tap = power*np.minimum(1.,(1-swing)*2.2)
    add(rgb,i,c["hoof"],(np.abs(d-.77*up)<.083)*power*up)
    # A vocal shock travels both ways round the front from the pitch
    # of the attack. Keep each wave distinct from the one before.
    i = v["front"]
    x,y = v["x"][i],v["y"][i]
    for w in v["waves"]:
        a,source,upside = w
        dist = np.abs(x-source)+np.maximum(0.,.88+(-y if not upside else y))
        delta = dist-1.92*a
        ring = (np.abs(delta)<.111+.042*h.level)
        add(rgb,i,c["hoof"]*.62+c["wool"]*.38,ring*min(1.,max(0.,2-a))*s.hero_light*(1-.5*tension))
        w[0] += dt
    v["waves"] = [w for w in v["waves"] if w[0]<2.]
    # Keep the hammer's red silhouette even over a passing vocal wave.
    strike = v["face"][rubber & (tap>.12)]
    press = tap[rubber & (tap>.12),None]
    rgb[strike] = rgb[strike]*(1-press)+c["hammer"]*press
    rgb *= min(1.,.15+3.6*f.energy)
