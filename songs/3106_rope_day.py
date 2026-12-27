"""Power Hour in the school gym. Four bibs climb hemp ropes, hand over
hand, feet catching up on the kicks. Each has a different reach and a
different point at which the grip fails. A sharp whistle skates over them.
They all slap the beam at the drop. A brass bell rings and the ropes swing
free, the pairs crossing under the bell. The second heat swaps partners
mid-air and swings them in relay, then all four come down together."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Power Hour", "artist": "Neonlight", "bpm": 174.0, "seconds": 320}
SWATCHES = {"hemp": "#bd6927", "brass": "#ffbb28", "chalk": "#fff6d3",
            "red": "#ff1210", "blue": "#155bff", "green": "#33e542", "gold": "#ffc409"}
KNOBS = {"reach": Knob(1.,.48,1.7), "swing": Knob(1.,.55,1.25)}
PADS = {"bell": Pad("fire","brass"), "slip": Pad("fire","chalk")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # A single U-shaped track on each face. Zero at the floor centre,
    # plus or minus one at the foot of a rope, three at the beam.
    i = np.concatenate((np.flatnonzero(cube.posts | (cube.corners & (y<0))),cube.paths[0],cube.paths[1]))
    q = np.where(cube.posts[i],np.sign(x[i])*(2+y[i]/.78),np.clip(x[i]/.78,-1,1))
    q[cube.corners[i]] = np.sign(x[i[cube.corners[i]]])
    rope = cube.posts[i] & (abs(x[i])>.9) & (abs(z[i])>.9)
    r = cube.paths[3]
    j = np.flatnonzero(cube.corners&(y>0))
    d = np.concatenate(cube.paths[8:])
    return dict(score=Score(),hero=Hero("lead",290,1080),i=i,q=q,
                depth=(z[i]<0).astype(int),rope=rope, knot=cube.corners[i] & ~cube.diagonals[i],
                beam=r,x=x[r]/.78,joint=j,diag=cube.diagonals[j],
                id=(x[j]>0).astype(int)+2*(z[j]<0).astype(int),
                sidebeam=d,along=(.78-z[d])/1.56,upper=y[d]>0,west=x[d]<0,
                age=99.,clap=99.,note=99.,bell=99.,second=False,voice=0,
                hands=np.array([.53,.79,.27,.46]),feet=np.array([.19,.41,.05,.13]),
                target=np.array([.53,.79,.27,.46]),slip=np.zeros(4),clock=0.,
                count=0,phase=0.,start=0,grip=np.zeros(4),pitch=.5)


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("lead",290,1080),age=99.,clap=99.,note=99.,bell=99.,
                 start=0,second=False,phase=0.,count=0)
        a["slip"].fill(0)
        a["grip"].fill(0)
        a["target"][:] = a["hands"][:] = .45
        a["feet"][:] = .12
    h = a["hero"]
    s = a["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    a["clock"] += b
    a["age"] = 0. if e.kick or s.drop else a["age"]+b
    a["clap"] = 0. if e.snap else a["clap"]+b
    a["note"] += b
    a["bell"] = 0. if s.drop or f.pad["bell"].pressed else a["bell"]+b
    if s.drop:
        a.update(start=e.beats,phase=0.,second=s.drops%2==0)
        if f.track and f.track.phrase:
            a["second"] = sum(p.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                              for i,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.5*s.span)%2==0
        a["slip"].fill(0)
        a["hands"][:] = a["target"][:] = 2.
        a["feet"][:] = 1.56
    n = e.beats-a["start"]
    act = (s.scene+int(a["second"]))%4
    pull = min(1.,max(0.,(10-s.since)/2))
    go = max(pull,s.drive)
    loose = bool(pull or (s.storm>.61 and s.drops and act!=3))
    table = np.array([c["red"],c["blue"],c["green"],c["gold"]])
    hands,feet,target = a["hands"],a["feet"],a["target"]
    slip,grip = a["slip"],a["grip"]
    grip *= np.exp(-b/.48)
    slip[:] = np.maximum(0,slip-b)
    # Each pitched bark picks out one of the two front bibs. With the beat
    # up, the back pair answer, taking longer pulls at wider intervals.
    if h.note or (h.on and abs(h.pitch-a["pitch"])>.17 and a["note"]>.3):
        a.update(note=0.,voice=1-a["voice"],pitch=h.pitch)
        v = a["voice"]
        grip[v] = 1.
        if not loose and not slip[v]:
            target[v] += (.16+.32*h.pitch)*f.knob["reach"]
    if e.kick and not loose:
        a["count"] += 1
        k = a["count"]
        for j,period in enumerate((2,3,4,5)):
            if (k+j)%period==0 and not slip[j]:
                target[j] += (.31+.08*j)*f.knob["reach"]
                grip[j] = .78
    if f.pad["slip"].pressed:
        slip[a["voice"]] = 1.65
    if not loose:
        np.clip(hands,.32,2.,out=hands)
        np.clip(feet,.045,1.8,out=feet)
        # A miss is a short accelerating descent leaving chalk dust.
        for j in range(4):
            if target[j]>2.04 and s.togo>12:
                slip[j] = 1.5
            if slip[j]>0:
                target[j] = max(.32,target[j]-(.92+1.65*(1.65-slip[j]))*b)
            if s.togo<12:
                target[j] = max(target[j],1.96-.135*max(0.,s.togo))
        np.clip(target,.32,1.98,out=target)
        hands += (target-hands)*(1-np.exp(-b/.13))
        feet += (hands-(.34+.13*e.rumble)+.15*e.thump-feet)*(1-np.exp(-b/(.09 if e.kick else .37)))
        np.maximum(feet,.045,out=feet)
    else:
        # A pendulum seen from the suspension point. Project the rope
        # onto whichever it meets first, the floor or a side post.
        a["phase"] += b*(np.pi/(1.55 if act==2 else 2.1))*(.93+.2*e.rumble)
        p = a["phase"]
        angles = p+np.array([0.,0.,.56,.56])
        if act==1:
            angles += np.array([0.,1.1,1.7,2.8])*min(1.,s.since/3.)
        elif n//8%2:
            angles += np.array([0.,.52,0.,-.52])
        alpha = np.clip(1.22*np.cos(angles)*f.knob["swing"],-1.4,1.4)
        tangent = np.tan(alpha)
        track = np.where(abs(tangent)<.5,2*tangent,np.sign(tangent)*(3-1/np.maximum(.5,abs(tangent))))
        start = max(0.,1-s.since/.85)
        hands[:] = (1-start)*track+start*2.98-1
        feet[:] = hands-(.38+.23*e.rumble)*np.sign(np.cos(angles))
        if f.pad["slip"].pressed or slip.max()>0:
            hands[slip>0] = -.95
            feet[slip>0] = -1.34
        target[:] = np.clip(hands,.32,1.95)
    # A single hemp strand with a large knot. The stance opens on
    # the bass. Distances are signed so a bib can pass its partner.
    i,q = a["i"],a["q"]
    depth = a["depth"]
    bright = np.where(depth==0,1.,.28+.29*go)
    cord = a["rope"]*(.6+.27*e.rumble)
    if loose:
        cord *= .37
    knot = a["knot"]*(.43+.55*e.thump)*(not loose)
    cord *= (depth==0) | (go>.6)
    lit = c["hemp"]*((cord+knot)*bright)[:,None]
    for side in range(2):
        bib = side+2*depth
        loc = (1 if side else -1)*q
        palm = loc-1-hands[bib]
        shoe = loc-1-feet[bib]
        reach = .13+.085*e.rumble+.035*pull
        suit = np.maximum(abs(palm)<reach,abs(shoe)<reach*.81)
        ink = table[bib]
        if loose and a["second"] and n//4%2:
            ink = table[bib^1]
        lit += ink*(suit*bright*(.77+.25*go))[:,None]
        chalk = (abs(palm)<.064)*(.32+.68*grip[bib])
        chalk += (palm>0)*(palm<.55)*(slip[bib]>0)*np.maximum(0.,.52-palm)
        lit += c["chalk"]*(chalk*bright)[:,None]
    # The two loose ends kick out from the middle of the mat.
    strike = (abs(abs(q)-min(1.,a["age"]*2.65))<.23) & (abs(q)<1) & (depth==0)
    lit += c["brass"]*(strike*max(0.,1-a["age"]*1.85)*go)[:,None]
    rgb[i] = lit
    # Snare whistle over the beam and a brass bell struck from the middle.
    x = a["x"]
    whistle = x*(-1 if n//8%2 else 1)+.85-2.65*a["clap"]
    blast = (abs(whistle)<.31)*max(0.,1-a["clap"])*(.56+.44*go)
    ring = np.exp(-a["bell"]/3.)
    echo = abs(abs(x)-.94*abs(np.sin(3.14*a["bell"]*.82)))
    clang = (echo<.17+.17*ring)*ring
    badge = (abs(x)<.12+.28*e.rumble)*(.36+.56*go)
    rgb[a["beam"]] = c["brass"]*np.maximum(badge,clang)[:,None]
    rgb[a["beam"]] += c["chalk"]*(blast+clang*.71)[:,None]
    j = a["id"]
    if loose:
        end = (hands+1)*np.array([-1,1,-1,1])
        opposite = j^1
        home = (2*(j%2)-1)*end[j]
        away = (2*(j%2)-1)*end[opposite]
        touch = (np.maximum(home,away)>2.48) | (s.since<.67)
        j = np.where(away>home,opposite,j)
        if a["second"] and n//4%2:
            j = j^1
    else:
        touch = hands[j]>1.69
    rgb[a["joint"]] = table[j]*(touch*(a["diag"] | (s.since<.67))*(.72+.25*e.thump))[:,None]
    # Footfalls drive the floorboards back, upper stays wobble with the bass.
    z = a["along"]
    skid = abs(z-1.46*a["age"])
    wave = abs(z-.49-.32*np.sin(a["clock"]*1.64+3*a["west"]))
    brace = (wave<.06+.115*e.rumble)*(.28+.58*go)
    floor = (skid<.23)*max(0.,1-a["age"])*(.42+.58*go)
    rgb[a["sidebeam"]] = c["brass"]*np.where(a["upper"],brace,floor)[:,None]
    rgb *= s.light*(.18+.82*min(1.,max(0.,s.togo/8)))
    rgb *= min(1.,4*f.energy)
