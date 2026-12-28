"""The party is trapped between two floors. The grey car shudders with the kick,
the indicator keeps choosing II or III and the voice pries a lime slit in the doors.
The snare jerks the cables. In the break the empty shaft swallows the car again.
On release the passengers cartwheel out along both landings, head, coat, shoes.
Next time they pour down the uprights and out from all four corners instead."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Party (This Is How We Do It) (Drumsound & Bassline Smith Remix)", "artist": "Joe Stone", "bpm": 174.0, "seconds": 264}
SWATCHES = {"steel":"#919ab7", "shaft":"#4728c2", "coat":"#b116ff", "lime":"#baff06", "face":"#fffbc4"}
KNOBS = {"bounce":Knob(1,.2,1.6), "crowd":Knob(1,.55,1.4)}
PADS = {"open":Pad("fire","lime"), "jam":Pad("hold","steel")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T
    p = np.flatnonzero(cube.posts & (z>0))
    r = np.flatnonzero(cube.rails & (z>-.92))
    j = np.flatnonzero(cube.corners & (z>0))
    return dict(score=Score(), hero=Hero("voice",285,820), p=p, r=r, j=j,
                y=y[p], side=np.sign(x[p]), front=z[p]>0, outer=abs(x[p])>1.19,
                u=np.where(abs(x[r])<abs(z[r]),x[r],z[r]), 
                level=np.sign(y[r]), near=z[r]>1.,
                gate=z[j]>0, pair=x[j]*y[j]>0, lace=cube.diagonals[j],
                clock=0., travel=0., start=0, open=0., manual=99., kick=9., snap=9.,
                call=9., floor=2, count=0, bass=0., car=0., pitch=.4)


def put(rgb,i,col,a):
    lit = np.flatnonzero(a>.008)
    rgb[i[lit]] += a[lit,None]*col


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",285,820), manual=99., open=0., kick=9., snap=9.,
                 call=9., start=0, travel=0., bass=0., car=0., count=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,travel=0.)
    v["manual"] = 0. if f.pad["open"].pressed else v["manual"]+b
    age = min(v["manual"],s.since)
    burst = min(1.,max(0.,(10-age)/2))
    n = e.beats-v["start"]
    act = (s.scene+s.drops)%4
    down = (s.drops%2 == 0) ^ bool(n//16%2)
    go = max(s.drive,burst)
    party = max(burst, go*min(1.,s.storm*1.7) if s.drops else 0.)
    if f.pad["jam"].held:
        party = 0.
    v["open"] += (party-v["open"])*(1-np.exp(-b/(.34 if party>.5 else 1.6)))
    door = v["open"]
    v["clock"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.16))
    low = min(1.,v["bass"])
    v["call"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["call"]>.36):
        v.update(call=0.,floor=5-v["floor"],count=v["count"]+1,pitch=h.pitch)
    sing = max(h.level*.84,np.exp(-v["call"]/.43))
    jump = f.knob["bounce"]
    k,snap = v["kick"],v["snap"]
    kick = np.exp(-k/.48)
    v["travel"] += b*(.22+.45*low+.45*kick)*(1 if act!=2 else 1.45)
    t = v["travel"]
    # The two springs briefly disagree about which floor the car should stop at.
    p,y = v["p"],v["y"]
    front,side = v["front"],v["side"]
    v["car"] += ((v["floor"]-2.5)*.51-v["car"])*(1-np.exp(-b/.65))
    centre = v["car"] + .12*np.sin(v["clock"]*.51)+jump*.32*kick*np.cos(7*k)
    gap = y-centre-side*.19*np.exp(-snap/.54)*np.cos(6*snap)
    extent = .43+.27*low+.15*kick
    d = abs(gap)
    slit = .048+.18*sing+.82*door
    shell = np.clip((extent+door*.55-d)*28,0,1)*(d>slit)
    steel = (.26+.29*v["outer"]+.13*kick)*(1-.86*door)
    depth = np.where(v["outer"],1.,.58)
    put(rgb,p,c["steel"],shell*steel*depth)
    put(rgb,p,c["coat"],(abs(d-slit)<.105+.07*low)*depth*(.57+.31*low))
    put(rgb,p,c["shaft"],(d<slit)*(.15+.3*low)*depth*(1-door))
    # Brake shoes on the snare slide inward from opposite ends of the cables.
    jaw = abs(abs(y)-(.94-1.28*min(.65,snap)))
    put(rgb,p,c["coat"],(jaw<.22)*max(0.,1.-snap)*depth*(.55+.53*go))
    # Doors sliding apart are visible on both lintels. The indicator has two or three bars.
    r,u,level = v["r"],v["u"],v["level"]
    near = v["near"]
    fade = np.where(near,1.,.48*((level>0)==bool(n//8%2)))
    rail = abs(u)
    edge = .11+.18*low+.44*kick*jump+.64*door
    plate = (rail>edge)&(rail<edge+.24+.16*low)
    put(rgb,r,c["shaft"],plate*fade*(.48+.46*go)*(1-door))
    put(rgb,r,c["lime"],(abs(rail-edge)<.112)*fade*(.23+.77*kick)*(level<0))
    floor = np.minimum(abs(rail-.32),np.where(v["floor"]==3,rail,3.))
    indicator = near & (level>0) & (floor<.09)
    put(rgb,r,c["lime"],indicator*(.55+.48*sing)*(1-door))
    # The four catches. One diagonal springs loose at a time, the others stay shut.
    j = v["j"]
    released = v["pair"]==bool((n//(1+n//8%2))%2)
    latch = np.where(v["lace"],1.,.94*(go>.42))
    put(rgb,j,c["coat"],latch*(released!=v["lace"])*(.27+.33*go+.28*low))
    put(rgb,j,c["lime"],latch*released*v["lace"]*(.2+.67*e.crack+.68*burst))
    # Packed bodies with a gap between head and coat tumble out of the widening slit.
    if door>.03:
        for idx,along,bright in ((p,y,depth),(r,u,fade)):
            sign = side if idx is p else level
            path = np.abs(along) if not down else 1.12-np.abs(along)
            if act==3 and age>8:
                path = sign*along
            hop = .13*jump*kick*sign*(1-2*(n//8%2))
            q = (path+hop-t*(1 if idx is p else .77))*(1.45+.49*(act==0))
            q += .23*sign + .16*np.sin(3*q+v["clock"])
            a = q-np.floor(q)
            size = f.knob["crowd"]*(.24+.08*low+.05*burst)
            lit = bright*door*(.64+.32*burst+.22*kick)
            put(rgb,idx,c["coat"],(abs(a-.43)<size*.53)*lit)
            put(rgb,idx,c["lime"],((a<.09+.07*e.crack)|(abs(a-.78)<.049))*lit)
    rgb *= s.light*(.21+.79*min(1.,max(0.,s.togo/8)))*(1-.24*sing)
    # A syllable forces a brilliant wedge between the doors. Once open it hops
    # from one passenger to the next, swapping sides on every answer.
    star = side*(1-2*(v["count"]%2))
    tip = (v["pitch"]-.5)*1.48*star+.24*np.sin(t*2)
    mouth = abs(y-((1-door)*(y-gap)+door*tip))
    lead = (mouth<.07+.17*sing+.13*door)*front*s.hero_light
    put(rgb,p,c["lime"],lead*(.58+.55*sing))
    put(rgb,p,c["face"],lead*(mouth<.12)*sing*(star>0))
    rgb *= min(1.,.18+3*f.energy)*(1+.28*burst)
