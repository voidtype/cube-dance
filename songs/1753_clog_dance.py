"""Infectious Funk. Two ochre clogs start a crooked step at the front.
Each time they bump a neighbour it joins in, turning mustard and finally
violet. The bass makes the heels stick and skip, the snare kicks up chaff.
On the drop the last bystander catches it. The cube pulls its legs off
the ground one after another, then in pairs, then dances on the ceiling."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Infectious Funk", "artist": "Icicle", "bpm": 174.02, "seconds": 314}
SWATCHES = {"wood": "#c05207", "rye": "#ffbf00", "heel": "#fff299", "fever": "#a322ff"}
KNOBS = {"limp": Knob(1.,.35,1.55), "hop": Knob(1.,.25,1.45)}
PADS = {"catch": Pad("fire","fever"), "stomp": Pad("fire","heel")}


def setup(cube):
    g = Place(cube)
    # Twelve dancers, three per side. Number zero straddles the front
    # left corner. Which rod a foot lands on depends on the stride.
    i = np.flatnonzero((~g.post)&(g.z>-.79))
    x,z = g.x[i],g.z[i]
    m = np.maximum(abs(x),abs(z))
    x,z = x/m,z/m
    path = 1.5*np.where(z>=abs(x),1+x,np.where(x>=abs(z),3-z,np.where(z<=-abs(x),5-x,7+z)))
    p = np.flatnonzero(g.post)
    leg = np.where(g.z[p]>0,(g.x[p]>0)*1,2+(g.x[p]<0))
    # Sample a single, closed strip at 96 points per dancer. The
    # parallel strands on the truss all see the same choreography.
    q = np.arange(12*96,dtype=np.float32)/96
    cell = np.rint(q).astype(int)%12
    pix = np.rint(path*96).astype(int)%len(cell)
    return dict(after=np.zeros((cube.n,3),np.float32),cell=cell,offset=q-np.rint(q),pix=pix,hero=Hero("bass",48,245),score=Score(),i=i,
                top=g.y[i]>0,grain=g.grain[i],front=z>.76,diag=cube.diagonals[i],
                p=p,leg=leg,y=g.y[p],outside=abs(g.z[p])>.91,
                order=np.arange(12,dtype=np.float32),infect=np.zeros(12,np.float32),feet=np.full(4,9.),turn=0,
                time=0.,step=9.,snap=9.,kick=9.,patient=0,start=0,run=0,pitch=.3,
                jitter=0.,move=0.,sick=0.,next=1,wait=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(time=0.,step=9.,snap=9.,kick=9.,patient=0,start=0,run=0,turn=0,
                 jitter=0.,move=0.,sick=0.,next=1,wait=0.,hero=Hero("bass",48,245))
        v["after"].fill(0)
        v["infect"].fill(0)
        v["feet"].fill(9.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    v["feet"] += b
    v["step"] += b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["kick"] = 0. if e.kick or f.pad["stomp"].pressed else v["kick"]+b
    v["wait"] += b
    if s.drop:
        v.update(start=e.beats,run=s.drops,turn=0,sick=1.,move=0.,kick=0.)
        if f.track and f.track.phrase:
            v["run"] = max(s.drops,sum(p.kind=="chorus" and
                (not k or f.track.phrases[k-1].kind!="chorus")
                for k,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.35*s.span))
        v["infect"][:] = 1.
        v["feet"][:] = (0.,.32,.16,.48)
    n = e.beats-v["start"]
    second = v["run"]>1
    surge = np.clip((11-s.since)/2,0,1)
    go = max(s.drive,surge)
    t = v["time"]
    target = float(s.drops and (s.since<16 or s.storm>.58 and s.calm<4))
    v["sick"] += (target-v["sick"])*(1-np.exp(-b/3))
    sick = v["sick"]
    flip = (second and sick>.52 and n//8%3!=2) or (sick>.65 and s.scene%4==3)
    # A lopsided skip. The front dancer passes a short kick on to his
    # neighbour, whose two feet separate as soon as it reaches him.
    if h.note or f.pad["catch"].pressed:
        v.update(step=0.,pitch=h.pitch,patient=(v["patient"]+1)%4)
        v["jitter"] += .21+.26*h.pitch
    if v["wait"]>1.7 and (h.note or e.kick or e.beat) or f.pad["catch"].pressed:
        v.update(wait=0.,next=min(12,v["next"]+1))
    if s.calm>8 and not surge:
        v["next"] = 1
    v["infect"][0] = 1.
    goal = (v["order"]<v["next"]) | (sick>.4)
    v["infect"] += (goal-v["infect"])*(1-np.exp(-b/np.where(goal,.27,3.)))
    v["jitter"] *= np.exp(-b/.27)
    v["move"] += b*(.22+.52*go+.37*e.rumble+v["jitter"])
    kick = np.exp(-v["kick"]/.41)
    answer = np.exp(-v["snap"]/.46)
    voice = max(h.level,np.exp(-v["step"]/.48))
    # The cube's four legs learn the step in a different order each
    # eight beats. The front pair always take the downbeats.
    pattern = (n//8+s.scene+second)%4
    if e.kick or e.snap or f.pad["stomp"].pressed or (e.beat and sick>.51):
        v["turn"] += 1
        foot = (0,1,1,0)[v["turn"]%4]
        if e.snap:
            foot = 1-foot
        v["feet"][foot] = 0.
        v["feet"][(foot if pattern%2 else 1-foot)+2] = 0.
        if pattern==2 or f.pad["stomp"].pressed:
            v["feet"][:] = 0.
    light = s.light*(.17+.83*np.clip(s.togo/8,0,1))
    # Each shoe is split into a heel and a broad toe, the pair offset
    # by the same hitch in the beat. Overhead their shadows anticipate it.
    i,top = v["i"],v["top"]!=flip
    q = v["offset"]
    phase = v["move"]*.76+v["order"]*(.63 if pattern!=3 else 1.27)
    shake = np.sin(phase*3.14)**3
    reach = .27*f.knob["limp"]*shake*v["infect"]
    reach += .22*v["jitter"]
    if n//16%2:
        reach[1::2] *= -1
    idx = v["cell"]
    d = q-reach[idx]
    other = np.sign(d).astype(int)
    alt = (idx+other)%12
    past = q-other-reach[alt]
    nearer = abs(past)<abs(d)
    d,idx = np.where(nearer,past,d),np.where(nearer,alt,idx)
    caught = v["infect"][idx]
    pair = .14+.065*e.rumble+.057*answer
    sole = abs(abs(d)-pair)
    toe = (sole<.052+.026*go+.016*surge)&(caught>.14)
    heel = (sole<.036+.013*kick)&(d*shake[idx]>0)
    hot = (idx==v["patient"]) & (caught>.1)
    tap = toe*caught*(.65+.24*kick+.27*surge)
    colour = np.clip(sick+.23*shake[idx]+.15*answer,0,1)
    ink = (tap*light)[:,None]*(c["rye"]+colour[:,None]*(c["fever"]-c["rye"]))
    ink += ((heel*toe*.67+hot*(abs(d)<.225)*voice)*s.hero_light)[:,None]*c["heel"]
    pix = (v["pix"]+top*17)%len(d)
    row = np.where(top,.13+.38*go+.33*sick,1.).astype(np.float32)
    row *= np.where(v["front"],1.,.61)
    row *= (~top | ((idx[pix]+n//8)%2==0) | (surge>.2))
    dance = ink[pix]*row[:,None]
    chaff = (v["grain"]>.79)&top&(abs(d[pix])<.11+.43*answer)&(caught[pix]>.2)
    dance[chaff] += c["rye"]*answer*light
    dance[v["diag"]&(~top)] += c["wood"]*(.27+.39*kick)*light
    rgb[i] += dance
    # Bent knees, raised soles and a long stocking. On the first
    # descent each leg lands separately, on the return they kick up.
    p,which = v["p"],v["leg"]
    y = 1+(-v["y"] if flip else v["y"])
    age = v["feet"][which]
    lift = np.clip(age/(.95-.26*sick),0,1)
    jump = 4*lift*(1-lift)*(.29+.33*go+.51*sick)*f.knob["hop"]
    ankle = y-.19-jump
    size = .24+.26*go+.24*sick+.21*e.rumble
    sock = (ankle>.21)&(ankle<size)&(v["outside"]|(sick>.6))
    clog = (abs(ankle)<.104+.058*voice)
    knee = abs(ankle-size)<.072+.092*answer
    strength = np.where(which<2,1.,.25+.33*go)*(.39+.51*go+.21*surge)
    strength *= np.maximum(sick, np.clip((t+2-which*5)/6,0,1))
    strength *= (which<2) | (which==2+n//8%2) | (surge>.15)
    legs = (sock*strength*light)[:,None]*(c["wood"]*(1-sick)+c["fever"]*sick)
    legs += (clog*strength*(.62+.42*voice)*s.hero_light)[:,None]*c["rye"]
    legs += (knee*strength*light*(.37+.49*answer))[:,None]*c["heel"]
    rgb[p] += legs
    rgb *= min(1.,.24+3.3*f.energy)
    # A short persistence on the clogs softens quick repeated taps.
    after = v["after"]
    after += (rgb-after)*(1-np.exp(-b/.082))
    rgb[:] = after
