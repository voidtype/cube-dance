"""A seaside sweet shop. Two steel hooks pull dark caramel long, then fold
it back on itself, a shade lighter with every turn. Each synth note catches
a fresh lump of salt on the rope. At the drop it draws out into a dozen
gold threads. The snare brings down the knife and the squares tumble off
the cooling rack. Later batches wind the other way and plait together."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title":"Salted Caramel Ice Cream","artist":"Metronomy","bpm":125.0,"seconds":210}
SWATCHES = {"syrup":"#b34102","gold":"#ffaf09","butter":"#ffe375","salt":"#fffef5",
            "steel":"#77b6db"}
KNOBS = {"pull":Knob(1,.45,1.45),"sugar":Knob(1,.35,1.65)}
PADS = {"snip":Pad("fire","steel"),"plait":Pad("toggle","butter")}
TAU = 2*np.pi


def setup(cube):
    g = Place(cube)
    x,y,z = g.x,g.y,g.z
    deep = cube.rails & (np.abs(x)>np.abs(z))
    # A full circuit in units of one rail. Follow both belts through
    # their corner pieces and back onto the straight sections.
    radius = np.maximum(np.abs(x),np.abs(y))
    u = np.where(np.abs(x)>np.abs(y),np.where(x>0,y,4-y),np.where(y>0,2-x,6+x))
    phase = (u*.5+.029*np.sign(radius-.89))%4
    front = ~deep & (z>0)
    return dict(g=g, score=Score(), hero=Hero("lead",346,822),
                face=np.flatnonzero(front), mill=np.flatnonzero(~deep & ~front),
                rack=np.flatnonzero(deep), u=phase.astype(np.float32),
                fibre=(g.lane-.5).astype(np.float32), time=0., turn=0., jerk=0.,
                note=9., pitch=.45, salt=0., pieces=[], kick=9., knife=9., cut=0.,
                start=0, batch=0, low=0., seam=0.)


def lay(rgb,i,tone,level):
    k = np.flatnonzero(level>.009)
    rgb[i[k]] += tone*level[k,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",346,822), time=0., turn=0., jerk=0., note=9., pitch=.45,
                 salt=0.,pieces=[],kick=9.,knife=9.,cut=0.,start=0,batch=0,low=0.,seam=0.)
    g,h = v["g"],v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["time"] += dt
    if s.drop:
        v.update(start=e.beats,batch=s.drops,turn=.26,jerk=0.,pieces=[])
        if f.track and f.track.phrase:
            v["batch"] = max(s.drops,sum(p.kind=="chorus" and
                (not j or f.track.phrases[j-1].kind!="chorus")
                for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+s.span*.22))
    n = e.beats-v["start"]
    t,b = v["time"],s.since
    burst = min(1.,max(0.,(11-b)/3))
    go = max(burst,s.drive)
    batch = v["batch"]
    flip = -1 if batch%2==0 else 1
    scene = (s.scene+batch)%3
    braid = f.pad["plait"].active or (batch>=2 and n//16%2==0) or scene==2
    v["note"] += dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["knife"] += dt
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.13))
    low = v["low"]
    strike = h.note or (h.on and v["note"]>.27 and abs(h.pitch-v["pitch"])>.14)
    if strike:
        v.update(note=0.,pitch=h.pitch,salt=1.-v["salt"])
        v["jerk"] += .112+.11*h.pitch
    if e.kick:
        v["jerk"] += .16
    lurch = v["jerk"]*(1-np.exp(-dt/.122))
    v["jerk"] -= lurch
    v["turn"] += dt*(.072+.18*go+.43*burst)+lurch
    # The cam turns twice for each fold. The two hooks linger close
    # together and part quickly under tension on the kick.
    angle = v["turn"]
    pull = .5-.5*np.cos(np.pi*angle)
    reach = (.19+.44*pull+.15*low)*f.knob["pull"]
    reach = min(.93,reach)
    pivot = (flip*angle*.53+.27*np.sin(t*.62))%4
    if braid:
        pivot += .22*np.sin(angle*2.7)
    if strike or s.drop:
        spot = pivot+2*v["salt"]+(2*v["pitch"]-1)*reach*.78
        v["pieces"] = v["pieces"][-3:]+[[0.,spot,flip]]
    if f.pad["snip"].pressed or (e.snap and v["knife"]>.52):
        v.update(knife=0.,seam=pivot,cut=1.-v["cut"])
    k,r = v["kick"],v["knife"]
    cut = max(0.,1-r/1.5)
    squares = (n//8%2 and go>.4) or (cut>.05 and b>4)
    pale = ((n//4)%4)/3
    caramel = c["syrup"]*(1-pale)+c["gold"]*pale
    # Two spans of candy on the front. A curved specular streak rolls
    # across each one. During a pull the near and far strips stretch apart.
    i = v["face"]
    u = v["u"][i]
    thread = v["fibre"][i]
    twist = .09*np.sin(4.7*u-angle*4) if braid else 0.
    local = u-pivot+thread*(.07+.19*pull)+twist
    d = local-2*np.rint(local*.5)
    end = np.abs(d)-reach
    gloss = np.abs(d-.46*reach*np.sin(angle*4.1))
    body = (end<-.048)
    if squares:
        # The knife leaves real black slots between adjacent sweets.
        notch = np.abs((u-v["seam"])*2.5+.3*cut-np.rint((u-v["seam"])*2.5+.3*cut))
        body &= notch>.12
    level = (.55+.30*go)*(.64+.36*low)
    if burst>.05:
        # Three filaments per side, the second batch wound in reverse.
        p = 3*local+flip*.43*angle+thread*.17
        line = np.abs(p-np.rint(p))
        lay(rgb,i,c["gold"],(line<.184)*burst*.92)
        lay(rgb,i,c["butter"],(line<.064)*burst*.58)
    lay(rgb,i,caramel,body*level*(1-burst))
    lay(rgb,i,c["gold"],body*np.clip(1-gloss/.21,0,1)*(.49+.22*low)*(1-burst))
    lay(rgb,i,c["butter"],body*(gloss<.037)*.68*(1-burst))
    # Polished ends of the two arms and a gap behind each return hook.
    hook = np.abs(end)<.045+.022*e.thump
    lay(rgb,i,c["steel"],hook*(.6+.37*go))
    lay(rgb,i,c["salt"],(np.abs(end)<.018)*(.54+.36*h.level))
    # The snip starts at opposite edges, racing across the folded rope.
    if r<.8:
        a = (u-v["seam"]+1)%2-1
        blade = np.abs(a-(1-2*v["cut"])*(.88-2.42*r))
        rgb[i] *= (1-.9*(blade<.16))[:,None]
        lay(rgb,i,c["steel"],(blade<.076)*(.6+.4*go))
    # The return belt carries the cut pieces away in staggered pairs.
    i = v["rack"]
    high = g.y[i]>0
    along = (1-g.z[i])*.5
    speed = 1.5 if scene==0 else 2.2
    pos = along*speed-.47*angle+.29*np.sign(g.x[i])+.34*high
    chunks = np.abs(pos-np.rint(pos))
    load = np.where(high,.26+.58*cut,.43+.44*e.thump)
    lay(rgb,i,c["gold"],(chunks<.077+.046*low)*load*go)
    lay(rgb,i,c["butter"],(chunks<.037)*go*.46)
    # Pressure from the kick shoves a fresh batch onto the belt.
    push = np.abs(along-1.2*k)
    lay(rgb,i,c["syrup"],(push<.115)*go*(~high))
    lay(rgb,i,c["salt"],(push<.05)*go*(g.grain[i]<.16+.57*e.air))
    i = v["mill"]
    back = v["u"][i]+pivot*flip-.5
    back -= 2*np.rint(back*.5)
    score = np.abs(np.abs(back)-(.31+.32*low))
    lay(rgb,i,c["syrup"],(score<.081+.033*burst)*(.36+.33*go)*go)
    lay(rgb,i,c["gold"],(score<.042)*(.3+.43*burst)*go)
    rgb *= s.light*(.22+.78*max(0.,min(1.,s.togo/8)))*(.81+.19*burst)
    # Crushed salt. A new note plants one brilliant crystal and the
    # earlier ones break up and move with the sugar, even between beats.
    i = v["face"]
    for grain in v["pieces"]:
        age,spot,direction = grain
        grain[0] += dt
        grain[1] += direction*dt*(.09+.17*go)
        gap = u-spot
        dist = np.abs(gap-4*np.rint(gap*.25))
        radius = (.138+.085*h.level)*f.knob["sugar"]
        if age<.5:
            rim = i[(dist<radius+.048)&(dist>radius*.76)]
            rgb[rim] *= .1+age*1.7
        speck = (dist<radius*.81)*(g.grain[i]>.09+.46*min(1.,age))
        shine = np.exp(-age/.68)*s.hero_light
        lay(rgb,i,c["salt"],speck*shine)
    v["pieces"] = [x for x in v["pieces"] if x[0]<1.85]
    rgb *= .12+.88*min(1.,3*f.energy)
