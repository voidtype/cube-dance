"""Innermost. A cut in a black cable walks round the front square, exposing
counterwound copper strands. The kick pulls the sleeve back, the snare
frays the braid, and a milk-white insulator slips out in the quiet.
At the drop the insulator tears away to leave one turquoise conductor.
Each lead note runs down it as a pulse with its own length and voltage.
On the second drop a return current comes to meet it from the other side."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Innermost", "artist":"Technimatic", "bpm":174.0, "seconds":297}
SWATCHES = {"copper":"#ff6815","rust":"#cb3305","milk":"#ffebbd",
            "signal":"#00ffd8","arc":"#bbfff3"}
KNOBS = {"braid":Knob(1.,.47,1.6),"voltage":Knob(1.,.35,1.6)}
PADS = {"inject":Pad("fire","arc"),"return":Pad("toggle","signal")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Unroll the cable starting at twelve o'clock. Separate conductors by
    # actual rod position so a pulse can jump from one strand to the next.
    m = np.maximum(abs(x),abs(y))
    a,b = x/m,y/m
    square = np.where(b>=abs(a),a,np.where(a>=abs(b),2-b,np.where(b<=-abs(a),4-a,6+b)))
    bridge = cube.rails & (abs(z)<np.minimum(abs(x),abs(y)))
    i = np.flatnonzero(~bridge)
    j = np.flatnonzero(bridge)
    front = z[i]>0
    lane = ((m[i]>.93).astype(int)*2 + (abs(z[i])>.93)).astype(np.int32)
    # The junctions are knotted on the diagonal lacing.
    core = np.where(cube.corners[i],cube.diagonals[i],lane==3)
    return dict(hero=Hero("lead",335,1090),score=Score(), wire=i, bridge=j,
                u=(square[i]*.5)%4, lane=lane, front=front, core=core,
                tint=np.where(front,1.,.135).astype(np.float32), z=z[j], y=y[j], x=x[j],
                time=0., cut=0., slip=0., pull=0., kick=9., snap=9., hand=1,
                volts=0., notes=[], origin=0, bass=0., twist=0., take=0)


def add(rgb,i,tone,level):
    j = np.flatnonzero(level>.01)
    if j.size:
        rgb[i[j]] += tone*level[j,None]


def distance(d):
    return abs(d-4*np.rint(d*.25))


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",335,1090),time=0.,cut=0.,slip=0.,pull=0.,kick=9.,
                 snap=9.,hand=1,volts=0.,notes=[],origin=0,bass=0.,twist=0.,take=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(volts=1.,notes=[],cut=0.,slip=0.,origin=e.beats,take=s.drops)
        if f.track and f.track.phrase:
            v["take"] = sum(p.kind=="chorus" and (k==0 or f.track.phrases[k-1].kind!="chorus")
                            for k,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.2)
    v["time"] += b
    t = v["time"]
    count = e.beats-v["origin"]
    back = (count//8)%2
    cross = (count//16)%2
    scene = s.scene%4
    double = v["take"]>=2 or f.pad["return"].active
    surge = min(1.,max(0.,(13-s.since)/3))
    go = max(s.drive,surge)
    target = max(surge,s.storm*go) if v["take"] else 0.
    v["volts"] += (target-v["volts"])*(1-np.exp(-b/2.5))
    live = v["volts"]
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.17))
    bass = v["bass"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["hand"] *= -1
    if e.kick:
        v["slip"] += (.21 if not cross else .36)*(-1 if back else 1)
    v["cut"] += (v["slip"]-v["cut"])*(1-np.exp(-b/.14))
    v["pull"] += (e.thump-v["pull"])*(1-np.exp(-b/.11))
    v["twist"] += b*(.07+.33*go)*(.55+bass)*(-1 if cross else 1)
    # A rolling blade. In the last 32 beats expose the dielectric instead of copper.
    i,u,lane = v["wire"],v["u"],v["lane"]
    front,core,tint = v["front"],v["core"],v["tint"]
    quiet = min(1.,max(0.,(32-s.togo)/24))
    reveal = min(1.,.27+t/32)
    width = (.24+.52*reveal+.23*v["pull"]+.116*bass)*f.knob["braid"]
    centre = v["cut"]+.114*t
    d = distance(u-centre)
    if scene==2 or double:
        d = np.minimum(d,distance(u+centre-2))
        width *= .60
    peel = (d<width) & (d>quiet*.35)
    cut = abs(d-width)
    # Clockwise and anticlockwise helices weave alternately over and under.
    phase = u*(3 if scene in (0,2) else 4)
    twist = v["twist"]
    over = np.cos(6.283*(phase+twist+.25*lane))
    under = np.cos(6.283*(phase-twist-.25*lane))
    weave = np.maximum(over,under*.89)
    strength = tint*(.64+.36*go)*(1-.95*live)
    add(rgb,i,c["rust"],peel*(weave>.38)*strength*(1-.89*quiet))
    add(rgb,i,c["copper"],peel*(weave>.76)*strength*(1-quiet)*(.78+.35*bass))
    add(rgb,i,c["milk"],(cut<.044)*tint*(.7+.24*e.thump)*(1-.68*live))
    tube = abs(d-.56-.18*np.sin(t*.47))
    add(rgb,i,c["milk"],(tube<.15)*quiet*tint*.56)
    # An impact drives two insulation plugs out of the bottom elbow.
    kick = v["kick"]
    impact = distance(u-2)
    plugs = abs(impact-.05-1.68*min(1.,kick))
    add(rgb,i,c["copper"],(plugs<.108+.066*bass)*tint*go*max(0.,1.14-kick))
    # The clap pulls four uneven whiskers off the cut at the top.
    snap = v["snap"]
    whisker = distance(u-v["hand"]*(.12+snap*(1.05+.22*lane)))
    add(rgb,i,c["milk"],(whisker<.128)*tint*max(0.,1.-snap)*go)
    # A single continuous wire, with a pair of bulges driven by the sub.
    flow = (u if not cross else abs(u-2))
    belly = np.cos(np.pi*(flow*(2 if scene==1 else 1)-twist))
    add(rgb,i,c["signal"],core*front*live*(.62+.35*bass+.36*surge))
    add(rgb,i,c["signal"],(belly>.99-.24*bass)*front*live*(.42+.46*bass))
    # Depth rails carry frayed ends. Snare and hats pull them towards the rear.
    j,z = v["bridge"],v["z"]
    comb = np.cos(14*z+4*v["x"]+twist*4)
    fray = (z>.54-.65*bass)&(comb>.33)
    add(rgb,j,c["copper"],fray*go*(.36+.57*e.air))
    add(rgb,j,c["signal"],(abs(z-.7+1.95*snap)<.17)*go*live)
    rgb *= s.light*(.26+.74*min(1.,max(0.,s.togo/8)))*(.91-.26*h.shine+.18*surge)
    # A note is a fresh packet. On held tones the leading edge leaves a longer tail.
    if h.note or f.pad["inject"].pressed or s.drop:
        start = (0.,1.,3.,2.)[int(h.pitch*4)%4]
        v["notes"] = v["notes"][-3:]+[[0.,start,1 if not back else -1,h.pitch]]
    for note in v["notes"]:
        age,at,way,pitch = note
        note[0] += b
        point = at+way*age*(.68+.65*pitch)
        gap = distance(u-point)
        if double and live>.23:
            gap = np.minimum(gap,distance(u+point))
        power = max(0.,1-age/1.08)*s.hero_light*f.knob["voltage"]
        hot = .064+.061*pitch+.022*live
        add(rgb,i,c["arc"],(gap<hot)*front*power*1.3)
        add(rgb,i,c["signal"],(gap<hot+.09+.12*h.held)*front*core*power)
    v["notes"] = [n for n in v["notes"] if n[0]<1.08]
    rgb *= min(1.,.19+4*f.energy)
