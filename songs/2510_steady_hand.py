"""Smooth Operator plays the steady hand game. A copper wire bends between
the inner and outer chords of the front truss. Each syllable nudges a hollow
gold loop along it. The sub bows the wire and a near miss rings it blue.
The lights on the wire cut out at the hairpin. The loop races around it,
slips off the end and coasts into the dark. Later two loops pass each other."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Smooth Operator", "artist": "The Good Son (Afterfab)", "bpm": 127.0, "seconds": 197}
SWATCHES = {"copper": "#f05416", "gold": "#ffbc05", "glint": "#fff9aa",
            "arc": "#008fff", "coil": "#1039dd"}
KNOBS = {"glide": Knob(1,.4,1.8), "clearance": Knob(1,.6,1.6)}
PADS = {"short circuit": Pad("fire","arc"), "twin loop": Pad("hold","gold")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Four edges of continuous wire. Spread each corner over a short bend.
    i = np.flatnonzero((z>.73)&(cube.corners|cube.posts|(abs(x)<.76)))
    a,d = x[i],y[i]
    angle = (np.arctan2(a,d)*2/np.pi)%4
    outward = np.maximum(abs(a),abs(d))>.91
    front = z[i]>.92
    edge = np.flatnonzero(cube.rails & (abs(x)>.76))
    return dict(score=Score(), hero=Hero("voice",320,945), face=i,
                u=angle.astype(np.float32), outside=outward, front=front, lace=cube.diagonals[i],
                leads=edge, length=(.77-z[edge])/.77, upper=y[edge]>0, right=x[edge]>0,
                bend=0., head=2., delta=0., vowel=5., pitch=.5, touch=9., source=0.,
                kick=9., beat=0, lap=0, low=0., travel=0.)


def paint(rgb,i,tone,mask):
    j = np.flatnonzero(mask>.015)
    rgb[i[j]] += tone*mask[j,None]


def gap(u,point):
    return abs((u-point+2)%4-2)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(head=2., delta=0., vowel=5., kick=9., touch=9., lap=0, beat=0,
                 hero=Hero("voice",320,945), low=0., travel=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["kick"] = 0. if e.kick else v["kick"]+b
    if s.drop:
        v.update(beat=e.beats, delta=0., kick=0., lap=s.drops, travel=0.)
        if f.track and f.track.phrase:
            v["lap"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
        v["head"] = (2.45,.55,1.5,3.5)[(v["lap"]-1)%4]
    n = e.beats-v["beat"]
    mirror, double = n//8%2, n//16%2
    act = (s.scene+v["lap"])%3
    hot = max(0.,min(1.,(10-s.since)/2))
    go = max(s.drive,hot)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.09))
    low = v["low"]
    v["vowel"] += b
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.20 and v["vowel"]>.27):
        v.update(vowel=0.,pitch=h.pitch)
        v["delta"] += .11+.22*h.pitch
    accent = max(np.exp(-v["vowel"]/.37),.72*h.level)
    v["touch"] += b
    if e.snap or f.pad["short circuit"].pressed:
        v.update(touch=0., source=v["head"])
    # On the first two beats the hand throws the loop around the hairpin.
    # After release it coasts to a stop, then the voice takes over again.
    way = (-1 if (mirror ^ (v["lap"]%2) ^ f.reverse) else 1)
    ds = 0 if f.freeze else b*f.knob["glide"]
    push = v["delta"]*(1-np.exp(-ds/.115))
    v["delta"] -= push
    rush = max(0.,1-s.since/3.4)
    speed = .044+.19*go+.14*low*go+1.76*rush
    v["head"] = (v["head"]+way*(speed*ds+push))%4
    v["travel"] += ds*(.16+.26*low)*way
    v["bend"] += ds*(.5+go+1.6*low)
    i,u = v["face"],v["u"]
    out,front,lace = v["outside"],v["front"],v["lace"]
    # The wire crosses between rods at the peaks of its bends. Clamp it to
    # one rod in the break and kick a pair of waves out of the lower socket.
    bend = np.sin(np.pi*(2+act)*u+.78*v["bend"]+.68*np.sin(np.pi*u))
    bend += .72*(low-.5)+.37*e.thump
    live = ((bend>0)==out)&~lace
    current = (.38+.28*go+.20*low)*(1-rush)*(.65+.35*front)
    wire = live*(front | (abs(bend)<.39+.29*go) | (go>.5 and double==1))
    pulse = gap(u,2 if act!=2 else 0)
    k = v["kick"]
    shock = abs(pulse-2.16*k)
    impact = np.clip((.24+.08*low-shock)*12,0,1)*max(0.,1-k)*go*.76
    # The snare sends a blue vibration along the metal in both directions.
    t = v["touch"]
    blue = abs(gap(u,v["source"])-2.65*t)
    buzz = max(0.,1-t/.89)
    echo = np.clip((.36-blue)*9,0,1)*buzz*(.24+.5*go)
    # Reflected paths on the second and fourth hairpins.
    twin = f.pad["twin loop"].held or (go>.5 and (double or (v["lap"] in (2,4) and s.storm>.5)))
    d = gap(u,v["head"])
    if twin:
        other = (v["head"]+2 if v["lap"]==4 or act==0 else 1-v["head"])
        d = np.minimum(d,gap(u,other))
    radius = (.123+.074*accent+.041*hot)*f.knob["clearance"]
    free = d>radius+.119
    paint(rgb,i,c["copper"], wire*current*free)
    paint(rgb,i,c["copper"], impact*free)
    paint(rgb,i,c["glint"], (shock<.054)*impact*free*.57)
    paint(rgb,i,c["arc"], echo*free)
    # The cut wire leaves a narrow live blue trail behind the loop.
    behind = ((v["head"]-u)*way)%4
    arc = np.clip(1-behind/(.60+1.34*hot+.31*low),0,1)
    paint(rgb,i,c["coil"], arc*free*(~live|lace)*go*(.69+.8*hot))
    paint(rgb,i,c["arc"], arc*free*front*hot*.64)
    # Four feed leads, two lower ones pushed out by the sub. The two
    # upper ones carry a short train of insulators on the offbeat.
    j,q,upper = v["leads"],v["length"],v["upper"]
    choose = v["right"]==bool(mirror)
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else k%1
    hat = min(1.,e.air*4)*max(0.,1-5*abs(phase-.5))
    plug = abs(q-(.19+.74*low+.24*e.thump))
    paint(rgb,j,c["copper"], (~upper)*(plug<.24+.18*low)*go*(.53+.44*low))
    paint(rgb,j,c["arc"], (upper==choose)*(abs(q-2.4*t)<.4)*buzz*go)
    cuts = abs(np.sin(7*q-4*v["travel"]))>.78
    paint(rgb,j,c["glint"], upper*cuts*hat*go)
    # The free loop slides off the hairpin onto the two top leads.
    slip = s.since-1.75
    if 0 < slip < 2.5:
        off = abs(q-1.94*(1-(1-slip/2.5)**2))
        paint(rgb,j,c["gold"], upper*(abs(off-.19)<.105)*(1-slip/2.5))
    paint(rgb,j,c["coil"], (abs(q-1.05)<.76)*cuts*hot*(.6+.32*choose))
    dim = .21+.79*max(0.,min(1.,s.togo/8))
    rgb *= s.light*dim*(1-.21*accent)
    # A gold annulus with a real gap around the conductor, even at corners.
    rim = abs(d-radius)
    ring = np.clip((.087+.025*accent+.026*hot-rim)*35,0,1)
    power = (.72+.27*accent+.11*hot)*s.hero_light
    paint(rgb,i,c["gold"], ring*power)
    paint(rgb,i,c["glint"], (rim<.044)*ring*power*(.25+.48*accent))
    # Limit the total light where the two loops and the vibration meet.
    np.minimum(rgb,1.,out=rgb)
    rgb *= min(1.,.29+3*f.energy)*min(1., (.158+.032*hot)/max(.001,float(rgb.max(axis=1).mean())))
