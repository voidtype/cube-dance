"""Coming Home. A marmalade sock keeps asking the folded grey pairs to dance.
Each syllable skips it to another pair. They turn up their cuffs to the clap
and pull their toes away. When the drums stop it dangles by one end.
A matching sock falls from the far top corner at the drop. They wind into
a striped ball, land together by the hearth and spring up on the kick.
The second time they wind the other way, then unroll in a skipping duet.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Coming Home", "artist": "A-Trak, Ferreck Dawn", "bpm": 123.0, "seconds": 190}
SWATCHES = {"wool": "#ffbd16", "heel": "#ff2055", "cream": "#fff0b3",
            "fold": "#9198c2", "shadow": "#6435af", "fire": "#ff4814"}
KNOBS = {"spring": Knob(1,.3,1.6), "stripes": Knob(4,2,7)}
PADS = {"skip": Pad("fire","wool"), "pair up": Pad("toggle","heel")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T.copy()
    side = cube.rails & (abs(z)<abs(x))
    front = np.flatnonzero((z>0) & ~side)
    # The clothesline starts at lower left, runs up the post, then clockwise.
    u,v = x[front],y[front]
    loop = (np.arctan2(u,v)*(2/np.pi)+1.5).astype(np.float32)%4
    seam = (abs(u)+abs(v)-1.52)*.11
    # Each fold uses two strips of the corner and turns back into the cube.
    pair = np.flatnonzero((z>0) | side)
    a = np.where(side,1-z,np.where(cube.posts,1-abs(y),1-abs(x)))
    which = np.where(x<0,y>0,3-(y>0).astype(int)).astype(int)
    low = np.flatnonzero((y<0) & (cube.rails | cube.corners))
    return dict(score=Score(),hero=Hero("voice",305,940),front=front,loop=loop,seam=seam,
                pair=pair,fold=a[pair],which=which[pair],
                trim=cube.diagonals[pair],light=np.where(z[pair]>0,1.,.45).astype(np.float32),
                low=low,along=np.where(side,z,x)[low],under=z[low]>0,
                path=np.flatnonzero(side & (y>0)),x=x,z=z,age=9.,kick=9.,snap=9.,
                place=.32,goal=.32,tick=0.,start=0,foot=0,step=0,roll=0.,answer=0)


def knit(rgb, i, c, mask):
    j = np.flatnonzero(mask>.01)
    rgb[i[j]] += c*mask[j,None]


def render(f,rgb):
    w,c = f.state,f.colour
    if f.discontinuity:
        w.update(age=9.,kick=9.,snap=9.,start=0,step=0,place=.32,goal=.32,roll=0.,
                 tick=0.,hero=Hero("voice",305,940))
    h = w["hero"]
    s = w["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    w["tick"] += b
    w["age"] += b
    w["snap"] += b
    w["kick"] += b
    if e.kick or s.drop:
        w["kick"] = 0.
        w["foot"] ^= 1
    if e.snap:
        w.update(snap=0.,answer=(w["answer"]+1)%4)
    if s.drop:
        w.update(start=e.beats,roll=0.,age=0.)
    n = e.beats-w["start"]
    t, k, slap = w["tick"], w["kick"], w["snap"]
    other = s.drops%2==0 and s.drops>0
    turn = -1 if n//8%2 else 1
    go = max(s.drive, min(1.,max(0.,10-s.since)))
    landing = min(1.,max(0.,(11-s.since)/3))
    rest = min(1.,s.calm/7)
    wind = max(0.,min(1.,1-s.togo/12))
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else t%1
    hat = min(1.,3*e.air)*max(0.,1-abs(phase-.51)*4.6)
    if h.note or f.pad["skip"].pressed:
        w["roll"] += .32*turn
        # Try a neighbour. Some pairs turn it away half way through a hop.
        w["step"] += 1
        move = (1.,-.44,1.44,.54,-.54,1.)[w["step"]%6]
        w.update(age=0.,goal=w["goal"]+move*turn)
    w["place"] += (w["goal"]-w["place"])*(1-np.exp(-b/.19))
    age = w["age"]
    hop = np.sin(np.pi*min(1.,age/.76))
    spring = f.knob["spring"]
    beat = np.sin(np.pi*min(1.,k/.94))**2
    w["roll"] += b*(.54+2.65*e.rumble+1.5*e.thump)*turn
    # Four pairs fold over the line. The clap flicks a cuff inside out,
    # the bass stretches both feet, the hat catches the ribbing.
    i, d, j = w["pair"],w["fold"],w["which"]
    even = (j%2 == (n//4)%2)
    flick = np.clip(1-slap*1.45,0,1)*((j-w["answer"])%2==0)
    reach = .34+.18*even*go+.18*e.rumble+.36*flick
    tip = d-.8*reach
    shadow = (d<reach) & (d>.19) & (abs(tip)>.065) & even
    layer = (.18+.44*go+.19*landing)*w["light"]*(1-.63*wind)*(even | (flick>.22) | (landing>.2))
    knit(rgb,i,c["shadow"], shadow*layer)
    knit(rgb,i,c["fold"], ((abs(tip)<.059) | ((d<.17)&w["trim"]))*layer*(.73+.54*flick))
    knit(rgb,i,c["cream"], (abs(d-reach)<.08)*(hat*.33+.57*flick)*w["light"])
    # A crumpled rug underneath, kicked up from each end in turn.
    i, u = w["low"],w["along"]
    home = 1 if other else -1
    foot = (1 if w["foot"] else -1) if n//16%2 else home
    crease = abs(u-foot*(.82-1.64*min(1.,k*1.4)))
    tuft = abs(np.sin(9*u+w["roll"]))>.5
    knit(rgb,i,c["heel"], (crease<.32)*(.24+.68*go)*max(0.,1-k)*w["under"])
    knit(rgb,i,c["fire"], (abs(u)<.15+.46*e.rumble)*tuft*(.21+.6*go)*np.where(w["under"],1.,.09))
    # One bright end at the back, then the whole twin comes over the top.
    i = w["path"]
    flight = w["z"][i]+.9-2.2*min(1.,s.since)
    knit(rgb,i,c["wool"], (abs(flight)<.49)*(w["x"][i]*home<0)*max(0.,1.3-s.since))
    knit(rgb,i,c["heel"], (np.cos(11*w["z"][i]+t)>0)*landing*.72)
    rgb *= s.light*(1-.28*h.shine)*(1-.73*wind)

    # Knit a toe, contrasting heel, rings and a turned-over cuff. The seam
    # slips across the separate rods of the truss when it rolls into a ball.
    i, loop = w["front"],w["loop"]
    def sock(at, length, face, rolled, power):
        gap = loop-at
        gap -= 4*np.rint(gap*.25)
        u = gap*face/length
        rgb[i[abs(u)<.62]] *= .09
        show = np.flatnonzero(abs(u)<.5)
        a = u[show]+.5
        bands = (a*f.knob["stripes"]+rolled*(w["roll"]+w["seam"][show]*5))
        bands -= np.floor(bands)
        stripe = np.where((bands<.42)[:,None],c["heel"],c["wool"])
        stripe[(a<.105)|(a>.88)] = c["cream"]
        stripe[(a>.69)&(a<.78)] = c["fire"]
        stripe[(a>.79)&(a<.86)] = 0.
        rgb[i[show]] = stripe*(power*s.hero_light*(1-.49*wind))
    glow = .75+.21*h.level+.22*np.exp(-age/.32)
    seek = w["place"]+.23*hop*spring*turn
    hang = 1-.39*rest+.09*np.sin(.71*t)
    seek += (hang-seek+4*round((seek-hang)/4))*rest
    paired = (s.drops and s.storm>.54) or f.pad["pair up"].active
    target = 3. if other else 0.
    if not paired:
        sock(seek, .69+.18*h.level+.19*hop,turn,0.,glow)
    elif s.since<4:
        p = min(1.,s.since/4)
        p = p*p*(3-2*p)
        sock(target-home*1.27*(1-p),.87,1,0.,1.)
        sock(target+home*1.73*(1-p),.88,-1,0.,1.)
    else:
        duet = (s.scene+int(other))%3==1 and s.since>12
        base = target-home*(.13+spring*beat*(.38+.58*e.rumble)+.29*hop)
        if n//8%2:
            base += home*(.5+.46*np.sin(np.pi*t/4))
        if duet:
            sock(base,.66,1,0.,glow)
            sock(3-base,.66,-1,0.,glow)
        else:
            sock(base,.77+.24*landing+.23*e.thump+.16*hop,turn,1.,glow)
    rgb *= min(1.,.19+3*f.energy)
