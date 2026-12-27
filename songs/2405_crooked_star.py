"""Perfect Imperfections. Six silver dendrites seen end on. One grows a crooked
rose tip and bends a little further with every repetition of the low lead.
Kicks send frost through the glass, claps chip off pairs of barbs. In the quiet
the six needles hang suspended. At the drop they all inherit the flaw, and the
new star spins free. Its next reflection turns against it, petal by petal."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Perfect Imperfections", "artist": "Maya Jane Coles", "bpm": 123.0, "seconds": 393}
SWATCHES = {"silver": "#a6daff", "frost": "#377eca", "rose": "#ff2566", "ice": "#fff6ff"}
KNOBS = {"bend": Knob(1., 0., 1.65), "facets": Knob(1., .45, 1.45)}
PADS = {"fracture": Pad("fire","rose"), "counterturn": Pad("toggle","silver")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    long = cube.rails & (abs(x)>abs(z))
    # Along each spoke, stagger the inner and outer truss chords to make forks.
    faces = []
    for sign in (1,-1):
        i = np.flatnonzero(~long & (sign*z>0))
        if sign < 0:
            i = i[(z[i]<-.965) | cube.diagonals[i]]
        bearing = np.arctan2(y[i],x[i])*(3/np.pi)
        inner = np.clip((.985-abs(z[i]))*9,0,1)
        faces.append((i,bearing,inner,cube.diagonals[i]))
    return dict(hero=Hero("lead",292,520), score=Score(), faces=faces,
                through=np.flatnonzero(long), depth=.5*(1-z[long]), pair=x[long]*y[long]>0,
                time=0., kick=9., chip=9., note=9., free=99., turn=0., push=0.,
                arm=1, curl=1., low=0., first=0, opened=0.)


def coat(rgb,i,colour,amount):
    for j in range(3):
        rgb[i,j] += colour[j]*amount


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",292,520),time=0.,kick=9.,chip=9.,note=9.,free=99.,
                 turn=0.,push=0.,arm=1,curl=1.,low=0.,first=0,opened=0.,mirror=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["chip"] = 0. if e.snap else v["chip"]+b
    v["note"] += b
    v["free"] += b
    if s.drop or f.pad["fracture"].pressed:
        v.update(free=0.,first=e.beats,turn=.5,push=0.,opened=1.)
    n = e.beats-v["first"]
    phase = (s.scene+s.drops)%4
    flip = (-1 if (n//16%2) ^ f.pad["counterturn"].active else 1)
    freed = v["free"]
    breakaway = np.clip((11-freed)/3,0,1)
    hard = max(breakaway,s.drive)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.13))
    low = v["low"]
    if h.note:
        # An attack selects the bent point. A repeated pitch steps to its neighbour.
        arm = int(5.99*h.pitch)
        v["arm"] = (arm+flip)%6 if arm==v["arm"] else arm
        v.update(note=0.,curl=.6+.6*h.pitch)
        v["push"] += flip*(.075+.09*hard)
    v["opened"] += (float(s.storm>.62)-v["opened"])*(1-np.exp(-b/2.))
    spread = max(v["opened"],breakaway)
    spin = flip*(.027+hard*(.058+.045*(n//8%2))+.14*spread)
    if freed<2:
        spin = flip*(1-freed*.4)*.85
    step = v["push"]*(1-np.exp(-b/.14))
    v["push"] -= step
    v["turn"] += b*spin+step
    k,snap,t = v["kick"],v["chip"],v["time"]
    voice = max(h.level,np.exp(-v["note"]/.44))
    # A kick drives an arrow of ice from the face into the four depth rails.
    # The bass leaves a second crystal growing back towards it from halfway.
    z,i = v["depth"],v["through"]
    if s.drops%2==0 and s.drops:
        z = abs(2*z-1)
    side = v["pair"] == bool(n//8%2)
    trail = 1.65*k-z
    spear = (trail>-.08)*np.clip(1-trail/.34,0,1)*max(0.,1-k)
    frost = (abs(z-.59)<.043+.087*low)*(.36+.32*low)
    coat(rgb,i,c["frost"],(frost*(side | (spread>.6))+.55*spear)*hard)
    coat(rgb,i,c["silver"],spear*hard*(.27+.45*side))
    coat(rgb,i,c["rose"],(abs(z-1.35*snap)<.12)*max(0.,1-snap)*hard*(~side))
    # The rear is a blue reflection. Only the audience sees the rose core.
    for back,(idx,a,inner,lace) in enumerate(v["faces"]):
        if back and hard<.24:
            continue
        turn = v["turn"]
        if back:
            turn = (.5-turn if phase in (0,2) else turn+.5)
        q = a-turn
        branch = np.rint(q)
        d = q-branch
        own = (branch%6==v["arm"])
        opposite = (abs(branch-v["arm"])%6==3)
        copied = spread
        if s.drops%2==0 and freed<6:
            copied = ((branch-v["arm"])%6 < 1+freed*2.6)
        if phase==3 and freed>8:
            copied = copied*(branch%2==n//4%2)
        crooked = np.maximum(own,copied)
        # The crooked branch changes direction halfway down. Its companions
        # stay straight until they snap to the same angle on the downbeat.
        bend = (.114+.136*voice*v["curl"])*f.knob["bend"]
        elbow = d-flip*crooked*bend*(inner-.22)
        r = abs(elbow)
        width = (.051+.037*hard+.025*low+.029*breakaway)*f.knob["facets"]
        stem = np.clip((width-r)*54,0,1)
        # Every other spoke draws in. The ice then grows from the outer
        # chord back into the centre as the bass pushes the branches apart.
        short = (branch%2==n//8%2) & ~own & (freed>8)
        stem *= 1-.73*short*inner
        length = .144+.064*low+.041*hard+.055*e.thump
        barb = abs(r-(length-.10*inner))
        twin = np.clip((.032+.020*hard+.020*breakaway-barb)*65,0,1)
        twin *= (inner<.42) & (~short | (phase==1))
        if back:
            coat(rgb,idx,c["frost"],(stem*.51)*hard)
            continue
        chips = (abs(abs(d)-(.14+.74*snap))<.044)*max(0.,1-snap*1.95)*hard
        # In the build, withdraw the five silver arms leaving the bent one.
        hold = np.clip(s.togo/8,0,1)
        body = (.46+.24*hard+.19*breakaway)*(.20+.80*hold)
        pink = np.maximum(own,spread*(.60+.39*inner))
        tip = own*(r<width+.038+.052*voice)
        cut = (1-.88*tip)
        coat(rgb,idx,c["silver"],(stem+.74*twin)*body*cut*(1-.78*pink))
        coat(rgb,idx,c["rose"],(stem+1.03*twin)*body*pink+tip*(.59+.43*voice))
        coat(rgb,idx,c["ice"],chips*.55*(inner>.4) + own*(r<.057)*voice + opposite*lace*e.air*.45)
        if freed<8:
            coat(rgb,idx,c["rose"],lace*breakaway*(.65+.25*e.thump))
            coat(rgb,idx,c["ice"],(r<.064)*breakaway*.62)
    rgb *= min(1.,.18+f.energy*3)*s.light*(.38+.62*np.clip(s.togo/8,0,1))
