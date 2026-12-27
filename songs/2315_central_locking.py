"""Cars. Steel lock pins sink one by one into the blue windows while
pairs of headlights skid past. Every synth attack changes the angle of
the reflected street lights. At the long synth break the last lock
clunks down, traffic cuts out, and a single porcelain face stares out
through the sealed glass. The windows take up the riff in pairs."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Cars", "artist": "Gary Numan", "bpm": 128.52, "seconds": 237}
SWATCHES = {"glass": "#0034f8", "tint": "#001b92", "chrome": "#5ccfff",
            "driver": "#f5fdff", "traffic": "#ff5310"}
KNOBS = {"traffic": Knob(1,.3,1.9), "travel": Knob(1,.48,1.26)}
PADS = {"lock": Pad("fire","chrome"), "defrost": Pad("hold","driver")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.30).T
    post = np.flatnonzero(cube.posts)
    q = (x[post]>0).astype(int)+2*(z[post]<0)
    floor = np.flatnonzero(cube.rails & (y<0))
    rim = np.flatnonzero(cube.rails & (y>0))
    corners = np.flatnonzero(cube.corners)
    # Horizontal distance round glass, starting at centre of windscreen.
    flat = np.where(abs(x)<abs(z), x*np.sign(z),-z*np.sign(x))
    pane = np.where(abs(x)<abs(z),2*(z<0),1+2*(x<0))
    return dict(score=Score(), lead=Hero("lead",325,910), low=Hero("bass",76,241),
                x=x,y=y,z=z, post=post,q=q, floor=floor,rim=rim,corner=corners,
                flat=flat, pane=pane, outer=(abs(x)+abs(z)>1.84),
                clock=0., road=0., pin=np.zeros(4,np.float32), lock=np.zeros(4,np.float32),
                note=9., pitch=.45, attack=0, kick=9., clap=9., bass=9.,
                weight=0., groove=0, start=0, seal=99., beat=0., tilt=0.)


def paint(rgb,i,c,a):
    lit = np.flatnonzero(a>.01)
    rgb[i[lit]] += a[lit,None]*c


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(lead=Hero("lead",325,910),low=Hero("bass",76,241), seal=99.,
                 kick=9.,clap=9.,bass=9.,note=9.,pitch=.45,start=0,beat=0.,attack=0,groove=0)
        v["pin"].fill(0)
        v["lock"].fill(0)
    h,low = v["lead"],v["low"]
    s = v["score"].follow(f,h)
    b,e = f.dt/s.span,s.ear
    low.hear(f.audio,e,f.dt,s.span)
    v["clock"] += b
    if s.drop:
        v["start"] = e.beats
    n = e.beats-v["start"]
    turn, pair, act = n//8%2,n//16%2,n//32%4
    if s.drop or f.pad["lock"].pressed:
        v['seal'] = 0.
    age = v["seal"]
    v["seal"] += b
    shut = max(0.,min(1.,(12-age)/3))
    drive = max(shut,s.drive)
    inside = max(shut,s.storm if s.drops else 0.)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["beat"] = 0. if e.beat else v["beat"]+b
    v["bass"] += b
    if low.note or (e.kick and v["bass"]>.44):
        v["bass"],v["groove"] = 0.,v["groove"]+1
    v["note"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.115 and v["note"]>.21):
        v.update(attack=v["attack"]+1,pitch=h.pitch,note=0.)
    note = max(np.exp(-v["note"]/.37),h.level*.56)
    v["tilt"] += (v["pitch"]-v["tilt"])*(1-np.exp(-b/.09))
    v["weight"] += (e.rumble-v["weight"])*(1-np.exp(-b/.12))
    bass, kick, clap = v["weight"],v["kick"],v["clap"]
    v["road"] += b*f.knob["traffic"]*(.35+.77*drive+.86*bass)
    # A test of three doors in changing order. In the last build the
    # driver's pin holds out until the other three have sunk.
    order = ((0,2,1,3),(1,3,2,0),(2,1,0,3),(3,0,2,1))[act]
    count = min(3,1+n%32//8)
    if s.togo<16:
        count,order = 3,(1,3,2,0)
    if inside>.57:
        count = 4
    if f.pad["defrost"].held:
        count = 0
    want = np.zeros(4,np.float32)
    want[list(order[:count])] = 1.
    if s.calm>5 and s.togo>16 and not shut:
        want[:] = 0
    v["pin"] += (want-v["pin"])*(1-np.exp(-b/.135))
    v["lock"] += (want-v["lock"])*(1-np.exp(-b/.62))
    i,q = v["post"],v["q"]
    y = v["y"][i]
    front = q<2
    sign = np.where(q%2==0,1.,-1.).astype(np.float32)
    chrome = np.where(front,1.,.37)
    # Snare pops the plungers back out a little. A sliding collar
    # reveals the stem, and blue safety glass follows each plunger.
    head = .61 - v["pin"][q]*.96*f.knob["travel"]+.20*e.crack
    head -= .19*shut*np.sin(5*age)*np.exp(-age)
    dist = y-head
    locked = v["lock"][q]
    shade = (dist>.135)&(dist<.53+.56*inside)&v["outer"][i]&front
    paint(rgb,i,c["tint"],shade*locked*chrome*(.73+.57*bass))
    paint(rgb,i,c["chrome"],(abs(dist)<.084)*chrome*(.57+.42*e.crack))
    paint(rgb,i,c["glass"],(dist<-.095)*(dist>-.32)*front*chrome*(.53+.37*drive))
    # A kick slams the lower door panel up against each latch.
    piston = y+.8-min(1.65,kick*2.7)
    paint(rgb,i,c["glass"],(abs(piston)<.18)*front*drive*chrome*max(0.,1.18-1.4*kick))
    # Four bevelled panes meet at the corner pieces. Clap snaps the
    # chrome trim between the two front corners and their rear mates.
    i = v["corner"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    side = (x>0) ^ (y>0)
    select = side==bool((v["groove"]//2+pair)%2)
    paint(rgb,i,c["glass"],select*(z>0)*(.29+.58*bass)*drive)
    paint(rgb,i,c["chrome"],(~select)*(z>0)*f.cube.diagonals[i]*max(0.,1-2.2*clap)*drive)
    # Bass changes gears under the driver. Broad chevrons recoil
    # from each new attack, then stay indexed to the last one.
    i = v["floor"]
    d,p = v["flat"][i],v["pane"][i]
    offset = (-.51,-.18,.51,.18)[v["groove"]%4]
    recoil = np.exp(-v["bass"]/.31)
    lane = np.where(p==0,1.,.45*((p==1+2*turn)|(p==3-2*turn)&(inside>.6)))
    gear = abs(d-offset*(1-1.8*recoil))
    if pair:
        gear = abs(abs(d)-abs(offset)-.25*recoil)
    paint(rgb,i,c["glass"],(gear<.13+.14*bass)*lane*(.39+.69*drive))
    paint(rgb,i,c["chrome"],(gear<.115)*lane*recoil)
    if inside<.98:
        traffic = np.where(p==0,.96,np.where(p==2,0.,.61))
        direction = -1 if act in (1,2) else 1
        past = (d+2*p-direction*v["road"]+1.35)%2.7
        twin = (past<.15)|((past>.28)&(past<.43))
        paint(rgb,i,c["traffic"],twin*traffic*(1-inside)*(.59+.48*drive))
    i = v["rim"]
    u,p = v["flat"][i],v["pane"][i]
    pane = v["lock"][np.array([0,1,3,2])[p]]
    glare = np.where(p==0,1.,.41*(p==1+2*pair))
    cut = abs(u-((v["road"]*.7+p)%2.5-1.25))
    paint(rgb,i,c["chrome"],(cut<.19)*glare*(1-inside)*(.34+e.air))
    paint(rgb,i,c["tint"],pane*(abs(u)<.67)*(abs(u+.30)>.23)*(p==0)*glare*(.51+.36*drive))
    # Seal runs from each lock round the window. Once inside there
    # are no passing cars, just a figure and blue reflections.
    if inside>.18:
        for ix in (v["rim"],v["floor"]):
            radius = abs(v["flat"][ix])
            pane = v["pane"][ix]
            edge = np.where(pane==0,1.,.66*(pane==1+2*turn))
            roll = .51+.22*np.sin(3.14*age+pane*1.57)
            band = (abs(radius-roll)<.12+.065*shut)
            paint(rgb,ix,c["glass"],band*edge*inside*(.72+.34*shut))
            paint(rgb,ix,c["chrome"],(abs(radius-1+age*1.6)<.15)*edge)
    rgb *= s.light*(.23+.77*min(1.,max(0.,s.togo/8)))
    # Synth line cuts a reflection across the windshield at a new
    # height for every note. It doubles in the sealed car.
    i = v["post"]
    y = v["y"][i]
    slope = sign*(-1 if turn else 1)
    offset = (v["tilt"]-.5)*1.14
    a = offset*slope if pair else offset
    row = (q%2)==(v["attack"]%2)
    line = abs(y-a-.19*slope*np.exp(-v["note"]/.23))
    echo = np.where(row,1.,.06+.62*inside)
    paint(rgb,i,c["chrome"],(line<.165+.088*note)*front*echo*(.29+.82*note)*s.hero_light)
    paint(rgb,i,c["driver"],(line<.071)*front*row*note*s.hero_light)
    i = v["rim"]
    glass = (v["pane"][i]==0)
    driver = abs(v["flat"][i]+.30-.16*np.sin(v["clock"]*.35)*(1-inside))
    rgb[i[glass & (driver<.24)]] *= .08
    paint(rgb,i,c["driver"],(driver<.115)*glass*(.36+.64*inside)*s.hero_light)
    rgb *= min(1.,.16+3.7*f.energy)
