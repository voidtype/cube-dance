"""Südwind. A far slate ridge seen through a window. Every gust brings
another sharp violet fold forward. Hot air spills down one flank on the
kick, the snare slams the shutters and the plucked notes pick out individual
summits. On the drop the mountains press against the glass, black teeth
cut from a yellow sky. A cold raindrop takes the view away again.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Südwind", "artist": "Daniel Bortz", "bpm": 126.0, "seconds": 390}
SWATCHES = {"sun":"#ffbf09","heat":"#ff5400","slate":"#493384","crag":"#6421fb",
            "snow":"#fff1ac","rain":"#689eff"}
KNOBS = {"altitude":Knob(1,.55,1.38), "wind":Knob(1,.25,2.1)}
PADS = {"gust":Pad("fire","sun"), "rain":Pad("fire","rain")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    front = np.flatnonzero((z>.70)&(cube.posts|cube.corners|(abs(x)<abs(z))))
    depth = np.flatnonzero(cube.rails&(abs(x)>=abs(z)))
    rear = np.flatnonzero((z<-.70)&(cube.posts|cube.corners|(abs(x)<abs(z))))
    i = front
    return dict(score=Score(),hero=Hero("lead",325,1100),front=i,x=x[i],y=y[i],z=z[i],
                high=y[i]>.79,low=y[i]<-.79,post=cube.posts[i],outer=cube.diagonals[i],
                rock=x[i]+.32*(z[i]-.9)+.19*(y[i]-.9),
                side=depth,d=z[depth],peak=y[depth]>0,west=x[depth]<0,
                rear=rear,back=y[rear],flat=x[rear],clock=0.,wind=0.,thrust=0.,
                snare=9.,kick=9.,rain=99.,gust=99.,last=None,note=9.,summit=0.,focus=1.,
                step=0,start=0,lowpass=0.,hill=0.,returning=False)


def peak(u):
    return 1-2*abs(u-np.rint(u))


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",325,1100),snare=9.,kick=9.,rain=99.,gust=99.,
                 last=None,note=9.,step=0,start=0,lowpass=0.,hill=0.,thrust=0.,returning=False)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    name = f.track.phrase.name if f.track and f.track.phrase else ""
    if name != v["last"]:
        if name=="Outro":
            v["rain"] = 0.
        v["returning"] = v["last"]=="Verse 3" and name=="Verse 2"
        v["last"] = name
    v["rain"] += b
    v["gust"] += b
    if f.pad["rain"].pressed:
        v["rain"] = 0.
    if f.pad["gust"].pressed or (v["returning"] and e.kick):
        v.update(gust=0.,returning=False)
    if s.drop:
        v.update(start=e.beats,gust=0.,hill=1.,wind=0.,rain=99.)
    n = e.beats-v["start"]
    act = (n//32+s.drops)%4
    invert = n//16%2
    hand = 1-2*(n//8%2)
    impact = min(1.,max(0.,(12-s.since)/4))
    burst = min(1.,max(0.,(5-v["gust"])/3))
    rain = v["rain"]
    clear = max(0.,min(1.,(11-rain)/6)) if name!="Outro" else 1.
    go = max(s.drive,impact,burst)
    v["clock"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snare"] = 0. if e.snap else v["snare"]+b
    k,r = v["kick"],v["snare"]
    v["lowpass"] += (e.rumble-v["lowpass"])*(1-np.exp(-b/.12))
    low = v["lowpass"]
    v["note"] += b
    if h.note or (h.on and abs(v["summit"]-h.pitch)>.17 and v["note"]>.32):
        v.update(summit=h.pitch,note=0.,step=v["step"]+1)
        v["focus"] = hand if v["step"]%3 else -hand
        v["thrust"] += .092
    # Nearer by discrete foothills every eight beats, farther away in
    # the still air. The foreground slips faster than the far mountain.
    goal = .22+.12*(n//8%4)+.25*go+.18*s.storm
    if s.calm>5:
        goal = .26+.11*np.sin(.18*v["clock"])
    v["hill"] += (goal-v["hill"])*(1-np.exp(-b/2.7))
    size = max(.16,max(v["hill"],impact,burst)*f.knob["altitude"]*(1-.79*clear))
    push = v["thrust"]*(1-np.exp(-b/.28))
    v["thrust"] -= push
    v["wind"] += hand*f.knob["wind"]*(push+b*(.021+.045*go+.13*burst))
    wind = v["wind"]
    i,x,y = v["front"],v["x"],v["y"]
    image = np.zeros((3,len(i)),np.float32)
    def paint(col,value):
        for j in range(3):
            image[j] += col[j]*value

    # Project crags on the frame itself. Changes of depth across the
    # truss reveal little discontinuities in the silhouette.
    u = v["rock"]*(1 if act!=2 else 1.42)
    if invert:
        u = abs(u)+.13*x
    fold = peak(1.59*u+wind)*.72+peak(4.27*u-.47*wind)*.28
    slope = peak(.81*u+.33*wind+.2)
    horizon = -.89+size*(.61+1.24*fold+.21*slope)+.23*low
    gap = y-horizon
    # The near side is in shadow. Leave a black fissure under the sunlit lip.
    lower = gap+.31+.26*slope
    lip = (gap>-.12)&(gap<.12+.11*low)&v["post"]
    band = (lower<.07)&(lower>-.31-.12*go)&v["post"]
    paint(c["crag"],band*(.52+.44*go))
    paint(c["sun"],lip*(.54+.28*low+.14*impact))
    # A burnt slit of sky. At full altitude sharp triangular bites cut
    # through the top rail as the peaks pass the window.
    tooth = peak((2.66-.92*size)*u+wind*.8)
    # Only a wedge of sky can be seen through the shutters at first.
    aperture = (x*hand<.16+.46*low) | (tooth>.89) | (impact>.1)
    sky = v["high"] & aperture & (tooth+.89*(y-.9)>.68-.37*impact-.11*burst)
    paint(c["sun"],sky*(.44+.28*go+.27*impact))
    paint(c["heat"],v["high"]*aperture*(abs(tooth-.69)<.085)*(.35+.44*go)*(1-impact))
    # Bass heaves the foothills apart from the centre. The clap shuts
    # both shutters, one reaching the latch just ahead of the other.
    foot = abs(x-.16*np.sin(wind))-.64*low
    paint(c["crag"],v["low"]*(abs(foot)<.12+.085*go)*(.55+.43*low))
    seal = abs(x)-.94+min(1.,r*2.1)+.14*y*hand
    paint(c["heat"],(v["high"]|v["low"])*(abs(seal)<.155)*max(0.,1.14-r)*(.33+.67*go))
    # The downhill wind rolls on to the far slopes a fraction late.
    flank = (x*hand<0)
    roll = y-.86+2.12*min(1.,k*1.28)-.45*flank+.26*(slope-.5)
    paint(c["heat"],v["post"]*(abs(roll)<.265)*max(0.,1.18-k)*(.34+.66*go)*(1-.7*impact))
    if impact:
        # The nearest ridge covers the sill and overhangs both lower corners.
        toothline = peak(2.9*x+wind+.41*(y+1))
        paint(c["crag"],v["low"]*(toothline>.38)*impact*.90)
        paint(c["sun"],v["low"]*(abs(toothline-.36)<.05)*impact*.57)
    if impact or burst:
        front = (y+.37*x+2*v["gust"])%1.52
        paint(c["crag"],v["post"]*(front<.59)*max(impact,burst)*.83)
    # Parallax on the side beams. Hats pick out the teeth of the far ridge.
    j,d = v["side"],v["d"]
    ridge = peak(1.42*d+.33*wind+.27*v["west"])
    reach = d<-.42+1.38*size
    pulse = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else k%1
    hat = min(1.,e.air*3)*max(0.,1-abs(pulse-.5)*5)
    top = v["peak"]
    cut = (ridge>.70)&reach
    rgb[j] += c["slate"]*(cut*(.52+.48*go))[:,None]
    rgb[j] += c["sun"]*(top*(ridge<.20)*(.14+.61*hat+.7*impact))[:,None]
    rgb[j] += c["heat"]*((abs(d+1-2.3*k)<.31)*(~top)*go)[:,None]
    j = v["rear"]
    faint = abs(v["back"]+.98-.38*peak(v["flat"]*5+wind*.18))
    rgb[j] += c["slate"]*((faint<.059)*(.36+.24*go))[:,None]
    rgb[j] += c["heat"]*((abs(v["back"]-.88+2.3*k)<.16)*(abs(v["flat"])>.79)*go*.49)[:,None]
    shade = s.light*(.19+.81*min(1.,max(0.,s.togo/9)))*(1-.29*h.shine)*(1-.71*clear)
    rgb *= shade
    image *= shade
    # A single peak catches the light on each pluck. It leaves a snow
    # cap on the jamb and a second glint directly above on the sky line.
    p = v["note"]
    rise = -.61+1.16*v["summit"]+.26*(1-np.exp(-p/.26))
    cap = abs(y-rise-.29*(fold-.5))
    glint = abs(x-v["focus"]*(.77-.62*v["summit"]))
    call = max(h.level,np.exp(-p/.61))
    lit = s.hero_light*(.36+.64*min(1.,max(0.,s.togo/5)))*(1-.89*clear)
    paint(c["snow"],v["post"]*(x*v["focus"]>0)*(cap<.16+.09*call)*(.39+.73*call)*lit)
    paint(c["snow"],v["high"]*(glint<.16)*call*lit)
    if clear:
        fall = y-.9+.46*rain**2
        paint(c["rain"],v["post"]*(x>0)*(abs(fall)<.22)*clear)
        ripple = abs(x-.84)+.15*(y+1)-max(0.,rain-2)*.57
        paint(c["rain"],v["low"]*(abs(ripple)<.17)*clear)
        paint(c["rain"],v["high"]*(tooth>.72)*clear*.35)
    # Only the upper glazing catches the stray light on the cross braces.
    image[:,v["outer"]] *= .09+.91*impact
    rgb[i] += image.T
    rgb *= .38+.62*min(1.,3.5*f.energy)
