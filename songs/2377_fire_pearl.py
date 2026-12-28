"""Fuego. A cold oyster with a live coal inside. The snare twists a knife
between two fluted valves and each growl shows a little more of the hot lip.
The hinge breaks on the drop. The lid skitters off down the depth rails
and a white pearl rolls around the front, leaving a trail of burning nacre.
The next shell opens from the other end and the pearl splits into twins.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Fuego", "artist": "KOAN Sound, Asa", "bpm": 125.0, "seconds": 245}
SWATCHES = {"shell": "#43746a", "brine": "#00eda1", "steel": "#b9fada",
            "pearl": "#fffbaa", "coal": "#ff4002"}
KNOBS = {"pry": Knob(1,.4,1.6), "roll": Knob(1,.3,1.9)}
PADS = {"crack": Pad("fire","coal"), "twins": Pad("toggle","pearl")}


def setup(cube):
    g = Place(cube)
    x,y,z = g.x,g.y,g.z
    # Distance along each valve from its hinge to the far lip, in edge lengths.
    a,b = abs(x),abs(y)
    arc = np.where(a>b, np.where(x<0,b,4-b),2+x)*.5
    half = np.sign(y)
    face = (z>.76) & (cube.posts | (abs(x)<abs(z)) | cube.corners)
    back = (z<-.76) & (cube.posts | (abs(x)<abs(z)) | cube.corners)
    rim = np.flatnonzero(face|back)
    rails = np.flatnonzero(~(face|back))
    return dict(score=Score(),hero=Hero("bass",52,245),rim=rim,
                arc=arc[rim],half=half[rim],front=face[rim],
                grain=g.grain[rim], ribs=g.lane[rim].astype('f'),
                rails=rails,depth=(1-z[rails])*.5,top=y[rails]>0,right=x[rails]>0,
                age=99.,time=0.,spin=0.,start=0,roll=0.,tap=8.,kick=8.,
                bite=0.,notch=0,cut=1.,swing=0.,note=8.,sense=1)


def paint(rgb,i,tone,amount):
    j = np.flatnonzero(amount>.01)
    rgb[i[j]] += tone*amount[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",52,245),age=99.,time=0.,spin=0.,start=0,
                 roll=0.,tap=8.,kick=8.,bite=0.,notch=0,cut=1.,swing=0.,note=8.,sense=1)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,d = s.ear,f.dt/s.span
    v["time"] += d
    v["age"] += d
    v["note"] += d
    if s.drop or f.pad["crack"].pressed:
        v.update(age=0.,roll=0.,spin=1.,start=e.beats,kick=0.,sense=1)
    age,t = v["age"],v["time"]
    n = e.beats-v["start"]
    act = s.scene%3
    blast = min(1.,max(0.,(10-age)/2))
    go = max(s.drive,blast)
    opened = max(blast,min(1.,s.storm*1.45)*go if s.drops and age<128 else 0.)
    pull = min(1.,max(0.,1-s.togo/8))
    mirror = s.drops>0 and s.drops%2==0
    pair = f.pad["twins"].active or (mirror and opened>.5)
    live = min(1.,.25+3.5*f.energy)
    v["kick"] = 0. if e.kick else v["kick"]+d
    v["tap"] += d
    if e.snap:
        v["notch"] = (v["notch"]+1)%8
        v["tap"] = 0.
        v["cut"] = (1.85,1.57,1.13,1.36,.94,.73,.39,.08)[v["notch"]]
        if act==1 and n%4<2:
            v["sense"] *= -1
    v["bite"] += (v["cut"]-v["bite"])*(1-np.exp(-d/.104))
    v["spin"] *= np.exp(-d/.34)
    if h.note or (h.on and abs(h.pitch-v["swing"])>.17 and v["note"]>.26):
        v.update(spin=1.,swing=h.pitch,note=0.)
    push = v["spin"]
    low = min(1.,.55*h.level+.65*e.rumble)
    speed = .28+.44*low+.77*push+.22*e.thump
    v["roll"] += d*speed*f.knob["roll"]*v["sense"]
    i = v["rim"]
    a = 2-v["arc"] if mirror else v["arc"]
    side = v["half"]
    behind = ~v["front"]
    arc = a*side
    k,r = v["kick"],v["tap"]
    # The grooves get closer as the shell clamps down. The exposed lip
    # withdraws from the knife on each backbeat.
    pry = (.08+.23*e.crack+.17*low+.13*push)*f.knob["pry"]
    tilt = .17*np.sin(.67*t)+.21*np.sin(.31*t)*side
    grooves = (a+tilt+.09*v["ribs"]+.16*side*pry)*(3 if n//16%2 else 4)
    tooth = abs(grooves-np.rint(grooves))
    lid = (side>0) if act!=2 else (side<0)
    loss = np.clip(age*1.5-a*.42,0,1)*opened
    width = .21+.072*go+.045*e.thump
    shell = (tooth<width)*(a<1.92-pry*.6)*(1-loss*lid*.91)
    shell *= np.where(behind,.36+.23*go,.9)
    paint(rgb,i,c["shell"],shell*(.39+.58*v["grain"]+.44*low))
    paint(rgb,i,c["brine"],shell*(tooth<.074)*(.53+.43*go))
    # The kick knocks on the lower valve from hinge to tip.
    if k<.9:
        at = 2.62*k if n//8%2==0 else 2-2.62*k
        knock = abs(a-at)
        paint(rgb,i,c["brine"],(knock<.36)*(~lid)*go*(1-.59*behind))
        paint(rgb,i,c["steel"],(knock<.105)*(~lid)*go*.78)
    # A steel knife, a dark bolster and a worn handle, twisting from one lip to the other.
    aim = v["bite"]*(1-pull)+.11*pull
    tilt = 1 if v["notch"]%2 else -1
    blade = (a-aim+.21*min(1.,r*3))*tilt
    edge = np.where(side==tilt,.34,.09+.19*e.crack)
    metal = ((blade>-.16)&(blade<edge))|((blade<-.22)&(blade>-.37))
    steel = metal*v["front"]*(.51+.54*e.crack)*(1-.71*opened)
    paint(rgb,i,c["steel"],steel)
    paint(rgb,i,c["coal"],(a>2-pry)*v["front"]*(.36+.57*low+.52*push)*(1-.6*opened))
    # Kick travels under the shell. A snap flicks brine out along the upper struts.
    j,z = v["rails"],v["depth"]
    top = v["top"]
    ripple = abs(z-.22-.45*low+.16*np.sin(2.1*t+v["right"]*2))
    paint(rgb,j,c["brine"],(~top)*(ripple<.14+.08*go)*(.38+.55*go))
    if r<.8:
        paint(rgb,j,c["steel"],top*(abs(z-1.43*r)<.19)*(.33+.47*go))
    if age<2:
        lid_off = abs(z-.88*age)
        paint(rgb,j,c["brine"],top*(lid_off<.39)*1.12)
        paint(rgb,j,c["pearl"],top*(lid_off<.105)*.95)
    rgb *= (1-.24*push)*s.light*(1-.74*pull)
    # The pearl starts at the hinge. Bass attacks impart momentum. In the
    # break it comes to rest, rocking just inside the still glowing lip.
    limit = 2. if pair else 4.
    pos = v["roll"] if opened>.35 else 1.91-.32*np.sin(.83*t)-.28*low
    if opened>.35 and act==2:
        pos = 1.84*np.sin(pos)
    q = (pos-arc)*v["sense"]
    q -= limit*np.floor((q+.38)/limit)
    size = .088+.064*push+.058*low+.078*blast
    coal = (.22+.40*low+.31*blast)*opened
    tail = np.clip(1-(q-size)/(.17+coal),0,1)*(q>size)
    glass = (abs(q)<size)
    light = (.53+.48*opened+.35*push+.27*blast)*s.hero_light
    paint(rgb,i,c["coal"],tail*light*(1-.71*behind))
    paint(rgb,i,c["pearl"],glass*light*v["front"]*1.22)
    if opened>.2:
        echo = abs(a-(1+.81*np.sin(v["roll"]*1.57)))
        paint(rgb,i,c["brine"],lid*(echo<.42+.22*blast)*opened*(1-.42*behind))
        paint(rgb,i,c["coal"],behind*(abs(q)<size+.09)*opened*.8)
    rgb *= live
