"""Drunk Fairy. A lime point with two fluttering wings hiccups backwards on
each lead note and lunges too far on the next. She draws a lilac square with a
fifth side, a circle with a dent and an upside down star. At the drop the wand
fires backwards into the frame. The spells go hot pink and stagger off, first
one at a time, then inside out, finally two turning against each other."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Drunk Fairy", "artist": "Teddy Killerz", "bpm": 127.0, "seconds": 332}
SWATCHES = {"gin": "#a8ff03", "spark": "#edffb6", "spell": "#bc68ff",
            "curse": "#ff008b", "shadow": "#7405de"}
KNOBS = {"wobble": Knob(1,.15,1.75), "wings": Knob(1,.55,1.8)}
PADS = {"hiccup": Pad("fire","gin"), "misfire": Pad("fire","curse")}
TAU = 2*np.pi


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.30).T
    theta = np.arctan2(y,x)
    front = np.flatnonzero(z>.79)
    # A spell is a solid extruded through the frame. Offset the rear end
    # so its damaged edge is visible along the beams going away from us.
    radius = np.hypot(x,y)+.105*(1-z)*np.sin(3*theta+.9)
    # Cache one revolution of each outline. A step is under 3 mm even
    # out at the corners, smaller than the spacing of the lights.
    circle = np.arange(4096,dtype=np.float32)*(TAU/4096)
    contours = [edge(circle,k).astype(np.float32) for k in range(3)]
    return dict(contours=contours,hero=Hero("lead",290,795), score=Score(), front=front,
                theta=theta, angle=(theta-.30*(1-z))*(4096/TAU), radius=radius,
                side_angle=(theta-.30*(1-z))[abs(z)<.77],
                radial=np.cos(2*(theta-.30*(1-z))), tangent=np.sin(2*(theta-.30*(1-z))),
                z=z, depth=np.clip(.46+.66*z,.055,1).astype(np.float32),
                dust=g.grain, lane=g.lane.astype(np.float32), side=np.flatnonzero(abs(z)<.77),
                clock=0., turn=0., fairy=2.4, leap=0., way=1, count=0, age=9.,
                kick=9., crack=9., blast=20., origin=0., impact=0., low=0., first=0, swing=0.)


def put(rgb, col, p, idx=None):
    j = np.flatnonzero(p>.008)
    rgb[j if idx is None else idx[j]] += col*p[j,None]


def edge(theta, shape):
    if shape==0:
        # Distance to one of five straight sides in the rotating plane.
        return 1.02/np.cos((theta+np.pi/5)%(TAU/5)-np.pi/5)
    if shape==1:
        return 1.13-.35*np.maximum(0.,np.cos(theta))**8+.07*np.sin(3*theta)
    return 1.08+.215*np.cos(5*theta+.5*np.pi)


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("lead",290,795),clock=0.,turn=0.,fairy=2.4,leap=0.,way=1,count=0,
                 age=9.,kick=9.,crack=9.,blast=20.,low=0.,first=0,swing=0.)
    h = a["hero"]
    s = a["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    a["clock"] += b
    t = a["clock"]
    a["low"] += (e.rumble-a["low"])*(1-np.exp(-b/.16))
    a["kick"] = 0. if e.kick or s.drop else a["kick"]+b
    a["age"] += b
    a["crack"] += b
    a["blast"] += b
    if s.drop or f.pad["misfire"].pressed:
        a.update(blast=0.,origin=a["fairy"],way=-a["way"],leap=1.65)
        if s.drop:
            a["first"] = e.beats
    n = e.beats-a["first"]
    shape = (n//32+s.drops)%3
    mirror = n//8%2
    split = n//16%2
    rush = min(1.,max(0.,(10-a["blast"])/2))
    go = max(s.drive,rush)
    wild = max(s.storm if s.drops else 0.,rush)
    wobble = f.knob["wobble"]
    # One stumble per clear note, including changes inside a legato phrase.
    if h.note or (h.on and abs(h.pitch-a.get("pitch",.5))>.19 and a["age"]>.27) or f.pad["hiccup"].pressed:
        a["age"] = 0.
        a["pitch"] = h.pitch
        a["count"] += 1
        if a["count"]%5 in (0,2) or f.pad["hiccup"].pressed:
            a["way"] *= -1
        a["leap"] = .48+.81*h.pitch
        a["fairy"] -= a["way"]*.18*wobble
    if e.snap or s.drop:
        a.update(crack=0.,impact=a["fairy"])
        a["swing"] += (-1 if mirror else 1)*.43
    lurch = a["leap"]*(1-np.exp(-b/.19))
    a["leap"] -= lurch
    a["fairy"] = (a["fairy"]+a["way"]*(lurch + b*(.16+.31*go+.12*np.sin(t*3))))%TAU
    stumble = a["swing"]*(1-np.exp(-b/.21))
    a["swing"] -= stumble
    a["turn"] += stumble + b*(.10+.34*go+.37*wild)*(-1 if split else 1)
    bass,th,depth = a["low"],a["angle"],a["depth"]
    kick = np.exp(-a["kick"]/.30)
    roll = a["turn"]+.31*np.sin(1.23*t)*wobble
    # The kick over-inflates the spell. The bass pulls two opposite sides
    # apart, pivoting ninety degrees every eight beats.
    q = th-roll*(4096/TAU)
    lean = mirror*np.pi+.6*t
    bulge = (.09+.12*bass)*(a["radial"]*np.cos(lean)-a["tangent"]*np.sin(lean))
    outline = a["contours"][shape][q.astype(np.int32)&4095]
    dist = a["radius"]-outline-bulge-.175*kick+.04
    if s.drops==2 and wild>.55:
        dist = 2*a["radius"]-2.17-dist
    width = .034+.032*go+.024*wild
    band = np.clip((width-abs(dist))*45+.5,0,1)
    hot = np.clip((.029-abs(dist+.021))*52,0,1)
    light = (.40+.37*go+.31*rush)*depth
    # One incomplete stroke in the introduction. Leave the broken end
    # hanging in the dark until the bass can push it round the bend.
    if not s.drops and t<16:
        light = light*(np.cos(q*(TAU/4096))>.34-.084*t)
    paint = c["spell"]*(1-wild)+c["curse"]*wild
    put(rgb,paint,band*light)
    put(rgb,c["spell"],hot*light*(.29+.44*kick))
    # The slipped edge of a second spell, loose inside the first.
    if s.drops>=3 and wild>.5:
        reverse = (th+roll*(4096/TAU)).astype(np.int32)&4095
        off = a["radius"]-a["contours"][(shape+1)%3][reverse]+.04
        put(rgb,c["shadow"],(abs(off)<.065)*(1-band)*depth*.79)
    # Gin sloshes from the front to the rear of the wand on the low end.
    i = a["side"]
    z = a["z"][i]
    cork = np.abs(z-.37*np.sin(t*1.57+a["side_angle"])-.28*kick)
    put(rgb,c["shadow"],(cork<.088+.22*bass)*(.23+.64*go),i)
    put(rgb,c["spell"],(abs(cork-.37)<.060)*e.air*go,i)
    # A snap showers the frame both ways from the exact point of impact.
    if a["crack"]<1.55:
        gap = abs(a["theta"]-((a["impact"]+np.pi)%TAU-np.pi))
        gap = np.minimum(gap, TAU-gap)
        tail = 2.48*a["crack"]-gap
        dust = (tail>0)&(tail<.66)&(a["dust"]>.38)
        put(rgb,c["spell"],(dust*.67+(abs(tail)<.116)*.91)*depth*(.34+.66*go))
    if a["blast"]<6:
        # Firework going the wrong way, breaking into sparks down the four
        # depth rails, then ricocheting back onto the front in forked tongues.
        r = a["blast"]
        gap = abs(a["theta"]-((a["origin"]+np.pi)%TAU-np.pi))
        gap = np.minimum(gap, TAU-gap)
        lag = r*2.05-gap-.77*(1-a["z"])
        if r>3:
            lag = (r-3)*1.84-(np.pi-gap)-.72*(1+a["z"])
        put(rgb,c["curse"],(abs(lag)<.45)*(.55+.43*depth))
        put(rgb,c["gin"],(abs(lag)<.21)*(.3+.7*(a["dust"]>.54)))
    rgb *= s.light*min(1.,.19+.81*s.togo/8)*(1-.18*h.shine)

    # The tiny fairy stays in front. A pair of beating wings around a white
    # pin, a crooked tail of pixie dust and a short black gap around her.
    i = a["front"]
    d = ((a["theta"][i]-a["fairy"]+np.pi)%TAU-np.pi)*a["way"]
    note = max(h.level,np.exp(-a["age"]/.32))
    size = (.081+.061*note)*f.knob["wings"]
    wing = abs(abs(d)-size*(1.7+.65*np.sin(t*13+4*a["lane"][i])))
    tail = np.clip(1+d/(.53+.44*note),0,1)*(d<0)*(a["dust"][i]>.48)
    rgb[i[abs(d)<size*3.25]] *= .13
    put(rgb,c["gin"],((abs(d)<size)*1.2+(wing<size*.55)*.83+tail*.78)*s.hero_light,i)
    put(rgb,c["spark"],(abs(d)<.043)*(.58+.49*note)*s.hero_light,i)
    rgb *= min(1.,.25+3*f.energy)
