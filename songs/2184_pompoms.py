"""Yeah Yeah. A pair of raspberry wool rings wind in opposite directions.
Each call gathers another wrap and pulls a white knot round to the front.
A snare snips off a length across the lintel. At the drop the rings burst
into pompoms. They punch left, right, together, then shed their cut ends.
The second burst starts inverted, with the two fists trading heights."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "9427902_Yeah_Yeah_Chocolate_Puma_Remix", "artist": "", "bpm": 126.0, "seconds": 291}
SWATCHES = {"wool": "#ff0058", "berry": "#bc0038", "silk": "#ffebea", "fray": "#ff5587"}
KNOBS = {"loft": Knob(1, .55, 1.5), "wind": Knob(1, .3, 2.4)}
PADS = {"snip": Pad("fire", "silk"), "shake": Pad("hold", "wool")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    # Two square bobbins. Zero is halfway up the post closest to the dancers.
    u = np.where(cube.posts, np.where(z>0,y,4-y), np.where(y>0,2-z,z-2))
    hoops = []
    for side in (-1,1):
        i = np.flatnonzero((x*side>0) & (cube.posts | cube.corners | (cube.rails & (abs(x)>abs(z)))))
        hoops.append((i,u[i],g.lane[i].astype(np.float32),g.grain[i],y[i],z[i]))
    bars = np.flatnonzero(cube.rails & (abs(x)<abs(z)))
    return dict(hero=Hero("voice",310,980), score=Score(), hoops=hoops,
                bars=bars, x=x[bars], top=y[bars]>0, face=z[bars]>0,
                spin=0., turns=0, call=9., cut=99., slap=9., kick=9., hand=0,
                wind=0., push=0., tick=0., base=0, bass=0.)


def dye(rgb,i,tone,amount):
    for j in range(3):
        rgb[i,j] += tone[j]*amount


def render(f,rgb):
    v,c,k = f.state,f.colour,f.knob
    if f.discontinuity:
        v.update(hero=Hero("voice",310,980), turns=0, call=9., cut=99., slap=9., kick=9.,
                 wind=0., push=0., base=0, bass=0., spin=0., hand=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(base=e.beats,turns=0,hand=0)
    n = e.beats-v["base"]
    v["tick"] += b
    v["cut"] = 0. if s.drop or f.pad["snip"].pressed else v["cut"]+b
    v["slap"] = 0. if e.snap else v["slap"]+b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["call"] += b
    if h.note or (h.on and v["call"]>.32 and abs(h.pitch-v.get("pitch",0.))>.22):
        v.update(call=0.,turns=v["turns"]+1,pitch=h.pitch,push=v["push"]+.61)
    if e.kick:
        v["hand"] = (v["hand"]+1)%4
    tug = v["push"]*(1-np.exp(-b/.14))
    v["push"] -= tug
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.14))
    bass = v["bass"]
    cut = v["cut"]
    burst = np.clip((11-cut)/3,0,1)
    go = max(burst,s.drive)
    loose = cut < 10 or (s.storm>.57 and s.drops and s.calm<4) or f.pad["shake"].held
    v["spin"] += (b*(.16+.44*go+.46*bass)+tug)*k["wind"]*(-1 if f.reverse else 1)
    v["wind"] += (min(1.,v["turns"]/9)-v["wind"])*(1-np.exp(-b/.32))
    voice = max(h.level,.98*np.exp(-v["call"]/.52))
    second = s.drops>0 and s.drops%2==0
    act = (s.scene+second)%3
    lift = .22+.78*min(1.,max(0.,s.togo/8))
    # Front cross-ties. Kick pulls two knots apart along the lower thread.
    i,x = v["bars"],v["x"]
    top,face = v["top"],v["face"]
    dx = abs(x)
    foot = abs(dx-.83*min(1.,v["kick"]*1.52))
    boot = (~top)*(foot<.19)*max(0.,1-v["kick"]*.94)
    scissor = abs(dx-(.84-1.43*v["slap"])) if n//8%2 else abs(dx-1.43*v["slap"])
    snip = top*(scissor<.16)*max(0.,1-v["slap"])
    yarn = abs(np.sin(6*x+v["spin"]*np.where(top,1.,-1.)))<.12+.25*bass
    dye(rgb,i,c["berry"],yarn*(.17+.58*go)*face*(~top | (n//8%2==1)))
    dye(rgb,i,c["wool"],boot*go*(.5+.65*face))
    dye(rgb,i,c["silk"],snip*(.09+.84*face)*(.28+.72*go))
    if cut < 2:
        tie = abs(dx-.81*min(1.,cut))<.26
        dye(rgb,i,c["fray"],tie*min(1.,2-cut)*(.4+.6*face))
    for j,(idx,u,lane,grain,y,z) in enumerate(v["hoops"]):
        sign = 1-2*j
        front = z>.66
        twist = sign*v["spin"]*(-1 if n//16%2 else 1)
        width = (.094+.053*go+.070*v["wind"]+.028*bass)*k["loft"]
        strand = 2.7*u+twist+.63*lane
        wraps = abs(strand-np.rint(strand))<.50*width
        # A wrap gathers at the front of each reel, then leaps on the next call.
        selected = (v["turns"]%2==j)
        anchor = sign*.54*np.sin(.62*v["tick"])+.48*(h.pitch-.5)
        if loose:
            # The impulse is followed by a short recoil, then a longer fall.
            both = (v["hand"]==0 or n//8%2 or f.pad["shake"].held)
            up = both or (v["hand"]%2==j)
            t = min(1.,v["kick"])
            arc = 4*t*(1-t)
            anchor = -.62+1.49*arc if up else -.49+.23*arc
            if act==1:
                anchor *= sign
            elif act==2:
                anchor = .83*np.cos(1.57*v["tick"]+j*np.pi)+.17*arc
            if cut<1:
                anchor = (1 if not second else sign)*(.84-1.54*cut**2)
            if f.pad["shake"].held:
                anchor = sign*.85*np.sin(v["tick"]*5.5)
            reach = (.36+.21*bass+.10*voice+.16*burst)*k["loft"]
            # Each loose end gets its own length and a lighter tip.
            r = abs(u-anchor)
            fringe = reach*(.54+.54*lane+.17*np.sin(19*lane+6*v["tick"])+.27*grain)
            body = r<fringe
            tips = body & (r>fringe-.15)
            dye(rgb,idx,c["wool"],body*(.54+.33*go+.15*burst))
            dye(rgb,idx,c["fray"],tips*(.54+.44*e.crack))
            # Cut ends still tumbling around the sides.
            dye(rgb,idx,c["berry"],wraps*(r>fringe+.3)*(.39+.34*go)*(z>-.8+.12*np.sin(twist)))
            if cut<3 or n//8%2:
                off = abs(abs(u)-(.85+cut*1.19 if cut<3 else 1.6+e.crack))
                dye(rgb,idx,c["fray"],(off<.23+.13*lane)*(.6+.25*burst))
        else:
            shade = (.36+.64*front)*(.54+.46*go)
            dye(rgb,idx,c["wool"],wraps*shade)
            rim = abs(u-anchor)<.14+.17*bass+.09*e.thump
            dye(rgb,idx,c["berry"],rim*(~wraps)*(.36+.53*go))
            dye(rgb,idx,c["fray"],(abs(u+sign*(.9-1.7*min(v["kick"],1)))<.22)*e.thump*go)
        knot = abs(u-anchor)<(.09+.19*voice if selected else .06+.05*voice)
        dye(rgb,idx,c["silk"],knot*(.32+.78*voice)*(1 if selected else .55))
    rgb *= (.25+.75*min(1.,f.energy*3.5))*lift*s.light
