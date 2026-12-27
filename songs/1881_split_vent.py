"""From Within. Two silver solder feet feed a sleeved navy capacitor. The liquid
lead buckles its pink seam a note at a time, pushing the scored lid up.
The four cuts fly apart on the drop and the winding spills over the lip.
A kick sends a charge back up through the feet, the break shears off folds
of foil, and the sub widens the coil. On the return it unwinds from both ends."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "From Within", "artist": "Technimatic", "bpm": 174.0, "seconds": 275}
SWATCHES = {"sleeve": "#123eab", "solder": "#b0dafa", "foil": "#ff1476", "edge": "#ffb9de"}
KNOBS = {"winding": Knob(1., .45, 1.75), "pressure": Knob(1., .4, 1.45)}
PADS = {"vent": Pad("fire", "foil"), "charge": Pad("hold", "solder")}


def setup(cube):
    a = Place(cube)
    x, y, z = (cube.xyz / 1.3).T
    # Distance along the winding, measured from the centre of the lid out
    # to all four creases, down the sides and back under the component.
    u = np.minimum(abs(x), abs(z))
    path = np.where(cube.posts | cube.corners, 2-y, np.where(y>0, u, 4-u))
    return dict(score=Score(), lead=Hero("lead",330,735), path=path.astype('f'),
                face=np.where(z>.72, 1., np.where(z<-.72,.43,.68)).astype('f'),
                hand=np.sign(x), y=y, z=z, u=u, side=abs(x)>abs(z),
                post=cube.posts, roof=cube.rails & (y>0), base=cube.rails & (y<0),
                lip=cube.corners & (y>0), cross=cube.diagonals,
                lane=(a.lane-.5).astype('f'), t=0., age=99., turn=0., pitch=.45,
                seam=.45, shot=9., shear=9., sign=1, foil=0., note=9., wind=0.)


def add(rgb, colour, light):
    i = np.flatnonzero(light>.012)
    for j in range(3):
        rgb[i,j] += colour[j]*light[i]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(age=99., shot=9., shear=9., note=9., wind=0., turn=0., foil=0.,
                 pitch=.45, seam=.45, lead=Hero("lead",330,735))
    h = v["lead"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["t"] += b
    if s.drop or f.pad["vent"].pressed:
        v.update(age=0., turn=v["turn"]+1, wind=0., foil=1.)
    v["age"] += b
    age = v["age"]
    burst = np.clip((11-age)/3,0,1)
    go = max(burst,s.drive)
    v["shot"] = 0. if e.kick or s.drop else v["shot"]+b
    v["shear"] = 0. if e.snap else v["shear"]+b
    if e.snap:
        v["sign"] *= -1
    v["note"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.21 and v["note"]>.32):
        v.update(note=0., pitch=h.pitch)
    v["seam"] += (v["pitch"]-v["seam"])*(1-np.exp(-b/.14))
    hit = max(np.exp(-v["note"]/.48), h.level*.75)
    v["foil"] += (float(v["turn"]>0 and (age<10 or (age<240 and s.drive>.42)))-v["foil"])*(1-np.exp(-b/2))
    foil = v["foil"]
    y, u, z, hand, face = (v[k] for k in ("y","u","z","hand","face"))
    press = min(1., (.22+.38*h.held+.54*e.lift+.23*e.rumble)*f.knob["pressure"])
    if f.pad["charge"].held:
        press = 1.
    roll = (s.scene+v["turn"])%4
    slope = .12*np.sin(.38*v["t"])+.12*e.crack*v["sign"]
    height = .94*(v["seam"]-.45)+slope*hand
    if roll==2:
        height *= hand
    gap = abs(y-height)
    # A shrink sleeve with two bare lips. The silver lid domes from
    # its centre, leaving a little more of the scored corners exposed.
    can = v["post"] & (abs(y-.08*press)<.41+.22*press+.11*e.rumble)
    add(rgb,c["sleeve"],can*(gap>.12)*face*(.66+.25*go)*(1-foil)*(z>0))
    lid = (v["roof"] & (u<.48+.25*press) & (z>.7) &
           (y>.85+.09*press*(1-u))) | (v["lip"] & v["cross"] & (z>0))
    add(rgb,c["solder"],lid*(.23+.25*press)*(1-foil))
    feet = v["base"] & (abs(u-.39)<.095+.12*e.rumble) & (z>.72)
    add(rgb,c["solder"],feet*(.38+.40*e.thump))
    path = v["path"]
    # Kick collects the two solder beads and shoots them into the can.
    if v["shot"]<1.4:
        d = path-3.71+2.65*v["shot"]
        pulse = np.clip(1-abs(d)/.32,0,1)
        add(rgb,c["solder"],pulse*face*(.19+.73*go)*(z>.1))
    # Snare tears across the top and down a different pair of creases.
    if v["shear"]<1.15:
        d = path-.23-1.93*v["shear"]
        rip = np.clip((.28-abs(d))*14,0,1)*(hand==v["sign"])
        add(rgb,c["edge"],rip*face*(z>0)*(.18+.76*go)*(1-.48*v["shear"]))
    if foil>.02:
        v["wind"] += b*f.knob["winding"]*(.16+.28*go+.21*e.rumble)
        back = v["turn"]%2==0
        fold = np.minimum(path,4-path) if back else path
        if age>8 and roll==3:
            fold = np.where(hand>0,4-path,path)
        if age>8 and roll==0:
            fold = abs(path-2)
        front = np.clip((1.03+age*1.54-fold)*8,0,1)
        # The light and dark sides of a ribbon appear in alternation.
        phase = (fold*(.89+.25*(roll==2)) + .13*v["lane"] - v["wind"]
                 + (.14+.23*e.crack)*hand*np.sin(v["t"]*.63))
        curl = abs(phase-np.rint(phase))
        width = .084+.052*e.rumble+.04*burst
        band = np.clip((width-curl)*33,0,1)*front*foil*face*((z>-.60) | (v["post"] & (hand==v["sign"])))
        add(rgb,c["foil"],band*(.94+.26*burst))
        add(rgb,c["edge"],band*(curl<.033)*.73)
        add(rgb,c["foil"],v["lip"]*(~v["cross"])*burst*face*(.45+.42*e.thump))
        if age<2.3:
            petal = abs(fold-.87-1.4*age)<.35
            add(rgb,c["edge"],petal*face*.78)
    damp = .25+.75*np.clip(s.togo/8,0,1)
    rgb *= s.light*damp*(1-.23*hit)
    # The exposed seam follows the pitch. A fresh note pries it apart,
    # then it springs back to a single hot wire.
    seam = abs(gap-.22*hit)
    mask = v["post"] & (z>0)
    add(rgb,c["foil"],mask*(seam<.082+.09*press)*(.66+.43*hit)*s.hero_light)
    add(rgb,c["edge"],mask*(seam<.036+.025*hit)*(.31+.64*hit)*s.hero_light)
    rgb *= min(1.,.22+3.4*f.energy)
