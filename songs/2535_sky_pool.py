"""A glass pool hung between two roofs. A black swimmer cuts through turquoise,
throwing a white bow wave on each vocal and blotting out the gold caustics below.
The water goes still, then a cannonball punches a coral lip out of the surface.
The displaced water rocks from tower to tower and pours over the rim. Next time
two craters race together and the overflow falls in sheets on both towers."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Idea of Happiness (What So Not remix)", "artist": "Van She", "bpm": 128.0, "seconds": 367}
SWATCHES = {"water": "#00decc", "glass": "#0077d4", "sun": "#ffbc43",
            "spray": "#cfffee", "lip": "#ff4333"}
KNOBS = {"stroke": Knob(1., .3, 2.), "depth": Knob(1., .45, 1.55)}
PADS = {"bomb": Pad("fire", "lip"), "float": Pad("hold", "water")}


def setup(cube):
    g = Place(cube)
    # Unroll the two lips of the glass. The centre of the long front window is zero.
    x, y, z = (cube.xyz/1.30).T
    u = np.where(z >= abs(x), x, np.where(-z >= abs(x), np.sign(x)*(4-abs(x)), np.sign(x)*(2-z)))
    def deck(mask):
        i = np.flatnonzero(mask)
        return i, u[i], x[i], z[i], g.lane[i].astype(np.float32)
    return dict(score=Score(), hero=Hero("voice", 350, 1020),
                pool=deck(~g.post & (y>0)), plaza=deck(~g.post & (y<0)),
                piers=deck(g.post), down=(1-y[g.post])*.5, y=y, grain=g.grain,
                clock=0., lap=0., stroke=0., note=9., kick=9., snap=9., bomb=99.,
                side=1, bass=0., cap=.5, origin=0., first=0)


def light(rgb, i, tone, power):
    j = np.flatnonzero(power>.01)
    rgb[i[j]] += tone * power[j,None]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(lap=0., stroke=0., note=9., kick=9., snap=9., bomb=99., bass=0., first=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if s.drop or f.pad["bomb"].pressed:
        v.update(bomb=0., first=e.beats, origin=.48*np.sin(v["lap"]))
    if h.note:
        v.update(note=0., stroke=1., cap=h.pitch)
    if e.snap:
        v.update(snap=0., side=-v["side"])
    if e.kick or s.drop:
        v["kick"]=0.
    for name in ("clock","note","kick","snap","bomb"):
        v[name] += dt
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-dt/.14))
    t, b, low = v["clock"], v["bomb"], v["bass"]
    n = e.beats-v["first"]
    twin = s.drops>0 and s.drops%2==0
    flood = min(1.,max(0.,(12-b)/3))
    go = max(s.drive, flood)
    rough = max(flood,s.storm)
    act = (s.scene+s.drops)%4
    glide = (1 if not f.reverse else -1)*f.knob["stroke"]
    carry = v["stroke"]*(1-np.exp(-dt/.22))
    v["stroke"] -= carry
    if not f.freeze and not f.pad["float"].held:
        v["lap"] += glide*(dt*(.021+.16*go)+.21*carry*go)
    swimmer = .84*np.sin(v["lap"])
    stroke = max(h.level, np.exp(-v["note"]/.49))
    rock = np.sin((b if b<30 else t)*np.pi/(2 if act in (1,3) else 4))
    kick = v["kick"]
    slap = v["snap"]
    hold = min(1.,max(.15,s.togo/8))
    alive = min(1.,.20+3*f.energy)

    # A swimmer seen through glass. During the jump its shadow becomes a
    # cavity with a sprung rim, whole at first, then bouncing off the walls.
    i,u,x,z,lane = v["pool"]
    centre = v["origin"]*(1-min(1.,b))+.48*rock*min(1.,b)
    radius = .14+min(1.,b*1.45)*(.28+.16*rock)+.11*low
    hole = np.abs(u-centre)-radius
    if twin:
        hole = np.abs(np.abs(u)-(.87-.69*np.sin(b*1.5)))-.22-.13*low
    d = np.abs(u-swimmer)
    rim = np.abs(hole) if flood>.2 else np.abs(d-.215)
    shadow = hole<0 if flood>.2 else d<.20
    ripple = np.sin(8*u+1.3*np.sin(5*u-t)+lane*2+t*.64)
    reach = 1.06+.29*go+.44*rough+.27*rock*np.sign(u)
    water = (abs(u)<reach) & ~shadow & ((abs(hole)>.15) | (flood<.2))
    light(rgb,i,c["water"], water*(.46+.23*rough+.15*ripple+.12*low))
    light(rgb,i,c["glass"], water*(ripple<.13)*.62)
    light(rgb,i,c["lip"], (abs(hole)<.16)*flood*1.2)
    # Audible strokes throw a pair of curling white crests out from the cap.
    bow = abs(rim-(.055+min(.6,v["note"])*(.35+.52*v["cap"])))
    foam = (bow<.09+.055*h.level) & ~shadow & (abs(u)<2.1)
    cap = (rim<.075) & ~shadow
    hero = (cap*(.55+.45*stroke)+foam*stroke)*((abs(hole)>.14) | (flood<.2))
    # A clap slaps the water against one wall, then breaks back in flakes.
    splash = abs(u*v["side"]-1.18+1.35*slap)<.43
    light(rgb,i,c["spray"], splash*(flood<.2)*(v["grain"][i]<.72)*max(0.,1-1.27*slap)*(.4+.6*go))

    # Thirty empty floors, except where the bass pushes the bottom of the
    # pool down, or a kicked-up bore meets a falling tongue of water.
    j,a,x,z,lane = v["piers"]
    y = v["down"]
    face = np.where(z>0,1.,.12+.21*flood)
    tilt = np.sign(x)*rock if not twin else rock
    depth = (.066+.18*low*go+rough*(.12+.12*tilt)+.04*np.sin(13*lane+t))*f.knob["depth"]
    light(rgb,j,c["water"], (y<depth)*face*(.48+.32*low+.15*flood))
    light(rgb,j,c["glass"], (abs(y-depth)<.048)*face*.88)
    if kick<1.15:
        dy = y-(.93-1.15*kick)
        light(rgb,j,c["sun"], (abs(dy)<.116)*go*face*max(0.,1.22-kick))
    spill = np.sign(x)==np.sign(rock) if not twin else z>0
    curtain = (y-.52*(b if b<32 else t)+.51*lane)
    tongue = np.clip(1-abs(curtain-np.rint(curtain))*4,0,1)
    light(rgb,j,c["lip"], tongue*spill*face*rough*(.32+.68*flood))
    light(rgb,j,c["spray"], (abs(y-(.14+slap**2))<.13)*(x*v["side"]>0)*max(0.,1-slap)*go*face)
    # A rippling net of sunlight on the plaza, torn apart by the kick.
    j,a,x,z,lane = v["plaza"]
    shift = .4*np.sin(.61*t+3*x)+.33*low
    w = a*(1.52+.41*(n//16%2))+shift+lane*.19
    net = abs(w-np.rint(w))<.10+.065*e.air
    dark = abs(a-swimmer-.09*np.sin(t))<.31
    light(rgb,j,c["sun"], net*~dark*(.49+.38*go)*np.where(z>0,1.,.09))
    wave = abs(abs(a)-kick*3.25)<.32+.16*rough
    light(rgb,j,c["glass"], wave*max(0.,1.2-kick)*go*(z>-.2))
    if rough>.6 and b>12:
        # Once the glass settles, the ripples carry a red reflection.
        # First a single inverted swimmer, then a pair peeling apart.
        ghost = abs(abs(a)-abs(swimmer)) if n//8%2 else abs(a+swimmer)
        light(rgb,j,c["lip"], (ghost<.18)*rough*(.5+.48*stroke))
    if flood:
        crest = abs(abs(a)-1.1-.65*rock)<.37
        light(rgb,j,c["lip"], crest*flood*.95)
    rgb *= s.light*hold
    light(rgb,i,c["spray"], hero*s.hero_light*(.58+.42*hold))
    rgb *= alive
