"""Turn Over. A Bessemer converter in red and black on two huge bearings.
Bass rocks the armoured belly, kicks pump the air rams. A high pip plunges
a pale lance down its throat. In the break the lance hangs above the coals.
At the drop the whole barrel tips upside down and pours flame over its lips.
The next barrel turns against it. Later they lock mouth to mouth and buck."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Turn Over", "artist": "Boris Brejcha", "bpm": 125.0, "seconds": 531}
SWATCHES = {"iron": "#b40905", "fire": "#ff1903", "jet": "#ff4930", "lance": "#ffccc0"}
KNOBS = {"tilt": Knob(1., .15, 1.55), "blast": Knob(1., .35, 1.6)}
PADS = {"invert": Pad("fire","fire"), "oxygen": Pad("hold","lance")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    j = np.flatnonzero(cube.rails & (abs(x)>abs(z)))
    i = np.flatnonzero(cube.posts | cube.corners | (abs(x)<=abs(z)))
    # Turn on square bearings. Zero is bottom dead centre.
    a,b = x[i],y[i]
    scale = np.maximum(abs(a),abs(b))
    ring = np.where(abs(b)>abs(a),np.where(b<0,a/scale,4-a/scale),
                    np.sign(a)*(2+b/scale)).astype(np.float32)
    return dict(score=Score(), hero=Hero("lead",325,770), i=i, j=j, ring=ring, rear=z[i]<0,
                teeth=np.sign(x[j]*y[j]), depth=z[j], scale=scale, grit=cube.rng.random(i.size).astype(np.float32),
                start=0, turn=0., load=0., kick=8., snare=8., tilt=0., pitch=.5,
                tap=8., tick=0., swing=0., slot=-1, count=0, pour=99., stage=0, hand=1)


def edge(d,w):
    return np.clip(.5+25*(w-abs(d)),0,1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",325,770), start=0, turn=0., load=0., kick=8., snare=8.,
                 tilt=0., pitch=.5, tap=8., tick=0., swing=0., slot=-1, count=0,
                 pour=99., stage=0, hand=1)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["tick"] += b
    if s.drop:
        v.update(start=e.beats, stage=s.drops, turn=0., tilt=0., count=0)
        if f.track and f.track.phrase:
            v["stage"] = max(1,sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                             for k,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.25*s.span))
    n = e.beats-v["start"]
    mode = (s.scene+max(0,v["stage"]-1))%4
    way = (1-2*(n//8%2))*(-1 if f.reverse else 1)
    flood = min(1.,max(0.,(11-s.since)/3))
    go = max(s.drive,flood)
    build = min(1.,max(0.,1-s.togo/12))
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snare"] = 0. if e.snap or s.drop else v["snare"]+b
    v["pour"] += b
    v["tap"] += b
    if h.note or (h.on and v["tap"]>.22 and abs(h.pitch-v["pitch"])>.14):
        v.update(tap=0., pitch=h.pitch, hand=-v["hand"])
    strike = max(np.exp(-v["tap"]/.37),.77*h.level,float(f.pad["oxygen"].held))
    if e.kick:
        v["count"] += 1
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else v["kick"]%1
    # The low notes catch a pawl between kicks. The next kick releases it.
    slot = int(phase*4)
    if slot!=v["slot"]:
        v["slot"] = slot
        if not slot:
            v["swing"] *= -.45
        elif e.rumble>.17:
            v["swing"] = (slot*.24+.35)*e.rumble*way*(-1)**(v["count"]//2)
    v["load"] += (e.rumble-v["load"])*(1-np.exp(-b/.11))
    low = v["load"]
    v["tilt"] += (v["swing"]-v["tilt"])*(1-np.exp(-b/.12))
    flip = e.beat and n and n%(4 if mode==3 else 8)==0 and go>.55 and v["stage"]
    if s.drop or f.pad["invert"].pressed or flip:
        v["pour"] = 0.
        v["turn"] += 4*way*(-1 if mode==1 else 1)
    a = v["pour"]
    # A heavy half turn. It goes past the stop, then falls back on it.
    angle = v["turn"]-4*way*(-1 if mode==1 else 1)*np.exp(-2.9*a)*np.cos(3.15*a)
    roll = (v["tilt"]*go*1.35+.38*np.sin(v["tick"]*.31))*(1-build)*f.knob["tilt"]
    pour = max(0.,1-a/3.6)
    i,j = v["i"],v["j"]
    # Four pistons, two working and two returning. White hat ticks between teeth.
    d = v["depth"]*v["teeth"]*way
    if n//16%2:
        d = abs(d)*2-1
    k = v["kick"]
    piston = .87-1.7*min(1., k*2.15)**2
    ram = edge(d-piston,.23+.095*low)*max(0.,1-k)
    rack = d*(2+mode%2)+.45*v["tilt"]
    teeth = edge(rack-np.rint(rack),.092)
    hat = max(0.,1-abs(phase-.52)*5.8)*min(1.,3.1*e.air)
    rgb[j] += c["iron"]*(teeth*(.11+.68*go))[:,None]
    rgb[j] += c["fire"]*(ram*(.25+.98*go))[:,None]
    rgb[j] += c["lance"]*(teeth*hat*go*.82)[:,None]
    rgb *= s.light*(1-.82*build)
    rear = v["rear"]
    counter = mode in (1,3) or v["stage"]>=5
    axis = angle+roll
    back = -axis+2 if counter else axis+roll*(-1 if mode==2 else .4)
    u = v["ring"]-np.where(rear,back,axis).astype(np.float32)
    u -= 8*np.rint(u/8)
    r = abs(u)
    mouth = 4-r
    # A solid belly with two iron hoops. Backbeat peels both hoops off together.
    width = .48+.36*low+.16*flood
    belly = edge(r,width)
    stave = (v["scale"]>.91) | (r<width*.53) | (flood>.3)
    weight = np.where(rear, (.34 if counter else .12)*go+.24*flood, 1.).astype(np.float32)
    weight[rear & (u*way>0)] = 0.
    hoop = edge(r-width-.52,.081+.04*go)
    plate = belly*stave*(.57+.28*go+.19*flood)
    hot = edge(r-width+.09,.09+.065*e.thump)*(.6+.34*go)
    hit = v["snare"]
    sparks = edge(r-width-.22-2.65*hit,.13+.08*go)*max(0.,1-.89*hit)
    hot = np.maximum(hot,sparks*(.34+.92*go)*(go>.29))
    # Bright jet curls around the mouth and pours down the outside of the vessel.
    reach = (.27+.29*low*go+.29*strike+.17*flood+(u*way>0)*1.6*pour)*f.knob["blast"]
    flow = np.clip((reach-mouth+.26*(v["grit"]-.5))*6,0,1)
    ash = .42+.58*(v["grit"]>.43+.16*np.sin(mouth*13-5*v["tick"]))
    lip = edge(mouth-1.35,.105+.04*flood)
    fire = np.maximum(flow*ash*(.45+.49*go+.25*pour),lip*(.10+.81*go))
    # Pitch picks the insertion depth. Each pip drives a new lance from the other lip.
    point = v["hand"]*(.21+.88*v["pitch"])*(.4+.6*strike)
    tip = edge(np.sign(u)*mouth-point,.118+.14*strike)
    lance = tip*(.51+.64*strike)*s.hero_light*weight
    power = s.light*weight*(1-.84*build)*(1-.13*h.shine)
    iron = np.maximum(plate,hoop*(.48+.5*go))*power
    flame = hot*power
    jet = fire*power
    for j in range(3):
        rgb[i,j] = c["iron"][j]*iron+c["fire"][j]*flame+c["jet"][j]*jet+c["lance"][j]*lance
    rgb *= min(1.,.14+3*f.energy)
