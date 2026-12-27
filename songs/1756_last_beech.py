"""Bittersweet Goodbye. A single copper leaf twists on a silver beech bough.
Each syllable turns its gilded underside to us. The snare bends the bough
and the kick throws sap up from roots that fork with the bass. For eight
beats at the drop the wind stops and the leaf rocks down to the ground.
A lime bud opens at the broken stem. The next fall splits like a reflection
and the two leaves skate together across the floor, then fly apart again."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Bittersweet Goodbye - Lens Remix", "artist": "Issey Cross, Lens",
        "bpm": 174.0, "seconds": 201}
SWATCHES = {"bark": "#747598", "silver": "#b3c2dc", "copper": "#ff5409",
            "vein": "#ffdc83", "root": "#ce2805", "bud": "#b2f338"}
KNOBS = {"flutter": Knob(1., .15, 2.), "leaf": Knob(1., .65, 1.55)}
PADS = {"let go": Pad("fire", "copper"), "twin": Pad("toggle", "bud")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz / 1.30).T
    front = z > .78
    roof = (y > .79) & ~g.post
    soil = (y < -.79) & ~g.post
    # A leaf can cross the foot of a post without a cut in its motion.
    arcs = []
    for side in (1,-1):
        i = np.flatnonzero(front & (((x*side>.8) & (y<.92)) | soil))
        d = np.where(soil[i], 3-side*x[i], 1-y[i])
        arcs.append((i,d, np.sign(x[i]*side+z[i]-1.85)))
    crown = np.flatnonzero(roof)
    field = np.flatnonzero((soil | g.post | ((y<0)&g.corner)) &
                           (front | (g.lane<.48)) & ~(front & g.post & (x>0) & (y>-.30)))
    reach = np.where(soil, np.minimum(abs(x),abs(z)), 2+y)
    return dict(score=Score(), hero=Hero("voice",360,1030), g=g, arcs=arcs,
                limb=(front & (y>.94) & (z>.93))[crown], crown=crown, bough=(x+1.03-z)[crown], field=field, d=reach[field],
                split=np.where(abs(x)+abs(z)>1.85,1.,-1.).astype('f')[field],
                tip=[g.gaps[:,i]*2.6 for i in (7,3)], front=front,
                age=99., time=0., yaw=0., impulse=0., kick=9., gust=9., side=1,
                sung=9., pitch=.5, turn=0, fall=0, bass=0.)


def add(rgb,i,colour,strength):
    rgb[i] += colour*strength[:,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",360,1030),age=99.,fall=0,kick=9.,gust=9.,
                 impulse=0.,sung=9.,turn=0,bass=0.)
    h,g = v["hero"],v["g"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    t = v["time"]
    v["age"] += b
    if s.drop or f.pad["let go"].pressed:
        v.update(age=0.,fall=v["fall"]+1,impulse=0.)
        if s.drop and f.track and f.track.phrase:
            v["fall"] = max(1,sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                                  for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.08))
    a = v["age"]
    pair = f.pad["twin"].active or (v["fall"]>0 and v["fall"]%2==0)
    burst = min(1.,max(0.,(11-a)/2))
    go = max(s.drive,burst)
    alive = min(1.,.27+f.energy*3)
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["gust"] += b
    if e.snap:
        v.update(gust=0.,side=-v["side"])
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.23))
    low = min(1.,v["bass"])
    v["sung"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.21 and v["sung"]>.34):
        v.update(sung=0.,pitch=h.pitch,turn=v["turn"]+1,impulse=2.7)
    voice = max(np.exp(-v["sung"]/.55),.7*h.level)
    twist = v["impulse"]*(1-np.exp(-b/.24))
    v["impulse"] -= twist
    v["yaw"] += (b*(.31+.42*go)+twist)*f.knob["flutter"]
    yaw = v["yaw"]
    wind = (1-burst)*(.16+.84*go)
    act = s.scene%3
    # Silver branches fork along separate rods. A crack runs from one
    # end of the canopy to the other, catching on the cross-lacing.
    i,d = v["crown"],v["bough"]
    front = v["front"][i]
    twig = g.lane[i] < (.16+.11*go+.19*burst)
    tip = 1.98-min(1.,t/10)*1.98
    bark = (twig | v["limb"]) & (d>tip) & (front | ((d<2.6)&(go>.45)))
    add(rgb,i,c["bark"],bark*(.72+.2*low)*np.where(front,1.,.49))
    travel = d*v["side"] if act!=2 else abs(d)*1.7-1
    gap = abs(travel+1.25-v["gust"]*3.2)
    add(rgb,i,c["silver"],np.clip((.68-gap)*6,0,1)*wind*(.35+.6*front))
    # Roots have a dark cleft between forks. On a kick a pair of
    # copper fronts runs from the ground all the way into the crown.
    i,d = v["field"],v["d"]
    depth = np.where(v["front"][i],1.,.50)
    fork = d+.13*v["split"]+.11*np.sin(2*t+g.x[i]*3)
    end = .61+low*(.86+.41*go)+.24*burst
    roots = (fork<end) & (fork>.22) & ((fork<.78) | (fork>1.02))
    add(rgb,i,c["root"],roots*depth*(.25+.49*go+.35*low))
    k = v["kick"]
    sap = fork-(.65+2.85*k)
    add(rgb,i,c["copper"],np.clip((.35-abs(sap))*6,0,1)*go*depth)
    # The root system lifts old leaves in the loud parts, in alternating
    # eddies. During the fall they all show their undersides together.
    rake = 2.87*d+.88*g.x[i]+g.z[i]*1.3
    v["drift"] = v.get("drift",0.) + (1. if e.beats//8%2 else -1.)*b*(1 if act==1 else .61)
    drift = rake + v["drift"]
    fleck = np.sin(drift*2+.48*v["split"])
    mask = (fleck>.59) & (d>1.05) & ((g.z[i]<0) | (g.x[i]<0) | (burst>.5))
    add(rgb,i,c["root"],mask*go*(.41+.54*burst+.22*low))
    if burst:
        add(rgb,i,c["vein"],(fleck>.88)*(d>1.05)*burst*.58)
    build = .19+.81*min(1.,max(0.,s.togo/8))
    rgb *= alive*s.light*build*(1-.25*voice+.36*burst)

    # Leaf with a pale midrib and three pairs of veins. The two sides
    # of the truss turn over at slightly different points in the swing.
    falling = a<8
    grounded = 8<=a<16
    held = .49+.1*np.sin(yaw)+.17*v["pitch"]+.11*e.crack
    if falling:
        centre = .56+1.57*a/8+.20*np.sin(np.pi*a*.75)
    elif grounded:
        centre = 2.13+.83*(1-np.cos((a-8)*np.pi/4))*(.52 if pair else 1.)
    else:
        centre = held
    for j,(i,d,lane) in enumerate(v["arcs"]):
        if j and not pair:
            continue
        spin = yaw*(1-2*j)
        u = d-centre+.07*lane*np.sin(spin)
        size = (.24+.21*abs(np.cos(spin))+.13*voice+.10*burst)*f.knob["leaf"]
        leaf = np.clip((size-abs(u))*23,0,1)
        rib = abs(u-.035*lane)<.055+.049*voice
        vein = np.cos(40*u+lane*1.3)>.56
        bright = alive*s.hero_light*(.77+.48*voice+.24*burst)
        if not falling and not grounded:
            add(rgb,i,c["silver"],(d<centre)*(lane>0)*.54*bright)
        if a<16:
            rgb[i] *= np.clip((abs(u)-size-.04)*8,0,1)[:,None]
        add(rgb,i,c["copper"],leaf*bright*(1-.54*rib))
        add(rgb,i,c["vein"],leaf*(rib+.72*vein*voice+.17)*bright)
        if v["fall"] and a>5:
            bud = v["tip"][j]
            r = min(1.,(a-5)/3)*(.24+.15*voice+.1*e.thump)
            rgb += c["bud"]*(np.clip((r-bud)*18,0,1)*bright*.79)[:,None]
