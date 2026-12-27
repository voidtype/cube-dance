"""The Power. A Van de Graaff machine on the front truss. The kick jerks
a striped plum belt through a silver globe, the bass flattens its rubber
feet and a few hairs start to stand up with the organ. At the drop every
lock springs out stiff with lemon tips. A finger comes close on the snare.
An electric blue arc jumps the gap and transfers the charge, first between
volunteers, later down to the floor and up the other side.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The Power", "artist": "Karizma", "bpm": 124.99, "seconds": 514}
SWATCHES = {"rubber": "#78346d", "metal": "#a495c5", "hair": "#ef7612",
            "lemon": "#fbff66", "arc": "#044aff", "pin": "#b5edff"}
KNOBS = {"charge": Knob(1, .45, 1.45), "belt speed": Knob(1, .35, 1.95)}
PADS = {"touch": Pad("fire", "arc"), "hair up": Pad("hold", "lemon")}


def setup(cube):
    g = Place(cube)
    x,y,z = g.x,g.y,g.z
    post = np.flatnonzero(cube.posts & (z>0))
    floor = np.flatnonzero((cube.rails & (y<0) & (z>-.32)) | (cube.corners & (z>0) & (y<0)))
    crown = np.flatnonzero((cube.rails & (y>0) & (z>-.72)) | (cube.corners & (z>0) & (y>0)))
    # A separate strand on every physical rod, measured out from its root.
    hair = []
    for root in (3,7,2,6):
        length = g.gaps[crown,root].astype(np.float32)
        near = np.flatnonzero(length<.76)
        ids = crown[near]
        hair.append((ids, length[near], g.run[ids], cube.diagonals[ids], g.grain[ids]))
    lane = cube.rng.random(len(cube.runs)).astype(np.float32)
    paths = []
    for sequence in ((3,7),(7,3),(3,1,5,7),(7,5,1,3),(3,2,6,7),(7,6,2,3)):
        legs = []
        for step,(a,b) in enumerate(zip(sequence,sequence[1:])):
            ids, u = cube.route(a,b)
            legs.append((ids,(step+u)/(len(sequence)-1),g.grain[ids]))
        paths.append(legs)
    return dict(score=Score(), hero=Hero("lead",310,940), post=post, y=y[post]/1.45+.5,
                right=x[post]>0, outside=z[post]>.9, floor=floor, 
                sole=np.where(abs(x[floor])<abs(z[floor]),abs(x[floor]),2-z[floor]),
                side=x[floor]>0, hair=hair, paths=paths, lane=lane, bend=np.zeros_like(lane),
                clock=0., shift=0., motor=0., kick=9., snap=9., note=9., spark=99.,
                call=0, charge=0., rightward=True, path=0, start=0, pitch=.5, waiting=False)


def light(rgb, ids, col, strength):
    a = np.flatnonzero(strength>.012)
    value = strength[a].astype(np.float32)
    ix = ids[a]
    for j in range(3):
        rgb[ix,j] += col[j]*value


def render(f, rgb):
    v,c = f.state,f.colour
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if f.discontinuity:
        v.update(kick=9.,snap=9.,note=9.,spark=99.,waiting=False,start=0,charge=0.)
        v["bend"].fill(0)
    if s.drop:
        v.update(start=e.beats,charge=1.,rightward=True,waiting=False,spark=99.)
    v["clock"] += b
    n, t = e.beats-v["start"], v["clock"]
    act = s.scene%5
    up = min(1.,max(0.,(12-s.since)/3))
    go = max(s.drive, up)
    chorus = max(up, s.storm if s.drops else 0.)
    v["note"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.20 and v["note"]>.26):
        v.update(note=0.,pitch=h.pitch,call=v["call"]+1)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["spark"] += b
    k, sn = v["kick"],v["snap"]
    attack = np.exp(-v["note"]/.48)
    bass = min(1.,e.rumble)
    if e.kick:
        v["motor"] += .17+.11*bass
    v["shift"] += (v["motor"]-v["shift"])*(1-np.exp(-b/.18))
    # A finger comes close once per phrase. Wait for actual contact.
    if e.beat and n%(8,16,8,16,8)[act]==6 and go>.4 and v["spark"]>4:
        v["waiting"] = True
    if f.pad["touch"].pressed or (v["waiting"] and e.snap and v["spark"]>3):
        v.update(waiting=False, spark=0., path=(0,2,0,4,2)[act]+int(not v["rightward"]))
        v["rightward"] = not v["rightward"]
    spark = v["spark"]
    target = max(.1+.23*go+.27*e.lift+.18*h.held, .88*chorus, up)
    v["charge"] += (target-v["charge"])*(1-np.exp(-b/(3 if target>v["charge"] else 1.2)))
    charge = max(float(f.pad["hair up"].held),v["charge"]*min(1.,.08+spark*.87))
    source = not v["rightward"]
    # The belt is continuous. A moving seam and its return strand trade
    # places when the machine hands its charge to the other volunteer.
    i, y = v["post"], v["y"]
    bearing = v["right"] == source
    pulley = (v["shift"]+.075*t)*f.knob["belt speed"]
    phase = y*(4 if n//16%2 else 3) - pulley*np.where(v["outside"],1.,-.76)
    rib = abs(phase-np.rint(phase))
    speed = (.64+.35*go)*np.where(bearing,1.,.28+.51*go)
    light(rgb,i,c["rubber"],(rib<.197)*speed)
    seam = abs(y-1.61*k)
    light(rgb,i,c["metal"], (seam<.135)*speed*(.37+.37*go))
    light(rgb,i,c["arc"], (seam<.22)*~v["outside"]*go*.8)
    # A dark ball with a bright curved rim, dipping under the weight of
    # the bass. On the other post the offered finger reaches up to meet it.
    radius = .16+.11*bass+.06*charge
    gap = abs(y-1.03)
    light(rgb,i,c["metal"], (gap<radius)*bearing*(.52+.43*(gap>radius-.05)))
    tip = .29+.53*np.exp(-sn/.56)+.13*v["waiting"]
    finger = abs(y-tip)
    light(rgb,i,c["pin"], (finger<.085)*~bearing*(.45+.5*e.crack))
    light(rgb,i,c["arc"], (y<tip-.07)*~bearing*v["outside"]*(.23+.54*go))

    i, dist = v["floor"], v["sole"]
    # Only the loaded foot bears weight between kicks.
    planted = (v["side"]==source) | (k<.36) | (n//8%2==1)
    foot = abs(dist-1.)
    push = abs(dist-(1.48-1.94*k))
    light(rgb,i,c["rubber"],(foot<.11+.4*bass)*planted*(.51+.59*go))
    light(rgb,i,c["arc"],(push<.155)*(.34+.6*go))
    light(rgb,i,c["metal"],(abs(foot-.12-.45*bass)<.044)*planted*(.34+.37*go))
    # The snap flicks the safety lead across the floor towards the free hand.
    lead = abs(dist-1.92*sn)
    light(rgb,i,c["arc"],(lead<.18)*(v["side"]!=source)*go)
    rgb *= s.light
    # One spring per strip. Notes choose a bundle by pitch and deflect
    # the whole bundle at once. At full charge the comb opens to both sides.
    lane = v["lane"]
    chosen = abs(lane-v["pitch"])<.18
    flutter = np.sin(6.28*lane+t*(1.2+lane*.77))
    aim = (.10+.48*lane+.12*flutter+.23*chosen*attack+.07*h.level)
    v["bend"] += (aim-v["bend"])*(1-np.exp(-b/.13))
    for j,(ids,d,wire,lace,grain) in enumerate(v["hair"]):
        rear = j>=2
        if rear and chorus<.48:
            continue
        main = (j%2==source)
        level = (.35+.47*go+.18*up) if main else .16+.41*go+.43*chorus
        if rear:
            level *= .4*chorus
        spread = charge*f.knob["charge"]
        if act==1:
            spread *= 1+.29*np.sin(t*1.57+j*3.14)
        elif act==2:
            spread *= 1 if j%2==n//2%2 else .58
        elif act==3:
            spread *= .63+.54*bass
        elif act==4:
            spread *= .8+.32*np.cos(t*3.14+1.57*j)
        length = .085+spread*(v["bend"][wire]+.09*up)+.07*e.crack
        # Opposite strands share a truss. Leave an air gap even when the
        # charge is strongest, with one long lock on alternating rods.
        sway = .082*np.sin(17*lane[wire]+t*.85)
        flick = .15*attack*(1 if (v["call"]+j)%2 else -1)
        limit = .412 + (sway if main else -sway) + flick
        length *= 1+.18*attack if main else 1-.26*attack
        length = np.maximum(.07,np.minimum(length,limit))
        if not main and not rear:
            length *= .43+.64*chorus
        reach = length-d
        body = (reach>.092) & (d>.115)
        highlight = chosen[wire]*attack
        power = level*s.hero_light
        light(rgb,ids,c["hair"], body*(.49+.21*grain+.25*highlight)*power)
        light(rgb,ids,c["lemon"], (abs(reach)<.042+.018*attack)*(.84+.33*highlight)*power)
        if not rear:
            light(rgb,ids,c["metal"], (d<.14)*(lace if not main else ~lace)*(.39+.29*charge)*s.light)
            light(rgb,ids,c["pin"], (d<.14)*lace*main*(.20+.33*h.level)*s.hero_light)
    if spark<1.25:
        for ids,u,grain in v["paths"][v["path"]]:
            off = spark*1.86-u
            arc = np.clip((off+.06)*24,0,1)*np.clip(1-off/.92,0,1)
            light(rgb,ids,c["arc"],arc*1.25*s.light)
            light(rgb,ids,c["pin"],(abs(off)<.12)*(.31+.47*grain)*s.hero_light)
    rgb *= (.2+.8*min(1.,max(0.,s.togo/8)))*min(1.,.28+3*f.energy)*(1+.11*up)
