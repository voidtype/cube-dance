"""Wildflowrr. Hammer wildflowers into calico, one wet print per synth
attack. A kick pounds the bottom fold and the snare answers from above.
At the drop the cloth flips up, printing its twin in reverse. The two
hammers trade edges, blue veins and red bruises dry into the cloth and
the bass squeezes streams of sap down through the print."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Wildflowrr", "artist": "Suzi Analogue", "bpm": 130.0, "seconds": 199}
SWATCHES = {"cornflower": "#2055ff", "poppy": "#ff2414", "buttercup": "#ffbd08",
            "bruise": "#9c2361", "sap": "#17c044", "calico": "#ffe5b9"}
KNOBS = {"petals": Knob(1.,.57,1.38), "seep": Knob(1.,.4,2.)}
PADS = {"whack": Pad("fire","buttercup"), "unfold": Pad("hold","cornflower")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T.astype(np.float32)
    # Four folds around the audience. Each has four printing stations
    # and a warp offset, so veins fork across neighbouring strands.
    i = np.flatnonzero(z>.74)
    across = abs(x[i])<=abs(y[i])
    rail = np.where(across, np.where(y[i]>0,0,2), np.where(x[i]>0,1,3))
    pos = np.where(across,x[i],-y[i]) * np.where(rail<2,1.,-1.)
    slot = np.clip(((pos+1)*2).astype(int),0,3)
    off = ((pos+1)*2-slot-.5).astype(np.float32)
    grain = cube.rng.random(len(i)).astype(np.float32)
    warp = (.38*(z[i]-.89)+.6*(np.maximum(abs(x[i]),abs(y[i]))-.89)).astype(np.float32)
    k = np.flatnonzero(cube.rails & (z<.74) & (abs(x)>.74))
    return dict(hero=Hero("lead",560,1030), score=Score(), front=i, rail=rail, slot=slot,
                off=off, warp=warp, fleck=grain, y=y[i], x=x[i], across=across,
                back=k, depth=z[k], top=y[k]>0, tip=0, note=9., pitch=.4, start=0,
                time=0., reveal=99., kick=9., clap=9., age=np.full(16,99.,np.float32),
                kind=np.arange(16)%3, radius=np.ones(16,np.float32), low=0.,
                sap=np.full(2,9.), tool=0, palette=np.zeros((16,3),np.float32))


def strike(v, station, kind, size):
    v["age"][station] = 0.
    v["kind"][station] = kind
    v["radius"][station] = size


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",560,1030), note=9., start=0, time=0., reveal=99.,
                 kick=9., clap=9., tip=0, low=0., tool=0)
        v["age"][:] = 99.
        v["sap"][:] = 9.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["age"] += b
    v["sap"] += b*f.knob["seep"]
    v["time"] += b
    v["reveal"] += b
    v["note"] += b
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["low"] += (min(1.,e.rumble)-v["low"])*(1-np.exp(-b/.12))
    if s.drop or f.pad["unfold"].pressed:
        v.update(start=e.beats, reveal=0., tool=0)
        for j in range(8):
            strike(v,j,(j+j//4)%3,1.)
            strike(v,15-j,(j+j//4)%3,1.)
        v["sap"][:] = 0.
    n = e.beats-v["start"]
    act = s.scene%4
    twin = s.drops>0 and s.storm>.57 or f.pad["unfold"].held
    lift = max(float(f.pad["unfold"].held),min(1.,max(0.,(10-v["reveal"])/2)))
    drive = max(s.drive,lift)
    bass = v["low"]
    if e.kick:
        v["tool"] += 1
        # Different pick order on each fold. Each impression dries
        # where it landed until the cloth is turned inside out.
        j = (0,2,1,3)[v["tool"]%4] + (4 if act==2 else 8)
        strike(v,j,(v["tool"]//2+act)%3,.94)
        v["sap"][v["tool"]%2] = 0.
    if e.snap:
        j = (3,1,0,2)[v["tool"]%4] + (12 if act==2 else 0)
        strike(v,j,(v["tool"]+2)%3,.85)
    if h.note or h.on and abs(h.pitch-v["pitch"])>.16 and v["note"]>.22 or f.pad["whack"].pressed:
        v.update(note=0.,pitch=h.pitch)
        row = (0,3,2,1)[(n//8+act)%4]
        slot = min(3,max(0,int(4*h.pitch)))
        if v["tip"]==4*row+slot:
            slot = (slot+1)%4
        v["tip"] = 4*row+slot
        strike(v,v["tip"],int(h.pitch*3)%3,1.21)
        if twin:
            strike(v,(v["tip"]+8)%16,int(h.pitch*3)%3,1.08)
    # Unfold across the horizontal crease, then the vertical one.
    # In later phrases turn the print by a quarter turn or offset it.
    i,rail,slot = v["front"],v["rail"],v["slot"]
    off = v["off"]
    address = 4*rail+slot
    if twin:
        if act==0 or lift:
            mirror = np.where(rail%2==0,11-address,19-address)
            newest = np.where(v["age"][mirror]<v["age"][address],mirror,address)
            other = np.where(v["age"][address]==v["age"][mirror],np.minimum(address,mirror),newest)
        elif act==1:
            other = (address+8)%16
        elif act==2:
            other = np.where(rail%2, (address+4)%16, address)
        else:
            other = (address+4*(n//4%4))%16
        address = other
    age = v["age"][address]
    a = v["age"]
    lacquer = v["palette"]
    lacquer[:] = np.array([c["cornflower"],c["poppy"],c["buttercup"]])[v["kind"]]
    red = v["kind"]==1
    lacquer[red] += (c["bruise"]-c["poppy"])*np.clip(a[red,None]/6,0,1)
    wet = np.clip(1-age*.12,0,1)
    width = (.175+.064*drive+.065*bass+.061*lift)*v["radius"][address]*f.knob["petals"]
    width *= .54+.46*np.minimum(1.,age*4)
    d = abs(off+v["warp"]*(1.15-wet*.43))
    vein = abs(d-.16-.64*v["warp"])<.032
    edge = (width-d)*26 + v["fleck"]*1.2
    petals = np.clip(edge,0,1)*(d>.056)*(1-.87*vein)
    pigment = np.maximum(lift,np.clip(1-age/(4+7*drive),0,1)**.66)
    if twin and n//8%2 and not lift:
        pigment *= np.where((slot+rail+n//2)%3,1.,.17)
    paint = lacquer[address]*(petals*pigment*(.62+.44*drive+.30*lift))[:,None]
    # Thin, uneven linen and a cut-out seed eye.
    thread = (abs(off)>.462)&(v["fleck"]>.44)&v["across"]
    seed = (d<.041)*pigment
    paint += c["calico"]*(thread*.32+seed*(.44+.38*wet))[:,None]
    # Green trails accelerate down the selvage, the deepest bass
    # pulls the ink through the folded layers towards the audience.
    post = ~v["across"]
    fall = v["sap"][(v["x"]>0).astype(int)]
    behind = 1.38*fall**2-(1-v["y"])
    ink = np.clip((.38+.47*bass-abs(behind))*3,0,1)*post
    paint += c["sap"]*(ink*drive*(.44+.42*bass))[:,None]
    k,z = v["back"],v["depth"]
    leaf = abs(z-.35*np.sin(1.4*v["time"]+v["top"]*3.14))<.09+.19*bass
    rgb[k] += c["sap"]*(leaf*(.27+.49*drive)*(.51+.49*bass))[:,None]
    # The two hammer heads recoil from opposite sides. Change which
    # edge takes the blow every sixteen beats.
    for side,age_hit,col in ((2,v["kick"],"buttercup"),(0,v["clap"],"calico")):
        edge_id = (side+n//16%2)%4
        target = ((0,2,1,3) if side else (3,1,0,2))[v["tool"]%4]
        wood = (rail==edge_id)&(abs(slot+off-target)<.61+.9*age_hit)
        paint += c[col]*(wood*drive*max(0.,1-age_hit*2.1))[:,None]
    rgb[i] = paint
    rgb *= s.light*(.17+.83*min(1.,s.togo/8))
    # A pitch-selected imprint bleeds through ahead of the hammer.
    press = (4*rail+slot==v["tip"]) & (abs(off)<.38)
    rgb[i[press]] += c["calico"]*(max(.48*h.level,np.exp(-v["note"]/.37))*s.hero_light)
    rgb *= min(1.,.18+3*f.energy)
