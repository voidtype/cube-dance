"""Your Love. Two magnets with their silver ends facing each other. They
rush in, shiver and recoil. Vocal cuts drag the filings into bright arcs.
One bar flips on the drop and the two snap together, kicking a fracture
down every edge. The joined pair slides round the bend, then stands upright
for the next collision. By the last chorus the field itself has four poles."""
import numpy as np
from cube_dance.songkit import Score, Hero
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Your Love - Mark Knight Remix", "artist": "TEED, Mark Knight", "bpm": 127.0, "seconds": 520}
SWATCHES = {"north":"#ff0032", "south":"#00bbff", "nickel":"#c6dae3", "steel":"#607489"}
KNOBS = {"repel":Knob(1.,.35,1.45), "length":Knob(1.,.65,1.37)}
PADS = {"reverse":Pad("toggle","south"), "clack":Pad("fire","nickel")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Signed distance from the top seam around the front. Project onto
    # the outer square so all four strips bend together at a corner.
    scale = np.maximum(abs(x),abs(y))
    X,Y = x/scale,y/scale
    top = Y>=abs(X)
    arc = np.where(top,X,np.where(Y<=-abs(X),4-X,np.where(X>0,2-Y,6+Y)))
    face = np.flatnonzero(z>.74)
    side = np.flatnonzero(cube.rails & (abs(x)>.74))
    rear = np.flatnonzero((z<-.74) & cube.edges)
    return dict(score=Score(), voice=Hero("voice",315,1010), arc=arc[face], face=face,
                side=side, rear=rear, z=z[side], sx=np.sign(x[side]), sy=np.sign(y[side]),
                back=arc[rear], cross=cube.diagonals[face],
                rod=(abs(x[face])+abs(y[face])>.96+np.minimum(abs(x[face]),abs(y[face]))),
                path=np.min(abs(np.stack((x,y,z))),axis=0), rails=np.flatnonzero(cube.edges),
                centre=0., aim=0., beat=0, phi=0., punch=8., shear=8., note=8.,
                pitch=.5, spin=1, flip=0, drops=0, clamp=99., drift=0., low=.0, tug=0.)


def add(rgb,i,w,colour):
    j = np.flatnonzero(w>.008)
    a = w[j].astype(np.float32)
    p = i[j]
    for k in range(3):
        rgb[p,k] += a*colour[k]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(voice=Hero("voice",315,1010),centre=0.,aim=0.,beat=0,phi=0.,punch=8.,
                 shear=8.,note=8.,spin=1,flip=0,drops=0,clamp=99.,tug=0.,low=0.)
    h = v["voice"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["phi"] += b
    if e.beat:
        v["beat"] += 1
        v["phi"] = 0.
    if s.drop:
        v["drops"] += 1
        if f.track and f.track.phrase:
            v["drops"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed)
        v.update(beat=0, phi=0., centre=2.*(v["drops"]==2), aim=2.*(v["drops"]==2))
    v["clamp"] = 0. if s.drop or f.pad["clack"].pressed else v["clamp"]+b
    v["punch"] = 0. if e.kick or s.drop else v["punch"]+b
    v["shear"] = 0. if e.snap else v["shear"]+b
    v["note"] += b
    v["drift"] += b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.11))
    bass = v["low"]
    age,n = v["clamp"], v["beat"]
    phase = min(1.,v["phi"])
    now = n+phase
    flip,scene = n//8%2,n//32%4
    go = max(s.drive, min(1.,max(0.,(12-age)*.5)))
    on = bool(age<8 or (s.drops and s.storm>.72))
    tight = max(0.,1-s.togo/32)
    power = .45+.55*go
    if h.note or (h.on and v["note"]>.38 and abs(v["pitch"]-h.pitch)>.21):
        v.update(note=0.,pitch=h.pitch,spin=-v["spin"],tug=.21+.20*h.pitch)
    v["tug"] *= np.exp(-b/.37)
    kick,snap = v["punch"],v["shear"]
    # Shift the line of force in quarter turns. Approach more slowly
    # near contact, then reverse sharply when the bass returns.
    if e.beat and n%8==0 and age>=7:
        v["aim"] += (2. if scene!=2 else -2.)*(1 if n//16%2 else -1)
        v["flip"] ^= n%16==0
    v["centre"] += (v["aim"]-v["centre"])*(1-np.exp(-b/.65))
    centre = v["centre"]
    if not on:
        centre += .16*np.sin(v["drift"]*.71)*(1-tight)
    else:
        centre += (1-2*flip)*.57*np.sin(now*np.pi/2)*min(1.,age/2)
    sway = .5+.5*np.cos(np.pi*(now if go>.55 else v["drift"]*.5))
    tremor = np.sin(25*v["drift"])*(.024+.03*tight)
    gap = (.23+.39*sway+.24*e.thump-.11*bass)*(1-.81*tight)
    gap = np.clip(gap*f.knob["repel"]+tremor-.48*v["tug"],.06,1.06)
    if on:
        gap = (.035+.38*min(1.,kick*1.2)**2)*(age>=1 and n%4==3)
    span = (.59+.19*bass+.12*go+.35*(age<8))*f.knob["length"]
    if v["drops"]>=3 and on:
        span *= .89
    positive = bool(v["flip"] ^ flip ^ f.pad["reverse"].active)
    i = v["face"]
    q = v["arc"]-centre
    # Two seams four units apart. The second impression becomes an
    # opposed pair in the last chorus.
    a = q-4*np.rint(q*.25)
    other = np.abs(q-8*np.rint(q*.125))>2
    side = (a>0) ^ (other & bool(on and v["drops"]>=3)) ^ positive
    r = abs(a)
    strength = np.where(other,.42+.43*go,1.)
    d = r-gap
    body = np.clip((span-d)*45,0,1)*np.clip(d*45,0,1)
    # Silver face, black collar, enamel, and a hairline at the far end.
    turned = side & on
    tail = np.where(turned,span-d,d)
    cap = (tail<.094+.07*v["tug"])*body
    enamel = body*(tail>.153)*(abs(tail-span+.14)>.037)
    load = strength*(power+.36*e.thump+.33*(age<8))
    add(rgb,i,enamel*load*side,c["north"])
    add(rgb,i,enamel*load*(~side),c["south"])
    add(rgb,i,cap*strength*(.48+.24*h.level+.11*go),c["nickel"])
    # Vocal filings. Each note pulls a bright curl out of the black gap
    # and sends it around the bend, opposite the preceding note.
    lead = v["note"]
    if lead<1.35:
        z = r-(.09+(1.28+v["pitch"])*lead)
        curl = abs(z+.14*v["rod"])<.091+.042*h.level
        arc = curl*np.where(a*v["spin"]>0,1.,.35)*max(0.,1-lead/1.35)
        add(rgb,i,arc*.87,c["nickel"])
    # Bass flexes the iron arcs on the posts opposite the blocks.
    bend = 1.68-.32*bass-.18*e.thump
    arc = abs(r-bend+.12*v["rod"])
    add(rgb,i,(arc<.089)*(.34+.46*bass)*go*(body<.1),c["steel"])
    add(rgb,i,v["cross"]*(body<.1)*e.air*go*(.21+.31*flip),c["nickel"])

    # Claps shear the field into the depth of the cube. Hats pick out
    # filings between the poles on the open half-beat.
    i = v["side"]
    line = v["z"]*v["sy"]*(1-2*flip)
    shear = abs(line-(.82-2.45*snap))
    add(rgb,i,(shear<.205)*go*max(0.,1-snap),c["nickel"])
    hat = max(0.,1-abs(phase-.5)*5)*min(1.,e.air*3.)
    comb = np.cos(line*19+.45*v["sx"])>.48
    add(rgb,i,comb*hat*go*(v["sx"]>0),c["steel"])
    i = v["rear"]
    u = v["back"]-centre
    stripe = abs(abs(u-4*np.rint(u*.25))-gap-.36)<.17
    add(rgb,i,stripe*go*(u>4*np.rint(u*.25))*(.28+.48*bass),c["north"] if flip else c["south"])

    # Impact travels out from the joint. The first eight beats repeat it
    # on the kick but let the two long magnets stay joined.
    strike = min(age,kick if on else 9.)
    if strike<.78:
        i = v["rails"]
        ring = abs(v["path"][i]-.97*strike)
        add(rgb,i,(ring<.13)*max(0.,1-1.25*strike)*(.72 if age<1 else .37),c["nickel"])
    rgb *= s.light*(.17+.83*min(1.,max(0.,s.togo/8)))*min(1.,.2+f.energy*3.5)
