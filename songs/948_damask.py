"""Clockwork Jacquard. The kick feeds brass cards down the front posts in steps.
A pitched strike pierces a row and draws a blue loop through to its twin.
The shuttle clacks across the top, the bass winds a bobbin below. In the long
break a blank card hangs by two threads. The drop pulls the design out of it,
a damask rosette opening on the four corners, then folding into double diamonds
and finally turning the whole cloth inside out."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Deadmau5 - Clockwork (Mr. Sam Remix)", "artist": "", "bpm": 137.0, "seconds": 385}
SWATCHES = {"brass": "#ffa82f", "warp": "#154bff", "silk": "#85caff", "pin": "#fff2be"}
KNOBS = {"treadle": Knob(1, .4, 1.6), "loops": Knob(1, .5, 1.5)}
PADS = {"punch": Pad("fire", "pin"), "unpick": Pad("toggle", "warp")}


def setup(cube):
    a = Place(cube)
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    cross = np.abs(x)<np.abs(z)
    rail = np.where(cross,x,z)
    # Unroll each corner into three equal ribbons. The outer strips
    # carry the pattern, the inner ones show its reverse.
    v = dict(score=Score(), hero=Hero("lead",295,1160), post=cube.posts,
                roof=cube.rails & (y>0), bed=cube.rails & (y<0),
                side=~cross, x=x,y=y,z=z,u=rail,arm=a.arm.astype(np.float32),
                front=np.where(z>.69,1.,np.where(z>-.6,.65,.28)).astype(np.float32),
                outer=np.abs(x)+np.abs(z)>1.88, diag=cube.diagonals,
                tick=0., feed=0., goal=0., row=0., sign=1, note=9., shot=9.,
                kick=9., count=0, start=0, tilt=1, pitch=.4, bass=0., act=0)
    # Most of the cloth hangs in the proscenium. Let the outer warp
    # extend halfway down the sides, leaving the rear dark.
    ids = np.flatnonzero(z>.10)
    for key,field in v.items():
        if isinstance(field,np.ndarray):
            v[key] = field[ids]
    v["ids"],v["cloth"] = ids,np.empty((4,len(ids)),np.float32)
    return v


def band(d,w):
    return np.clip((w-np.abs(d))*45+.5,0,1)


def render(f,out):
    v,c = f.state,f.colour
    rgb = v["cloth"]
    rgb.fill(0.)
    if f.discontinuity:
        v.update(hero=Hero("lead",295,1160),tick=0.,feed=0.,goal=0.,note=9.,
                 shot=9.,kick=9.,count=0,start=0,bass=0.,act=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,feed=0.,goal=0.,act=s.drops)
        if f.track and f.track.phrase:
            parts = f.track.phrases
            v["act"] = sum(p.kind=="chorus" and (i==0 or parts[i-1].kind!="chorus")
                           for i,p in enumerate(parts) if p.time<=(f.track.elapsed or 0)+.2*s.span)
    n = e.beats-v["start"]
    mirror = (n//8%2==1) ^ f.pad["unpick"].active
    split = n//16%2
    design = (s.scene+max(0,v["act"]-1))%4
    bloom = min(1.,max(0.,(12-s.since)/4))
    go = max(s.drive,bloom)
    v["tick"] += dt
    t = v["tick"]
    v["kick"] += dt
    v["shot"] += dt
    v["note"] += dt
    if e.kick or s.drop:
        v["kick"] = 0.
        v["goal"] += (-1 if mirror else 1)*f.knob["treadle"]
    if e.snap or s.drop:
        v["shot"],v["tilt"] = 0.,-v["tilt"]
    if h.note or (h.on and v["note"]>.19 and abs(h.pitch-v["pitch"])>.135) or f.pad["punch"].pressed:
        v.update(note=0.,sign=-v["sign"],pitch=h.pitch,count=v["count"]+1)
        v["row"] = .235*(round(6*h.pitch)-3)
    v["feed"] += (v["goal"]-v["feed"])*(1-np.exp(-dt/.09))
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-dt/.14))
    low = v["bass"]
    k,sh = v["kick"],v["shot"]
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else k%1
    hat = max(0.,1-abs(phase-.53)*5)*min(1.,e.air*3)
    z,x,y,u = v["z"],v["x"],v["y"],v["u"]
    front,post = v["front"],v["post"]
    brass,blue = (0,1) if design!=3 or bloom else (1,0)

    def put(mask,col):
        # Group the threads by dye and mix each dye only once.
        rgb[col] += mask

    # The leading edge is solid, the punched area alternates with the
    # returning warp. Cam motion is a quick advance and a long dwell.
    side = np.sign(x)
    fold = side if split else 1.
    tooth = y*fold*2.12 + .5*v["feed"] + .27*side + .14*v["outer"]
    if design==2:
        tooth = np.abs(y)*3.1 + .5*v["feed"]+.18*side
    hole = band(tooth-np.rint(tooth),.235+.05*low)
    alive = min(1.,.18+3*f.energy)
    if go < .99:
        card = np.abs(y-.45*np.sin(.4*t+side))
        put(post*front*(1-go)*band(card,.36)*.68,brass)
        put(post*front*(1-go)*band(card-.43,.037),blue)
    put(post*(1-hole)*front*go*(.54+.35*e.thump)*(1-bloom),brass)
    put(post*hole*front*go*(.38+.51*low)*(v["outer"] ^ bool(mirror)),blue)

    # Two bobbin flanges below. Bass packs more silk between them.
    radius = np.abs(u) if not split else np.abs(u+.22*np.sign(z))
    reel = .27+.34*low+.14*np.sin(.79*t)
    put(v["bed"]*front*band(radius-reel,.09+.075*low)*(.28+.72*go),blue)
    put(v["bed"]*front*band(radius-reel-.035,.042)*(.3+.68*low),2)
    put(v["bed"]*front*band(radius-.76*min(1.,k*1.65),.18)*max(0.,1-k)*go,brass)

    # Shuttle with an ivory eye. A clap throws it the other way.
    reach = v["tilt"]*(1.5*min(1.,sh*1.8)-.75)
    d = u-reach*np.where(v["side"],-1.,1.)
    flight = max(0.,1-sh*.88)*(.24+.76*go)
    put(v["roof"]*front*band(d,.38)*flight,brass)
    put(v["roof"]*front*band(d,.105)*flight,3)
    comb = 3.2*u+.5*mirror
    put(v["roof"]*band(comb-np.rint(comb),.16)*hat*front,2)
    put(v["roof"]*band(np.abs(u)-(.42+.26*np.cos(.43*t)),.09)*front*.67,blue)

    # A rose made of nested chevrons radiating across the three arms of
    # each corner. Later cards make opposite petals open out of phase.
    arm = v["arm"]
    cross = np.sign(x*y)
    petal = .35+.18*np.cos(t*1.57+cross*design*1.55)+.13*e.thump
    if bloom:
        petal = .22+.55*abs(np.sin(s.since*np.pi/(4 if v["act"]%2 else 2)+cross*design*.78))
    power = max(bloom,go*(.30+.51*s.storm))
    selected = (cross>0) ^ mirror
    weave = front*power*np.where(selected | (bloom>.1),1.,0.).astype(np.float32)
    put(band(arm-petal,.105+.055*bloom)*weave,blue)
    put(band(arm-.46*petal,.045+.043*bloom)*weave,2)
    put(v["diag"]*selected*front*(.32+.65*low)*go,brass)
    if bloom:
        put(band(arm-petal-.21,.061)*front*bloom,1)
        put((~v["diag"])*(arm<.18)*bloom,1)
    rgb *= s.light*(.29+.71*min(1.,max(0.,s.togo/8)))*(1-.25*h.shine)

    # Pitch chooses a punch height. A dark hole, two bright rims and a
    # loop in the opposite post read as one strike even over the rose.
    note = v["note"]
    strike = max(np.exp(-note/.47),.73*h.level)
    row = v["row"]+.08*np.sin(.83*t)
    hit = side==v["sign"]
    dy = np.abs(y-np.where(hit,row,(-row if split else row)))
    width = (.1+.12*min(1.,note*3))*f.knob["loops"]
    mask = post & (z>0)
    rgb[:,mask & (dy<width+.095)] *= .13
    put(mask*hit*band(dy-width,.074)*(.52+.62*strike)*s.hero_light,3)
    put(mask*(~hit)*band(dy,width)*(.55+.65*strike)*s.hero_light,2)
    palette = np.stack([c[key] for key in ("brass","warp","silk","pin")])
    out[v["ids"]] = rgb.T @ (palette*float(alive))
