"""Que Calor. Four turquoise saucers and four ringing glasses above a white
fringed cloth. The flute tips a candle from plate to plate. The kick tugs
one corner of the linen, the clap makes the glasses jump, the bass knots
the hem. At the drops the cloth whips away left, right, out from the middle
or folded in two. Nothing falls. The plates keep wobbling in the dark."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Que Calor (with J Balvin & El Alfa)", "artist": "Major Lazer, J Balvin, El Alfa, Diplo", "bpm": 126.0, "seconds": 169}
SWATCHES = {"linen":"#e5f6ff", "glass":"#00eddb", "rim":"#008fbc",
            "flame":"#ff4892", "wick":"#fff5ba", "hem":"#7633ed"}
KNOBS = {"drape": Knob(1,.45,1.35), "wobble": Knob(1,0,2)}
PADS = {"yank": Pad("fire","linen"), "relight": Pad("hold","flame")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Down the cloth from the centre of the table to either fringe.
    over = np.where(cube.posts,np.sign(x)*(2-y),x)
    front = z>.79
    return dict(hero=Hero("lead",416,1120), score=Score(),
                ties=np.flatnonzero(cube.corners & (y<0) & front),
                posts=np.flatnonzero(cube.posts), glasses=np.flatnonzero(cube.corners & (y>0)),
                table=np.flatnonzero(cube.rails & (y>0)), skirt=np.flatnonzero(cube.rails & (y<0)),
                front=front, x=x,y=y,z=z, over=over, diag=cube.diagonals,
                outer=(abs(x)+abs(z)>1.88), along=np.where(abs(x)<abs(z),x,z),
                path=np.flatnonzero((cube.posts|cube.rails)&front&(y>-.88)),
                plate=0, pitch=.5, tap=9., yank=99., hit=9., clink=9., count=0,
                wind=0., stroke=0, trick=0, rumble=0., time=0., rings=np.full(4,9.))


def add(rgb,i,col,level):
    j = np.flatnonzero(level>.008)
    rgb[i[j]] += level[j,None]*col


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",416,1120), tap=9., yank=99., hit=9., clink=9.,
                 count=0, trick=0, rumble=0., wind=0.)
        v["rings"].fill(9)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    t = v["time"]
    v["rings"] += b
    v["tap"] += b
    v["yank"] += b
    v["clink"] = 0. if e.snap else v["clink"]+b
    v["hit"] = 0. if e.kick else v["hit"]+b
    if e.kick:
        v["stroke"] ^= 1
    if s.drop or f.pad["yank"].pressed:
        v.update(yank=0., count=e.beats, trick=v["trick"]+1)
        if s.drop and f.track and f.track.phrase:
            v["trick"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.18*s.span)
        v["rings"][:] = 0.
    n = e.beats-v["count"]
    trick = (v["trick"]-1)%4
    age = v["yank"]
    yank = max(0.,min(1.,(10-age)/2))
    go = max(s.drive,yank)
    v["rumble"] += (e.rumble-v["rumble"])*(1-np.exp(-b/.12))
    bass = v["rumble"]
    pull = np.exp(-v["hit"]*3.8)
    ping = np.exp(-v["clink"]*3.1)
    v["wind"] += b*(.18+.41*go+.3*bass)
    w = v["wind"]
    # A fresh breath or a new pitch within a breath rings just one saucer.
    if h.note or (h.on and v["tap"]>.21 and abs(h.pitch-v["pitch"])>.144):
        plate = int(np.clip(h.pitch*4.5,0,3))
        if plate==v["plate"]:
            plate = (plate+(1 if n//8%2 else -1))%4
        v.update(tap=0., pitch=h.pitch, plate=plate)
        v["rings"][plate] = 0.
    sing = max(h.level*.67,np.exp(-v["tap"]/.34),float(f.pad["relight"].held))
    # Hanging ends. Pull one short and the other has to grow longer.
    i = v["posts"]
    drop = 1-v["y"][i]
    side = np.sign(v["x"][i])
    front = v["front"][i]
    hand = side*(1-2*v["stroke"])
    fall = min(1.,max(0.,(age-9)/6))
    swing = .18*np.sin(1.3*w)+.54*pull
    reach = (.86+.33*bass+hand*swing)*f.knob["drape"]
    if n//16%2:
        reach = 1.86-reach*.78
    reach = reach*fall*(1-.46*e.lift)
    dist = reach-drop
    # Woven white edges, a violet stripe, and a short gap above the tassels.
    strip = v["outer"][i]
    width = np.where(front,1.,.045+(.31*yank+.21*go)*(side<0))
    cloth = (dist>.21)*width
    add(rgb,i,c["linen"],cloth*strip*(.42+.22*go))
    add(rgb,i,c["hem"],cloth*(~strip)*(.54+.36*go)*(dist<.52))
    add(rgb,i,c["linen"],(abs(dist)<.089)*width*.86)
    add(rgb,i,c["flame"],(abs(dist+.18)<.115)*(hand>0)*width*(.45+.53*pull))
    # After the trick a stack of rings travels down from each struck glass.
    bell = max(yank,.67*s.storm) if age<32 else 0.
    if bell:
        r = drop-.67*w*side*(1-2*(trick%2))
        arc = abs(r-np.rint(r))
        add(rgb,i,c["glass"],(arc<.14)*width*bell*(.56+.42*ping))
        add(rgb,i,c["hem"],(abs(arc-.28)<.046)*width*bell)
    # Bass ties and unties a bow in the spare cloth below the table.
    i = v["skirt"]
    u = v["along"][i]
    ends = abs(u+.22*np.sin(w*2)*(n//8%2))
    knot = .14+.46*bass-.13*pull
    bow = abs(ends-knot)
    weight = np.where(v["front"][i],1.,.065+(.31*go+.21*yank)*(abs(v["x"][i])>.85))
    add(rgb,i,c["hem"],(bow<.12+.066*go)*weight*(.52+.47*go))
    add(rgb,i,c["flame"],(bow<.083)*weight*(.24+.66*pull+.21*yank))
    # At either end of the bow a loose tail flips over on the kick.
    i = v["ties"]
    tail = (v["x"][i]>0)==bool(v["stroke"])
    add(rgb,i,c["hem"],(tail ^ v["diag"][i])*(.24+.34*bass+.26*go))
    add(rgb,i,c["flame"],v["diag"][i]*tail*pull*.74)
    # The glasses rock back and forth on their bases when the clap hits.
    i = v["glasses"]
    tilt = (v["x"][i]>0) ^ bool(n//8%2)
    glass = (v["diag"][i]==tilt)
    gain = np.where(v["front"][i],1.,.065+.42*yank+.23*go*(v["diag"][i]))
    add(rgb,i,c["glass"],glass*gain*(.56+.40*ping+.22*yank))
    add(rgb,i,c["linen"],(~glass)*gain*(.73*ping+.32*yank))
    # One travelling fold sweeps the two front posts and the top between.
    if age<2.:
        i = v["path"]
        u = v["over"][i]
        path = (u+3)/6 if trick==0 else (3-u)/6 if trick==1 else abs(u)/3 if trick==2 else 1-abs(u)/3
        gap = age*.82-path
        add(rgb,i,c["linen"],np.clip((.24-abs(gap))*7,0,1))
        add(rgb,i,c["hem"],(gap>.19)*(gap<.44)*.91)
    rgb *= s.light*(.22+.78*min(1.,max(0.,s.togo/8)))
    # Four plates on the beam. Separate rims leave black between notes.
    i = v["table"]
    u = v["along"][i]
    plate = np.clip(np.floor((u+.80)*2.5).astype(int),0,3)
    delay = v["rings"][plate]
    shake = .060*np.sin(17*delay)*np.exp(-delay*1.2)*f.knob["wobble"]
    off = u-(plate-1.5)*.4-shake
    r = abs(off)
    front = v["front"][i]
    sound = np.exp(-delay*1.35)
    gain = np.where(front,1.,.045+.42*go*(v["x"][i]*(1-2*(n//8%2))>.84)+.13*yank)
    candle = front & ((plate==v["plate"])|f.pad["relight"].held)
    add(rgb,i,c["rim"],(r<.129)*gain*(~candle)*(.49+.39*go))
    add(rgb,i,c["glass"],(abs(r-.112)<.028)*(~candle)*gain*(.6+.40*sound))
    add(rgb,i,c["flame"],front*(r<.147)*np.maximum(candle*(.64+.42*sing),sound*.72))
    add(rgb,i,c["wick"],candle*(abs(off-.034*np.sin(7*t))<.018+.025*sing)*(.31+.61*sing))
    rgb *= s.hero_light*min(1.,.14+3.6*f.energy)
