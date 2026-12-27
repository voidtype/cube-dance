"""The Grey Agenda. A pencil rubs back and forth on the crowd side. The
bass bears down on the graphite, a snare rubs it out, each synth cut reveals
another embossed sign. A break leaves just the marks and drifting dust.
The drops burn the plan through the page: first the boxes, then the crosses,
then two halves of a stencil sliding over each other on a concertina fold."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"The Grey Agenda", "artist":"Wolfgang Gartner", "bpm":128.0, "seconds":390}
SWATCHES = {"lead":"#697183","carbon":"#343d52","paper":"#f6fcff","dent":"#98bcde"}
KNOBS = {"pressure":Knob(1,.48,1.48),"slant":Knob(.61,.2,1.25)}
PADS = {"rub":Pad("fire","dent"),"negative":Pad("toggle","paper")}


def setup(cube):
    x,y,z = cube.xyz.T/1.3
    face = np.flatnonzero(cube.edges & (z>.76))
    # Each truss is a ruled margin. Offset strokes on adjacent strips so
    # that the hatching has a visible slant across the width of the beam.
    a,d = x[face],y[face]
    u = np.where(cube.posts[face],d,a)
    transverse = np.where(cube.posts[face],abs(a),abs(d))
    nib = (transverse-.92)+.64*(z[face]-.92)
    flank = np.flatnonzero(cube.rails & (abs(x)>.8) & (abs(z)<.8))
    corner = np.flatnonzero(cube.corners & (z>0))
    sign = ((x[corner]>0).astype(int)+2*(y[corner]>0).astype(int))
    return dict(score=Score(), synth=Hero("lead",335,1110), face=face, u=u, nib=nib,
                x=a,y=d,outer=transverse>.93, side=flank,z=z[flank],high=y[flank]>0, hand=np.sign(x[flank]),
                corner=corner,sign=sign,cross=cube.diagonals[corner],grain=cube.rng.random(len(face)).astype(np.float32),
                back=np.flatnonzero(cube.posts & (z<0)),bar=cube.posts[face],
                line=np.zeros(len(face),np.float32), marks=np.zeros(4,np.float32),
                t=0., slide=0., pen=0., turn=1, page=0, kick=9., erase=9., note=9.,
                pitch=.4, last=0, start=0, drop=0, deep=0., syllable=0, rub=9.)


def draw(rgb,idx,tone,w):
    j = np.flatnonzero(w>.008)
    for k in range(3):
        rgb[idx[j],k] += tone[k]*w[j]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(synth=Hero("lead",335,1110),t=0.,slide=0.,pen=0.,turn=1,page=0,
                 kick=9.,erase=9.,note=9.,start=0,drop=0,deep=0.,syllable=0,rub=9.)
        v["line"].fill(0)
        v["marks"].fill(0)
    h = v["synth"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,t=0.,drop=s.drops,page=0,slide=0.,pen=0.)
        # Count contiguous chorus groups on the deck, even when cued late.
        if f.track and f.track.phrases and f.track.elapsed is not None:
            phrases = f.track.phrases
            v["drop"] = max(s.drops,sum(p.kind=="chorus" and
                (j==0 or phrases[j-1].kind!="chorus") for j,p in enumerate(phrases)
                if p.time<=f.track.elapsed+.2*s.span))
        v["line"].fill(0)
        v["marks"][:] = 1.
    v["t"] += b
    t,n = v["t"],e.beats-v["start"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["erase"] = 0. if e.snap else v["erase"]+b
    v["rub"] = 0. if f.pad["rub"].pressed else v["rub"]+b
    v["note"] += b
    if e.snap:
        v["turn"] *= -1
    if e.kick:
        v["page"] += 1
    v["deep"] += (max(e.rumble,f.audio.bass)-v["deep"])*(1-np.exp(-b/.1))
    low = min(1.,v["deep"])
    k,r = v["kick"],v["erase"]
    mirror,fold = n//8%2,n//16%2
    mode = (s.scene+v["drop"])%4
    burn = max(0.,min(1.,(12-s.since)/3))
    go = max(burn,s.drive)
    inverse = bool(v["drop"] and s.storm>.56) ^ f.pad["negative"].active
    v["marks"] *= np.exp(-b/(1.9 if inverse else 1.1))
    # A legato octave jump cuts a fresh sign even without a silent gap.
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["note"]>.23) or v["rub"]==0:
        v["syllable"] += 1
        which = (2 if h.pitch>.43 else 0) + v["syllable"]%2
        v["marks"][which] = 1.
        v.update(last=which,pitch=h.pitch,note=0.)
        v["slide"] += (.16+.36*h.pitch)*v["turn"]
    v["pen"] += (v["slide"]-v["pen"])*(1-np.exp(-b/.09))
    # The pencil changes direction at the ends of a stroke. It leaves a
    # patch of lead on the paper which can be physically erased.
    i,u,x,y = v["face"],v["u"],v["x"],v["y"]
    a = f.knob["slant"]*(1-2*mirror)
    across = x+a*y if mode in (0,2) else y-a*x
    if fold:
        across = np.abs(across)*2-1.
    swing = np.sin(np.pi*(t*(.48 if go>.45 else .19)+.24*v["pen"]))
    centre = (1+.6*abs(a))*swing
    pressure = f.knob["pressure"]
    edge = abs(across-centre)
    point = (edge<(.19+.29*low)*pressure)
    grain = .58+.42*v["grain"]
    v["line"] *= np.exp(-b/(.63+1.25*low))
    v["line"][point] = 1.
    eraser = abs(u*v["turn"]+.86-r*2.42)
    v["line"][eraser<.32] = 0.
    scroll = u + v["nib"]*a + .09*v["pen"]
    if mode==3:
        scroll = abs(scroll)-.24
    hatch = (2.4+.58*(mode==1))*scroll
    cut = abs(hatch-np.rint(hatch))
    thick = (.116+.086*low+.042*burn)*pressure
    stroke = cut<thick
    pencil = (.32+.66*go)*grain*(.25+.72*v["line"])
    # Clean holes in the rub become the white plan when the page flips.
    # First page carries a continuous line, second carries opposed slashes.
    # The two sheets on the last page cancel where both would print.
    if v["drop"]==2:
        stroke = abs(cut-.28)<thick*.78
    elif v["drop"]>=3:
        layer = (u-v["nib"]*a)*1.78-.24*v["pen"]+.17*t
        stroke = stroke ^ (abs(layer-np.rint(layer))<.15)
    ink = np.where(eraser<.26,.0,1.)
    if burn>.5 and v["drop"]==1:
        stroke = v["outer"] ^ (abs(across-centre)<.29)
    if inverse:
        draw(rgb,i,c["paper"],stroke*ink*(.39+.35*burn+.21*low)*(.67+.33*grain))
        draw(rgb,i,c["lead"],(~stroke)*point*.56)
    else:
        draw(rgb,i,c["lead"],stroke*ink*(.29+.64*pencil))
        draw(rgb,i,c["carbon"],(~stroke)*point*grain)
        draw(rgb,i,c["dent"],(edge<.09)*.78)
    draw(rgb,i,c["paper"],(abs(eraser-.29)<.06)*go*.72)
    # The kick folds the bottom margin sharply in half and opens it
    # towards the audience. The snare peels the upper corners back.
    j,z = v["side"],v["z"]
    offset = .17*v["hand"]*(1-2*mirror)
    pos = z+offset
    lower = np.abs(pos-.82+2.15*k)
    upper = np.abs(pos+.85-2.45*r)
    amount = np.where(v["high"],upper,lower)
    draw(rgb,j,c["dent"],(amount<.32)*(.29+.59*go))
    draw(rgb,j,c["paper"],(amount<.075)*go)
    holes = pos*3.1+(v["page"]%3)*.33
    draw(rgb,j,c["lead"],(abs(holes-np.rint(holes))<.088+.055*low)*(.24+.57*go))
    centre = np.abs(u) if not mirror else .87-np.abs(u)
    beat = np.abs(centre-1.41*k)
    draw(rgb,i,c["dent"],(beat<.24)*(~v["bar"])*(y<0)*go)
    if burn:
        j = v["back"]
        row = f.cube.xyz[j,1]*2.3 + t*(1 if v["drop"]%2 else -1)
        draw(rgb,j,c["lead"],(abs(row-np.rint(row))<.16)*burn)
    rgb *= s.light*(.16+.84*min(1.,max(0.,s.togo/8)))*(1-.26*h.shine)
    # A hard-edged embossed symbol on the corner lacing and an underline
    # on both adjacent beams, leaping to the next symbol on the next cut.
    i,g = v["corner"],v["sign"]
    cross = v["cross"]
    shape = cross if (v["drop"]+n//8)%2==0 else ~cross
    if v["drop"]>=3:
        shape = cross ^ ((g==0)|(g==3))
    level = v["marks"][g]
    margin = ((g==v["last"]) | (g==3-v["last"]))
    strength = np.maximum(level,.18+.41*go*margin+.63*burn)
    draw(rgb,i,c["paper"],shape*strength*s.hero_light)
    draw(rgb,i,c["lead"],(~shape)*margin*(.33+.51*low)*s.light*(1-burn))
    side = 2*(y>0).astype(int)+(x>0)
    tip = abs(u)>.64-.52*v["pitch"]
    mark = (side==v["last"]) & tip
    hit = max(h.level,np.exp(-v["note"]/.52))
    rgb[v["face"][mark]] *= 1-.83*hit
    draw(rgb,v["face"],c["paper"],mark*hit*s.hero_light)
    rgb *= min(1.,.16+3.6*f.energy)
