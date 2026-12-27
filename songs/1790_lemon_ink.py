"""All I Know in invisible ink. A copper iron rolls over a cream page,
toasting the singer's syllables into strokes of brown that slowly cool.
The first drop prints the whole street map at once. The vocal points out
addresses, the kick stamps junctions and a snare crosses out a street.
The second pass unfolds the map from paired creases, inside out."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "All I Know - M&F's Rolling Out DJ Mix", "artist": "Matrix & Futurebound, Luke Bingham", "bpm": 174.0, "seconds": 260}
SWATCHES = {"paper": "#ffe7b8", "iron": "#ff2503", "ink": "#933006",
            "copper": "#ee610b", "lemon": "#ffe24d"}
KNOBS = {"roll": Knob(1., .45, 1.9), "cool": Knob(1., .42, 2.0)}
PADS = {"stamp": Pad("fire","lemon"), "unfold": Pad("hold","iron")}
CELLS = 384


def setup(cube):
    x,y,z = cube.xyz.T
    a = np.stack((abs(x),abs(y),abs(z)))
    axis = a.argmin(0)
    # Page reads clockwise, starting at the middle of the top margin.
    # Keep the corner's own crossed strokes at each intersection.
    u = np.where(abs(x)>abs(y),np.where(x>0,1-y/2.3,3+y/2.3),
                 np.where(y>0,x/2.3,2-x/2.3))%4
    page = np.flatnonzero((z>0)&((axis!=2)|cube.corners))
    depth = np.flatnonzero((axis==2)&cube.rails)
    reverse = np.flatnonzero((z<0)&((axis!=2)|cube.corners))
    cross = np.maximum(abs(x),abs(y))>1.15
    lane = cross.astype(int)+2*(abs(z)>1.15).astype(int)
    number = np.floor((u+.5)*8).astype(int)
    # Cartographer's marks. The main road changes chord at every block.
    # Short side streets end in a dot, a wide avenue joins each crossing.
    offset = (u+.5)*8-number
    highway = lane==((number//2+number//5)%4)
    side = (offset<.29)&(lane==(number+2)%4)
    avenue = (number%4==0)&(offset<.29)
    road = (highway | side | avenue | cube.diagonals)
    return dict(hero=Hero("voice",410,1120),score=Score(),page=page,depth=depth,back=reverse,
                cell=(u[page]*CELLS/4).astype(int)%CELLS, u=u[page],lane=lane[page],
                cross=cross[page], street=road[page], turn=cube.diagonals[page],
                rear=u[reverse], faint=road[reverse],d=(1.15-z[depth])/2.3,
                corner=(np.sign(x[depth])+2*np.sign(y[depth])),outer=cross[depth],
                heat=np.zeros(CELLS,np.float32), letters=np.zeros(CELLS,int),
                roll=0.,target=0.,phase=0.,note=9.,snap=9.,kick=9.,seal=9.,
                word=0,arm=0,mark=.0,turns=0,low=0.,second=False)


def lay(rgb,i,tone,power):
    k = np.flatnonzero(power>.012)
    rgb[i[k]] += tone*power[k,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(roll=0.,target=0.,phase=0.,note=9.,snap=9.,kick=9.,seal=9.,
                 word=0,turns=0,low=0.,second=False,hero=Hero("voice",410,1120))
        v["heat"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    b,e = f.dt/s.span,s.ear
    v["phase"] += b
    v["note"] += b
    v["seal"] += b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    if s.drop:
        v.update(phase=0.,turns=0,second=s.drops%2==0)
        if f.track and f.track.phrase:
            v["second"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                              for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0))>=2
    if e.snap:
        v["arm"] = (v["arm"]+1)%4
    if e.kick or s.drop:
        v["turns"] += 1
    fan = min(1.,max(0.,(10-s.since)/2))
    go = max(fan,s.drive)
    plan = max(fan,float(f.pad["unfold"].held),s.storm if s.drops else 0.)
    mapped = plan>.58
    t,second = v["phase"],v["second"]
    act = (s.scene+int(second))%4
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.18))
    bass = v["low"]
    hit = max(0.,1-v["kick"]*1.37)
    if h.note or f.pad["stamp"].pressed:
        v["word"] += 1
        v["target"] += .17+.15*h.pitch
        v["note"] = 0.
        v["mark"] = ((v["word"]*(3 if second else 1))%4+.56*(h.pitch-.5))%4
    if f.pad["stamp"].pressed:
        v["seal"] = 0.
    # Write the actual phrases into a circular strip of paper. The nib
    # splits across two chords on a strong vowel. Unvoiced gaps stay bare.
    prev = v["roll"]
    push = v["target"]*(1-np.exp(-b/.12))
    v["target"] -= push
    v["roll"] += (b*(.088+.105*go+.12*bass)+push)*f.knob["roll"]
    head = v["roll"]%4
    v["heat"] *= np.exp(-b/(4.3*f.knob["cool"]))
    slots = np.arange(int(prev*CELLS/4),int(v["roll"]*CELLS/4)+1)
    nib = (slots//6+v["word"]+int(h.pitch*3))%4
    v["letters"][slots%CELLS] = nib
    v["heat"][slots%CELLS] = min(1.,.55+.37*h.level+.27*np.exp(-v["note"]/.35))
    i,u = v["page"],v["u"]
    lane = v["lane"]
    k = v["cell"]
    ink = v["heat"][k]
    stroke = (lane==v["letters"][k]) | ((ink>.63)&(lane==(v["letters"][k]+1)%4))
    gap = (head-u+2)%4-2
    # Paper margins and scorched words give way to a network of streets.
    if plan<.99:
        paper = (abs(gap)<.76)&(gap<-.14)&v["cross"]
        lay(rgb,i,c["paper"],paper*(.48+.27*h.level)*(1-plan))
        lay(rgb,i,c["ink"],stroke*ink*1.59*(1-plan))
        lay(rgb,i,c["copper"],stroke*ink**2*(1-plan))
    if mapped:
        flip = int(t/8)%2
        road = v["street"]
        if act==2 and flip:
            road = (lane==(v["letters"][k]+2)%4) | v["turn"] | (ink>.59)
        lay(rgb,i,c["copper"],road*(.57+.36*bass+.27*fan))
        lay(rgb,i,c["lemon"],v["turn"]*(.45+.43*fan))
        # Iron is laid flat on all four margins. Then a fold doubles
        # back on itself, revealing pairs of streets from the centre.
        if second:
            dist = abs(u-np.rint(u))
            g = dist-.48*abs(np.sin(t*np.pi/4))
        else:
            g = (u-t*.25+.5)%1-.5
        if not fan:
            # After the fold, alternate double print, single address
            # and a pair of converging redaction bars.
            pages = (2.,4.,2.,1.)[act]
            where = abs(u-2) if flip else u
            g = (where-head+pages/2)%pages-pages/2
        iron = abs(g)<.063+.038*fan
        lay(rgb,i,c["iron"],iron*1.14)
        lay(rgb,i,c["paper"],(abs(g)<.032)*(.68+.25*fan))
    else:
        lay(rgb,i,c["iron"],(abs(gap)<.19+.06*h.level)*1.16)
        lay(rgb,i,c["copper"],(abs(gap+.13)<.036)*.81)

    # Kick stamps a broad diamond across a junction and the two roads
    # either side. Snare strikes out one line in the singer's notebook.
    stamp = (v["turns"]*(1 if act!=1 else 3)+.5)%4
    dist = abs((u-stamp+2)%4-2)
    if second and mapped:
        dist = np.minimum(dist,2-dist)
    lay(rgb,i,c["iron"],(dist<.09+.29*hit)*(.48+.51*hit)*go)
    lay(rgb,i,c["lemon"],(abs(dist-.26+.21*hit)<.11)*hit*go)
    strike = (u-v["arm"]+2)%4-2
    pen = v["snap"]*1.45-.46
    lay(rgb,i,c["paper"],(abs(strike-pen)<.175)*max(0.,1-v["snap"])*(.43+.52*go))

    # Bass opens the cross streets back into the cube in pairs. Each
    # intersection leaves a short parallel mark on the reverse of the page.
    j,d = v["depth"],v["d"]
    at = .32+.18*np.sin(t*1.44+v["corner"])+.28*bass
    width = .068+.125*bass+.042*fan
    pair = (abs(v["corner"])==(1 if int(t/4)%2 else 3)) | (v["outer"] & (fan>.5))
    lay(rgb,j,c["copper"],(abs(d-at)<width)*pair*(.38+.52*go+.21*fan))
    lay(rgb,j,c["ink"],(abs(d-at-.29)<.085)*v["outer"]*pair*go)
    lay(rgb,j,c["iron"],(abs(d-1.35*v["kick"])<.15)*hit*go*(~pair))
    j,r = v["back"],v["rear"]
    fold = abs(r-np.rint(r)) if mapped else abs((head-r+2)%4-2)
    lay(rgb,j,c["ink"],v["faint"]*(fold<.15+.16*bass)*(r.astype(int)==v["arm"])*(.51+.48*go))
    if mapped:
        lay(rgb,j,c["iron"],(abs(fold-.35*hit)<.058)*v["faint"]*(.6+.4*fan))
    rgb *= s.light*(.23+.77*min(1.,max(0.,s.togo/8)))*(.9+.18*fan)

    # A bright address on the map, or the live writing edge of the iron.
    point = v["mark"] if mapped or v["seal"]<1 else head
    delta = abs((u-point+2)%4-2)
    fresh = np.exp(-v["note"]/.46)
    lay(rgb,i,c["paper"],(delta<.065+.10*fresh)*(.49+.52*h.level+.49*fresh)*s.hero_light)
    lay(rgb,i,c["lemon"],(abs(delta-.26)<.059)*fresh*s.hero_light)
    rgb *= min(1.,.2+3.5*f.energy)
