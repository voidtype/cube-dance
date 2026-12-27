"""A wet beer garden. A single coal goes from hand to hand with the chopped
voice, hot at the tip, a crooked grey paper behind it. Indigo rain streaks
past and the kick leaves spreading glass rings on the bench. A quick exit
just before the drop, then forty people come back for a light. A second
round sends the glow in two directions round a single glistening ring."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title":"I Only Smoke When I Drink", "artist":"nimino", "bpm":127.0, "seconds":198}
SWATCHES = {"rain":"#174bff", "wet":"#689cff", "paper":"#bbcede",
            "coal":"#fa3702", "drag":"#ff9a21", "spark":"#fff2b2"}
KNOBS = {"draught": Knob(1,.3,2), "drizzle": Knob(1,.4,1.65)}
PADS = {"round": Pad("fire","drag"), "pass back": Pad("toggle","coal")}


def setup(cube):
    a = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    # Unfold the front into eight half-edges,
    # zero at the left end of the top beam. The paper bends at a joint.
    scale = np.maximum(abs(x),abs(y))+.00001
    u,v = x/scale,y/scale
    route = np.where(v>=abs(u),1+u,np.where(u>=abs(v),3-v,np.where(-v>=abs(u),5-u,7+v)))
    face = np.flatnonzero(z>.79)
    bench = np.flatnonzero((y<-.77)|(cube.posts & (z>0)))
    weather = np.flatnonzero(cube.posts | (cube.rails & (y>0)))
    return dict(hero=Hero("voice",310,740), score=Score(), face=face, road=route[face],
                x=x,y=y,z=z, wet=bench, weather=weather, run=a.lane.astype(np.float32),

                beat=0, cup=1, pitch=.45, here=1., target=1., breath=9., clap=9.,
                drag=0., pours=[], rain=0., time=0., rush=99., crowd=0., turn=1,
                low=0., last=9., order=0)


def put(rgb,i,col,v):
    j = np.flatnonzero(v>.01)
    rgb[i[j]] += col*v[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",310,740),beat=0,here=1.,target=1.,breath=9.,clap=9.,
                 drag=0.,pours=[],rain=0.,rush=99.,crowd=0.,low=0.,last=9.,order=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    t = v["time"]
    v["rush"] += b
    v["breath"] += b
    v["last"] += b
    v["clap"] = 0. if e.snap else v["clap"]+b
    if s.drop or f.pad["round"].pressed:
        v.update(rush=0.,beat=e.beats,crowd=1.,order=v["order"]+1)
        if s.drop and f.track and f.track.phrase:
            v["order"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.2*s.span)
    n = e.beats-v["beat"]
    rush = v["rush"]
    entrance = max(0.,min(1.,(11-rush)/3))
    go = max(entrance,s.drive)
    double = v["order"]>0 and v["order"]%2==0
    way = -1 if bool(n//16%2)^f.pad["pass back"].active else 1
    scene = (s.scene+int(double))%4
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.15))
    bass = v["low"]
    # Each syllable is a new draw. A longer gap sends the cigarette to
    # the opposite hand, and a high note passes it over a neighbour.
    if h.note or (h.on and v["breath"]>.28 and abs(h.pitch-v["pitch"])>.22):
        jump = 3 if v["breath"]>1.5 else 2 if h.pitch>.59 else 1
        v["target"] += way*jump*.66
        v.update(breath=0.,pitch=h.pitch,turn=way)
    v["here"] += (v["target"]-v["here"])*(1-np.exp(-b/.108))
    v["drag"] = max(np.exp(-v["breath"]/.46),h.level*.82)
    drag = v["drag"]
    want = max(entrance,go*s.storm if v["order"] else 0.)
    v["crowd"] += (want-v["crowd"])*(1-np.exp(-b/1.1))
    # Falling water. Every strip gets a separate head and a tapered tail.
    # A clap gusts across the top and for a beat it rains sideways.
    v["rain"] += b*f.knob["drizzle"]*(.27+.49*go+.25*e.air)
    i = v["weather"]
    x,y,z,lane = (v[k][i] for k in ("x","y","z","run"))
    slant = .26*np.sin(t*.38)+.42*np.exp(-v["clap"]*3)
    d = (1.42*y+slant*x+.61*z+2*lane+v["rain"]*(.8+.37*lane))%1
    sheath = np.clip(1-d/(.26+.125*go),0,1)
    weight = np.where(z>.77,1.,.35+.24*go)
    put(rgb,i,c["rain"],sheath*weight*(.66+.34*bass))
    put(rgb,i,c["wet"],(d<.052)*weight*(.35+.54*e.air))
    if v["clap"]<.95:
        edge = x*way+.91-2.55*v["clap"]+.28*z
        put(rgb,i,c["paper"],(abs(edge)<.26)*(y>.77)*weight*(1-v["clap"])*.89)
    # A glass put down hard. Keep the last two prints. Bass swells the
    # water between the rings and washes it over the edge onto the posts.
    if (e.kick and v["last"]>.42) or s.drop:
        v["cup"] *= -1
        v["last"] = 0.
        v["pours"] = v["pours"][-1:]+[[0.,v["cup"]*(.49 if n//8%2 else .16)]]
    i = v["wet"]
    x,y,z = (v[k][i] for k in "xyz")
    width = .065+.16*bass
    rim = np.zeros_like(x)
    for print_ in v["pours"]:
        print_[0] += b
        age,spot = print_
        dist = np.sqrt((x-spot)**2+(z-.91)**2)+np.maximum(0.,1+y)
        radius = .17+age*(1.55 if scene!=2 else 2.1)
        ring = np.minimum(abs(dist-radius),abs(dist-radius+.42))
        np.maximum(rim,np.clip((width-ring)*19,0,1)*min(1.,max(0.,1.58-.72*age)),out=rim)
    put(rgb,i,c["wet"],rim*(.51+.33*go)*(1-.36*v["crowd"]))
    put(rgb,i,c["rain"],(abs(x)<.16+.57*bass)*(y<-.83)*(z>.72)*(.24+.63*bass))
    rgb *= s.light*(.17+.83*min(1.,max(0.,s.togo/8)))
    i,u = v["face"],v["road"]
    p = v["here"]+.064*np.sin(t*3)
    gap = ((p-u)*v["turn"]+4)%8-4
    # Forty independent coals. A breath passes round them in sequence.
    # They bunch in pairs, break into banks, and then mirror each other.
    crowd = v["crowd"]
    if crowd>.035:
        # The second crowd opens a clear aisle behind two bright leaders.
        # Four beats from the smoker to the opposite point, then back.
        if double:
            reach = abs(4.-abs(rush%8.-4.))
            split = abs(abs(gap)-reach)
            cell = (abs(gap)-reach)*3.25
        else:
            cell = u*5
        k = np.floor(cell).astype(int)
        theta = k*.47+t*(.76+.11*(k%3))
        ash = abs(cell-k-.5+.16*np.sin(theta))
        arc = abs(gap) if double else gap%8
        swell = .5+.5*np.cos(2.35*arc-1.6*t)
        draw = .28+.42*drag+.30*swell
        if scene==1:
            draw *= np.where((k%2)==n%2,1.,.38)
        elif scene==2:
            draw *= np.where((k//5%2)==n//2%2,1.,.19)
        elif scene==3:
            draw *= .56+.44*np.sin(.79*k+t)**2
        grow = (.145+.10*draw+.057*entrance)*f.knob["draught"]
        heat = np.clip((grow-ash)*12,0,1)*crowd
        if double:
            bank = np.clip((1.46-split)*3,0,1)
            heat *= .08+.92*bank
            put(rgb,i,c["drag"],(split<.26)*crowd)
            put(rgb,i,c["spark"],(split<.075)*crowd*.89)
            rgb[i[(split>.38)&(split<1.52)]] *= .58
        put(rgb,i,c["coal"],heat*(.72+.55*draw))
        put(rgb,i,c["drag"],(ash<.102)*heat*draw)
        put(rgb,i,c["spark"],(ash<.059)*heat*(swell>.68)*.74)
    # Break a dark notch for the single coal. Curl the paper up at the end.
    ember = (.135+.19*drag)*f.knob["draught"]
    wick = abs(gap)<ember
    paper = (gap>ember+.06)&(gap<ember+.51+.16*drag)
    rgb[i[wick|paper]] *= .13
    lit = s.hero_light*min(1.,max(.10,s.togo/2))
    put(rgb,i,c["paper"],paper*(.21+.26*v["run"][i])*lit)
    put(rgb,i,c["coal"],wick*lit)
    put(rgb,i,c["drag"],(abs(gap)<ember*.70)*(.57+.58*drag)*lit)
    put(rgb,i,c["spark"],(abs(gap)<.089)*drag*lit)
    rgb *= min(1.,.14+3.7*f.energy)
