"""One bite too many. A puffed blue sleeve pushes out of a little amber
window. Each high stab walks four white fingers farther up the door frame.
On the drop the sleeve shrinks to a blue crumb under two enormous listening
ears. Bass bends their tips, the snare folds one over, and kicks kick the
crumb across the sill. The ears crisscross next time and finally stand
upside down while the room tumbles about them."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Lick It feat. Skrillex", "artist": "Kaskade", "bpm": 128.0, "seconds": 214}
SWATCHES = {"puff":"#219aff", "fold":"#163dcb", "fur":"#fff3e7",
            "lining":"#ff6392", "lamp":"#ff8a12"}
KNOBS = {"Sleeve":Knob(1.,.58,1.42), "Flop":Knob(1.,.32,1.65)}
PADS = {"Bite":Pad("fire","puff"), "Inverted":Pad("toggle","lining")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Each ear follows a post and can bend over either corner onto the roof.
    depth = cube.rails & (abs(x)>abs(z))
    front = (z>0)&~depth
    post = front & (cube.posts|cube.corners)
    bars = front & ~post
    edge = np.flatnonzero(front)
    house = np.flatnonzero(~front)
    inner = (abs(x)<.91)&cube.posts
    return dict(score=Score(),hero=Hero("lead",350,820), edge=edge, room=house,
                x=x[edge], y=y[edge], post=post[edge], lining=inner[edge],
                side=np.sign(x[edge]), bar=bars[edge], lace=cube.diagonals[edge],
                wood=np.where(depth,z,np.where(cube.posts,y,x))[house],
                high=y[house]>0, deep=depth[house], left=x[house]<0,
                tick=0., reach=-.4, goal=-.4, tap=0, kick=9., snap=9.,
                note=9., flop=1, bite=99., mouse=0., from_x=0., to_x=0.,
                size=0., low=0., start=0, game=0, count=0)


def paint(rgb,i,col,amount):
    j = np.flatnonzero(amount>.008)
    rgb[i[j]] += col*amount[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",350,820),tick=0.,reach=-.4,goal=-.4,tap=0,
                 kick=9.,snap=9.,note=9.,bite=99.,size=0.,low=0.,game=0,
                 start=0,count=0,mouse=0.,from_x=0.,to_x=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["tick"] += b
    t = v["tick"]
    if s.drop:
        v.update(start=e.beats,game=s.drops,tap=0,count=0)
        if f.track and f.track.phrase:
            q = f.track.phrases
            v["game"] = max(s.drops,sum(p.kind=="chorus" and (not j or q[j-1].kind!="chorus")
                          for j,p in enumerate(q) if p.time<=(f.track.elapsed or 0)+.2*s.span))
    v["bite"] = 0. if s.drop or f.pad["Bite"].pressed else v["bite"]+b
    n,game = e.beats-v["start"],v["game"]
    answer = n//8%2
    if h.note:
        v["tap"] += 1
        v["goal"] = .62*np.sin(.85*v["tap"])+.29*(h.pitch-.5)
    v["note"] = 0. if h.note else v["note"]+b
    v["reach"] += (v["goal"]-v["reach"])*(1-np.exp(-b/.135))
    if e.snap:
        v["flop"] *= -1
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.kick or s.drop:
        v["from_x"] = v["mouse"]
        v["count"] += 1
        v["to_x"] = (-.61,.28,-.23,.59,0.)[v["count"]%5]*(-1 if answer else 1)
        v["kick"] = 0.
    else:
        v["kick"] += b
    k,a = v["kick"],v["snap"]
    v["mouse"] = v["to_x"]+(v["from_x"]-v["to_x"])*max(0.,1-2*k)**2
    v["low"] += (min(1.,max(e.rumble,f.audio.bass))-v["low"])*(1-np.exp(-b/.12))
    low = v["low"]
    burst = np.clip((11-v["bite"])/3,0,1)
    go = max(s.drive,burst)
    tiny = max(burst,float(game>0 and s.storm>.58 and s.togo>12))
    v["size"] += (tiny-v["size"])*(1-np.exp(-b/(.071 if tiny else 1.2)))
    ears = v["size"]
    big = 1-ears
    hit = max(h.level,np.exp(-v["note"]/.36))
    # Window shutters. The bass opens the slats. A kick spreads warm
    # lamplight away from the sill, a clap slams the upper shutters shut.
    i,w = v["room"],v["wood"]
    high,deep = v["high"],v["deep"]
    tilt = (.11+.16*ears)*np.sin(t*.84)*np.where(v["left"],1,-1)
    groove = (w+tilt)*np.where(deep,1.85,1.25)
    panel = abs(groove-np.rint(groove))<(.063+.057*low)
    warm = panel*deep*(.33+.32*go)*big
    paint(rgb,i,c["lamp"],warm)
    ripple = np.abs(w-.77+1.86*min(1.,k*1.24))
    clap = np.abs(w+.78-1.88*min(1.,a*1.45))
    paint(rgb,i,c["puff"],(ripple<.22+.09*low)*~high*deep*max(0.,1-k)*go)
    paint(rgb,i,c["lining"],(clap<.26)*high*deep*max(0.,1-a)*go)
    if ears>.02:
        paint(rgb,i,c["fold"],panel*ears*(.42+.4*low)*deep)
        hat = max(0.,1-abs(f.audio.beat-.5)*5)*e.air
        paint(rgb,i,c["fur"],deep*high*(abs(groove-np.rint(groove))>.41)*hat*ears)
    rgb *= s.light
    i,x,y,post = v["edge"],v["x"],v["y"],v["post"]
    side,bar = v["side"],v["bar"]
    if big>.015:
        # One exaggerated elbow, caught on the corner. Across the square
        # only the cuff and separate fingers get through the window.
        hand = -1 if (n//16+game)%2 else 1
        swell = max(e.lift,min(1.,s.opened/16)*go)
        centre = -.65+.61*np.sin(t*.42)+.46*swell
        r = (.52+.32*swell+.23*low+.19*e.thump)*f.knob["Sleeve"]
        d = np.hypot(x+hand*.86,y-centre)
        puff = np.clip((r-d)*14,0,1)
        pleat = .65+.35*np.cos(14*d-3*t)
        paint(rgb,i,c["puff"],puff*pleat*(pleat>.39)*big*s.light*(.65+.35*go))
        paint(rgb,i,c["fold"],(abs(d-r-.095)<.067)*big*s.light)
        # A band of light thrown up under the eaves when a snare hits.
        beam = (abs(x)<.29+.55*e.crack)&bar&(y>0)
        paint(rgb,i,c["lamp"],beam*big*(.38+.55*e.crack)*s.light)
        dy = (y-v["reach"])*(-1 if answer else 1)
        glove = post&(side==hand)
        fingers = (dy>-.04)&(dy<.44)&(np.cos(54*dy)>-.23)
        palm = (dy>-.34)&(dy<-.04)
        paint(rgb,i,c["fur"],glove*(palm|fingers)*big*(.55+.59*hit)*s.hero_light)
        paint(rgb,i,c["puff"],glove*(abs(dy+.49)<.089)*big*s.hero_light)
    if ears>.015:
        upside = (game>=3 and not answer) != f.pad["Inverted"].active
        up = -y if upside else y
        # Distance from root to tip. Each sharp sound hinges one ear,
        # exposing its pink inside as the tip turns onto the crossbar.
        path = np.where(post,up+.84,2.54-abs(x))
        bend = max(0.,1-a*1.23)*(side==v["flop"])
        flex = np.sin(t*1.57+side*(1.57 if game==2 else .78))
        length = 1.59+(.56*flex+.61*bend-.43*low)*f.knob["Flop"]+.41*burst
        if game==2:
            length += side*.39*(1-2*answer)
        root = .24+.31*low+.12*np.sin(t*3.14)
        tip = np.clip(length,1.01,2.5)-path
        shape = (path>root)&(tip>0)&(post|(up>0))
        velvet = v["lining"]&(tip>.21)&(path>root+.18)
        accent = side==(1 if v["tap"]%2 else -1)
        paint(rgb,i,c["fur"],shape*~velvet*ears*(.66+.29*burst+.3*hit*accent)*s.light)
        paint(rgb,i,c["lining"],velvet*ears*(.65+.5*low)*s.light)
        # High stabs flick a notch down the inside of the answering ear.
        notch = abs(path-(1.76-.92*h.pitch-.94*min(1.,v["note"])))
        paint(rgb,i,c["fur"],(notch<.17)*post*accent*hit*ears*s.hero_light)
        dx = abs(x-v["mouse"])
        sill = bar&(up<0)
        paint(rgb,i,c["fold"],sill*(abs(dx-1.7*k)<.18)*ears*go*s.light)
        paint(rgb,i,c["puff"],sill*(dx<.105+.09*e.thump)*ears*1.5*s.hero_light)
    rgb *= (.18+.82*min(1.,3*f.energy))*(.19+.81*min(1.,max(0.,s.togo/7)))
