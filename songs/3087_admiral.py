"""One enormous ginger handlebar has appointed itself admiral. It rows
with its waxed ends, loses whiskers on every snare, then stops dead to
salute under a gold cap. The bass is a very rough sea. At the last chorus
each corner gets its own smaller, equally unreasonable commanding officer."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title":"L. Ron Hubbard's Moustache", "artist":"Mensa Group International", "bpm":180.0, "seconds":120}
SWATCHES = {"ginger":"#ff4804", "braid":"#ffb810", "wax":"#fff1ae", "surf":"#00dacc"}
KNOBS = {"curl":Knob(1.,.55,1.4), "chop":Knob(1.,.2,1.6)}
PADS = {"salute":Pad("hold","braid"), "fleet":Pad("toggle","ginger")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # The two halves bend round the lower corners and back along the
    # inner chords of the posts like the two ends of a hairpin.
    face = np.flatnonzero((z>.74)&(cube.posts|(y<-.74)))
    brim = np.flatnonzero((z>.74)&(y>.74)&~cube.posts)
    water = np.flatnonzero((z<=.74)&(y<-.74)&~cube.posts & (abs(x)>.76) & ~cube.corners)
    wakes = np.flatnonzero((abs(x)>.94)&(abs(z)<.74)&(y>.74))
    end = np.flatnonzero(cube.posts&(z<0)&(abs(x)>.94))
    # For the fleet, measure outwards along three axes from each corner.
    p = np.abs(cube.xyz/1.3)
    branch = p.argmin(1)
    distance = 1-p.min(1)
    near = np.flatnonzero(distance<.71)
    who = 4*(x>0)+2*(y>0)+(z>0)
    return dict(hero=Hero("bass",48,245), score=Score(), clock=0., beat=9., snip=9.,
                command=9., count=0, pitch=.4, start=0, bob=0., sea=0., low=0., cut=0,
                face=face, left=x[face]<0, jaw=abs(x[face]), up=y[face]+1,
                upright=cube.posts[face], seaedge=(y[face]<-.96)&(abs(x[face])<.76), outside=abs(x[face])>.94, lace=cube.diagonals[face],
                brim=brim, cap=x[brim], rim=y[brim]>.93, rear=end, leg=y[end],
                water=water, wave=x[water]*2.2+z[water]*3.8, foam=y[water]<-.96,
                speed=(cube.rng.random(cube.n)*.46+.77).astype(np.float32),
                wakes=wakes, rope=z[wakes], near=near, who=who[near], dist=distance[near],
                blade=branch[near], trim=cube.diagonals[near], front=z[near]>0,
                rates=np.array([.58,-.79,1.18,-.95,-1.31,.87,-.73,1.09],np.float32))


def add(rgb,i,tone,a):
    j = np.flatnonzero(a>.01)
    rgb[i[j]] += tone*a[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",48,245),beat=9.,snip=9.,command=9.,count=0,start=0,bob=0.,low=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,clock=0.,count=0)
    n = e.beats-v["start"]
    row, turn, act = n//8%2,n//16%2,s.scene%4
    fleet = (s.drops>0 and s.storm>.45) ^ f.pad["fleet"].active
    salute = (n%16==15 and s.drive>.32) or f.pad["salute"].held
    v["beat"] = 0. if e.kick or s.drop else v["beat"]+b
    v["snip"] = 0. if e.snap else v["snip"]+b
    if e.snap:
        v["cut"] ^= 1
    v["command"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.22 and v["command"]>.25):
        v.update(pitch=h.pitch,command=0.,count=v["count"]+1)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.12))
    k,r,low = v["beat"],v["snip"],v["low"]
    go = max(s.drive,min(1.,max(0.,(12-s.since)/3)))
    v["sea"] += b*(.6+low*1.15)*f.knob["chop"]
    if not salute:
        v["clock"] += b*(.37+.74*go)
    t = v["clock"]
    order = max(.75*h.level,np.exp(-v["command"]/.48))
    push = max(0.,1-k/.93)
    v["bob"] += (push-v["bob"])*(1-np.exp(-b/.09))
    # Breakers travel under the whiskers. Each kick throws a pair of
    # great oarfuls back along the gunwales. The snare takes the tips off.
    i = v["water"]
    swell = np.sin(v["wave"]*(1+.42*row)-v["sea"])
    crest = np.clip((swell-.16+.39*low)*2,0,1)
    add(rgb,i,c["surf"],crest*(.24+.33*go)*(.54+.46*low))
    add(rgb,i,c["wax"],v["foam"]*(swell>.74)*e.air*.37)
    i = v["rear"]
    height = -.63+.57*low+.23*np.sin(v["sea"]+np.sign(f.cube.xyz[i,0])*2)
    add(rgb,i,c["surf"],np.clip(1-abs(v["leg"]-height)/.35,0,1)*(.26+.4*go))
    i = v["wakes"]
    oar = v["rope"]-.74+1.94*k
    add(rgb,i,c["surf"],np.clip(1-abs(oar)/.4,0,1)*go*.69)
    shavings = abs(v["rope"]-.8+1.6*r*v["speed"][i])
    add(rgb,i,c["ginger"],(shavings<.22)*(.3+.65*go))

    if not fleet:
        i = v["face"]
        l,u,x,post = v["left"],v["up"],v["jaw"],v["upright"]
        # Bass growls alternate two styles of rowing. The kick digs both
        # tips into the sea, a new order sends one curling up to the cap.
        stroke = np.sin(t*2.35+l*(3.14 if row else .34))
        if act==2:
            stroke = np.sign(stroke)*np.sqrt(abs(stroke))
        winner = l==bool(v["count"]%2)
        cut = (l==v["cut"])*np.exp(-r/.44)
        length = .69+.39*stroke*go+.17*low-.34*v["bob"]+.4*order*winner
        length = length*f.knob["curl"]-.44*cut+.16*np.sin(min(r,1.5)*2.1)
        if salute:
            length = np.where(l==bool(turn),1.8,.48)
        length = np.clip(length,.28,1.83)
        # Wax doubles back on the inside rod. A black parting under the
        # nose stays visible even when both sides reach full size.
        root = (~post)&(x>.08+.12*e.thump)&(~v["lace"])&~v["seaedge"]
        sea = np.sin(7*x+v["sea"]+l*3.1)
        add(rgb,i,c["surf"],v["seaedge"]*(sea>.34-.45*low)*(.27+.5*go))
        bristles = np.sin(32*x+3.5*u+1.1*stroke)>.07
        outer = post&v["outside"]&(u<length)
        inner = post&(~v["outside"])&(u<length)&(u>length-.19-.14*h.level)
        add(rgb,i,c["ginger"],root*(.31+.55*bristles)*(.79+.21*go))
        add(rgb,i,c["ginger"],(outer|inner)*(.75+.25*order))
        add(rgb,i,c["braid"],((abs(u-length)<.115)&post)*(.49+.42*order))
        add(rgb,i,c["wax"],(inner&(abs(u-length+.18)<.065))*order)
        # Splash on the inside only, so the long red arm is never lost.
        splash = abs(u-.21-1.35*k+.74*k*k)
        add(rgb,i,c["surf"],(post&~v["outside"]&~inner)*(splash<.18)*(k<1.65)*go*.83)
        chips = abs(u-.36-r*v["speed"][i]*1.8)
        add(rgb,i,c["braid"],(chips<.18)*post*(l==v["cut"])*go)
        # A lopsided peaked cap slides above whoever just gave the order.
        i = v["brim"]
        centre = 0. if salute else .29*np.sin(t*.78)+.17*(1-2*v["cut"])*e.crack
        d = abs(v["cap"]-centre)
        band = np.where(v["rim"],.2+.12*low,.44+.14*v["bob"])
        add(rgb,i,c["braid"],(d<band)*(.52+.34*go))
        add(rgb,i,c["wax"],(d<.074+.09*h.pitch)*(.47+.5*order))
        if salute:
            add(rgb,i,c["ginger"],(d>.64)*.69)
    else:
        # Eight independent drills. At first they all face the audience,
        # then the columns shear, swap arms and salute in pairs.
        i,q,d,arm = v["near"],v["who"],v["dist"],v["blade"]
        sync = max(0.,1-s.since/4)
        rot = (t*v["rates"]+np.arange(8)*.65)*(1-sync)
        if salute:
            rot[:] = 0.
        cap = (np.floor(rot).astype(int)+1+row)%3
        caparm = arm==cap[q]
        wave = np.sin(3.1*rot)[q]
        reach = .39+.12*wave*np.where((arm-cap[q])%3==1,1,-1)+.16*push+.11*order
        reach *= f.knob["curl"]
        front = np.where(v["front"],1.,.54)
        whisker = (~caparm)&(d<reach)&~v["trim"]&((d>.071)|v["front"])
        peak = caparm&(d<.21+.11*low)&~v["trim"]
        add(rgb,i,c["ginger"],whisker*front*(.8+.2*push))
        add(rgb,i,c["braid"],peak*front*(.56+.34*order))
        tip = (abs(d-reach)<.055)&~caparm
        add(rgb,i,c["wax"],tip*front*(.65+.23*order))
        chief = (q==1+2*(v["count"]%4))
        add(rgb,i,c["surf"],v["trim"]*front*(.31+.65*chief*order))
    rgb *= s.light*(.2+.8*min(1.,max(0.,s.togo/8)))*min(1.,.15+3*f.energy)
