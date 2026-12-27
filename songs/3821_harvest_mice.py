"""Two harvest mice sleep inside one tulip. The bass bows the stem, and
every little pitched call stirs an ear. The clap flicks the loose leaf.
Six rose petals fold out, apricot inside, and two ginger curls uncoil
with their tails still tied. Later openings roll round the cup in pairs,
then the mice swap sides under the petals and nestle down again."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Tender Love", "artist": "TroyBoi", "bpm": 121.0, "seconds": 279}
SWATCHES = {"leaf": "#398f16", "sap": "#a3df44", "rose": "#e00039",
            "heart": "#ff7840", "fur": "#ff8a08", "ear": "#fff2bb"}
KNOBS = {"bend": Knob(1., .2, 1.46), "breath": Knob(1., .22, 1.6)}
PADS = {"unfurl": Pad("fire","heart"), "nuzzle": Pad("hold","fur")}


def setup(cube):
    a = Place(cube)
    x,y,z = cube.xyz01.astype(np.float32).T
    axis = np.argmin(abs(cube.xyz),axis=1)
    # Unroll the arch over the DJ. The two mice can curl over a corner
    # without ever disappearing into the empty space inside the truss.
    arch = np.flatnonzero((z>.5)&(((axis==0)&(y>.5))|(axis==1)|
                                (cube.corners&(y>.5)))&~(cube.corners&(y<.5)))
    way = np.where((axis[arch]==0)&~cube.corners[arch],1+x[arch],
                   np.where(x[arch]<.5,y[arch],3-y[arch]))
    way[cube.corners[arch]] = np.where(x[arch][cube.corners[arch]]<.5,1.,2.)
    lane = (z[arch]>.945)
    floor = np.flatnonzero((axis==0)&(y<.5)&(z>.5)&cube.edges)
    sides = np.flatnonzero((axis==2)&cube.edges)
    # Six petals, nearest point of each one tied to a different corner.
    # The last two hinge over the far side of the top beam.
    petals = []
    for corner in (3,7,1,5,2,6):
        d = a.gaps[:,corner].astype(np.float32)
        i = np.flatnonzero((d<.52)&(a.near==corner))
        petals.append((i,d[i],cube.diagonals[i]))
    return dict(hero=Hero("lead",320,1060),score=Score(fade=False), arch=arch,u=way,lane=lane,
                floor=floor,x=x[floor],sides=sides,z=z[sides],top=y[sides]>.5,right=x[sides]>.5,
                petals=petals, t=0., bend=.0, speed=0., start=0, kick=9., clap=9.,
                bass=0., side=1, age=99., bloom=0, stir=np.zeros(2), pitch=.5, mouse=0, note=9.)


def add(rgb,i,tone,v):
    j = np.flatnonzero(v>.009)
    rgb[i[j]] += tone*v[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",320,1060), t=0.,bend=0.,speed=0.,start=0,
                 kick=9.,clap=9.,bass=0.,age=99.,bloom=0,note=9.)
        v["stir"][:] = 0.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    v["age"] += b
    v["note"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    if e.snap:
        v["side"] *= -1
    if s.drop or f.pad["unfurl"].pressed:
        v.update(age=0.,start=e.beats,bloom=v["bloom"]+1)
        if s.drop and f.track and f.track.phrase:
            seq = f.track.phrases
            v["bloom"] = max(s.drops,sum(p.kind=="chorus" and (not j or seq[j-1].kind!="chorus")
                                       for j,p in enumerate(seq) if p.time <= (f.track.elapsed or 0)+.14))
    age,k,cl,t = v["age"],v["kick"],v["clap"],v["t"]
    n = e.beats-v["start"]
    verse = n//16%2
    flip = (n//32+v["bloom"])%2
    act = (v["bloom"]-1)%4
    opening = max(0.,min(1.,(12-age)/3))
    go = max(s.drive,opening)
    bloom = max(opening,min(1.,s.storm*1.03) if v["bloom"] and age<64 else 0.)
    close = min(1.,max(0.,s.togo/9))
    bloom *= close
    # A damped spring takes the load of the bass. The flower dips quickly,
    # then gently springs back up the post and out over the roof.
    bass = v["bass"] = v["bass"]+(e.rumble-v["bass"])*(1-np.exp(-b/.16))
    goal = (.31*bass+.26*e.thump)*f.knob["bend"]*(1-.84*bloom)
    for _ in range(3):
        dt = min(.09,b/3)
        v["speed"] += dt*(32*(goal-v["bend"])-7.5*v["speed"])
        v["bend"] += dt*v["speed"]
    v["stir"] *= np.exp(-b/.58)
    if h.note or (h.on and v["note"]>.34 and abs(h.pitch-v["pitch"])>.21):
        v["mouse"] = 1-v["mouse"] if .24<h.pitch<.63 else int(h.pitch>=.63)
        v["stir"][v["mouse"]] = 1.
        v["note"],v["pitch"] = 0.,h.pitch
    if s.drop:
        v["stir"][:] = 1.
    # Both diaphragms move even in the quietest passages.
    breath = (.5+.5*np.sin(t*1.13),.5+.5*np.sin(t*.94+1.5))
    sway = .115*np.sin(t*.59)+.05*np.sin(t*1.21)
    at = 1.18+sway*(1-.7*bloom)+.34*bloom-v["bend"]
    i = v["arch"]
    u = 3-v["u"] if flip else v["u"]
    lane = v["lane"]
    # One long stem. The kick lifts sap from its foot to the cup.
    stem = (u<min(at-.12,1.28-.66*bloom))&(lane|(u<.37))
    add(rgb,i,c["leaf"],stem*(.39+.35*bass+.15*go))
    shoot = abs(u-min(1.,k*1.55)*at)
    add(rgb,i,c["sap"],(shoot<.135)*(u<at)*max(0.,1-k)*(.4+.6*go))
    # A broad pointed leaf curled back over the other post.
    furl = 2.55+.16*np.sin(.83*t)-.37*np.exp(-cl/.33)
    if verse:
        furl += .13*np.sin(2.11*t)
    vein = abs(u-furl)
    add(rgb,i,c["leaf"],(vein<.095+.10*bass+.09*e.crack)*(.4+.47*go))
    add(rgb,i,c["sap"],(vein<.061+.065*e.crack)*(.31+.53*e.crack))
    # The root ball sways with the bass and sends two runners out on the kick.
    j = v["floor"]
    x = (1-v["x"]) if flip else v["x"]
    root = abs(x-.24-.31*bass-.12*np.sin(t*.65))
    run = abs(abs(x-.5)-.46*min(1.,k*1.66))
    add(rgb,j,c["leaf"],(root<.115+.067*bass)*(.42+.51*go))
    add(rgb,j,c["sap"],(run<.093)*max(0.,1.2-1.6*k)*(.23+.77*go))
    # A slap at the leaf sends dew down the two side rails.
    j,z = v["sides"],v["z"]
    take = v["top"] ^ (v["right"]==(v["side"]>0))
    dew = abs(1-z-min(1.,1.36*cl))
    hat = max(0.,1-4*abs(f.audio.beat-.51))*min(1.,3.6*e.air)
    add(rgb,j,c["leaf"],take*(dew<.18)*max(0.,1.16-cl)*go)
    add(rgb,j,c["ear"],take*(dew<.066)*max(0.,1-cl)*go)
    add(rgb,j,c["sap"],v["top"]*(np.cos(31*z)>.65)*hat*.67)
    # Petal hinges. Red outside, a narrow lip, then a broad apricot lining.
    # After the first opening they fold in pairs, far to near, then in a spiral.
    orders = ((0,0,1,1,2,2),(1,2,0,0,2,1),(2,2,1,1,0,0),(0,1,3,2,4,5))
    for p,(j,d,lacing) in enumerate(v["petals"]):
        front = p<4
        delay = orders[act][p]*(.24 if act!=3 else .16)
        opened = bloom*min(1.,max(0.,.4+(age-delay)*1.6))
        curl = breath[p%2]
        nod = .5+.5*np.cos(t*(1.1 if verse else .66)+p*1.47)
        warm = (p==flip or (p==1-flip and go>.48))
        reach = opened*(.235+.085*nod+.055*e.crack)
        if not front:
            reach *= .70
        if warm:
            reach += .12*(1-opened)*(.5+curl)
        if reach<.014:
            continue
        rim = (d<reach)&(d>reach-.085)
        flesh = (d<reach-.09)&(~lacing)
        add(rgb,j,c["rose"],rim*(.63+.34*curl))
        add(rgb,j,c["heart"],flesh*(.34+.48*opened)*(.92 if front else .61))
        add(rgb,j,c["ear"],lacing*(d<reach)*opened*(.25+.55*h.shine))
    rgb *= (1-.16*h.shine)*(.23+.77*close)
    # Cup and mice. A pair of thin tails wind round each other on the
    # inside strips. Bright nose, dark hollow, round back and a twitching ear.
    cup = abs(u-at)
    add(rgb,i,c["rose"],(cup<.31+.069*h.level)*(1-bloom)*(.57+.33*h.shine)*close)
    nuzzle = f.pad["nuzzle"].held
    for m in range(2):
        direction = 2*m-1
        curl = breath[m]*f.knob["breath"]
        stir = v["stir"][m]
        spread = .149+.078*bloom+.026*curl
        if nuzzle:
            spread = .081
        if act>=2 and age<8:
            spread *= np.cos(np.pi*age/4)
        centre = at+direction*spread+.052*stir*direction
        delta = (u-centre)*direction
        fur = (.078+.025*curl+.031*stir+.016*bloom)
        body = (abs(delta)<fur)&(lane|(abs(delta)>.036))
        ear = (abs(delta-.68*fur)<.026+.043*stir)
        tail = (~lane)&(cup<abs(spread))&(np.cos(34*u+direction*t)>.04)
        level = (.44+.22*curl+.49*bloom+.42*stir)*(.45+.55*close)
        outline = (abs(delta)<fur+.038)
        rgb[i[outline]] *= .12
        add(rgb,i,c["fur"],body*level)
        add(rgb,i,c["ear"],ear*level*(.45+.76*stir))
        add(rgb,i,c["heart"],tail*bloom*.78)
    rgb *= min(1.,.18+4*f.energy)
