"""Air. A tawny bag of wind swells against silver cords on the left mast.
Each clear note prises another loop off the neck. At the drop the skin
collapses and four winds pour out of the knot. They curl round the crowd
in pairs, dive down the sides and tug the remains of the bag behind them.
The second squall turns back on itself and the third braids the tails."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Air", "artist": "Outrun", "bpm": 170.0, "seconds": 232}
SWATCHES = {"hide": "#eb7c20", "seam": "#ffd586", "cord": "#e0f3ff",
            "ice": "#138aff", "jade": "#00ec85", "dust": "#ffad32", "plum": "#cb15ff"}
KNOBS = {"gust": Knob(1.,.4,1.7), "tails": Knob(1.,.55,1.4)}
PADS = {"untie": Pad("fire","jade"), "backwind": Pad("toggle","plum")}


def setup(cube):
    at = Place(cube)
    x,y,z = cube.xyz.T
    # Unroll the front and two flanks. The inner chords curve behind
    # the outer ones, so a curl can turn without breaking at the corner.
    paths = []
    for u,depth in ((x,z),(-z,-x),(z,x)):
        a = np.arctan2(u,y)
        t = (a+np.pi*.25)*(2/np.pi)
        j = np.flatnonzero(depth>.97)
        bow = (1.3-depth[j])+.6*(1.3-np.maximum(abs(u[j]),abs(y[j])))
        paths.append((j,t[j].astype(np.float32),bow*np.sin(3.14*t[j]),bow*np.cos(3.14*t[j]),
                      at.lane[j].astype(np.float32)))
    sack = np.flatnonzero((z>.98) & ((x<-.97) | (y>.98)))
    mast = np.flatnonzero((abs(x)>.98) & (z>.98) & cube.posts)
    low = np.flatnonzero((y<-.98) & (z>-.93))
    stays = np.flatnonzero(cube.rails & (y>.98) & (abs(z)<1.01))
    return dict(stays=stays, depth=1.-z[stays], phase=x[stays]*1.1,
                score=Score(), hero=Hero("lead",310,880), paths=paths,
                sack=sack, x=x[sack]+1.16, y=y[sack]-.88, lace=at.lane[sack].astype(np.float32),
                mast=mast, high=y[mast], left=x[mast]<0, outer=abs(x[mast])>1.15,
                low=low, beach=np.where(abs(x[low])<1.01,abs(x[low]),2.-z[low]),
                grain=at.grain[low], clock=0., age=100., kick=9., snare=9., note=9.,
                origin=0, turns=0, turn=0., knot=0, pitch=.5, pressure=.25,
                wind=np.zeros(4), gust=np.zeros(4), current=0, blowing=0.)


def ribbon(rgb,path,head,way,length,power,tone,tip,time,twist):
    i,t,sine,cosine,lane = path
    bend = (sine*np.cos(time)+cosine*np.sin(time))*twist + .20*lane
    lag = way*(head-t)+bend
    lag -= 4*np.floor((lag+.04)*.25)
    ix = np.flatnonzero(lag<length)
    d = lag[ix]/length
    # One sharp silver lip, a hollow, then a long taper with a second curl.
    body = np.clip(1.-d,0,1)*(.77+.23*np.cos(11*d+lane[ix]*2))
    lip = np.clip(1.-abs(lag[ix]-.04)*8,0,1)
    j = i[ix]
    for channel in range(3):
        rgb[j,channel] += (body*tone[channel] + lip*(tip[channel]*.87))*power


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(age=100., kick=9., snare=9., note=9., knot=0, turns=0,
                 blowing=0., origin=0, hero=Hero("lead",310,880))
        v["wind"][:],v["gust"][:] = 0.,0.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    t = v["clock"]
    v["age"] += b
    v["note"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snare"] = 0. if e.snap else v["snare"]+b
    if s.drop or f.pad["untie"].pressed:
        v.update(age=0.,origin=e.beats,blowing=1.,knot=0)
        v["turns"] += 1
        if s.drop and f.track and f.track.phrase:
            v["turns"] = 1+sum(p.kind=="chorus" and f.track.phrases[k+1].kind!="chorus"
                               and f.track.phrases[k+1].time<(f.track.elapsed or 0)
                               for k,p in enumerate(f.track.phrases[:-1]))
        v["wind"][:] = ((0.,0.,3.,1.) if v["turns"]==1 else
                        (0.,0.,1.,3.) if v["turns"]==2 else (2.,2.,0.,2.))
        v["gust"][:] = 1.
    age = v["age"]
    squall = min(1.,max(0.,(12-age)/3))
    n = e.beats-v["origin"]
    act = (s.scene+v["turns"])%4
    push = max(s.drive,squall)
    free = max(squall, float(v["turns"]>0 and s.calm<6 and s.togo>12)*push)
    v["blowing"] += (free-v["blowing"])*(1.-np.exp(-b/1.8))
    loose = v["blowing"]
    v["pressure"] += (e.rumble-v["pressure"])*(1-np.exp(-b/.17))
    bass = v["pressure"]
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.17 and v["note"]>.27):
        v.update(note=0., pitch=h.pitch, knot=(v["knot"]+1)%5)
        v["current"] = (v["current"]+1+2*(h.pitch>.5))%4
        v["gust"][v["current"]] = 1.
    note = max(.65*h.level,np.exp(-v["note"]/.46))
    thud = np.exp(-v["kick"]/.48)
    snap = np.exp(-v["snare"]/.42)
    v["gust"] *= np.exp(-b/.68)
    if e.kick:
        v["gust"][1] = 1.
    if e.snap:
        v["gust"][0] = 1.

    # The bag sags away from the yardarm. The cinch bites deeper with
    # every syllable. Its loose end keeps flapping when the leather folds.
    i,x,y = v["sack"],v["x"],v["y"]
    sway = .25*np.sin(.57*t)+.22*thud
    r = np.hypot(x-.12-sway, y+.08+.36*(1.-bass))
    size = (.75+.37*bass+.10*np.sin(.32*t))*(1.-.78*loose)
    skin = np.clip((size-r)*13,0,1)
    thread = abs(r-.46*size-.075*np.sin(v["lace"]*8+t))<.053
    hem = abs(r-size)<.05
    rgb[i] = ((skin*(~thread))[:,None]*c["hide"]*(.44+.43*bass) +
              (hem | (thread & (r<size)))[:,None]*c["seam"]*.77)
    i,Y = v["mast"],v["high"]
    fold = .34*np.sin(t*2.1+v["outer"]*1.4)
    flap = v["left"] & (abs(Y-.43-fold)<.25)
    rgb[i[flap]] += c["hide"]*loose*.83
    # Silver rope runs over the two masts. Snare snaps its bight from
    # one side to the other. The live knot jumps in pitch on each note.
    knot = -.62+1.22*v["pitch"]
    loop = (Y+.23*np.sin(.5*t)+.19*v["outer"])*2.5
    line = (abs(loop-np.rint(loop))<.13) & (~v["left"] | (Y<-.24))
    whip = abs(Y-np.where(v["left"],1.,-1.)*(1.12-2.45*v["snare"]))<.3
    rgb[i] += c["cord"]*((line*.43*(1-loose)+whip*snap*push)[:,None])
    # Spray lifts off both sides of the keel with each low hit.
    i,d = v["low"],v["beach"]
    sea = .5+.5*np.sin(5*d-1.52*t)
    wake = 2.75*v["kick"]-d
    foam = np.clip(1.-abs(wake-.21)/.67,0,1)
    spray = (v["grain"]<.14+.4*e.air)*sea
    rgb[i] += c["jade"]*((foam+.42*spray)*(.17+.83*push))[:,None]
    # The snare catches the sails on both upper stays. Wind tears the
    # cloth into long pennants, which lift from opposite ends in the braid.
    i = v["stays"]
    d = v["depth"]
    crest = np.sin(4.2*d+t*1.3+v["phase"])
    reach = .18+.52*bass+.55*snap
    silk = (d<reach) & (crest>-.33) & (d>.04)
    rgb[i[silk]] += c["plum"]*(.31+.53*push)*(.55+.45*loose)
    rgb *= 1.-.23*note
    # Two winds steal through the seams before the knot comes undone.
    # Four at release. The side ribbons turn onto the front for the braid.
    direction = -1 if f.pad["backwind"].active else 1
    for j,tone in enumerate(("ice","jade","plum","dust")):
        side = j>=2
        way = (1 if j%2==0 else -1)*direction
        if (v["turns"]==2) ^ (n//16%2 and act!=1):
            way = -way
        run = v["gust"][j]
        speed = (.24,.28,.31,.21)[j]+.17*bass+.35*run
        if age<2.:
            speed += .46
        v["wind"][j] += b*speed*way*f.knob["gust"]*(.36+.64*push)
        head = v["wind"][j]
        if side:
            path = v["paths"][j-1]
            if (act==3 or n//8%2) and age>2.5 and (n//4+j)%2:
                path = v["paths"][0]
            power = loose*(.81+.29*run)
        else:
            path = v["paths"][0]
            power = (.32+.42*push+.24*run)*(.63+.37*loose)
        if power<.04:
            continue
        length = (.81+.47*bass+.43*run+.41*squall)*f.knob["tails"]
        if n//8%2 and not side:
            length *= 1.25
        ribbon(rgb,path,head,way,length,power,c[tone],c["cord"],t*1.15+j,
               .38+.68*(act in (2,3)))
    rgb *= s.light*(.16+.84*min(1.,max(0.,s.togo/8)))
    i = v["mast"]
    pull = abs(Y-knot-.13*np.sin(t+v["knot"]))<.11+.16*note
    pick = v["left"] == bool(v["knot"]%2)
    rgb[i[pull & pick]] += c["cord"]*(.32+.89*note)*s.hero_light
    rgb *= min(1.,.2+3*f.energy)
