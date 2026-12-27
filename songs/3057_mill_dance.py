"""Footloose in the mill. Slatted sunlight on two walls, one pair of shoes on the boards.
Each syllable sends a black shadow swinging across the rafters opposite a bright hand.
The kick stamps a heel, the bass drags the toe and a snare throws dust up the posts.
The shutters close. On the break the town joins in, twelve pairs of boots hitting the
boards together, then kicking up the walls in rows. Another break turns the dance upside down.
"""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Footloose", "artist": "Kenny Loggins", "bpm": 174.17, "seconds": 227}
SWATCHES = {"wheat":"#ff9c23", "honey":"#ea4806", "dust":"#ffecad",
            "cherry":"#ff1232", "denim":"#1872ff", "tan":"#ffaf62"}
KNOBS = {"stride":Knob(1.,.35,1.5), "slats":Knob(1.,.55,1.6)}
PADS = {"stomp":Pad("fire","dust"), "town":Pad("hold","cherry")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Each floorboard runs from -.8 to .8, three couples on a board.
    side = abs(x)>abs(z)
    u = np.where(side, -z*np.sign(x), x*np.sign(z))
    board = np.where(side,np.where(x>0,1,3),np.where(z>0,0,2))
    floor = np.flatnonzero(cube.rails & (y<0))
    roof = np.flatnonzero(cube.rails & (y>0))
    wall = np.flatnonzero(cube.posts)
    knots = np.flatnonzero(cube.corners)
    return dict(score=Score(), hero=Hero("voice",370,1010), x=x,y=y,z=z, u=u,
                board=board, floor=floor,roof=roof,wall=wall,knots=knots,
                grain=cube.rng.random(cube.n).astype(np.float32), diag=cube.diagonals,
                foot=1, hand=1, kick=8., snap=8., time=0., swing=0., aim=0.,
                start=0, note=8., bass=0., stamp=9.)


def paint(rgb,i,col,a):
    j = np.flatnonzero(a>.01)
    rgb[i[j]] += col*a[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",370,1010),kick=8.,snap=8.,time=0.,note=8.,
                 swing=0.,aim=0.,start=0,bass=0.,stamp=9.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v["start"] = e.beats
    n = e.beats-v["start"]
    v["time"] += b
    t = v["time"]
    if f.pad["stomp"].pressed:
        v["stamp"] = 0.
    v["stamp"] += b
    if e.kick or s.drop or f.pad["stomp"].pressed:
        v["foot"] *= -1
        v["kick"] = 0.
    if e.snap or f.pad["stomp"].pressed or s.drop:
        v["snap"] = 0.
    if h.note:
        v["hand"] *= -1
        v["aim"] = v["hand"]*(.22+.45*h.pitch)
        v["note"] = 0.
    for key in ("note","snap","kick"):
        v[key] += b
    v["swing"] += (v["aim"]-v["swing"])*(1-np.exp(-b/.28))
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.15))
    low = v["bass"]
    k,p = v["kick"],v["snap"]
    slam = np.exp(-k/.44)
    voice = max(h.level,np.exp(-v["note"]/.55))
    big = np.clip((10-s.since)/2,0,1)
    go = max(s.drive,big,np.clip(2-v["stamp"],0,1))
    town = f.pad["town"].held or (s.drops and (s.since<25 or s.drive>.45))
    solo = not town and s.opened<16 and not s.drops
    flip = town and (s.drops%2==0 or n//16%2)
    step = n//8%2
    x,y,z = v["x"],v["y"],v["z"]
    swing = v["swing"] + .10*np.sin(t*1.56)
    # The light comes through the gaps. A dark shoulder swings higher on
    # one wall while the knees bend together below it.
    i = v["wall"]
    height = y[i]
    front = z[i]>0
    side = np.sign(x[i])
    tilt = side*(.10+.33*swing) * (1 if step else -1)
    slat = (height*(1.65+.4*(s.scene%3))*f.knob["slats"] + tilt +
            .12*np.sin(t*.39) + .18*low + .12*z[i])
    slit = np.abs(slat-np.rint(slat))
    shadow = abs(height-.11+side*swing-.22*slam)<(.16+.21*voice)
    light = np.clip((.155+.058*low-slit)*35,0,1)*(~shadow)
    weight = np.where(front,1.,.32*go*(side==v["foot"])*(not solo))*(.48+.32*go+.2*low)
    paint(rgb,i,c["wheat"],light*weight*(.25 if town else 1.))
    paint(rgb,i,c["denim" if town else "honey"],(slit<(.13 if town else .062))*(~shadow)*weight)
    # Shoes leave the floor: a high kick from alternate front corners.
    heel = side==v["foot"]
    lift = .10+(1.12 if town else .65)*np.sin(np.pi*min(1.,k/1.5))
    boot = abs((height if flip else -height)-(1-lift))<.135+.12*low
    paint(rgb,i,c["cherry"],boot*(heel|bool(big))*go*np.where(front,1.,.45*bool(town)))
    # Dust rises ballistically in the light, a whole column on the snare.
    a = min(1.,p/2)
    edge = -1.+(1.-(1-a)**2)*(2.2 if town else 1.9)
    dust = (height<edge)*(height>edge-.82)*(v["grain"][i]>.69-.17*big)
    paint(rgb,i,c["dust"],dust*go*(front|bool(town))*max(0,1-p/2.2))
    # Heel, black arch, long toe. Partners come together then turn out.
    i = v["roof" if flip else "floor"]
    u,j = v["u"][i],v["board"][i]
    spacing = .52 if town else 1.56
    pair = np.rint(u/spacing).astype(int)
    slide = (.025 if town else .216)*np.sin(t*(.785 if step else 1.57))*f.knob["stride"]
    d = (u-spacing*pair-slide)/spacing
    left = np.sign(d)
    foot = np.where((j+pair+step)%2==0, v["foot"], -v["foot"])
    active = (left==foot) | (big>.4)
    offset = .20 + (.09*low-.045*slam)*f.knob["stride"] + .04*step
    sole = (abs(d)-offset)*(1-2*((n//4+pair)%2))
    shoe = (abs(sole+.105)<.052) | (abs(sole-.071)<.085+.028*low)
    weight = np.where(j==0,1.,.66 if town else .4*go*(j==1+2*step)*(not solo))
    if solo:
        shoe &= active
    colour = (j+pair+1+n//8)%3 if town else np.full(len(i),2) if s.scene%3==0 else (left>0).astype(int)
    for q,name in enumerate(("cherry","denim","tan")):
        paint(rgb,i,c[name],shoe*(colour==q)*weight*(.48+active*(.36+.43*slam)+.31*big))
    paint(rgb,i,c["dust"],(abs(sole+.105)<.049)*active*weight*slam)
    # A crossbeam over the dancer. The shadow opens a moving hole in it.
    i = v["floor" if flip else "roof"]
    u,j = v["u"][i],v["board"][i]
    shade = abs(u+swing)<.17+.21*voice
    shaft = np.abs(u*(1.25+1.25*step)+.3*swing-np.rint(u*(1.25+1.25*step)+.3*swing))<.16+.06*go
    light = np.where(j==0,1.,go*(.44*big+.32*(j==3-2*step)*(not solo)))
    paint(rgb,i,c["denim" if town else "wheat"],shaft*(~shade)*light*(.34+.42*low+.25*big))
    clack = abs(abs(u)-min(.82,p*.88))<.18
    paint(rgb,i,c["tan"],clack*light*max(0,1-p/1.35)*go)
    # Cross braces take the stamp. Only the struck corner sheds dust.
    i = v["knots"]
    hit = (np.sign(x[i])==v["foot"]) | bool(big)
    bottom = (y[i]>0) if flip else (y[i]<0)
    paint(rgb,i,c["cherry" if town else "honey"],hit*bottom*(z[i]>0)*(.34+.7*slam)*go)
    paint(rgb,i,c["denim" if town else "wheat"],(~bottom)*v["diag"][i]*(z[i]>0)*((np.sign(x[i])==v["hand"])|bool(town))*(.25+.72*e.crack+.28*big))
    if town:
        paint(rgb,i,c["denim"],(~bottom)*(~v["diag"][i])*(z[i]>0)*big)
        paint(rgb,i,c["denim"],(~hit)*bottom*v["diag"][i]*go*.8)
    rgb *= s.light*(.16+.84*min(1,max(0,s.togo/8)))*(1-.19*voice)
    # One hand lets go, the other catches. A bright cuff echoes on the post.
    i = v["floor" if flip else "roof"]
    d = abs(v["u"][i]-swing)
    paint(rgb,i,c["dust"],(d<.095+.18*voice)*(v["board"][i]==0)*(.54+.64*voice)*s.hero_light)
    i = v["wall"]
    cuff = abs(height-.11+side*swing-.22*slam)<.077+.078*voice
    paint(rgb,i,c["dust"],cuff*front*(side==v["hand"])*(.44+.66*voice)*s.hero_light)
    rgb *= min(1.,.13+3.5*f.energy)
