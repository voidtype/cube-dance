"""Baltic amber after a storm. A violet torch searches the strand and the
snare finds buried resin. The kick sends surf through the weed, a rising
bass floats the stones. Hold one up at the drop and a gnat's black body,
wings and folded legs climb the two walls inside a great honey lens."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Amber", "artist": "Ivy Lab", "bpm": 171.92, "seconds": 197}
SWATCHES = {"uv": "#811cff", "salt": "#d399ff", "sap": "#ff6703",
            "resin": "#ffbc26", "phosphor": "#daff73"}
KNOBS = {"tide": Knob(1.,.36,1.55), "magnify": Knob(1.,.65,1.42)}
PADS = {"unearth": Pad("fire","phosphor"), "hold up": Pad("hold","resin")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    far = np.abs(x)<np.abs(z)
    frame = (z>0)&(cube.posts | cube.corners | (cube.rails & far))
    i = np.flatnonzero(frame)
    # The tide runs from the back beach, along the base rails, and up
    # both front posts. Edges of a tilted wave strike different rods first.
    j = np.flatnonzero((~frame)&((y<-.75)|cube.posts))
    k = np.flatnonzero(cube.rails & ~far & (y>0))
    grain = cube.rng.random(cube.n).astype(np.float32)
    rough = .052*np.sin(18*x+13*z+11*y)+.024*np.sin(42*z-16*y)+.032*grain
    coast = y+.83-.39*(1-z)+rough
    # A necklace of independent stones follows the beach up each jamb.
    path = np.where(cube.posts | (cube.corners & (y>0)), np.sign(x)*(1.83+y),x)
    path = np.where((y>.75)&cube.rails, 3.6*np.sign(x)-x,path)
    marks = np.array([-.08,-.57,.34,.89,-.94,1.39,-1.25,1.92,-1.86,2.38,-2.4],np.float32)
    delta = abs(path[i,None]-marks)
    pebble = delta.argmin(1)
    return dict(hero=Hero("lead",330,1290), score=Score(), front=i, beach=j, high=k, x=x[i], y=y[i],
                under=coast[j], spray=grain[j], foam=rough[i], sand=grain[i], depth=z[k],
                cell=pebble, d=delta.min(1), glow=np.zeros(len(marks),np.float32),
                radius=cube.rng.uniform(.09,.217,len(marks)).astype(np.float32)[pebble],
                t=0., found=-1, pulse=9., kick=9., tide=0., lift=0., bass=0.,
                lens=0., mote=.5, wade=0., start=0, note=9., flip=1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v["glow"].fill(0)
        v.update(found=-1, kick=9., pulse=9., lift=0., bass=0., lens=0.,
                 hero=Hero("lead",330,1290), start=0, note=9., wade=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    b,e = f.dt/s.span,s.ear
    if s.drop:
        v.update(start=e.beats, lens=1., lift=0.)
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["t"] += b
    n = e.beats-v["start"]
    act = n//32%3
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.28))
    bass = v["bass"]
    go = max(s.drive, min(1.,max(0.,(12-s.since)/3)))
    # The glass stays up through the chorus and sinks slowly afterwards.
    want = f.pad["hold up"].held or s.since<16 or (s.drops and s.storm>.68 and go>.42)
    v["lens"] += (float(want)-v["lens"])*(1-np.exp(-b/(.33 if want else 3.)))
    lens = v["lens"]
    v["lift"] = min(1.,v["lift"]+b*.54) if want else max(0.,v["lift"]-b*.26)
    v["wade"] += b*(.13+.19*go+.08*bass)
    v["tide"] += b*(.47+.44*go)*f.knob["tide"]
    v["note"] += b
    if h.note:
        v.update(note=0., mote=h.pitch, flip=-v["flip"])
    spark = max(h.level,np.exp(-v["note"]/.62))
    v["pulse"] += b
    v["glow"] *= np.exp(-b/(5+6*go))
    if e.snap or f.pad["unearth"].pressed:
        v["pulse"] = 0.
        v["found"] = (v["found"]+1) % (11 if go>.45 else 5)
        v["glow"][v["found"]] = 1.
        if go>.6 and n//8%2:
            v["glow"][(v["found"]+5)%11] = .78
    snare = np.exp(-v["pulse"]/.74)
    # A pulse climbs the tideline instead of lighting the entire floor.
    i,j = v["front"],v["beach"]
    x,y = v["x"],v["y"]
    t = v["tide"]
    sea = -.58+.24*np.sin(t)+.27*bass+.13*go
    rise = v["kick"]*(1.04+.38*go)
    line = y-.13*np.sin(4*x+t)-.22*x*np.sin(.41*t)-v["foam"]
    wash = line-sea
    crest = abs(line+.94-rise)
    drift = v["under"]+.12*np.sin(t*1.7)
    bight = abs(drift+.22-.55*bass)
    foam = (abs(drift+.83-rise)<.22)&(v["spray"]>.56)
    rgb[j[bight<.083+.085*go]] = c["uv"]*(.32+.43*go)
    rgb[j[foam]] = c["salt"]*(.25+.45*go)
    # Fixed flecks make the black wrack cut into the violet water.
    ripple = .5+.5*np.sin(9*x-3*t+4*v["foam"])
    wrack = (v["sand"]+.66*ripple>.84)&(wash<0)
    wet = np.clip(1-abs(wash)*2.45,0,1)
    face = c["uv"]*np.maximum(wet,wrack*(.28+.41*ripple))[:,None]*(.54+.42*go)
    face += c["salt"]*(np.clip((.24-crest)*7,0,1)*(.2+.4*go))[:,None]
    # A narrow torch swings low and occasionally reaches right up a post.
    beam = np.sin(v["wade"])*1.13
    radius = abs(x-beam+.12*y)
    lamp = np.clip((.37+.19*spark-radius)*5,0,1)*np.clip(.08+.55*go-y,0,1)
    face += c["uv"]*(lamp*(.68+.32*spark))[:,None]
    shine = v["glow"][v["cell"]]
    r = v["radius"]*(.74+.41*bass+.39*snare)
    stone = np.clip((r-v["d"]+.04*v["foam"])*25,0,1)*shine
    face *= (1-stone[:,None])
    face += c["phosphor"]*(stone*(.69+.28*lamp))[:,None]
    # The snare uncovers a wider layer of fragments around each stone.
    dust = (v["sand"]>.49)&(abs(v["d"]-r-.21*v["pulse"])<.095)&(y<.64)
    face += c["resin"]*(dust*snare*(.36+.43*go))[:,None]
    # Weighty verses before the chorus lift a smaller piece to each post.
    jewel = -.13+.5*np.sin(.48*t+.82*x*(1+act))+.18*bass
    edge = abs(y-jewel+.42*v["foam"])
    skin = np.clip((.16+.225*bass-edge)*9,0,1)*go
    if s.drops:
        # Afterwards the stone has shed flakes. Suspend them for a beat
        # on each kick before they sink back into the moving tideline.
        fall = .76*y+.14*v["t"]+.21*x+.14*e.thump
        path = abs(fall-np.rint(fall))
        skin = np.clip((.18+.09*bass-path)*10,0,1)*go*(y>sea)
        jewel = y-path
    face *= (1-.86*skin[:,None])
    face += c["sap"]*(skin*(.67+.28*bass))[:,None]
    vein = abs(y-jewel-.19*(v["mote"]-.5))
    if s.drops:
        vein = np.where(y>sea,vein,1.)
    face += c["resin"]*((vein<.11)*spark*(.24+.6*go))[:,None]
    face *= s.light*(1-.72*np.clip((9-s.togo)/6,0,1))
    rgb *= (1-.81*lens)*s.light*(1-.72*np.clip((9-s.togo)/6,0,1))
    # Inside the lens. The shadow is larger on the nearer wall.
    # Legs bend at different angles on adjacent truss rods.
    if lens>.03:
        mid = -.9*(1-v["lift"])**2+.28*np.sin(.52*t)
        w = 1.21+.09*bass+.1*e.thump
        ell = ((x-.16*np.sin(.34*t))/1.36)**2+((y-mid)/w)**2+v["foam"]
        cut = np.clip((1.23-ell)*8,0,1)
        amber = c["sap"]*cut[:,None]
        silk = .48+.37*np.sin(6*y+4*x+t+v["foam"]*3)
        amber += c["resin"]*(cut*silk*.86)[:,None]
        rim = np.clip(1-abs(ell-1.1)*8,0,1)
        amber += c["phosphor"]*(rim*(.46+.31*spark))[:,None]
        at = -.57+1.1*((s.since%16)/16 if s.drops else v["lift"]*.5)
        scale = f.knob["magnify"]*(1.+.27*x*(1-2*(act==1)))
        Y = (y-at-.21*x-.14*snare)/scale
        leg = abs(abs(Y)-.31-.11*(abs(x)-.77)*4)
        wings = abs(Y-.52-.14*x*snare)
        bug = (abs(Y)<.145)|(leg<.072)|(wings<.105)
        amber[abs(abs(Y)-.17)<.038] *= .5
        amber[bug] = 0.
        # Thin rays on the roof pulse out from the magnified body.
        ray = abs(abs(x)-min(1.3,v["pulse"]*1.38))<.14
        amber[ray & (y>.76)] = c["phosphor"]*.85
        face = face*(1-lens)+amber*(lens*s.hero_light)
        k = v["high"]
        seam = abs(v["depth"]-.49*np.sin(.83*t))
        rgb[k[seam<.36]] = c["resin"]*lens*s.light
    # The clear high notes strike inclusions on the newly lit face.
    spot = abs(x-(v["mote"]*1.58-.79)*v["flip"])
    glint = (spot<.13+.12*spark)&(y*(1 if lens>.48 or n//16%2 else -1)>.76)
    face[glint] = c["phosphor"]*(.38+.61*spark)*s.hero_light
    rgb[i] = face
    rgb *= min(1.,.23+3*f.energy)
