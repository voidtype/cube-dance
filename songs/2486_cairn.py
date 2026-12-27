"""Rock by rock a mountain cairn goes up. The bass tips the slabs on edge,
the chopped lead strikes quartz out of individual stones and dawn burns up
the left face. One last pebble and out flies the footing. The pile falls
one place, bounces and holds. Next time the two halves slip in succession
and the dislodged stones run uphill and build an upside down cairn."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Rock 'n' Roll (Will Take You to the Mountain)", "artist": "Skrillex", "bpm": 128.0, "seconds": 284}
SWATCHES = {"granite": "#5479a4", "quartz": "#fff3d8", "sun": "#ff5404", "lava": "#df2502"}
KNOBS = {"balance": Knob(1., 0., 1.8), "dawn": Knob(1., .2, 1.6)}
PADS = {"dislodge": Pad("fire", "sun"), "invert": Pad("toggle", "granite")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    post = np.flatnonzero(cube.posts)
    faces = []
    for sign in (-1,1):
        i = np.flatnonzero(~cube.posts & (y*sign>0))
        # Across the lip and then down both sides of the ledge
        u = np.where(abs(x[i])<abs(z[i]), x[i], np.sign(x[i])*(1.8-z[i]))
        faces.append((i,u,z[i],cube.diagonals[i]))
    return dict(score=Score(), hero=Hero("lead",355,1010), post=post, faces=faces,
                y=y[post], side=np.sign(x[post]), front=z[post]>0,
                fleck=cube.rng.random(len(post)).astype(np.float32),
                width=np.array([.126,.085,.116,.092,.074,.105],np.float32),
                glow=np.zeros(6,np.float32), age=99., kick=8., crack=8., t=0.,
                start=0, flip=1, last=0, pitch=.5, low=0., hit=9.)


def put(rgb,i,tone,w):
    j = np.flatnonzero(w>.008)
    rgb[i[j]] += tone*w[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",355,1010),age=99.,kick=8.,crack=8.,start=0,low=0.,hit=9.)
        v["glow"].fill(0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    t = v["t"]
    if s.drop:
        v["start"] = e.beats
    n = e.beats-v["start"]
    if s.drop or f.pad["dislodge"].pressed:
        v["age"] = 0.
    else:
        v["age"] += b
    age = v["age"]
    burst = np.clip((9-age)/2,0,1)
    go = max(s.drive,burst)
    second = s.drops>=2
    scene = (s.scene+2*second)%4
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["crack"] = 0. if e.snap else v["crack"]+b
    if e.snap:
        v["flip"] *= -1
    k,a = v["kick"],v["crack"]
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.11))
    low = v["low"]
    v["glow"] *= np.exp(-b/.52)
    v["hit"] += b
    # Repeated pitches strike the neighbouring slab instead of merging.
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["hit"]>.22):
        j = int(round(4*h.pitch))
        if j==v["last"]:
            j = (j+1+n//8%2)%5
        v.update(last=j, pitch=h.pitch, hit=0.)
        v["glow"][j] = 1.
    v["glow"][v["last"]] = max(v["glow"][v["last"]],h.level*.77)
    # The tower has a hinge at its foot. A low growl shears the upper
    # courses. Each has an independent tilt and chipped top and bottom.
    i,y,x,front = v["post"],v["y"],v["side"],v["front"]
    inverse = (second and age>2 and n//16%2==0) ^ f.pad["invert"].active
    if inverse:
        y = -y
    rise = min(5.,1.2+s.opened/9+t/48) if not s.drops else 5.
    if s.calm>6 and s.togo>16:
        rise = 2.6+1.35*np.sin(.32*t)
    if s.togo<16:
        rise = max(rise,5.+max(0.,1-s.togo/5))
    sway = (.036+.065*low+.045*e.lift)*np.sin(.81*t+1.7*low)*f.knob["balance"]
    delay = (.38*(x>0)+.15*(~front)) if second else 0.
    q = np.maximum(0.,age-delay)
    sink = np.minimum(1.,(q/.68)**2)-.21*np.maximum(0.,1-((q-.88)/.20)**2)
    # Between collapses replenish the top, one blow at a time.
    fall = sink if age<2 else 1.
    level = (y+.621-x*sway*(y+.79))/.307 + fall
    level -= .29*go*np.maximum(0.,1-k*2.5)*np.where(scene==1,x,1.)
    if scene==3:
        level += .23*np.sin(4*y+t*2.1)*go
    level += .12*x*np.sin(5*y+1.3*t)*go
    if age>2:
        level -= 1.
    j = np.clip(np.rint(level).astype(int),0,5)
    dist = (level-j)*.307 + .021*(v["fleck"]-.5)
    size = v["width"][(j+n//8)%6]*(.76+.18*low+.14*burst)
    # Lower the next stone from the crown before it joins the stack.
    if rise<5 and age>2:
        top = int(rise)
        target = -.621+.307*top
        incoming = .84+(target-.84)*(rise-top)**2
        put(rgb,i,c["sun"],front*(abs(y-incoming)<.077)*.89)
    size *= (j<int(rise))
    stone = (abs(dist)<size)*(front*.68+.32)*np.where(front,1.,go*((j+n//8)%3==0))
    hot = v["glow"][j]*front
    horizon = -.72+1.51*(.5+.5*np.sin(t*.21)) if s.drops else -.7+1.5*min(1.,s.opened/60)
    east = (x<0) ^ bool(second)
    rim = (dist>size*.31) | (east & (y<horizon))
    grain = .64+.36*v["fleck"]
    body = stone*grain*(.51+.34*go+.18*burst)*(1-.64*hot)
    put(rgb,i,c["granite"],body*(~rim))
    put(rgb,i,c["sun"],body*rim*f.knob["dawn"])
    # The expelled foundation skids along the lower shelf. Further kicks
    # roll it up the depth rails. Snare ricochets break the summit in two.
    for roof,(idx,u,z,cross) in enumerate(v["faces"]):
        roof = bool(roof)^inverse
        depth = np.where(z>.62,1.,.46*(z>-.28))
        if not roof:
            r = abs(u) if n//8%2 else u*v["flip"]
            centre = (2.7*k if n//8%2 else -1.+4.1*k)
            skip = np.clip((.42-abs(r-centre))*12,0,1)*max(0.,1-k*.93)
            shelf = (abs(u)<.35+1.44*low)*(~cross)*(np.cos(u*8+low*3)>.14)
            put(rgb,idx,c["lava"],shelf*(.42+.55*low)*(.37+.63*go)*depth)
            put(rgb,idx,c["sun"],skip*(.35+.85*go)*depth)
            if age<1.55:
                out = np.abs(u*(1 if not second else -1)-(-.55+2.55*age))
                put(rgb,idx,c["quartz"],np.clip((.55-out)*5,0,1)*depth*.93)
        else:
            r = abs(u)
            chip = np.clip((.30-abs(r-.12-2.85*a))*11,0,1)*max(0.,1-.79*a)
            put(rgb,idx,c["quartz"],chip*depth*(.28+.42*go))
            tip = (abs(u-.51*np.sin(.71*t))<.15+.12*h.level) & (z>0)
            put(rgb,idx,c["sun"],tip*(.52+.48*h.level))
            put(rgb,idx,c["granite"],cross*(z>0)*(u*v["flip"]>0)*(.22+.61*e.air)*go)
        if burst:
            fracture = (np.cos(6.5*u+(1-2*roof)*age*3.1)>.28)
            put(rgb,idx,c["sun"],fracture*burst*depth*(.58+.27*low))
    build = min(1.,.23+.77*s.togo/8)
    rgb *= s.light*build
    put(rgb,i,c["quartz"],hot*stone*1.23*s.hero_light)
    rgb *= min(1.,.18+3.5*f.energy)
