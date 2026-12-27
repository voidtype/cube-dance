"""Ascent. Two toothed ascenders climb a chalk line hand over hand. Each clear tone
bites the next grip into the rope. Three ledges sink beneath the climber, with
a copper foothold kicked out of the rock and a piton skidding on each snare.
On the summit the clamps fly apart and sunlight unfolds along the roof. On the
next ascent two teams crest opposite lips and their ropes uncoil down the wall."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Ascent", "artist": "Villem, Fields, Mako", "bpm": 172.0, "seconds": 346}
SWATCHES = {"chalk":"#d2fff7", "teal":"#00b99c", "rock":"#087680",
            "copper":"#ff3605", "sun":"#ffce1c"}
KNOBS = {"stride":Knob(1,.55,1.6), "ledge":Knob(1,.45,1.55)}
PADS = {"haul":Pad("fire","teal"), "summit":Pad("fire","sun")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    post = np.flatnonzero(cube.posts)
    rope = (np.abs(x[post])+np.abs(z[post]) > 1.87)
    flat = np.where(np.abs(x)<np.abs(z),x,z)
    upper = np.flatnonzero((~cube.posts) & (y>0))
    floor = np.flatnonzero((~cube.posts) & (y<0))
    return dict(hero=Hero("lead",275,640), score=Score(), x=x, y=y, z=z,
                post=post, rope=rope, flat=flat, upper=upper, floor=floor,
                hands=[-.12,-.65], turn=0, goal=-.12, age=9., height=0.,
                kick=9., snap=9., rim=99., sign=1, base=0, time=0., pull=0.)


def draw(rgb, i, colour, mask):
    j = np.flatnonzero(mask>.006)
    rgb[i[j]] += mask[j,None]*colour


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("lead",275,640), hands=[-.12,-.65], turn=0, goal=-.12,
                  age=9., height=0., kick=9., snap=9., rim=99., base=0, pull=0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    st["time"] += b
    if s.drop or f.pad["summit"].pressed:
        st.update(rim=0.,base=e.beats)
    else:
        st["rim"] += b
    n = e.beats-st["base"]
    act = (n//32+s.drops)%4
    tandem = (n//16)%2
    other = s.drops>0 and s.drops%2==0
    side = 1 if (n//8)%2 else -1
    r = st["rim"]
    peak = min(1.,max(0.,(11-r)/3))
    go = max(s.drive,peak)
    bass = e.rumble
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["snap"] = 0. if e.snap else st["snap"]+b
    if e.snap:
        st["sign"] *= -1
    # A hand stops exactly where it was when the other releases. Wrap the
    # rope, not the hand positions, so a long climb has no jump at the seam.
    st["age"] += b
    note = h.note or (h.on and abs(h.pitch-st["pull"])>.21 and st["age"]>.29)
    if note or f.pad["haul"].pressed or (st["age"]>.95 and (e.kick or e.beat)):
        st["turn"] ^= 1
        st["pull"] = h.pitch
        st["age"] = 0.
        st["goal"] = st["hands"][1-st["turn"]]+(.33+.28*h.pitch)*f.knob["stride"]
    m = st["turn"]
    st["hands"][m] += (st["goal"]-st["hands"][m])*(1-np.exp(-b/(.23-.13*go)))
    st["height"] += b*(.06+.17*go+.23*bass+.42*e.thump)
    flare = np.exp(-st["age"]/.42)
    # Three rock shelves peel away. Bass thickens their undersides. The
    # second pitch banks left and right and the third shears front from back.
    i = st["post"]
    x,y,z = st["x"][i],st["y"][i],st["z"][i]
    front = z>0
    drift = st["height"]
    bank = (.14*x if act==1 else .23*z if act==2 else .21*x*z if act==3 else 0)
    shelf = (y+drift+bank)*1.5
    d = shelf-np.floor(shelf)
    rock = (d < (.12+.14*bass)*f.knob["ledge"])*(.28+.72*go)
    # Keep the silhouette of each clamp clear of the rock behind it.
    v = np.where(x*side>0,y,(-y if tandem else y)+(.65 if act%2 else .25))
    gaps = [np.abs((v-pos+.81)%1.62-.81) for pos in st["hands"]]
    exposed = (~front | (np.minimum(*gaps)>.24))
    draw(rgb,i,c["rock"],rock*np.where(front,.92,.56)*exposed)
    draw(rgb,i,c["teal"],(d<.055)*exposed*(.18+.42*bass)*go)
    # A kicked foothold splits into two boots, then swings around the corner.
    j = st["floor"]
    q = st["flat"][j]
    near = np.where(st["z"][j]>.66,1.,.44*(st["z"][j]>-.25))
    radius = np.abs(q) if not tandem else np.abs(q-.24*side)
    boot = np.abs(radius-(.13+.77*min(1.,st["kick"]*1.63)))
    weight = max(0.,1-st["kick"]*.92)
    foot = (radius<.17+.50*bass)*(radius>.055)
    draw(rgb,j,c["rock"],foot*(.36+.63*go)*near)
    draw(rgb,j,c["copper"],(boot<.19)*weight*(.32+.75*go)*near)
    draw(rgb,j,c["sun"],(boot<.067)*weight*go*near)
    # The piton runs out along the top beam on the snare. Little hammer marks
    # are left on the side beams by the high percussion.
    j = st["upper"]
    q = st["flat"][j]
    near = np.where(st["z"][j]>.66,1.,.42*(st["z"][j]>-.54))
    u = q*st["sign"] if not tandem else 2*np.abs(q)-1
    cut = np.abs(u+.83-2.6*st["snap"])
    draw(rgb,j,c["copper"],(cut<.34)*near*(.36+.62*go))
    draw(rgb,j,c["chalk"],(cut<.097)*near*(.36+.58*go))
    marks = np.abs(q*3-np.rint(q*3))<.09
    draw(rgb,j,c["teal"],marks*near*(.13+e.air)*go)
    if peak:
        # The lip opens from a single anchor, then from two. On the far
        # side the ropes whip out, casting descending bands of morning light.
        a = st["x"][j]
        spread = (1-np.abs(a) if other else 1+side*a)+1-st["z"][j]
        margin = .52+2.6*r-spread
        sun = np.clip(margin*7,0,1)*peak
        fissure = np.abs(q-.58*np.sin(1.57*r))<.13
        draw(rgb,j,c["sun"],sun*(1-.84*fissure)*(.78+.18*e.thump)*near)
        draw(rgb,j,c["chalk"],(np.abs(margin)<.23)*peak)
        unwind = np.abs(y-1+(r*(1.4 if other else .95)+.19*x)%2.5)
        draw(rgb,i,c["sun"],(unwind<.27)*peak*np.where(front,1.,.54))
    build = .28+.72*min(1.,max(0.,s.togo/8))
    rgb *= s.light*build*(1-.18*h.shine)
    # The second rope is an echo. On alternate pitches the partner is
    # rappelling, so the two bright jaw tips meet at the centre.
    active = x*side>0
    rope = front*np.where(active,1.,.24+.66*go)
    draw(rgb,i,c["chalk"],st["rope"]*rope*(.32+.26*h.shine)*s.hero_light*(1-peak))
    for k,colour in enumerate(("teal","copper")):
        gap = gaps[k]
        size = .165+.055*bass+.07*peak
        hot = flare if k==m else .05
        jaw = ((gap<size)&(gap>.035)) | (gap<.019)
        light = rope*s.hero_light
        draw(rgb,i,c[colour],jaw*light*(.79+.21*hot))
        draw(rgb,i,c["chalk"],(gap<size*.46)*light*hot)
        if r<2.4:
            # Jaws separate horizontally along the newly lit ridge.
            edge = np.abs(st["x"][j]-(1-2*k)*min(.96,r*1.45))
            draw(rgb,j,c[colour],(edge<.24)*(st["z"][j]>.76)*1.25)
    rgb *= min(1.,.29+3*f.energy)
