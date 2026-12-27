"""A whale slides through the front of the cube, one green glimmer beneath its belly.
The growl pulls that spark into a corkscrew. A snare bites a round black hole with a
scarlet rim and the plug tumbles down. At the drop a school boils up from the floor.
On the second pass they attack in pairs and leave a double trail of holes."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Bitemark - Zardonic Remix", "artist":"Black Sun Empire, Zardonic", "bpm":175.0, "seconds":307}
SWATCHES = {"whale":"#315694", "silver":"#749fd3", "scar":"#ff0021",
            "shark":"#62ff09", "tooth":"#e6ffae"}
KNOBS = {"jaws":Knob(1.,.6,1.52), "twist":Knob(1.,.2,2.)}
PADS = {"bite":Pad("fire","scar"), "school":Pad("hold","shark")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # A wide shallow body just brushing the nearest four trusses. Punch
    # each hole through its skin in 3D, so a corner loses all three arms.
    i = np.flatnonzero(z>.13)
    j = np.flatnonzero(cube.posts | cube.corners)
    m = np.flatnonzero(cube.rails & (y<0) & (z>-.12))
    u,v,w = x[i],y[i],z[i]
    sites = []
    for a,b in [(-.92,.36),(.92,-.36),(.4,.92),(-.41,-.92),(.92,.61),(-.92,-.56),
                (-.42,.92),(.5,-.92),(.92,.08),(-.92,-.07),(.94,.94),(-.94,-.94)]:
        which = np.flatnonzero((u-a)**2+(v-b)**2+(w-.93)**2<.98)
        sites.append((which,u[which]-a,v[which]-b,(w[which]-.93)**2,a,b))
    return dict(score=Score(),hero=Hero("bass",70,248),i=i,j=j,m=m,x=u,y=v,z=w,
                py=y[j],px=x[j],near=z[j]>0,across=np.where(abs(x[m])<abs(z[m]),x[m],z[m]),
                lane=(abs(x[j])+abs(z[j])-1.87)*4.,
                sites=sites,clock=0.,kick=9.,snap=9.,snarl=9.,swim=0.,low=0.,spin=0.,
                wounds=[],target=0,number=0,start=0,side=1,school=0.,pitch=.5)


def add(rgb,i,c,w):
    k = np.flatnonzero(w>.01)
    rgb[i[k]] += c*w[k,None]


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("bass",70,248),clock=0.,kick=9.,snap=9.,snarl=9.,swim=0.,low=0.,
                  spin=0.,wounds=[],target=0,number=0,start=0,side=1,school=0.,pitch=.5)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        st.update(start=e.beats,school=1.,number=0,wounds=[],side=1 if s.drops%2 else -1)
    n = e.beats-st["start"]
    way = st["side"]
    burst = float(np.clip((11-s.since)/3,0,1))
    go = max(s.drive,burst)
    st["clock"] += b
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["snap"] += b
    st["snarl"] += b
    if h.note or (h.on and abs(h.pitch-st["pitch"])>.25 and st["snarl"]>.32):
        st.update(snarl=0.,pitch=h.pitch)
    st["low"] += (max(e.rumble,h.level)-st["low"])*(1-np.exp(-b/.22))
    st["school"] += (go-st["school"])*(1-np.exp(-b/1.8))
    school = max(burst,st["school"],float(f.pad["school"].held))
    t,k,low = st["clock"],st["kick"],st["low"]
    growl = np.exp(-st["snarl"]/.49)
    st["swim"] += way*b*(.016+.054*go+.031*low)
    st["spin"] += b*(1.4+4*go+2*growl)*f.knob["twist"]
    roll = st["swim"]
    # Alternate flanks and belly. The two hunters take opposite sides
    # of the same section on the second pass.
    pair = way<0 and school>.52 and (n//8%2==0 or burst)
    if s.drop or f.pad["bite"].pressed or (e.snap and st["snap"]>(.71 if go>.43 else 3.8)):
        st["snap"] = 0.
        index = (st["number"]*5+2*(s.scene%3)+2*(n//16%2))%12
        st["number"] += 1
        st["target"] = index
        for origin in ([index,index^1] if pair else [index]):
            size = (.235+.10*low+.105*burst+.052*h.pitch)*f.knob["jaws"]
            st["wounds"].append([origin,0.,size,roll])
        st["wounds"] = st["wounds"][-5:]
    i,j,m = st["i"],st["j"],st["m"]
    x,y,z = st["x"],st["y"],st["z"]
    # The body rolls slowly. Bass flexes the belly and kick sends a broad
    # silver compression wave from tail to head, reversing every eight bars.
    tail = x*(1 if s.scene%2==0 else -1)
    bow = .4*np.sin(roll+1.32*x)+.13*np.sin(roll*.4+z*2)
    height = .64+.13*low+.12*go+.21*burst
    d = ((x-.58*np.cos(roll))/1.68)**2+((y-bow)/height)**2+((z-1.04)/.67)**2
    body = np.clip((1.05-d)*12,0,1)
    glint = np.clip((.08-abs(.96-d))*16,0,1)
    muscle = .6+.15*np.sin(5*y-2.6*roll+1.8*x)+.16*go
    add(rgb,i,c["whale"],body*muscle)
    add(rgb,i,c["silver"],glint*(.34+.36*low))
    shock = abs(tail+.96-2.32*k+.26*y)
    add(rgb,i,c["silver"],(shock<.33)*body*go*max(0.,1-.74*k))
    along = abs(st["across"])
    add(rgb,m,c["whale"],(abs(along-.72+.5*low)<.16)*go*(.56+.43*low))
    add(rgb,m,c["scar"],(abs(along-1.21*k)<.19)*go*max(0.,1-k))

    # The cut drifts with the skin. Work from oldest to newest so a fresh
    # hole can bite a chunk out of the rim of the previous one.
    for wound in st["wounds"]:
        origin,age,size,then = wound
        wound[1] += b
        q,dx,dy,z2,ax,ay = st["sites"][origin]
        sx = dx-.25*(roll-then)
        sy = dy-.14*(np.sin(roll+ax)-np.sin(then+ax))
        radius = np.sqrt(sx*sx+sy*sy+z2)
        reach = size*min(1.,.52+age*2.4)*min(1.,max(0.,(7-age)*.55))
        edge = radius-reach
        cut = np.clip((.032-edge)*28,0,1)
        ids = i[q]
        dark = np.flatnonzero(cut>.003)
        rgb[ids[dark]] *= (1-cut[dark])[:,None]
        red = np.clip((.105-abs(edge-.037))*19,0,1)*min(1.,max(0.,(7-age)*.47))
        add(rgb,ids,c["scar"],red*(.7+.3*np.exp(-age)))
        if age<.92:
            angle = np.arctan2(sy,sx)-st["spin"]*1.7
            teeth = (np.cos(3*angle)>.08)*(abs(edge-.095)<.115)
            add(rgb,ids,c["shark"],teeth*max(0.,1-age)*(.59+.49*school))
        if age<1.85:
            # Each plug is flung to the nearest post, falls and turns edge-on.
            y0 = ay+.43*age-1.14*age**2
            gap = abs(st["py"]-y0)
            spot = (st["px"]*ax>0)&st["near"]
            add(rgb,j,c["silver"],spot*(gap<size*(.34+.4*abs(np.cos(6*age))))*min(1.,age*4))
    st["wounds"] = [w for w in st["wounds"] if w[1]<7]
    rgb *= s.light*(.22+.78*np.clip(s.togo/8,0,1))*(1-.24*h.shine)

    # A bass attack sends the little shark up to a new depth in a tight twist.
    # In the frenzy a second spiral wells up, crossing the first at its throat.
    right = st["px"]>0
    lead = right==(st["target"]%2==0)
    py = st["py"]
    drift = -.61+.23*np.sin(t*.62)
    aim = drift+(.56+.76*st["pitch"])*growl+.28*low
    turn = np.sin(st["spin"]+st["lane"]*2.7)
    gap = abs(py-aim-.13*turn)
    shark = lead*st["near"]*np.clip((.18+.10*growl-gap)*23,0,1)
    add(rgb,j,c["shark"],shark*(.54+.56*growl)*s.hero_light)
    add(rgb,j,c["tooth"],(gap<.08)*shark*growl*s.hero_light)
    if school>.06:
        climb = py*(np.where(right,-1.,1.) if pair else 1.)
        phase = .48*climb-.54*s.since if burst else .48*climb-.37*t
        rings = abs((phase+.07*turn+.5*right+.5)%1-.5)
        wake = np.clip((.071+.068*burst-rings)*33,0,1)
        strength = np.where(st['near'],1.,.5*burst)*school*(.5+.31*e.crack+.19*burst)
        add(rgb,j,c["shark"],wake*strength*s.hero_light)
        if burst:
            add(rgb,j,c["tooth"],(rings<.043)*strength*burst*s.hero_light)
    rgb *= min(1.,.22+3*f.energy)
