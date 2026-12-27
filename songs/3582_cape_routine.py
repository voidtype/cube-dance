"""The Boss takes a knee. A dresser walks in, lowers a heavy plum cape with
a brass hem and tries to walk the singer off. One bright toe keeps interrupting.
A shout flings the lapel back. On the drop the entire cape lands on the ceiling
while two white shoes skid from wing to wing. On the return they do the splits,
and the cape starts to come down first on one shoulder, then the other."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Boss", "artist": "Elvis Guetta, James Brown", "bpm": 128.0, "seconds": 196}
SWATCHES = {"satin": "#8314e7", "wine": "#ab0743", "gold": "#ff9d05",
            "silk": "#ffda73", "shoe": "#fffdf4"}
KNOBS = {"stride": Knob(1., .5, 1.4), "drape": Knob(1., .55, 1.45)}
PADS = {"encore": Pad("fire", "gold"), "splits": Pad("hold", "shoe")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Unfold both wings and the top bar onto one line. The low rail
    # and the first part of each side rail form a continuous stage.
    wings = cube.rails & (np.abs(z)<np.abs(x))
    front = ~wings & (z>0)
    floor = (front & (y<0) & ~cube.posts) | (wings & (y<0))
    i = np.flatnonzero(floor)
    stage = np.where(wings,np.sign(x)*(2-z),x)[i]
    j = np.flatnonzero(front & ~floor)
    arch = np.where(cube.posts,np.sign(x)*(2-y),x)[j]
    r = np.flatnonzero(wings & (y>0))
    return dict(hero=Hero("voice",355,1150),score=Score(),floor=i,x=stage,arch=j,q=arch,
                roof=r,z=1-z[r],side=np.sign(x[r]),rib=(np.abs(z[j])>.96),
                piping=(y[j]>.955),show=0,t=0.,step=0.,shout=9.,hand=1,heel=99.,
                clap=99.,toss=99.,start=0,low=0.,heels=1,walk=0.)


def edge(d,width):
    return np.clip((width-np.abs(d))*31+.5,0,1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",355,1150),t=0.,step=0.,shout=9.,heel=99.,clap=99.,
                 toss=99.,start=0,low=0.,walk=0.,show=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["t"] += dt
    if s.drop or f.pad["encore"].pressed:
        v.update(toss=0.,start=e.beats,walk=0.,show=s.drops)
        if f.track and f.track.phrase:
            v["show"] = max(s.drops,sum(ph.kind=="chorus" and
                (not k or f.track.phrases[k-1].kind!="chorus")
                for k,ph in enumerate(f.track.phrases) if ph.time<=(f.track.elapsed or 0)+s.span*.2))
    else:
        v["toss"] += dt
    age = v["toss"]
    n = e.beats-v["start"]
    flying = max(0.,min(1.,(10-age)*.5))
    go = max(s.drive,flying)
    v["shout"] += dt
    if h.note:
        v.update(shout=0.,hand=-v["hand"])
    if e.kick or s.drop:
        v.update(heel=0.,heels=-v["heels"])
    else:
        v["heel"] += dt
    v["clap"] = 0. if e.snap else v["clap"]+dt
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.19))
    low,t = v["low"],v["t"]
    shout = max(np.exp(-v["shout"]/.49),h.level*.8)
    side = v["hand"]
    # The walk off stage takes four bars at first. Less and less time on
    # his knees each time, until he refuses to leave at all.
    v["walk"] += dt/(16 if s.drops==0 else 12 if s.drops==1 else 8)
    p = v["walk"]%1
    exit_side = 1 if int(v["walk"])%2 else -1
    progress = min(1.,max(0.,(p-.17)*1.9))
    escort = (np.floor(progress*5)+min(1.,(progress*5%1)*3))/5
    home = max(0.,min(1.,(1-p)*3.3))
    bow = (1-go)*home
    stride = f.knob["stride"]
    v["step"] += dt*(.5 if n//8%2 else .25)
    swagger = np.sin(np.pi*v["step"])*(.61+.14*low)
    position = exit_side*(.36+.64*escort)*home
    centre = (1-go)*position+go*swagger
    spread = .23+.09*e.thump
    if flying:
        # Stop dead on the outside foot, slide back on the other.
        glide = 2*min(1.,(age%4)*.36)-1
        centre = (.92*glide)*(-1 if int(age/4)%2 else 1)
        if v["show"]%3==2:
            spread,centre = .18+.76*(1-glide**2),.17*glide
    elif n//16%2 and go>.5:
        spread = .2+.33*abs(swagger)
    if flying and v["show"]%3==0:
        spread = .54+.29*np.cos(age*np.pi)
        centre = .26*np.sin(age*np.pi/2)
    if f.pad["splits"].held:
        centre,spread = 0.,.91
    i,x = v["floor"],v["x"]
    # The dresser enters along a side beam. The kick strikes the boards
    # and sends two golden scuffs away from the supporting foot.
    helper = exit_side*x-(2.55-1.49*min(1.,p*4))
    shoes = c["wine"]*(edge(helper,.41)*bow)[:,None]
    support = np.clip(centre*stride,-.94,.94)
    if v["heel"]<.89:
        dust = np.abs(x-support)-.14-1.91*v["heel"]
        shoes += c["gold"]*(edge(dust,.23+.16*low)*(1-v["heel"])*(.28+.72*go))[:,None]
    for foot in (-1,1):
        stamp = foot==v["heels"]
        toe = np.clip(support+foot*spread*stride,-1.3,1.3)
        shoe = edge(x-toe,.105+.073*stamp*e.thump+.023*flying)
        sole = edge(x-toe+.13*foot,.16+.25*flying)
        shoes += c["wine"]*(sole*(.37+.54*go))[:,None]
        shoes += c["shoe"]*(shoe*(1.13 if stamp else .62+.37*shout))[:,None]
    shoes *= (1-.96*edge(x-support,min(.075,spread*.32)))[:,None]
    rgb[i] = shoes
    # Satin. During the walk it hangs on one post, with a moving pleat
    # and a double gold border. Once thrown, its weight swings across both.
    j,q = v["arch"],v["q"]
    elbow = exit_side*(1.42+.76*progress)
    hang = elbow*home
    swing = (.72+.24*(s.scene%2))*np.sin(np.pi*t/4)
    mid = hang*(1-go)+go*swing
    width = (.94+.33*progress+.33*go+.62*low)*f.knob["drape"]
    if go<.45:
        width *= .78
    if flying:
        mid = .15*np.sin(np.pi*age) if v["show"]%3==1 else .55*np.sin(np.pi*age/2)
        width = (1.74+.42*low+.46*np.cos(age*np.pi))*f.knob["drape"]
    elif n//8%2:
        mid += .51*go*v["heels"]*e.thump
    seam = np.abs(q-mid)-width
    fold = .5+.5*np.cos(6.6*(q-mid)+2.3*t+1.7*v["rib"])
    silk = (.51+.42*fold+.13*low)*np.clip(-seam*40,0,1)
    cloth = c["satin"]*(silk*(.68+.32*go))[:,None]
    # One raised cord runs along the edge that catches the light.
    cord = v["rib"] & v["piping"] & (np.abs(q)<.91) & (seam<0)
    cloth[cord] = c["gold"]*(.52+.37*low)
    cloth[~cord & (fold<.14) & (seam<-.44)] *= .13
    gilt = edge(seam,.131)+.72*edge(seam+.35,.061)
    cloth += c["gold"]*(gilt*(.68+.32*go))[:,None]
    # Backbeat flips the tassels. Every syllable snaps a new gold lapel
    # up the other front post. An open throat holds it at its pitch.
    if v["clap"]<1.05:
        tassel = edge(np.abs(q)-1.03-1.82*v["clap"],.26)
        cloth += c["wine"]*(tassel*go)[:,None]
        cloth += c["gold"]*(tassel*go*(q*side<0)*.9)[:,None]
    lapel = q*side-(2.56-1.13*h.pitch-.46*min(1.,v["shout"]*2))
    voice = edge(lapel,.26+.19*shout)
    cloth = cloth*(1-.86*voice[:,None])+c["silk"]*(voice*(.39+.82*shout))[:,None]
    cloth += c["shoe"]*(edge(lapel+.2,.11)*shout)[:,None]
    rgb[j] = cloth
    # The train sticks to the roof, then peels off in two long ripples.
    r,z = v["roof"],v["z"]
    train = .19+.76*low+.74*flying+.33*e.crack
    hem = z-train+.19*v["side"]*np.sin(t*np.pi)
    rgb[r] += c["satin"]*((hem<0)*go*(.42+.43*e.thump))[:,None]
    rgb[r] += c["gold"]*(edge(hem,.11)*go)[:,None]
    rgb *= min(1.,.21+f.energy*3)*s.hero_light*(.29+.71*min(1.,max(0.,s.togo/8)))
