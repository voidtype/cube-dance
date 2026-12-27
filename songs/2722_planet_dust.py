"""A lander's last battery on the left post. Gold grit chokes its two blue
solar wings one cell at a time. The growl swings a tilted dust devil around it,
each kick lifts the sand and the snare slings it over the aerial.
A direct hit scours the collectors clean and charges the battery in one stroke.
Later passes peel from the tips in, split the funnel and throw the sand back."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Planet Dust", "artist": "Bad Company", "bpm": 173.74, "seconds": 431}
SWATCHES = {"solar": "#0756ff", "charge": "#69ff39", "dust": "#ffae40",
            "oxide": "#b6520a", "arc": "#99eaff"}
KNOBS = {"vortex": Knob(1.,.3,1.9), "grit": Knob(1.,.28,1.5)}
PADS = {"clean": Pad("fire","arc"), "twin": Pad("hold","dust")}


def setup(cube):
    a = Place(cube)
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Two hinged wings wrap around into the side rails.
    d = np.where(abs(z)>.74, abs(x), 1.8-z)
    deck = np.flatnonzero((y<-.73)&(z>-.73)&~cube.posts)
    span = d[deck]
    cell = span*4.35
    left = np.flatnonzero(cube.posts & (z>0)&(x<0))
    mast = np.flatnonzero(cube.posts & (z>0)&(x>0))
    wind = np.flatnonzero(~((y<-.73)&(z>-.73)) & ~((z>0)&cube.posts&(x<0)))
    crown = np.flatnonzero((y>.73)&(z>-.73)&~cube.posts)
    # A continuous bearing and an independent wind shear for each strip.
    theta = np.arctan2(x[wind],z[wind])
    return dict(score=Score(),hero=Hero("bass",65,250),deck=deck,
                pos=span, west=x[deck]<0, cell=np.floor(cell), glass=(cell%1<.55),
                dust=a.grain[deck], forward=z[deck]>.65, lace=cube.diagonals[deck],
                battery=left, gauge=(y[left]+.73)/1.46, mast=mast, height=y[mast],
                wind=wind, theta=theta, y=y[wind], z=z[wind], x=x[wind], grit=a.grain[wind],
                lane=(a.lane[wind]-.5).astype(np.float32), crown=crown,
                rim=d[crown], right=x[crown]>0, diagonals=cube.diagonals[crown],
                t=0.,turn=0.,pull=0.,age=99.,kick=9.,snap=9.,gust=9.,
                swing=False,base=0,passage=0,level=.78,low=0., pitch=.3)


def ink(rgb,i,tone,a):
    j = np.flatnonzero(a>.009)
    rgb[i[j]] += a[j,None]*tone


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("bass",65,250),t=0.,turn=0.,pull=0.,age=99.,
                  kick=9.,snap=9.,gust=9.,swing=False,base=0,passage=0,level=.78,low=0.,pitch=.3)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    st["t"] += dt
    if s.drop or f.pad["clean"].pressed:
        st.update(age=0.,base=e.beats,passage=st["passage"]+1)
        if s.drop and f.track and f.track.phrase:
            st["passage"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                     for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.14))
    n = e.beats-st["base"]
    age = st["age"]
    st["age"] += dt
    number = st["passage"]
    blast = min(1.,max(0.,(11-age)/3))
    go = max(s.drive,blast,.62*s.storm)
    act = (s.scene+number)%4
    t = st["t"]
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+dt
    st["snap"] += dt
    if e.snap:
        st.update(snap=0.,swing=not st["swing"])
    st["gust"] += dt
    if h.note or s.drop:
        st.update(gust=0.,pitch=h.pitch)
        st["pull"] += .83+1.13*h.pitch
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-dt/.115))
    low = st["low"]
    k = np.exp(-st["kick"]/.4)
    gust = max(.55*h.level,np.exp(-st["gust"]/.48))
    # A bar of dust at a time. During a long run the kick shakes loose
    # a strip at the hinge, but the far ends are slowly buried again.
    coat = min(1.,(n//4+min(1.,(n%4)/4))/16)
    if number and go>.45:
        coat = min(coat,.48+.26*np.sin(t*.18))
    coat = max(coat,e.lift)
    if blast:
        coat = 1-min(1.,age*1.3)
    desired = max(.095, .97-.88*coat)
    st["level"] += (desired-st["level"])*(1-np.exp(-dt/(.35 if blast else 1.8)))
    j,u = st["battery"],st["gauge"]
    charge = st["level"]
    bars = ((u*9)%1<.61)&(u<charge)
    ink(rgb,j,c["charge"],bars*(.44+.19*k+.19*blast))
    ink(rgb,j,c["arc"],(abs(u-charge)<.026)*(.43+.54*blast))
    # The two banks discharge from tip to hinge. On the kick a blue
    # connection leaps across a whole string of dirty cells.
    i = st["deck"]
    side = st["west"] == bool(n//8%2)
    d = st["pos"]
    cell = st["cell"]
    cover = np.clip((coat*12+cell-10+.7*side)*.76,0,1)
    if blast:
        swipe = (2.5-d if number%2==0 else d) + .55*side
        cover = np.clip((swipe-age*2.7)*2.4,0,1)
    dirt = st["dust"]<cover
    clear = st["glass"] & ~dirt
    beam = np.abs(d-2.5*min(1.,st["kick"]*1.42))
    sun = np.where(st["forward"],1.,.58).astype(np.float32)
    sun *= np.where(st["forward"] | side | (blast>.1),1.,.09)
    bank = sun*(.48+.37*go+.34*blast)*(.58+.42*side)
    ink(rgb,i,c["solar"],clear*bank)
    ink(rgb,i,c["oxide"],dirt*st["glass"]*sun*(.47+.34*low))
    ink(rgb,i,c["dust"],dirt*(st["dust"]>.82)*bank)
    ink(rgb,i,c["arc"],(beam<.17)*(.14+.61*go)*max(0.,1-st["kick"])*sun)
    ink(rgb,i,c["solar"],(d<.145)*(.58+.62*k))
    ink(rgb,i,c["charge"],st["lace"]*(.17+.49*charge))
    # The whip aerial catches a flying packet on each sharp hit.
    j = st["mast"]
    up = st["height"]
    snap = st["snap"]
    leap = -.68+1.6*min(1.,snap*1.76)
    ink(rgb,j,c["solar"],(abs(up-leap)<.245)*max(0.,1-snap)*(.22+.71*go))
    ink(rgb,j,c["arc"],(abs(up-leap)<.10)*max(0.,1-snap))
    j = st["crown"]
    arc = st["rim"]-2.65*max(0.,snap-.12)
    throw = np.clip(1-abs(arc)/.39,0,1)*max(0.,1.25-snap)
    wing = st["right"]==st["swing"]
    ink(rgb,j,c["dust"],throw*wing*(.24+.78*go))
    ink(rgb,j,c["arc"],throw*(~wing)*go*.55*blast)
    ink(rgb,j,c["solar"],st["diagonals"]*(.05+.51*blast+.17*e.air*go))
    # Dust devil. Its foot moves round the hull in short bass steps,
    # winding to a different pitch every eight bars. At a direct hit
    # the vortex straightens into a moving sheet passing across the lander.
    dtwist = st["pull"]*(1-np.exp(-dt/.19))
    st["pull"] -= dtwist
    way = -1 if bool(n//16%2)^f.reverse else 1
    st["turn"] += way*(dtwist+dt*(.23+.72*go))*f.knob["vortex"]
    angle = st["turn"]
    twin = (act==2 and go>.46) or f.pad["twin"].held or (number%3==0 and blast)
    j = st["wind"]
    x,y,z = st["x"],st["y"],st["z"]
    grit,lane = st["grit"],st["lane"]
    tilt = (1.32,2.35,-1.14,-2.65)[act]+.64*st["pitch"]
    bend = .24*np.sin(4*y-2.3*t)+lane*.35
    dist = st["theta"]-angle+tilt*y+bend
    period = np.pi if twin else 2*np.pi
    radius = np.abs(dist-period*np.rint(dist/period))
    spread = (.23+.30*low+.25*gust+.12*y)*(.61 if twin else 1.)
    if age<3.4:
        path = -1.38+2.76*min(1.,age/2.75)
        plane = abs((x if number%2 else -x)+.29*y+.11*z-path)
        radius = np.minimum(radius,plane*2.1)
    thick = np.clip(1.11-radius/np.maximum(spread,.15),0,1)
    sand = np.clip((thick*f.knob["grit"]-grit+.12)*6,0,1)*(thick>0)
    weight = (.17+.62*go+.19*blast)*np.where(z>.62,1.,.56).astype(np.float32)
    ink(rgb,j,c["oxide"],sand*weight)
    ink(rgb,j,c["dust"],sand*(.35+.41*grit)*weight*(.47+.46*gust))
    ink(rgb,j,c["arc"],(grit>.89)*(thick>.46)*weight*e.air)
    build = .24+.76*min(1.,max(0.,s.togo/8))
    rgb *= s.light*build
    # The visible lip of the vortex on the front. Each new growl opens a
    # fan across the roof and then carries its grains down the right post.
    j = st["crown"]
    head = .28+st["pitch"]+st["gust"]*.94
    fan = abs(st["rim"]-head)<.22+.19*low
    face = st["right"] == bool(n//8%2)
    strong = s.hero_light*(.45+.55*build)
    ink(rgb,j,c["dust"],fan*(face | bool(twin))*strong*gust)
    ink(rgb,j,c["arc"],fan*(~face)*strong*blast*.42)
    j = st["mast"]
    cloud = abs(up-.57*np.cos(angle))<.13+.21*low
    ink(rgb,j,c["dust"],cloud*(.32+.47*gust)*strong)
    rgb *= min(1.,.15+3.6*f.energy)
