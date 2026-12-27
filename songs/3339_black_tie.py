"""U Can Dance. Two lengths of midnight silk hang from the collar. Each clap
turns one over, exposing a wine lining, and Ferry nudges a pearl through the fold.
The drop pinches the knot shut above the crowd and flicks both tails up into wings.
Later bows invert or grow a second pair of loops. A final tug undoes the lot.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "U Can Dance - Carl Craig Remix V. 1", "artist": "DJ Hell, Bryan Ferry",
        "bpm": 124.0, "seconds": 512}
SWATCHES = {"satin": "#193dff", "lining": "#ce145b", "pearl": "#fff4ef", "sheen": "#658dff"}
KNOBS = {"drape": Knob(1.,.55,1.35), "pleats": Knob(1.,.4,2.1)}
PADS = {"cinch": Pad("fire","pearl"), "untie": Pad("hold","lining")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # From the centre of the collar, down either lapel to the centre of the sill.
    i = np.flatnonzero(z>.75)
    scale = np.maximum(abs(x[i]),abs(y[i]))
    a,b = abs(x[i])/scale, y[i]/scale
    length = np.where(a>=abs(b),2-b,np.where(b>0,a,4-a))
    edge = (z[i]>.93) & (scale>.92)
    # The cut at each tail is a swallowtail, staggered across the truss.
    notch = np.where(edge,.09,np.where(scale>.92,-.15,.02)).astype(np.float32)
    side = np.flatnonzero(cube.rails & (abs(x)>.75) & (abs(z)<.75))
    return dict(hero=Hero("voice",270,740), score=Score(), face=i, length=length,
                sign=np.sign(x[i]), edge=edge, notch=notch, diag=cube.diagonals[i],
                side=side, x=x[side], y=y[side], z=z[side], clock=0., since=99., kick=9.,
                fold=9., hand=1, moves=0, cue=0, take=0, jewel=0., goal=0., note=9.,
                turn=np.zeros(2), loose=0., low=0., breath=0.)


def put(rgb, i, colour, level):
    j = np.flatnonzero(level>.016)
    rgb[i[j]] += colour*level[j,None]


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice",270,740),since=99.,kick=9.,fold=9.,moves=0,hand=1,
                  cue=0,take=0,jewel=0.,goal=0.,note=9.,loose=0.,low=0.,breath=0.)
        st["turn"][:] = 0
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear, f.dt/s.span
    st["clock"] += dt
    st["since"] += dt
    st["note"] += dt
    st["fold"] += dt
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+dt
    track = f.track if f.track and f.track.phrase else None
    if s.drop or f.pad["cinch"].pressed:
        st.update(since=0.,cue=e.beats,take=st["take"]+1,moves=0,goal=0.)
        if track and s.drop:
            st["take"] = max(1,sum(p.kind=="chorus" and (not j or track.phrases[j-1].kind!="chorus")
                                  for j,p in enumerate(track.phrases) if p.time<=(track.elapsed or 0)))
    if e.snap and st["fold"]>.47:
        st.update(fold=0.,moves=(st["moves"]+1)%8)
        st["hand"] = (-1,1,-1,-1,1,-1,1,1)[st["moves"]]
    if h.note:
        st.update(note=0.,goal=(.14+.48*h.pitch)*(-1 if st["goal"]>0 else 1))
    t,age,k = st["clock"],st["since"],st["kick"]
    n = e.beats-st["cue"]
    rev,paired,scene = n//8%2,n//16%2,(s.scene+st["take"])%3
    loose = f.pad["untie"].held or bool(track and track.phrase.kind=="outro")
    st["loose"] += (loose-st["loose"])*(1-np.exp(-dt/1.25))
    free = st["loose"]
    firm = min(1.,max(0.,(12-age)/3))*(1-free)
    go = max(s.drive,firm)
    drawn = max(firm,.76*s.storm*go)*(1-free)
    tug = min(1.,s.togo/12)
    voice = max(np.exp(-st["note"]/.52),h.level)
    st["jewel"] += (st["goal"]-st["jewel"])*(1-np.exp(-dt/.11))
    st["low"] += (min(1.,max(e.rumble,f.audio.bass))-st["low"])*(1-np.exp(-dt/.23))
    st["breath"] += (h.level-st["breath"])*(1-np.exp(-dt/.6))
    low = st["low"]
    # Turn over one side of the ribbon, keeping the turn until the next clap.
    poses = ((0,0),(1,0),(1,1),(.28,1),(.28,.36),(1,.36),(0,1),(0,.25))
    st["turn"] += (np.asarray(poses[st["moves"]])-st["turn"])*(1-np.exp(-dt/.175))
    i,u,side = st["face"],st["length"],st["sign"]
    flip = st["take"]%3==2 and age<16
    if flip:
        u = 4-u
    over = np.where(side>0,st["turn"][1],st["turn"][0])
    hem = st["edge"]
    # The two ends exchange length. In a break the left one almost touches
    # the floor. The kick takes up the slack and it falls back under gravity.
    swing = np.sin(t*(.36+.15*scene)+.37*np.sin(.8*t))
    slack = (.37*swing+.34*(over-.5))*(1-drawn)
    pull = max(0.,1-k/1.06)**2
    end = 2.12+side*slack+.29*low-.53*pull*go*(1-.48*side*(-1)**rev)
    end += .68*free*side+.34*(1-go)
    end = 1+(end-1)*f.knob["drape"]+st["notch"]
    # Snap into two wings. Their outside corners open first and the pleat
    # follows, oscillating once as each wing settles.
    settle = np.exp(-age*1.45)*np.cos(5*age)
    wing = 1.28+.38*low+.28*side*np.sin(t*1.55)+.73*settle+st["notch"]
    if scene==1:
        wing += .37*abs(np.sin(1.55*age))
    end = (1-drawn)*end+drawn*wing
    pleat = .53+.23*over+.24*np.sin(t*.67+side*1.2)
    fold = st["fold"]
    # Black on either side of the knot makes the cinch readable at a distance.
    pleat = (1-drawn)*pleat+drawn*(.47+.13*low)
    crease = abs(u-pleat)
    cut = .085+.077*drawn
    silk = (u<end)&(crease>cut)&(~st["diag"])
    reverse = ((u>pleat)^(over>.55)) & (u> .21)
    wave = np.square(np.sin(f.knob["pleats"]*(u*5.2+side*1.3)-t*(.72+go)))
    grain = wave*wave*wave
    sheen = (.42+.38*grain+.17*low+.22*firm)*(1-.3*voice)
    put(rgb,i,c["satin"], silk*(~reverse)*sheen)
    put(rgb,i,c["lining"], silk*reverse*sheen*.84)
    put(rgb,i,c["sheen"], silk*hem*(.42+.29*go))
    put(rgb,i,c["pearl"], (abs(u-end)<.066)*(.65+.34*pull))
    # Kick sends the two heel tips apart. The bass curls them back up the
    # outside of the bow. On the third tie these become a second pair of loops.
    foot = 4-u
    reach = .31+.57*low+.41*pull
    if (scene==0 or st["take"]%3==0) and st["take"]:
        reach += (1.08+.28*np.sin(2*age))*drawn
    heel = (foot<reach)&(foot>.09+.45*pull)&(u>end+.12)
    put(rgb,i,c["satin"],heel*(.26+.63*go+.21*pull))
    put(rgb,i,c["sheen"],(abs(foot-reach)<.115)*go*(.4+.72*pull))
    if fold<1.28:
        # A broad travelling crease in one wing, returned by its partner.
        d = abs(u-(.23+1.92*fold))
        reply = abs(u-(2.6-2*fold))
        who = (side>0)==(st["hand"]>0)
        put(rgb,i,c["pearl"],(d<.21)*who*(1-fold/1.28)*(.52+.48*go))
        put(rgb,i,c["lining"],(reply<.29)*(~who)*go*(.56+.35*paired))
    # Side seams pull in towards the audience with the bass. Hats put
    # a short line of pearl stitches along the collar.
    j,x,y,z = st["side"],st["x"],st["y"],st["z"]
    p = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else k%1
    hat = max(0,1-abs(p-.5)*5)*min(1.,4*e.air)
    seam = abs(z-.56+low*.96+.16*x*swing)
    bank = (y>0) | (firm>.2) | (paired & (x>0))
    put(rgb,j,c["satin"],(seam<.21+.19*go)*bank*(.24+.56*go))
    put(rgb,j,c["pearl"],(y>0)*(np.cos(z*23+rev*3)>.36)*hat)
    if firm:
        # A pearl dart runs from the centre through each corner as it ties.
        dart = abs(u-1.98*(age%2))
        put(rgb,i,c["pearl"],(dart<.148)*(u<2.)*firm*.96)
        put(rgb,j,c["lining"],(abs(z)<.52)*(y<0)*firm*.74)
        put(rgb,i,c["lining"],(abs(u-1)<.21)*st["diag"]*firm)
    rgb *= s.light*(.27+.73*tug)*(.89+.24*firm)
    # The knot stays visible as the rest of the collar disappears.
    offset = st["jewel"]*(1-drawn)*(1-free)*tug
    dist = abs(side*u-offset)
    width = .105+.11*st["breath"]+.074*firm
    put(rgb,i,c["lining"],(dist<width+.09)*s.hero_light*(1-free))
    put(rgb,i,c["pearl"],(dist<width)*s.hero_light*(.56+.68*voice)*(1-free))
    rgb *= .14+.86*min(1.,3*f.energy)
