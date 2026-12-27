"""A stilt walker lets out another fold of blue and cream trousers every
phrase. A singing note pulls a red knee higher, the kick stamps a big patent
shoe, and the snare snaps the braces. The knees break through the ceiling
at the drop. Four giant legs parade, skip, do the splits and land together.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title":"4482898_Higher_Extended_Mix","artist":"","bpm":124.0,"seconds":394}
SWATCHES = {"sky":"#0094f8","cream":"#ffdc8b","shoe":"#fc2809","lace":"#fff5ce"}
KNOBS = {"stride":Knob(1.,.5,1.45), "pleats":Knob(1.,.65,1.75)}
PADS = {"split":Pad("fire","shoe"), "tiptoe":Pad("hold","cream")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    legs = np.flatnonzero(cube.posts | cube.corners)
    low = np.flatnonzero(cube.rails & (y<0))
    high = np.flatnonzero(cube.rails & (y>0))
    # A boot can point across the front, or round the corner.
    foot = np.where(abs(x)<abs(z),1-abs(x),1-abs(z))
    who = (x>0).astype(int)+2*(z<0)
    return dict(score=Score(), hero=Hero("lead",336,1190), legs=legs, low=low, high=high,
                up=cube.xyz01[legs,1], limb=who[legs], outer=abs(x[legs])>.9,
                sole=foot[low], heel=who[low], straight=z[low]>.72, across=abs(x[low])>.76,
                ceiling=foot[high], corner=who[high], front=z[high]>.72,
                k=9., clap=9., split=9., step=0, start=0, tick=0., pitch=.4,
                bright=np.zeros(4), knee=np.array([.32,.26,.19,.17]),
                lift=np.zeros(4), side=0, bass=0., number=0, nextleg=0)


def stripe(gap,r):
    return np.clip((r-abs(gap))*65+.5,0,1)


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("lead",336,1190),k=9.,clap=9.,split=9.,step=0,start=0,
                  tick=0.,bass=0.,side=0,number=0,nextleg=0)
        st["bright"][:] = st["lift"][:] = 0
        st["knee"][:] = [.32,.26,.19,.17]
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    st["tick"] += b
    if s.drop:
        st.update(start=e.beats,step=0,number=s.drops,side=0)
        if f.track and f.track.phrase:
            parts = f.track.phrases
            st["number"] = max(1,sum(p.kind=="chorus" and (not j or parts[j-1].kind!="chorus")
                                      for j,p in enumerate(parts) if p.time<=(f.track.elapsed or 0)+.08))
        st["knee"][:] = .87
        st["bright"][:] = 1.
    st["split"] = 0. if f.pad["split"].pressed else st["split"]+b
    n = e.beats-st["start"]
    t = st["tick"]
    big = min(1.,max(0.,(11-s.since)/3))
    go = max(big,s.drive)
    parade = s.storm>.55 and st["number"]>0
    act = (s.scene+max(0,st["number"]-1))%4
    if e.kick or s.drop:
        st["k"] = 0.
        st["step"] += 1
    else:
        st["k"] += b
    st["clap"] = 0. if e.snap else st["clap"]+b
    if e.snap:
        st["side"] ^= 1
    k,r = st["k"],st["clap"]
    st["bass"] += (e.rumble-st["bass"])*(1-np.exp(-b/.14))
    bass = st["bass"]
    st["bright"] *= np.exp(-b/.54)
    if h.note or (h.on and abs(st["pitch"]-h.pitch)>.21):
        st["pitch"] = h.pitch
        st["nextleg"] ^= 1
        st["bright"][st["nextleg"]] = 1.
        st["bright"][3-st["nextleg"]] = .74
    # Gather the cloth above the ankles. Every eighth beat another
    # stripe unrolls. In the quiet section it's just two bent knees.
    j = np.arange(4)
    on = (j%2==st["step"]%2) ^ ((j>=2)&(n//8%2==0))
    if act==1:
        on = np.logical_xor(on,(st["step"]//3)%2==1)
    elif act==2:
        on = (j<2) if st["step"]%2 else (j>=2)
    split = max(0.,1-st["split"]/2)
    if act==3 and parade and n%8 in (6,7):
        split = max(split,.94)
    if s.since<.45:
        on[:] = True
    # One heel stays planted until its partner lands.
    height = .32+.09*(n//8%4)+.098*np.sin(.52*t+3*j)
    if s.togo<32:
        height = .39+.42*(1-s.togo/32)+.081*np.cos(j*3+t*.66)
    if parade:
        height = 1.13+.12*st["bright"]
    elif s.calm>6 and s.togo>32:
        height = .39+.109*np.sin(t*.49+j*2)
    height = height+(.09+.16*st["pitch"])*st["bright"]+.11*bass
    st["knee"] += (height-st["knee"])*(1-np.exp(-b/(.095 if big else .31)))
    hop = np.sin(np.pi*min(1.,k*1.2))**2
    lift = (~on)*hop*(.24+.14*go)*f.knob["stride"]+.12*f.pad["tiptoe"].held
    if act==1:
        lift += hop*.12
    st["lift"] += (lift-st["lift"])*(1-np.exp(-b/.09))
    # Continuous stripes from the cuff to the knee, offset slightly
    # on the outside rods to wrap round the poles. The bass squeezes them.
    leg = st["limb"]
    up = st["up"]
    hem = st["lift"][leg]
    top = st["knee"][leg]
    front = leg<2
    shadow = np.where(front,1.,.04+.32*float(parade)+.17*big)
    phase = (up-hem)*f.knob["pleats"]*(4.15+.61*bass)+.082*st["outer"]
    phase += .45*st["bright"][leg]+.27*(leg%2)
    fold = phase-np.floor(phase)
    cloth = (up>hem+.063)&(up<top-.04)
    blue = (fold<.42)&cloth
    cream = (fold>.55)&(fold<.77)&cloth
    knee = stripe(up-top,.061+.059*st["bright"][leg])
    cuff = stripe(up-hem-.055,.038)
    stomp = max(0.,1-1.42*k)
    boot = (abs(up-hem)<.046+.054*stomp*on[leg])
    fabric = (blue*(.72+.19*go))[:,None]*c["sky"]+(cream*(.38+.36*go))[:,None]*c["cream"]
    fabric += (boot*(.52+.55*stomp*on[leg]))[:,None]*c["shoe"]
    fabric += (cuff*.54)[:,None]*c["lace"]
    fabric += (knee*(.57+.6*st["bright"][leg]))[:,None]*c["shoe"]
    # The red knee shows above the ceiling as a travelling fold in the cloth.
    tug = stripe(up-(.19+.53*st["pitch"]+.16*st["bright"][leg]),.088)
    fabric += (tug*st["bright"][leg]*cloth)[:,None]*c["shoe"]
    # One back leg recedes behind the planted shoe on alternating steps.
    # Leave both outlined through the first two bars of a launch.
    shadow *= np.where(front | ~on[leg] | (big>.1),1.,.26)
    rgb[st["legs"]] = fabric*shadow[:,None]
    # The heel strikes first, then the toe slaps down. The bass lengthens
    # the shoe. The offbeat hat threads cream laces over the instep.
    u,foot = st["sole"],st["heel"]
    planted = on[foot]
    straight = st["straight"]
    face = np.where(straight,1.,np.where(st["across"],.48,.06))
    reach = (.25+.42*bass+.23*planted+.28*split)*f.knob["stride"]
    toe = reach*(.52+.48*min(1.,k*4.4))
    toe = np.where(st["across"],toe*(.35+.65*float(n//16%2 or big>0)),toe)
    sole = (u<toe)*np.clip(1-4*st["lift"][foot],0,1)
    force = .48+planted*(.22+.45*stomp)
    lace = (abs(np.sin(23*u+.9*foot))<.56)*sole*e.air
    shoes = (sole*force)[:,None]*c["shoe"]+(lace*.92)[:,None]*c["lace"]
    shoes += (stripe(u-toe,.076)*(.39+.52*stomp)*np.clip(1-4*st["lift"][foot],0,1))[:,None]*c["cream"]
    if split:
        shoes += (stripe(u-1+split,.17)*split)[:,None]*c["shoe"]
    rgb[st["low"]] = shoes*face[:,None]
    # Braces crack across the roof in opposite directions. The block
    # that broke through stays above its own stilt as the other steps.
    d,q = st["ceiling"],st["corner"]
    cap = (d<.18+.43*st["bright"][q])*(st["knee"][q]>.92)
    slap = stripe(d-min(1.35,1.86*r),.21)*max(0.,1-r)
    strap = (np.cos(15*d+3*q+2*t)>.18)*(q%2==st["side"])
    edge = np.where(st["front"],1.,.065+.38*big)
    roof = (strap*(.27+.47*go)+cap*.64)[:,None]*c["sky"]
    roof += (slap*(.5+.52*go))[:,None]*c["cream"]
    roof += (cap*st["bright"][q]*.86)[:,None]*c["shoe"]
    rgb[st["high"]] = roof*edge[:,None]
    rgb *= s.light*(.26+.74*np.clip(s.togo/8,0,1))*(.78+.31*big)*min(1.,.26+3*f.energy)
