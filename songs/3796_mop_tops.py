"""Beatlemania, a moving two-ink print. The black hair exists only as a
scalloped edge cut out of the lemon paper. A clap flings it across the
brows. The lead's scarlet mouth opens on one front post and the other
answers late. Bass twists the collars over planted shoes. On the shout
their hair flies up and four jaws drop, then the whole print flips over.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Twist And Shout - Remastered 2009", "artist": "The Beatles", "bpm": 126.19, "seconds": 155}
SWATCHES = {"paper": "#fff6c2", "lemon": "#ffdc08", "scarlet": "#ff1207", "ink": "#b60903"}
KNOBS = {"fringe": Knob(1,0,1.8), "jaw": Knob(1,.4,1.45)}
PADS = {"shout": Pad("fire","scarlet"), "twist": Pad("hold","lemon")}


def setup(cube):
    x,y,z = cube.xyz.T
    heads = []
    for a,b in ((-1,1),(1,1),(1,-1),(-1,-1)):
        i = np.flatnonzero(cube.posts & (a*x>0) & (b*z>0))
        # The left, middle and right rows of a woodcut move separately.
        lane = a*((abs(x[i])-1.15)*4.2+(abs(z[i])-1.15)*2.2)
        heads.append((i,y[i],lane,abs(z[i])>1.15))
    rails = np.flatnonzero(cube.rails)
    u = np.where(abs(x[rails])<1.01,x[rails],z[rails])
    return dict(hero=Hero("voice",405,1330), score=Score(), heads=heads,
                rails=rails,u=u,top=y[rails]>0,front=z[rails]>.95,side=abs(x[rails])>1.01,
                corners=np.flatnonzero(cube.corners), x=x,y=y,z=z,cross=cube.diagonals,
                t=0.,bass=0.,twist=0.,goal=0.,foot=1,whip=1,snap=9.,step=9.,note=9.,
                start=0,take=0,blast=99.,pitch=.5,echo=np.zeros(4),queue=[])


def print_ink(rgb,i,tone,amount):
    j = np.flatnonzero(amount>.012)
    rgb[i[j]] += tone*amount[j,None]


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(bass=0.,twist=0.,goal=0.,snap=9.,step=9.,note=9.,start=0,take=0,
                  blast=99.,queue=[],hero=Hero("voice",405,1330))
        st["echo"][:] = 0
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    st["t"] += dt
    st["blast"] += dt
    if s.drop or f.pad["shout"].pressed:
        st.update(start=e.beats,blast=0.,take=max(1,s.drops))
        if s.drop and f.track and f.track.phrase:
            st["take"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                   for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.08))
    n = max(0,e.beats-st["start"])
    t,age = st["t"],st["blast"]
    blast = max(0.,min(1.,(10-age)/2))
    go = max(s.drive,blast)
    lead = (n//8+st["take"])%2
    turn = (n//16+st["take"])%2
    # The print turns red on the second take. The final one alternates
    # paper and ink on the two faces like separate plates of the same print.
    flip = st["take"]==2 and age<32 or (st["take"]>=3 and n//8%2==1)
    face,lip = (c["scarlet"],c["lemon"]) if flip else (c["lemon"],c["scarlet"])
    st["step"] += dt
    st["snap"] += dt
    if e.kick or s.drop:
        st.update(step=0.,foot=-st["foot"])
    if e.snap:
        st.update(snap=0.,whip=-st["whip"])
    st["bass"] += (min(1.,max(e.rumble,f.audio.bass))-st["bass"])*(1-np.exp(-dt/.12))
    bass = st["bass"]
    st["goal"] = st["foot"]*(.34+.66*bass)*np.cos(min(st["step"],1.)*2.1)
    if f.pad["twist"].held:
        st["goal"] = np.sin(t*6.28)
    st["twist"] += (st["goal"]-st["twist"])*(1-np.exp(-dt/.16))
    twist = st["twist"]
    snap,k = st["snap"],st["step"]
    toss = st["whip"]*np.cos(7*snap)*np.exp(-snap/.55)*f.knob["fringe"]
    st["note"] += dt
    # A little delay line for the other three. The harmonies close up
    # on long vowels and come in together when the chorus hits.
    st["echo"] *= np.exp(-dt/.49)
    if h.note or (h.on and abs(h.pitch-st["pitch"])>.2 and st["note"]>.32) or s.drop:
        st.update(note=0.,pitch=h.pitch)
        for j,delay in enumerate((0.,.65,1.,1.45)):
            which = (lead,1-lead,2,3)[j]
            st["queue"].append((t+delay*(1-blast),which))
    wait = []
    for when,j in st["queue"]:
        if when<=t:
            st["echo"][j] = 1.
        else:
            wait.append((when,j))
    st["queue"] = wait
    shout = max(blast, min(1.,h.held*1.7))
    for j,(i,y,lane,out) in enumerate(st["heads"]):
        live = j<2
        main = j==lead
        side = (-1,1,1,-1)[j]
        if not live and go<.4 and shout<.65:
            continue
        response = max(st["echo"][j],h.level*(1. if main else .15+.61*shout))
        w = 1. if main else (.76+.21*go if live else (.103+.23*blast)*go)
        # Dipped chins, out of phase, with a scallop of hair over each eye.
        lean = twist*(side if turn else 1.)
        bob = .155*lean+.095*np.sin(t*3.14+j)-.13*(live and not main)*(1-blast)
        q = y-bob
        brow = .68+.16*toss*lane+.085*np.sin(lane*2.7+3*toss)+.31*blast
        eye = .48+.065*lane*lean+.04*response
        print_ink(rgb,i,face,(q<brow)*(q>eye+.065)*w*.68)
        print_ink(rgb,i,c["paper"],(abs(q-eye)<.036)*(lane*lean>-.25)*(.48+.39*e.crack)*w)
        # The mouth is cut right out of the head. The teeth stay fixed
        # on the top jaw while the chin peels away on every syllable.
        top = .29+.038*lane*lean+.07*st["pitch"]
        depth = min(1.22,(.21+.64*response+.27*blast)*f.knob["jaw"])
        jaw = top-depth+.065*lane*lane
        mouth = (q<top)&(q>jaw)
        edge = (q>top-.11) | (q<jaw+.12)
        print_ink(rgb,i,lip,mouth*edge*w*(.65+.42*response))
        print_ink(rgb,i,c["ink"],mouth*~edge*out*w*(.07+.16*blast))
        print_ink(rgb,i,c["paper"],(q<top-.105)*(q>top-.19)*mouth*w*(.44+.6*response))
        print_ink(rgb,i,face,(q<jaw-.04)*(q>jaw-.15)*w*(.68+.32*response))
        # Two stiff white points swing out over a black jacket.
        collar = -.72+.35*lean*lane+.15*side*twist
        print_ink(rgb,i,c["paper"],(abs(y-collar)<.08+.065*bass)*(q<jaw-.17)*w*(.44+.42*go))
    i,u,sky,front,side = st["rails"],st["u"],st["top"],st["front"],st["side"]
    # A comb of uneven bangs parts at the centre on the shout.
    seam = abs(u-.19*toss)
    teeth = seam*(3 if turn else 4)+.38*toss+.11*np.sin(t*2)
    fringe = abs(teeth-np.rint(teeth))<.18+.055*e.crack
    stage = front | (side & (st["x"][i]*st["whip"]>0) & (st["z"][i]>-.12))
    print_ink(rgb,i,face,sky*stage*fringe*(seam>.48*blast)*(.39+.42*go))
    # The lead shakes the fringe loose from his corner. A sharp
    # scarlet wedge shoots towards the answering voice.
    call = (u if lead else -u)
    point = 1.03-min(1.85,st["note"]*2.35)
    cut = sky & front & (call>point-.21) & (call<point+.38)
    strength = max(0.,1.-st["note"]*.98)*(1-.76*blast)
    rgb[i[cut]] *= 1-strength
    print_ink(rgb,i,lip,cut*strength*1.2)
    split = abs(seam-.88*min(1.,snap*1.25))<.24
    print_ink(rgb,i,c["paper"],sky*stage*split*max(0.,1-snap)*(.49+.35*go))
    # Toe planted, heel out. On the backbeat they come toe to toe.
    toe = abs(abs(u-.19*twist)-.31)<.12
    heel = abs(abs(u-.19*twist)-.71)<.09+.1*e.thump
    print_ink(rgb,i,lip,(~sky)*stage*heel*(.42+.6*go))
    print_ink(rgb,i,c["paper"],(~sky)*stage*toe*(.31+.68*e.thump)*(.6+.4*go))
    if blast:
        print_ink(rgb,i,lip,sky*(seam<.49)*stage*blast*(.48+.5*h.level))
    i = st["corners"]
    near,high = st["z"][i]>0,st["y"][i]>0
    cross = st["cross"][i]
    left = st["x"][i]*st["foot"]>0
    print_ink(rgb,i,face,near*~high*left*~cross*max(0.,1-k)*(.48+.56*go))
    print_ink(rgb,i,lip,near*high*cross*(.12+.75*e.crack+.21*blast))
    if blast:
        print_ink(rgb,i,face,near*high*~cross*blast*(.55+.4*e.thump))
    build = min(1.,max(.19,s.togo/8)) if s.since>12 else 1.
    rgb *= s.light*build*(.22+.78*min(1.,f.energy*3))*(.82+.18*blast)
