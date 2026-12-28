"""A pantomime horse on holiday. Two people in one toffee costume pull the
sky-blue stitching out of shape. The lead tosses the head, kick and snare
work different pairs of white shoes, and the sub stretches the belly.
At the rip the halves bolt in opposite directions, collide nose to rump,
then backpedal. In the quieter passages the hind legs have to catch up."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Happy Travels", "artist":"Reso", "bpm":170.0, "seconds":328}
SWATCHES = {"toffee":"#ed8019","rump":"#b63b0e","sock":"#fff9dd",
            "patch":"#0cd9ff","stitch":"#71fffa"}
KNOBS = {"prance":Knob(1,.3,1.6), "belly":Knob(1,.65,1.32)}
PADS = {"bolt":Pad("fire","patch"), "backwards":Pad("toggle","toffee")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    a,b = x/np.maximum(abs(x),abs(z)),z/np.maximum(abs(x),abs(z))
    # Unroll both tracks with the seam at centre front. Corners are
    # short flat sections so a shoe can turn without changing size.
    u = np.where(b>=abs(a),a,np.where(b<=-abs(a),np.sign(a)*4-a,np.sign(a)*(2-b)))
    r = np.flatnonzero(~cube.posts)
    p = np.flatnonzero(cube.posts)
    return dict(score=Score(),hero=Hero("lead",338,965),p=p,r=r,u=u[r],
                top=y[r]>0,eye=cube.diagonals[r], y=y[p], near=z[p]>0,
                right=x[p]>0, stripe=abs(x[p])>.9, clock=0.,front=0.,back=.36,
                nick=9., pitch=.5, nod=1, burst=99., low=0., run=0., start=0,
                left=0.,rightshoe=0.,trot=0.,turn=1)


def dab(rgb,i,c,w):
    j = np.flatnonzero(w>.012)
    rgb[i[j]] += c*w[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",338,965),front=0.,back=.36,nick=9.,burst=99.,
                 low=0.,run=0.,start=0,trot=0.,turn=1,clock=0.,left=0.,rightshoe=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    if s.drop or f.pad["bolt"].pressed:
        v.update(burst=0.,start=e.beats,turn=1,trot=0.,run=0.)
    else:
        if v["burst"]<8<=v["burst"]+b:
            v["turn"] *= -1
        v["burst"] += b
    age = v["burst"]
    n = e.beats-v["start"]
    act = (n//32+s.drops)%4
    way = v["turn"]*(-1 if f.pad["backwards"].active else 1)
    if e.kick:
        v["front"] = 0.
        v["rightshoe"] = 1-v["rightshoe"]
        v["trot"] += way*(.14+.17*s.drive)
    if e.snap:
        v["back"] = 0.
        v["left"] = 1-v["left"]
    if h.note or (h.on and v["nick"]>.30 and abs(h.pitch-v["pitch"])>.16):
        v.update(nick=0.,pitch=h.pitch,nod=-v["nod"])
    v["nick"] += b
    v["front"] += b
    v["back"] += b
    v["run"] += (v["trot"]-v["run"])*(1-np.exp(-b/.23))
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.18))
    gallop = min(1.,max(0.,10-age))
    go = max(s.drive,gallop)
    low = v["low"]
    t = v["clock"]
    k,j = v["front"],v["back"]
    neigh = max(np.exp(-v["nick"]/.43),.78*h.level)
    height = v["pitch"]
    spring = f.knob["prance"]
    bright = (.59+.27*go+.28*gallop)*(.2+.8*min(1.,s.togo/8))
    u,i,up = v["u"],v["r"],v["top"]
    # They sidestep, stretch at the corners and pull back together.
    # On the rip make a circuit each in eight beats. Their reflections
    # pass across the apron while the bodies are behind the DJ.
    centre = (.22+.37*go)*np.sin(v["run"]+.26*t)
    lean = .08*np.sin(.83*t)
    if act==2:
        centre *= 1.5
    if act==3:
        centre *= .48
    if age<8:
        centre = 0.
    seam = centre + lean
    solo = not gallop and ((not s.drops and t<24) or s.calm>8)
    if solo:
        centre = -.24*way
    rear = (not solo and act in (1,3) and n//8%2 and not gallop)
    for front in (True,False):
        sign = way if front else -way
        strike = k if front else j
        shoe = v["rightshoe"] if front else v["left"]
        jump = max(0.,1-strike/1.12)
        hop = 4*jump*(1-jump)*spring
        offset = (.55 if front else .69)+.20*low+.12*hop
        if age<8:
            offset = .64+age
        elif n//8%2:
            offset += .16*np.sin(t*1.6+(0 if front else 2.1))
        pos = centre+sign*offset
        d = (sign*(u-pos)+4)%8-4
        coat = c["toffee"] if front else c["rump"]
        width = ((.51 if front else .63)+.18*low+.21*gallop)*f.knob["belly"]
        if solo and not front:
            if t>8:
                dab(rgb,i,c["sock"],~up*(abs(d)<.14)*bright*.78)
            continue
        if rear and front:
            width *= .68
        cloth = (abs(d)<width) & up
        patch = abs(d+(.18 if front else -.24)+.13*hop)<(.12+.085*low)
        dab(rgb,i,coat,cloth*~patch*bright)
        dab(rgb,i,c["patch"],cloth*patch*bright)
        if front:
            # White blaze at the nose. The head snaps forward on a note.
            nose = d-width-.06-.32*neigh*height
            dab(rgb,i,c["sock"],up*(abs(nose)<.083+.13*neigh)*(~v["eye"])*(.43+.7*neigh)*s.hero_light)
        else:
            tail = abs(d-width-.28-.24*np.sin(3*t)*hop)
            dab(rgb,i,c["rump"],up*(tail<.19)*bright*(.46+.54*jump))
        # Each pair of shoes exchanges the lead on its own drum.
        spread = .22+.14*hop
        feet = abs(abs(d-.22*hop)-spread)
        down = (d>0)==bool(shoe)
        if rear and front:
            continue
        dab(rgb,i,coat,~up*(feet<.118+.059*go)*bright)
        dab(rgb,i,c["sock"],~up*down*(feet<.078+.054*jump)*bright*(.6+.66*jump))
        if age<8:
            echo = abs((u+sign*(age/2%2-1)+2)%4-2)
            dab(rgb,i,c["patch"],~up*(echo<.35)*(.45+.38*jump)*bright)
    if age>=8 and not solo:
        stitching = (abs(u-seam)<.17+.26*low)*up*(np.cos(37*(u-seam))>-.15)
        dab(rgb,i,c["stitch"],stitching*bright)
    elif age<8:
        tear = abs(abs(u)-min(3.9,.2+age*1.25))
        dab(rgb,i,c["stitch"],(tear<.16)*up*bright)

    # Four long socks. Even when the horse races round the back its
    # two halves pull the front legs apart and leave a bright pair of knees.
    p,y = v["p"],v["y"]
    fore = v["right"]==(way>0)
    step = np.where(fore,k,j).astype(np.float32)
    if n//16%2:
        step = np.where(v["near"],step,step-.32)
    lift = np.clip(1-abs(step-.38)*2,0,1)*spring
    knee = -.51+.47*lift+.12*low
    if age<8:
        knee += .29*np.sin(age*np.pi+fore*2.5)
    if rear:
        knee += fore*(.56+.20*neigh)
    power = np.where(v["near"],1.,.06+.38*gallop).astype(np.float32)*bright
    if solo:
        power *= fore
    legs = (y>knee-.09)&(y<knee+.145+.37*low+.18*gallop)
    dab(rgb,p,c["toffee"],legs*fore*power)
    dab(rgb,p,c["rump"],legs*~fore*power)
    dab(rgb,p,c["sock"],(abs(y-knee)<.075+.10*e.thump)*power)
    bib = abs(y-(.58-.33*neigh-.12*lift))
    dab(rgb,p,c["patch"],(bib<.14+.18*low)*power*(.52+.54*fore))
    rgb *= s.light
    # The tune pulls a tuft of mane up the front. Its tip alternates
    # between two rows of hair for repeated notes of the same pitch.
    delta = y-(-.08+.72*height+.23*min(1.,v["nick"]*2))
    edge = v["near"] & (fore | (gallop>.3))
    dab(rgb,p,c["patch"],edge*(abs(delta)<.26)*(.28+.74*neigh)*s.hero_light)
    dab(rgb,p,c["sock"],edge*(abs(delta)<.12)*(v["stripe"]==(v["nod"]>0))*neigh*s.hero_light)
    if rear:
        dab(rgb,p,c["sock"],fore*v["near"]*(abs(y-knee+.21)<.085)*bright)
    rgb *= min(1.,.13+3.6*f.energy)
