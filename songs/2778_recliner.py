"""A very bad recliner. The two buttoned leather pads sink a notch at a time as
the high notes work the brass handle. A motor hums under the seat. One click too
many and the springs launch a tartan rug over the audience. The kick keeps
slamming out the footrest and the snare bucks the cushions. The second throw
turns the blanket over and brings it down in two tails on the front posts."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Lounge (DC Breaks Remix)", "artist": "HoldTight", "bpm": 174., "seconds": 297}
SWATCHES = {"hide": "#c00639", "welt": "#ff4662", "tartan": "#00b49d",
            "lamp": "#ffdfbf", "brass": "#ffae28"}
KNOBS = {"springs": Knob(1., .25, 1.6), "plaid": Knob(1., .5, 1.8)}
PADS = {"eject": Pad("fire","tartan"), "recline": Pad("hold","brass")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype('f').T
    # The outside and inside strips are the two faces of each padded arm.
    post = np.flatnonzero(cube.posts | cube.corners)
    foot = np.flatnonzero(cube.rails & (y<0))
    canopy = np.flatnonzero((cube.rails & (y>0)) | (cube.corners & (y>0) & (z>0)))
    return dict(score=Score(), hero=Hero("lead",385,855), x=x,y=y,z=z,
                post=post,foot=foot,roof=canopy,diag=cube.diagonals,
                near=(z>0), side=np.sign(x), depth=(abs(x)>abs(z)),
                coil=np.sin(26*y+np.sign(x)*.7+z*4), start=0,
                time=0.,rest=0.,lever=0.,pitch=.5,handle=1,
                kick=9.,snap=9.,note=9.,toss=99.,snap_side=1,bass=0.,throws=0)


def dab(rgb, i, amount, colour):
    on = np.flatnonzero(amount>.01)
    rgb[i[on]] += amount[on,None]*colour


def cloth(rgb,i,c,u,v,shown,scale):
    # Wide green checks separated by black, crossing burgundy stripes and
    # a fine cream overcheck. The dark fringe stays visible against the leather.
    warp = np.abs(u*scale-np.rint(u*scale))
    weft = np.abs(v-np.rint(v))
    dab(rgb,i,shown*((warp<.29) | (weft<.14)),c["tartan"])
    dab(rgb,i,shown*(warp>.36)*(weft>.17)*.85,c["hide"])
    dab(rgb,i,shown*((warp<.048) | (abs(weft-.28)<.044))*.84,c["lamp"])


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("lead",385,855),start=0,time=0.,rest=0.,
                  kick=9.,snap=9.,note=9.,lever=0.,toss=99.,bass=0.,throws=0)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        st["start"] = e.beats
    if s.drop or f.pad["eject"].pressed:
        st["toss"],st["throws"] = 0.,st["throws"]+1
    else:
        st["toss"] += dt
    st["time"] += dt
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+dt
    st["snap"] = 0. if e.snap or s.drop else st["snap"]+dt
    if e.snap:
        st["snap_side"] *= -1
    st["note"] += dt
    if h.note or (h.on and abs(h.pitch-st["pitch"])>.17 and st["note"]>.34):
        st.update(note=0.,pitch=h.pitch,lever=1.)
    st["lever"] *= np.exp(-dt/.66)
    st["bass"] += (e.rumble-st["bass"])*(1-np.exp(-dt/.12))
    n = e.beats-st["start"]
    st["handle"] = 1 if n//16%2==0 else -1
    t,age = st["time"],st["toss"]
    launch = min(1.,max(0.,(10-age)/2))
    alternate = st["throws"]%2==0 and st["throws"]>0
    go = max(launch,s.drive)
    bass = min(1.,st["bass"])
    # Long, loud verses keep the spring loaded even outside a marked chorus.
    target = .18+.68*((n//4)%8)/7
    if s.togo<32:
        target = 1.-.11*int(max(0.,s.togo)//4)
    if launch:
        target = 0.
    if f.pad["recline"].held:
        target = 1.
    st["rest"] += (target-st["rest"])*(1-np.exp(-dt/(.11 if launch else .65)))
    recline = st["rest"]
    k,j = st["kick"],st["snap"]
    boot = np.sin(np.pi*min(1.,k/.98))**2
    spring = np.sin(np.pi*min(1.,j/1.25))**2*f.knob["springs"]
    # The footrest. Extend in depth and open the leather panel sideways
    # from a single row of buttons in the middle, then slam it back.
    i = st["foot"]
    x,z = st["x"][i],st["z"][i]
    extent = .22+.29*recline+.16*bass+.41*boot
    edge = np.where(st["depth"][i],1.03-z,abs(x)) - extent
    pad = (edge<0)&(z>-.6)
    dab(rgb,i,pad*(.53+.4*boot+.18*bass),c["hide"])
    dab(rgb,i,(abs(edge)<.067)*(.55+.41*boot),c["welt"])
    dab(rgb,i,(z>.86)*(np.cos(x*16)>.9)*pad*.62,c["brass"])
    if k<1.25:
        dab(rgb,i,(abs(z-1.02+1.61*k)<.27)*st["depth"][i]*(.17+.64*go),c["lamp"])

    # Upholstery. Two fat slabs sit on compressing springs. One side
    # gets caught on the lever and bucks higher than the other.
    i = st["post"]
    y,x,z = st["y"][i],st["x"][i],st["z"][i]
    front = z>0
    catches = st["side"][i]==st["snap_side"]
    sway = .055*np.sin(t*.48)*np.sign(x)
    jump = spring*(.17+.29*go)*np.where(catches | (n//8%2==1),1.,.38)
    hub = -.13-.29*recline+sway+jump+.12*bass
    hub += np.where(front,.19*boot,.26-.42*recline)
    length = .255+.11*bass+.075*go
    d = y-hub
    end = abs(d)-length
    trim = (abs(x)>.9)
    weight = np.where(front,1.,.05+.35*go*(launch+(1-launch)*catches*(j<.83)))
    puff = (.63+.28*go+.24*e.crack)*weight
    stud = (np.cos(19*d)>.86) & trim
    dab(rgb,i,(end<0)*puff*np.where(stud,.16,1.),c["hide"])
    dab(rgb,i,(abs(end)<.042)*weight*.88,c["welt"])
    dab(rgb,i,stud*(end<0)*weight*.54,c["lamp"])
    # The bass opens the coils from below. The backbeat kicks the
    # free end of the throw off the arm, alternating sides.
    coil = (y<hub-length-.05) & (y>-.95) & (st["coil"][i]>.46)
    dab(rgb,i,coil*(.22+.70*bass)*weight,c["tartan"])
    if j<1.4:
        slap = (abs(y-hub-length-.45*j)<.17)&catches
        dab(rgb,i,slap*weight*(1-j/1.4)*.86,c["lamp"])
    # A continuous ballistic arc, followed by the two corners floating
    # down. In the verses the rug rides one arm and jumps with every snare.
    phase = min(1.,age/7.)
    flight = 4*phase*(1-phase)
    if age<7:
        hem = -.32+1.86*flight + (.27*np.sign(x) if alternate else .16*x*np.cos(age))
        height = .37+.22*flight
    else:
        hem = hub+length+.10+.19*spring
        height = .14+.11*go
    wing = front | (launch>.4)
    if age>=7:
        wing &= front & ((st["side"][i]!=st["handle"]) | (s.scene%3==2))
    cover = (abs(y-hem)<height)&wing
    strength = cover*np.where(front,.57+.33*go,.48)
    rgb[i[cover]] *= .17
    cloth(rgb,i,c,2.16*(y-hem)+x*.41,z*2.3+y*.7, strength,f.knob["plaid"])
    # Overhead folds travel against one another as the blanket flips over.
    roof = st["roof"]
    u,v = st["x"][roof],st["z"][roof]
    high = max(0.,min(1.,(flight-.36)*3))
    fold = .42*np.sin(1.65*age) if alternate else .32*np.cos(age)
    reach = (v>-.25) & (abs(u-fold)<.32+high)
    if high:
        reverse = dict(c,tartan=c["hide"],hide=c["tartan"]) if alternate else c
        cloth(rgb,roof,reverse,2.35*(u-fold)+.4*v,2.8*v+.34*u+.21*age,
              reach*high,f.knob["plaid"])
    elif s.drops or s.opened>24:
        tassels = (v>.76)&(abs(u)<.31+.52*bass)&(np.cos(24*u+.65*t)>.13)
        dab(rgb,roof,tassels*(.14+.46*go)*(.68+e.air),c["tartan"])
    if launch:
        dab(rgb,roof,st["diag"][roof]*launch*.8,c["brass"])
    rgb *= s.light*(.21+.79*min(1.,max(0.,s.togo/8)))*(.91+.18*launch)
    # The brass handle is always on a front arm. The note grabs the
    # knob and pulls it down through a slot cut into the upholstery.
    pull = st["lever"]
    center = .26+.47*st["pitch"]-.22*recline-.35*pull
    slot = front & (st["side"][i]==st["handle"])
    knob = slot & (abs(y-center)<.13+.075*h.level)
    stem = slot & (y<center) & (y>center-.39) & trim
    rgb[i[slot & (abs(y-center)<.20+.075*h.level)]] *= .045
    dab(rgb,i,stem*.45*s.hero_light,c["brass"])
    dab(rgb,i,knob*(.88+.28*pull)*s.hero_light,c["brass"])
    dab(rgb,i,knob*(abs(y-center)<.08)*max(pull,h.level)*s.hero_light,c["lamp"])
    rgb *= .17+.83*min(1.,3*f.energy)
