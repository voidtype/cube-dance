"""Anomaly. Every truss carries a pair of frost blue compass needles on fixed
pivots. One sulphur pole stirs behind them. The growl wrenches the giant front
compass away from north, leaving its opposite point behind in blue. Kicks
magnetise the feet, snares knock whole banks of needles past their stops.
At the drop all the needles swing towards the fault. The aligned points turn
yellow in successive waves and the field shivers between two rival poles.
"""
import numpy as np
from cube_dance.songkit import Score, Hero


API = 1
SONG = {"title": "Anomaly", "artist": "Noisia", "bpm": 172.0, "seconds": 243}
SWATCHES = {"steel":"#1759b7", "frost":"#65c9ff", "pole":"#f4ff08", "ice":"#d6f6ff"}


def setup(cube):
    p = (cube.xyz/1.3).astype(np.float32)
    x,y,z = p.T
    i = np.flatnonzero(cube.edges)
    axis = np.argmin(abs(p[i]),axis=1)
    u = p[i,axis]/.77
    # Signed distance from the spindle in half-truss units
    spindle = np.where(u>=0,1.,-1.).astype(np.float32)
    along = 2*u-spindle
    parity = np.sign(x[i]*y[i]*z[i])
    group = (axis==1)*1.7+(axis==2)*3.6+spindle*.8+parity
    j = np.flatnonzero(z>.76)
    a = np.arctan2(x[j],y[j]).astype(np.float32)
    # Angular coordinates of the large dial. Zero points up.
    gaps = [np.linalg.norm(p-v,axis=1).astype(np.float32)
            for v in cube.corner_xyz[[6,0,2,4]]/1.3]
    return dict(hero=Hero("bass",58,255), score=Score(), rails=i, along=along,
                foot=np.hypot(1-abs(x[j]),1+y[j]), axis=axis, parity=parity, group=group.astype(np.float32),
                gain=np.clip(.60+.50*z[i],.18,1.), dial=(j,a), diag=cube.diagonals,
                corner=cube.corners, x=x, y=y, z=z, gaps=gaps,
                t=0., angle=0., aim=0., vel=0., torque=0., note=9., kick=9., crack=9.,
                bank=1, side=1, bearing=0, pole=0, base=0)


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("bass",58,255),t=0.,angle=0.,aim=0.,vel=0.,torque=0.,
                  note=9.,kick=9.,crack=9.,bank=1,side=1,bearing=0,pole=0,base=0)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        st.update(base=e.beats,pole=0,bank=1)
    n = e.beats-st["base"]
    st["t"] += b
    t = st["t"]
    st["note"] += b
    st["crack"] += b
    st["kick"] += b
    if e.kick or s.drop:
        st["side"] *= -1
        st["kick"] = 0.
    if e.snap:
        st["bank"] *= -1
        st["crack"] = 0.
    snap,k = st["crack"],st["kick"]
    seized = min(1., max(0.,(12-s.since)/4))
    go = max(s.drive,seized)
    lock = s.storm if s.drops else 0.
    if lock>.5:
        st["pole"] = (0,2,1,3)[n//16%4]
    g = st["gaps"][st["pole"]]
    px,py = ((1,1),(-1,-1),(-1,1),(1,-1))[st["pole"]]
    # A damped compass. An attack moves its magnetic heading immediately,
    # but the needle overshoots. Upper partials bend sustained growls.
    if h.note or (h.on and abs(h.pitch-st["torque"])>.19 and st["note"]>.36) or s.drop:
        st["note"] = 0.
        st["torque"] = h.pitch
        st["bearing"] += 1
        st["aim"] = (-1 if st["bearing"]%2 else 1)*(.48+1.94*h.pitch+.38*(n//8%2))
    note = np.exp(-st["note"]/.55)
    aim = st["aim"]*(.27+.73*go)*max(h.shine,note)
    if lock>.5:
        aim = np.arctan2(px,py) + .13*np.sin(17*t)*h.level
    st["vel"] += (aim-st["angle"])*min(.12,b)*36
    st["vel"] *= np.exp(-8.5*b)
    st["angle"] += st["vel"]*min(.12,b)
    if s.drop:
        st["angle"] = aim
    # Little needles swing past the spindles and reverse, in banks.
    i,u,ax = st["rails"],st["along"],st["axis"]
    side = st["parity"]
    group = st["group"]
    gain = st["gain"]
    motion = np.sin(group+.62*t)*.14
    if n//32%3==0:
        swing = np.sin(st["angle"]*1.5+group)*h.level
    elif n//32%3==1:
        swing = side*np.cos(t*1.57+group*.4)
    else:
        swing = np.sin(group*2.4+st["angle"]*3+t*.6)
    throw = st["bank"]*np.exp(-snap/.58)*np.cos(6*snap)
    north = np.where(ax==2,-1.,1.).astype(np.float32)
    flip = np.where(ax==1,side,1.) if n//16%2 else 1.
    turn = north*(.7+motion)+go*(1.28*swing*flip + 1.45*throw*side)
    pull = np.where(ax==0,px,np.where(ax==1,py,-1))
    if lock>.01:
        turn = turn*(1-lock) + lock*(pull+.15*np.sin(group+11*t)*e.rumble)
    scale = np.clip(turn,-1,1)
    length = .33+.22*go*e.rumble+.17*seized
    tip = scale*length
    dist = abs(u-tip)
    rod = (u*scale>0)&(abs(u)<abs(tip)) 
    shaft = (rod|(abs(u)<.053))*gain*(.69+.2*go)
    bright = (dist<.085+.035*go+.035*e.crack)*(1.-.5*dist)
    points = bright*gain*(.49+.16*go)
    for ch in range(3):
        rgb[i,ch] = c["steel"][ch]*shaft+c["frost"][ch]*points
    # Kick snaps a horseshoe round the two feet and up the front posts.
    x,y,z = st["x"],st["y"],st["z"]
    if k<1.2:
        radius = .21+1.46*k
        j,foot = st["dial"][0],st["foot"]
        band = np.clip((.27-abs(foot-radius))*11,0,1)
        rgb[j] += c["frost"]*(band*go*.59*(1-k*.7))[:,None]
    # A clap splits the two upper bearings apart, alternately towards
    # the audience and into the back corners.
    back = st["corner"] & (y>0) & ((x*z*st["bank"])>0)
    rgb[back] += c["steel"]*(.75*go*np.exp(-snap/.58))
    rgb[back & st["diag"]] += c["ice"]*(.57*go*np.exp(-snap/.36))
    # The fault. First just one yellow X. The collapse travels inward
    # from the front, shrinking to the far pole once every two beats.
    rgb[(g<.45)&st["diag"]] += c["pole"]*(.22+.54*h.level)
    if lock>.08:
        r = (s.since*(.5 if n//8%2==0 else 1.) + g*.52)%1.
        wave = np.clip((.32-abs(r-.45))*12,0,1)*lock
        rgb[i] += c["pole"]*(wave[i]*(dist<.23)*.89)[:,None]
        cut = st["corner"] & ((x*px>0) | (y*py>0))
        rgb[cut] += c["pole"]*(wave[cut]*(.21+.23*seized))[:,None]
    fold = min(1.,max(0.,s.togo/8))
    rgb *= (.22+.78*fold)*s.light*(1-.23*note)
    # The big pointer and counterweight. Hollow butt, sulphur nose,
    # with a thin white line revealing the new bearing on each attack.
    j,a = st["dial"]
    gap = abs(a-st["angle"])
    gap = np.minimum(gap,abs(gap-2*np.pi))
    width = .195+.18*h.level+.125*note+.145*seized
    head = np.clip((width-gap)*19,0,1)
    tail = abs(np.pi-gap)
    strength = (.40+.21*h.level+.135*note+.10*seized)*s.hero_light*(.54+.46*fold)
    rgb[j] *= (1-head*.92)[:,None]
    rgb[j] += c["pole"]*(head*strength)[:,None]
    rgb[j] += c["ice"]*((gap<.078)*note*s.hero_light)[:,None]
    rgb[j] += c["frost"]*((abs(tail-width*.66)<.109)*strength)[:,None]
    # Bound the light at overlapping tips, including the kick crossing a pole.
    np.minimum(rgb,.83,out=rgb)
    rgb *= min(1.,.09+3.5*f.energy)
