"""Supique. Three copper cutting lips wobble round the front in a square hole.
Each pluck bites with one lip, the bass twists the shank behind it, and claps
peel off curly olive filings. In the break the bit rocks free of its socket.
At the drop the copper lifts away leaving a porcelain square. The second time
two opposing cutters come out of that hole together, turning against each other.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Supique", "artist": "Gorge", "bpm": 124.0, "seconds": 404}
SWATCHES = {"copper": "#fa5815", "bevel": "#ffac50", "cut": "#fff5df", "oil": "#97af21"}
KNOBS = {"feed": Knob(1., .2, 2.), "lip": Knob(1., .5, 1.55)}
PADS = {"extract": Pad("fire", "cut"), "left hand": Pad("toggle", "copper")}


def perimeter(x, y):
    # From the middle of the right post, one unit per edge.
    r = np.maximum(abs(x), abs(y))
    return np.where(abs(x) >= abs(y), np.where(x > 0, y/r, 4-y/r),
                    np.where(y > 0, 2-x/r, 6+x/r))*.5


def setup(cube):
    x, y, z = (cube.xyz/1.30).astype(np.float32).T
    face = np.flatnonzero((abs(z) > .74) & (np.maximum(abs(x),abs(y)) > .72))
    rail = np.flatnonzero(cube.rails & (abs(z) < abs(x)))
    post = np.flatnonzero(cube.posts)
    # Tabulate the eccentric orbit. A vertex touches a wall within 30 degrees
    # of its normal. Outside that arc the wall rests on the opposite round flank.
    a = 2*np.pi*(np.arange(1440)[:,None]/1440 + np.arange(3)/3)
    def fitted(v):
        tip = v.max(axis=1,keepdims=True)
        return v + np.where(tip >= 1., 1.-tip, -1.-v.min(axis=1,keepdims=True))
    u, v = fitted(np.cos(a)*2/np.sqrt(3)), fitted(np.sin(a)*2/np.sqrt(3))
    return dict(hero=Hero("lead",315,690), score=Score(), table=perimeter(u,v).astype(np.float32),
                face=face, front=z[face]>0, y=y[face], pos=perimeter(x[face],y[face]),
                outside=(np.maximum(abs(x[face]),abs(y[face]))>.965), rail=rail,
                depth=(1-z[rail])*.5, sign=np.sign(x[rail]*y[rail]), post=post,
                lane=(np.arctan2(abs(z[post])-.89,abs(x[post])-.89)/6.283).astype(np.float32),
                height=y[post], side=np.sign(x[post]), near=z[post]>0,
                angle=0., kick=9., clap=9., chip=9., tooth=0, advance=0., clock=0.,
                eject=99., start=0, roll=1., low=0., turns=0.)


def paint(rgb,i,tone,a):
    j = np.flatnonzero(a>.012)
    rgb[i[j]] += a[j,None]*tone


def render(f,rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(hero=Hero("lead",315,690), kick=9., clap=9., chip=9., advance=0.,
                  eject=99., start=0, low=0., turns=0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    st["clock"] += dt
    st["eject"] += dt
    if s.drop or f.pad["extract"].pressed:
        st.update(eject=0., advance=0.)
    if s.drop:
        st["start"] = e.beats
    n = e.beats-st["start"]
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else st["clock"]%1
    act = (s.scene+s.drops)%4
    out = st["eject"]
    shaft = min(1.,max(0.,(10-out)/2))
    go = max(s.drive,shaft)
    twin = s.drops >= 2 and (out < 16 or act==2)
    k = st["kick"] = 0. if e.kick or s.drop else st["kick"]+dt
    sn = st["clap"] = 0. if e.snap else st["clap"]+dt
    if e.snap:
        st["roll"] *= -1
    st["chip"] += dt
    if h.note:
        st["tooth"] = (st["tooth"]+1)%3
        st["chip"] = 0.
        st["advance"] += .037
    bite = max(np.exp(-st["chip"]/.36),.74*h.level)
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-dt/.14))
    bass = st["low"]
    step = st["advance"]*(1-np.exp(-dt/.09))
    st["advance"] -= step
    handed = -1 if (act==3) ^ f.pad["left hand"].active ^ f.reverse else 1
    speed = (.025+.077*go+.041*e.thump+.018*(n//8%2))*f.knob["feed"]
    if not f.freeze:
        st["angle"] += handed*(speed*dt+step)*min(1.,max(0.,out-1))
        st["turns"] += dt*(.17+.55*bass)*handed
    turn = st["angle"]+.052*(1-go)*np.sin(st["clock"]*.9)
    tips = st["table"][int(turn*1440)%1440]

    # The tool feeds one step deeper every eight bars. A kick rams it
    # forward along all four guides. The bass winds two opposite flutes.
    i,d = st["rail"],st["depth"]
    feed = .29+.17*act
    front = (.91-min(1.,1.95*k)*.95) if n//16%2==0 else -.02+min(1.,k*1.95)*.98
    ram = np.clip((.143-abs(d-front))*24,0,1)*max(0.,1-k)
    helix = d*(1.33+.47*(act==2)) + st["sign"]*.23 - st["turns"]
    flute = (abs(helix-np.rint(helix))<.046+.08*bass)*(d<feed+.25*bass)
    hat = max(0.,1-abs(phase-.52)*5)*min(1.,e.air*3.4)
    paint(rgb,i,c["copper"],flute*(.22+.56*bass)*go)
    paint(rgb,i,c["bevel"],ram*(.4+.7*go))
    paint(rgb,i,c["cut"],(abs(d*6-np.rint(d*6))<.072)*hat*go)

    # Swarf uncoils around the individual rods, then drops away.
    i,y = st["post"],st["height"]
    coil = y*1.62 + st["lane"]*st["side"] + st["clock"]*(.29 if act==1 else .48)
    peel = np.clip((.109-abs(coil-np.rint(coil)))*30,0,1)
    fall = np.clip((.425-abs(y-.91+sn*2.6))*9,0,1)*(sn<1.1)
    catch = (st["side"]==st["roll"]) | (n//8%2==1)
    paint(rgb,i,c["oil"],np.maximum(peel*(.25+.46*go),fall*catch)*st['near']*(1-shaft))
    rgb *= s.light*(.24+.76*min(1.,s.togo/8))

    # The empty square is cut into the outer rods. Light runs up the
    # inside wall with the departing bit, or splits from the centre.
    i,p = st["face"],st["pos"]
    front = st["front"]
    if shaft:
        lift = abs(st["y"])*2-1 if twin else st["y"]
        lip = np.clip((.46-abs(lift+1.-out*1.6))*12,0,1)
        ring = (st["outside"] | (lift < -1+out*1.6)*(out<1.35)) & front
        paint(rgb,i,c["cut"],ring*shaft*(.69+.25*e.thump)*s.hero_light)
        paint(rgb,i,c["bevel"],lip*front*1.2*s.hero_light)
    # The three bevels run on the front. Their impressions in the blind
    # end of the hole fall progressively further behind as the bass digs.
    width = f.knob["lip"]*(.245+.115*go+.11*bass+.047*shaft)
    weight = np.where(front,1.,(.16+.32*go)*st['outside']*(n//8%2)*(1-shaft))
    entry = min(1.,max(0.,(out-2.7)*1.4))
    if out<1.15:
        entry = (st["y"]>out*1.85-1.)
    dim = (.32+.68*min(1.,s.togo/8))*s.hero_light
    for j,tip in enumerate(tips):
        gap = handed*(tip-p)*(1 if j!=1 or not n//16%2 else -1)-np.where(front,0.,.17+.51*bass)
        gap -= 4*np.rint(gap*.25)
        length = width*(1.24 if j==st["tooth"] else .87)
        land = (gap>-.10)&(gap<length)
        body = np.clip(1.-gap/length,.20,1.)*land
        hot = np.clip((.104-abs(gap))*25,0,1)
        power = weight*entry*dim
        paint(rgb,i,c["copper"],body*power*(.68+.29*go))
        paint(rgb,i,c["bevel"],hot*power*(.68+.23*go))
        if j==st["tooth"]:
            paint(rgb,i,c["cut"],(abs(gap)<.105+.095*bite)*power*bite*1.4)
        if twin:
            oppose = p+tip
            oppose -= 4*np.rint(oppose*.25)
            paint(rgb,i,c["bevel"],(abs(oppose)<.116)*front*(out>2.7)*(.61+.35*e.thump)*dim)
    rgb *= min(1.,.18+3*f.energy)
