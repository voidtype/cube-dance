"""Goblin Jazz Banquet. Two apple green mouths take turns biting the gold
notes. The kick makes a swallowed lump, the sub swells the bellies, a snare
sends crumbs flying out of both ears. A striped tongue unrolls at the drop,
stealing the other diner's food. In the last course the tongues play tug of war.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Goblin Jazz Banquet", "artist": "Random Movement", "bpm": 175.0, "seconds": 312}
SWATCHES = {"apple":"#8ffa08", "hide":"#06a13b", "tooth":"#f3ffbd",
            "brass":"#ffaf0b", "tongue":"#ff295d"}
KNOBS = {"gape": Knob(1.,.48,1.4), "reach": Knob(1.,.55,1.33)}
PADS = {"steal": Pad("fire","tongue"), "feast": Pad("hold","brass")}


def setup(cube):
    x,y,z = (cube.xyz/1.30).astype(np.float32).T
    posts = np.flatnonzero(cube.posts & (z>0))
    # Give each face one long and one short tusk. The black between
    # the teeth closes on the note, then the bottom jaw bounces back.
    tusk = ((abs(x[posts])>.91) ^ (z[posts]>.91))
    brow = np.flatnonzero((y>.78)&(z>.72)&~cube.posts)
    ear = np.flatnonzero((y>.75)&(abs(x)>.77)&~cube.posts)
    belly = np.flatnonzero((y<-.76)&~cube.posts)
    path = np.flatnonzero((cube.posts & (z>0)) | ((y<-.76)&(z>.76)))
    u = np.where(cube.posts, np.sign(x)*(2+y), x)
    return dict(hero=Hero("lead",305,485), score=Score(), posts=posts, y=y[posts],
                side=(x[posts]>0).astype(int), tusk=tusk, brow=brow, x=x[brow],
                ear=ear, flight=1-z[ear], grain=cube.rng.random(len(ear)).astype(np.float32),
                belly=belly, distance=np.minimum(abs(x[belly]),abs(z[belly])),
                face=z[belly]>.70, path=path, u=u[path], low=0., clock=0., start=0,
                age=np.full(2,9.), pitch=np.array([.35,.6]), kick=9., crack=9.,
                sidekick=0, steal=99., course=0, who=0, last=9., bites=0)


def draw(rgb,i,c,amount):
    j = np.flatnonzero(amount>.008)
    a,w = amount[j].astype(np.float32),i[j]
    for ch in range(3):
        rgb[w,ch] += a*c[ch]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",305,485), low=0., clock=0., start=0, sidekick=0,
                 kick=9., crack=9., steal=99., course=0, who=0, last=9., bites=0)
        v["age"][:] = 9.
    h = v["hero"]
    s = v["score"].follow(f,h)
    b,e = f.dt/s.span,s.ear
    v["clock"] += b
    v["age"] += b
    v["last"] += b
    v["steal"] += b
    if s.drop or f.pad["steal"].pressed:
        v.update(start=e.beats,steal=0.,course=v["course"]+1,bites=0)
        if s.drop and f.track and f.track.phrase:
            v["course"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                              for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    t,age = v["clock"],v["steal"]
    n = e.beats-v["start"]
    swap, duet, act = (n//8)%2,(n//16)%2,(s.scene+v["course"])%3
    feast = f.pad["feast"].held
    hot = max(float(feast),float(np.clip((12-age)/3,0,1)))
    go = max(hot,s.drive)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["crack"] = 0. if e.snap else v["crack"]+b
    if e.kick:
        v["sidekick"] = 1-v["sidekick"]
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.21))
    k,sn,low = v["kick"],v["crack"],v["low"]
    if h.note or (h.on and abs(h.pitch-v["pitch"][v["who"]])>.21 and v["last"]>.28) or s.drop:
        v["bites"] += 1
        j = v["bites"]%2 if not duet else (v["bites"]//2)%2
        if act==2:
            j = int(h.pitch>.46)
            if v["last"]>1.7:
                j = 1-v["who"]
        v["who"],v["last"] = j,0.
        v["age"][j],v["pitch"][j] = 0.,h.pitch
        if feast or (hot and v["course"]>2) or (duet and v["bites"]%4==0):
            v["age"][1-j],v["pitch"][1-j] = .08,1-h.pitch
    # Eyebrows cock in opposite directions. In the break they droop
    # until only one crooked grin and two tiny pupils are left.
    i,x = v["brow"], v["x"]
    sneer = .54+.24*np.sin(t*.32)+.09*e.air
    d = abs(abs(x)-sneer)
    draw(rgb,i,c["hide"],(d<.16+.085*go)*(.42+.47*go))
    draw(rgb,i,c["apple"],(d<.065+.035*e.thump)*(.65+.32*hot))
    draw(rgb,i,c["apple"],(abs(x)>.81)*(.19+.28*go+.38*hot))
    # The hi-hat tickles the crumbs on their way back past the ears.
    i,r = v["ear"],v["flight"]
    crumbs = np.clip((.45-abs(r-2.48*sn))*9,0,1)
    draw(rgb,i,c["brass"],crumbs*(.22+.78*go)*(.38+.62*(v["grain"]>.41)))
    draw(rgb,i,c["tooth"],(v["grain"]>.87)*(r<1.24)*e.air*go)
    i,d = v["belly"],v["distance"]
    radius = .135+.32*low+.10*hot
    bulge = np.clip((radius-abs(d-(.66 if swap else .39)))*16,0,1)
    depth = np.where(v["face"],1.,.17+.3*hot)
    draw(rgb,i,c["hide"],bulge*depth*(.23+.62*go))
    draw(rgb,i,c["apple"],(abs(d-.86+.57*low)<.102)*depth*go)
    # Flat binding round the belly pops open on the kick.
    buckle = abs(d-.95*min(1.,k*1.8))
    draw(rgb,i,c["brass"],(buckle<.15)*depth*max(0.,1-k)*go)
    # A bitten note falls from the mouth and becomes the kick.
    i,y,j = v["posts"],v["y"],v["side"]
    a = v["age"][j]
    pitch = v["pitch"][j]
    jaw = .27+.48*(pitch-.5)+.09*np.sin(t*.54+j*np.pi)
    shut = np.exp(-np.square((a-.38)/.21))
    gap = (.23+.14*low+.13*hot)*f.knob["gape"]*(1-.91*shut)
    gap *= .63+.37*go
    bite = abs(y-jaw)-gap
    lip = np.clip((.112-abs(bite-.105))*25,0,1)
    active = np.where(j==v["who"],1.,.46+.43*go)
    draw(rgb,i,c["apple"],lip*active*(.61+.27*go+.23*hot))
    tooth = (bite<0)&(bite>np.where(v["tusk"],-.138,-.048))
    draw(rgb,i,c["tooth"],tooth*active*(.56+.24*go))
    swallowed = abs(y+.1+1.48*k)
    draw(rgb,i,c["brass"],(swallowed<.175)*go*np.where(j==v["sidekick"],1.,.54))
    # Tongue goes from jaw to foot, across the bottom and hooks up
    # under the other diner's chin. The far end recoils in a rubbery curve.
    if age<12 or feast or (s.storm>.61 and act==1 and v["last"]<2):
        now = age if age<12 else (t%4 if feast else v["last"]*2)
        portion = (now%4)/4
        length = (.48+3.53*np.sin(portion*np.pi)**.72)*f.knob["reach"]
        two = v["course"]>=3 or feast
        sign = (-1 if v["course"]%2 else 1)*(-1 if int(now//4)%2 else 1)
        u = v["u"]
        dist = 2.1-(abs(u) if two else sign*u)
        if two:
            length = min(2.07+.39*np.sin(now*3),length)
        back = length-dist
        ribbon = (dist>0)&(back>0)
        rows = np.sin(13*back+.5*low)
        idx = v["path"]
        rgb[idx[ribbon]] *= .09
        draw(rgb,idx,c["tongue"],ribbon*(.055+.94*(rows>-.51)))
        draw(rgb,idx,c["tooth"],ribbon*(back<.185)*.94)
    dim = .16+.84*min(1.,max(0.,s.togo/8))
    rgb *= s.light*dim*(.94+.25*hot)
    # The brass note shines in the open space between the tusks.
    held = h.level*(j==v["who"])*h.on
    glint = np.maximum(np.exp(-a/.49),.73*held)
    note = (abs(y-jaw)<(.065+.15*glint))*(1-.79*shut)
    draw(rgb,i,c["brass"],note*(.16+1.16*glint+.27*hot)*s.hero_light)
    draw(rgb,i,c["tooth"],note*(abs(y-jaw)<.076)*glint*.9*s.hero_light)
    rgb *= min(1.,.26+3*f.energy)
