"""Borrowed Time VIP. A station clock with a juicy apricot hour between one
and two. Each note borrows a piece, skipping out onto the dial ahead of
the minute hand. A black sleeve reaches down to collect in the break.
At the drop both hands wrench backwards, replaying the stolen hour in gold.
The next rewind splits the dial in two and pays out on opposite sides."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Borrowed Time VIP", "artist": "TC, Sub Focus, TC feat. Sub Focus",
        "bpm": 173.01, "seconds": 299}
SWATCHES = {"paper":"#ffe7b1", "brass":"#bf700d", "apricot":"#ff680c", "gold":"#ffbd12", "lemon":"#fffbbf"}
KNOBS = {"tempo":Knob(1.,.35,1.65), "slice":Knob(1.,.45,1.55)}
PADS = {"rewind":Pad("fire","gold"), "stop time":Pad("hold","lemon")}


def setup(cube):
    a = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    # Midnight at the centre of the upper rail. Every side is three hours.
    outer = np.maximum(abs(x),abs(y))
    u,v = x/(outer+1e-6),y/(outer+1e-6)
    clock = np.where(abs(y)>abs(x),np.where(y>0,u,4-u),np.where(x>0,2-v,6+v))
    face = (z>.69)&(~cube.rails | (abs(z)>abs(x)))
    i = np.flatnonzero(face)
    hour = ((clock[i]*1.5)%12).astype('f')
    tick = abs(hour-np.rint(hour))
    side = np.flatnonzero(cube.rails & (abs(x)>abs(z)))
    return dict(hero=Hero("lead",306,1100),score=Score(),i=i,hour=hour,x=x[i],y=y[i],
                gilt=outer[i]>.97, big=(np.rint(hour)%3==0), tick=tick, diag=cube.diagonals[i],
                minute=abs(hour*5-np.rint(hour*5)), side=side, depth=z[side], high=y[side]>0,
                right=x[side]>0, grain=a.grain[i], hand=0., target=0., t=0., spent=0.,
                kick=9., snap=9., rew=40., start=0, pitch=.5, note=9., chips=[], low=0.,
                count=0, hat=8., air=0., swing=1., hourhand=7., sleeve=0.)


def gap(hour,centre,period=12.):
    x = (hour-centre)/period
    return abs(x-np.rint(x))*period


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",306,1100), hand=0., target=0., t=0., spent=0., kick=9.,
                 snap=9., rew=40., start=0, pitch=.5, note=9., chips=[], low=0., count=0,
                 hat=8., air=0., swing=1., hourhand=7., sleeve=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    play = not f.pad["stop time"].held
    dt = b*play
    v["t"] += dt
    v["rew"] += dt
    v["note"] += b
    v["hat"] += dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.kick:
        v["swing"] *= -1
    if s.drop or f.pad["rewind"].pressed:
        v.update(rew=0.,start=e.beats,count=v["count"]+1,spent=0.,chips=[])
        if s.drop and f.track and f.track.phrase:
            v["count"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.3*s.span))
    age,k,snap = v["rew"],v["kick"],v["snap"]
    t = v["t"]
    n = e.beats-v["start"]
    act = (s.scene+v["count"])%4
    double = v["count"] in (2,4,5)
    burst = min(1.,max(0.,(11.-age)/3))
    go = max(s.drive,burst)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.11))
    low = v["low"]
    # The escapement hears the leading edge of the hats between kicks.
    if play and v["hat"]>.18 and e.air>max(.10,v["air"]*1.23):
        v["target"] += (.2,.4,.6,.4)[act]*f.knob["tempo"]
        v["hat"] = 0.
    v["air"] += (e.air-v["air"])*(1-np.exp(-b/.16))
    if play and e.beat:
        v["target"] += (.6 if n//8%2 else .4)*f.knob["tempo"]
        v["spent"] *= .77
    if age<8.:
        # One fast turn back. Catch at two, then pass the hour twice.
        if age<2.:
            v["hand"] = 2.+(18. if double else 12.)*(1-age/2.)**2
        else:
            v["hand"] = 2.-1.1*((age-2.)%3.)/3.
        v["target"] = v["hand"]
    else:
        v["hand"] += (v["target"]-v["hand"])*(1-np.exp(-dt/.12))
    v["hourhand"] += dt*(.047+.049*low)*(-5 if burst else 1)*f.knob["tempo"]
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["note"]>.3):
        v["pitch"],v["note"] = h.pitch,0.
        v["spent"] = min(.84,v["spent"]+.14)
        direction = -1. if (n//8%2) ^ (h.pitch>.48) else 1.
        v["chips"] = v["chips"][-3:]+[[0.,direction,1.2+4.8*h.pitch]]
    # The exposed movement behind the face. Two brass counterweights
    # hammer down the lower rails. The rack behind the bell answers.
    z,high = v["depth"],v["high"]
    i = v["side"]
    off = abs(z-.73*v["swing"]*np.cos(min(1.,k)*np.pi))
    teeth = abs(np.sin(9*z+v["hand"]))>.51
    weight = (~high)*(off<.155+.225*low)*(.38+.6*go)
    rack = high*teeth*(z>-.10-.35*e.crack)*(.14+.59*go)
    rgb[i] += (weight+rack)[:,None]*c["brass"]
    rgb[i] += (high*(abs(z-1.+1.94*snap)<.32)*go)[:,None]*c["gold"]
    # Parchment is printed only behind the engraved marks. The blank
    # part follows a sleeve down from twelve as the bass drains away.
    i,u,x,y = v["i"],v["hour"],v["x"],v["y"]
    def ink(name,p):
        j = np.flatnonzero(p>.012)
        rgb[i[j]] += c[name]*p[j,None]
    h1,h2 = v["hand"],v["hourhand"]
    minute = gap(u,h1)
    short = gap(u,h2)
    shy = (s.calm>4 and not burst) or s.togo<7
    v["sleeve"] += (float(shy)-v["sleeve"])*(1-np.exp(-b/(2.4 if shy else .33)))
    visible = (y<1.1-1.28*v["sleeve"]) | (x<-.38)
    engraved = v["tick"]<(.069+.083*v["big"])
    finer = (v["minute"]<.10)&v["gilt"]
    light = (engraved | finer)*visible
    ink("paper",light*(.46+.22*go))
    ink("brass",(minute<.69+.32*low)*(.53+.32*go))
    ink("gold",(short<.39)*(.49+.27*low))
    # A swinging bob, and a struck bell that splits around midnight.
    bob = v["swing"]*.69*np.cos(np.pi*min(1.,1.31*k))
    if act==3:
        bob = abs(bob)*np.sign(x)
    ink("apricot",(y<-.75)*(abs(x-bob)<.16+.27*low)*(.64+.45*go))
    ink("gold",(y<-.75)*(abs(x-bob)<.14)*e.thump*go)
    if snap<1.23:
        ring = gap(u,0.)-2.14*snap
        ink("gold",(abs(ring)<.39)*go*.79)
        ink("paper",(abs(ring)<.12)*go*.43)
    # The debt. A widening bite of orange behind the numeral. Other
    # hours acquire it as a bass shadow, a different pair every phrase.
    arc = gap(u,1.5)
    radius = (.57-.39*v["spent"]+.19*low)*f.knob["slice"]
    debt = arc<radius
    if go>.38:
        copy = gap(u, (4.5,7.5,10.5,7.5)[act])
        ink("brass",(copy<.15+.45*low)*(.58+.29*go))
    ink("apricot",debt*.95)
    ink("gold",debt*v["diag"]*(.42+.5*low))
    if burst:
        period = 6. if double else 12.
        sweep = gap(u,h1,period)
        # The wedge is spent again, twice as wide on the return.
        ink("gold",(gap(u,1.5,period)<1.22)*burst*.87)
        if double:
            # Opposite faces of the mechanism mesh on the final return.
            ink("apricot",(gap(u,7.5)<.79)*burst)
            ink("gold",(gap(u,12.-h1)<.66)*burst*.83)
        ink("apricot",(sweep<1.58)*burst*.84)
        ink("paper",(abs(sweep-.35)<.11)*burst*.72)
    # Black steel hands in the illuminated print, with a polished lip.
    cut = (minute<.218)|(short<.141)
    if double and burst:
        cut |= gap(u,h1+6.)<.22
    rgb[i[cut]] *= .018
    ink("lemon",(abs(minute-.292)<.06)*(.66+.26*e.air))
    rgb *= s.light*(.19+.81*min(1.,max(0.,s.togo/10)))*(1-.29*h.shine)
    for chip in v["chips"]:
        chip[0] += dt
        q,way,r = chip
        centre = 1.5+way*r*np.sin(np.pi*min(q/2.,1.)**.73)
        d = gap(u,centre)
        life = min(1.,max(0.,(2.-q)*1.25))*s.hero_light
        ink("apricot",(d<.26)*life*.78)
        ink("lemon",(d<.115)*life)
    rgb *= min(1.,.24+3.7*f.energy)
    np.minimum(rgb,.79,out=rgb)
