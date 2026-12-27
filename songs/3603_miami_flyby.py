"""Two Miami jet skis idle at the beach. Every lead note pumps the
throttles, towing twin wakes up to a nose-to-nose meeting at the roof.
They jump through each other on the drop, leaving a huge split spray.
Next time they dive to meet below. The last jump has a rebound.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Meet Her In Miami - Original Mix", "artist": "Gareth Emery", "bpm": 128.0, "seconds": 330}
SWATCHES = {"ski": "#ff0872", "surf": "#00eaff", "sea": "#0059dc", "foam": "#d6fffa"}
KNOBS = {"throttle": Knob(1.,.35,1.75), "wake": Knob(1.,.45,1.5)}
PADS = {"jump": Pad("fire","ski"), "spray": Pad("hold","surf")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Along the front, zero at the crest and +/-4 at water level.
    u = np.where(abs(x)>abs(y),np.sign(x)*(2-y),np.where(y>0,x,np.sign(x)*(4-abs(x))))
    i = np.flatnonzero(z>.69)
    j = np.flatnonzero((z<.69)&(y<-.7))
    l = np.flatnonzero((z<.69)&(y>.7))
    m = np.flatnonzero(cube.posts)
    grain = cube.rng.random(cube.n).astype(np.float32)
    return dict(h=Hero("lead",384,668), score=Score(), i=i, u=u[i], grain=grain,
                j=j, tide=np.where(z[j]<-.74, x[j], np.sign(x[j])*(2+z[j])),
                l=l, air=np.where(z[l]<-.74,x[l],np.sign(x[l])*(2+z[l])),
                m=m, y=y[m], near=z[m]>0, side=np.sign(x[m]), t=0., rev=0.,
                pitch=.4, who=1, flight=99., count=0, phase=0., kick=9., clap=9., boost=0., start=0)


def spray(rgb, i, colour, w):
    j = np.flatnonzero(w>.01)
    rgb[i[j]] += w[j,None]*colour


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(h=Hero("lead",384,668), flight=99., rev=0., boost=0., kick=9., clap=9., start=0, count=0)
    h = v["h"]
    s = v["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    v["t"] += b
    t = v["t"]
    v["flight"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["rev"] *= np.exp(-b/.38)
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.135 and v["rev"]<.53):
        v.update(rev=1., pitch=h.pitch, who=-v["who"])
        v["boost"] += .31+.44*h.pitch
    if s.drop or f.pad["jump"].pressed:
        v.update(flight=0., phase=0., count=v["count"]+1, start=e.beats)
        if s.drop and f.track and f.track.phrase:
            v["count"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                  for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.12*s.span))
    age, jump = v["flight"], v["count"]%3
    show = max(0.,min(1.,(10-age)/2))
    go = max(s.drive,show)
    n = e.beats-v["start"]
    act, stagger = n//32%4, (n//8)%2
    tug = v["boost"]*(1-np.exp(-b/.17))
    v["boost"] -= tug
    v["phase"] += ((.19+.38*go)*b+tug*.56)*f.knob["throttle"]*(-1 if f.reverse else 1)
    a = v["phase"]
    close = min(1.,max(0.,(16-s.togo)/15))
    light = s.light*(1-.78*close)
    k, clap = v["kick"], v["clap"]
    # Breaking surf along the far beach. Bass compresses the gaps
    # between successive waves. The kick launches the bow waves.
    j = v["j"]
    shore = abs(v["tide"]+.28*np.sin(t*.66))
    wave = np.sin((4.5+1.9*e.rumble)*shore-t*1.54)
    sea = (.22+.55*go+.23*show)*(.6+.4*e.rumble)
    spray(rgb,j,c["sea"],(wave>.60-.23*e.rumble)*sea)
    spray(rgb,j,c["surf"],(wave>.89)*sea*(.23+.37*e.rumble))
    spray(rgb,j,c["foam"],(abs(shore-(.1+2.86*k))<.23)*go*.58*max(0.,1-k*.78))
    # A clap sends a fan of droplets off the handlebars. The
    # offbeat hats break it up into separate glints overhead.
    i = v["l"]
    high = abs(v["air"])
    fan = np.maximum(0.,1.-abs(high-2.7+3.3*clap)/.40)
    hat = max(0.,1-abs(f.audio.beat-.5)*5)*min(1.,e.air*3)
    spray(rgb,i,c["surf"], fan*go*.65)
    spray(rgb,i,c["foam"], (np.cos(15*high+.8*stagger)>.37)*hat*go*.46)
    if show:
        spray(rgb,i,c["ski"], (np.sin(6*high-3*age)>.63)*show*.58)
    m,y = v["m"],v["y"]
    lift = -1+1.66*np.sin(np.pi*min(1.,k*1.12))
    fizz = np.clip((lift-y)*2.9+.65,0,1)*np.clip(1.-(lift-y)/.62,0,1)
    spray(rgb,m,c["surf"],fizz*.78*go*v["near"]*max(0.,1-k))
    if show or f.pad["spray"].held or clap<.84:
        # Alternating launch heights give a parabolic plume on each post.
        burst = max(show,float(f.pad["spray"].held),max(0.,1-clap)*go)
        p = (age*.48+v["grain"][m]*.32+.24*v["side"]+.12*v["near"])%1 if age<10 else (clap*.82+.17*v["grain"][m])%1
        mist = abs(y+1.-7.62*p*(1-p))<.24
        spray(rgb,m,c["foam"],mist*burst*(.16+.40*v["near"]))
    # A rolling lip of water under the riders, split by the sub.
    beach = 4.-abs(v["u"])
    lip = abs(beach-.13-.68*e.rumble)
    spray(rgb,v["i"],c["sea"],(lip<.085+.088*e.rumble)*go*(.44+.52*e.rumble))
    rgb *= light
    # The two bows are solid, their wakes curl and break up behind them.
    # A little throttle input pulls one ahead, then the other catches up.
    i,u = v["i"],v["u"]
    for sign,name in ((1,"ski"),(-1,"surf")):
        own = v["who"]==sign
        kick = v["rev"]*(1. if own else .28)
        r = a+(.72 if stagger and own else 0.)
        reach = (.54+1.06*go+.28*h.level)
        centre = 2.63-.89*go
        if act==1:
            r += sign*1.16
        if act==2:
            centre = 1.28+.24*np.cos(t*.78)
        if act==3:
            r *= 1.36
        bow = sign*(centre-reach*np.cos(r))
        way = sign*(1 if np.sin(r)>=0 else -1)
        if close:
            target = 3.83 if v["count"]%3==1 else .17
            bow = bow*(1-close)+sign*target*close
            way = sign*(1 if target>2 else -1)
        if age<8:
            # At first the two bows part fast, banking at the foot of
            # the uprights. One last rider doubles back across the wake.
            arc = age*np.pi*(.5 if jump==0 else .375)
            bow = -sign*(.14+3.28*np.sin(arc))
            way = -sign*(1 if np.cos(arc)>=0 else -1)
            if jump==2:
                bow += 4.
            if jump==0 and sign<0:
                loop = arc+.88*np.sin(.5*arc)
                bow = .14+3.28*np.sin(loop)
                way = 1 if np.cos(loop)>=0 else -1
        lag = (bow-u)*way
        lag -= np.rint(lag/8.)*8.
        length = (.68+.56*go+.24*show+.46*kick)*f.knob["wake"]
        spray_line = np.clip(1.-lag/length,0,1)*(lag>.22)
        crest = np.cos(lag*11-3*t+1.35*v["grain"][i])
        trail = spray_line*(crest>-.27)*(.48+.42*go)*light
        spray(rgb,i,c[name],trail)
        spray(rgb,i,c["foam"],trail*(crest>.87)*(.35+.4*e.air))
        hull = (lag>-.12-.16*kick)&(lag<.37+.19*go+.16*show)
        spray(rgb,i,c[name],hull*(.79+.24*kick)*s.hero_light*(1-.48*close))
        spray(rgb,i,c["foam"],(abs(lag+.06)<.046+.084*kick)*(.34+.56*kick)*s.hero_light)
    rgb *= min(.87,.19+3*f.energy)
