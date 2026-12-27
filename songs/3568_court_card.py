"""Upside Down. A double-ended Queen of Hearts, rose at the top, lagoon
at the bottom. The bass gathers their silk trains. Each sung note picks
out a pearl on one of the three points of a crown. Kicks stamp the heart
pips. Claps fan the pack behind them. The drop turns the card end for end.
Next deal the queens part, kiss at one edge, then exchange crowns.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Upside Down (DJOKO Edit)", "artist": "Diana Ross", "bpm": 126.0, "seconds": 414}
SWATCHES = {"rose":"#ff006e", "lagoon":"#00e6ce", "velvet":"#930253",
            "sea":"#006995", "pearl":"#ffecdf"}
KNOBS = {"train": Knob(1,.5,1.42), "sway": Knob(1,.15,1.6)}
PADS = {"turn": Pad("fire","rose"), "kiss": Pad("hold","lagoon")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Centre of the top rail = 0, right post = 2, floor = 4.
    # Project the four truss chords onto the edge of the card.
    depth = cube.rails & (abs(x)>abs(z))
    u = np.arctan2(x,y)*np.float32(4/np.pi)
    face = np.flatnonzero((z>0)&~depth)
    deck = np.flatnonzero(depth)
    pips = np.flatnonzero(cube.corners & (z>0))
    side = np.sign(x[deck]*y[deck])
    outside = (abs(x)+abs(y)>1.12)
    return dict(score=Score(), hero=Hero("voice",280,1270),face=face,
                u=u[face],outer=outside[face],lip=z[face]>.91,
                deck=deck,side=side,d=1-z[deck],high=y[deck]>0,
                pips=pips,slash=cube.diagonals[pips],pair=x[pips]*y[pips]>0,
                back=np.flatnonzero((z<0)&~depth),reverse=u[(z<0)&~depth],
                start=0,t=0.,turn=0.,spin=0.,old=0.,age=99.,deal=0,low=0.,
                step=9.,clap=9.,breath=9.,sing=0,join=0.,hand=1.,lift=0.,
                swing=0.,tap=0.,last=0.,gems=np.zeros((2,3),np.float32))


def light(rgb,i,col,power):
    k = np.flatnonzero(power>.009)
    rgb[i[k]] += col*power[k,None]


def arc(x):
    return x-8*np.rint(x/8)


def ease(x):
    r = min(1., max(0., x))
    return r*r*(3-2*r)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",280,1270),start=0,t=0.,turn=0.,spin=0.,old=0.,
                 age=99.,deal=0,low=0.,step=9.,clap=9.,breath=9.,sing=0,
                 join=0.,hand=1.,lift=0.,swing=0.,tap=0.,last=0.)
        v["gems"][:] = 0.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    tr = f.track
    if s.drop or f.pad["turn"].pressed:
        deal = v["deal"]+1
        if s.drop and tr and tr.phrase:
            deal = max(1,sum(p.kind=="chorus" and (not j or tr.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(tr.phrases) if p.time <= (tr.elapsed or 0)+s.span*.15))
        v.update(old=v["turn"],age=0.,deal=deal,start=e.beats)
        v["gems"][:] = .9
    else:
        v["age"] += b
    age,n,t = v["age"],e.beats-v["start"],v["t"]
    part = (n//32+v["deal"])%4
    pair = v["deal"]%2==0 and v["deal"]>0
    big = ease((12-age)/4)
    go = max(s.drive,big)
    v["step"] = 0. if e.kick or s.drop else v["step"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    if e.snap:
        v["hand"] *= -1
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.18))
    bass,k,clap = v["low"],v["step"],v["clap"]
    v["breath"] += b
    v["gems"] *= np.exp(-b/.6)
    if h.note or (h.on and abs(h.pitch-v["last"])>.205 and v["breath"]>.33):
        v.update(sing=v["sing"]+1,breath=0.,last=h.pitch)
        prong = min(2,int(h.pitch*3))
        v["gems"][v["sing"]%2,prong] = 1.
        if big or n//8%2:
            v["gems"][1-v["sing"]%2,2-prong] = .72
    # The two heads move as one stiff card, until the clap frees them.
    # A kick displaces the centre of rotation, a new phrase changes the axis.
    strike = np.exp(-k/.38)
    v["tap"] += (strike-v["tap"])*(1-np.exp(-b/.082))
    v["swing"] += b*(.26+.37*go+.22*bass)
    swing = np.sin(v["swing"])
    v["lift"] += ((1-2*(n//8%2))-v["lift"])*(1-np.exp(-b/.84))
    opening = not v["deal"] and n<32
    loose = (1-.76*e.lift)*(.24+.52*go)
    lean = (.62*swing+.32*v["tap"]*v["hand"])*loose*f.knob["sway"]
    if age<8:
        # One four-edge turn, briefly balanced on the two posts.
        angle = 2*ease(age/1.25)+2*ease((age-1.7)/1.55)
        if v["deal"]>=3:
            angle += 8*ease((age-3.3)/4.5)
        v["turn"] = v["old"]+angle
        v["spin"] = 0.
    else:
        # Hip sway, quarter turns, four steps into a curtsey, then side-on.
        goal = (.36*v["lift"], 2*v["lift"], (n//4%4-1.5)*.89,
                1.8*np.sin(t*np.pi/8))[part] * go
        if opening:
            goal *= .16
        v["spin"] += (goal-v["spin"])*(1-np.exp(-b/.55))
    pivot = v["turn"]+v["spin"]+lean
    meet = float(f.pad["kiss"].held)
    if pair and age<8:
        meet = max(meet,ease(age/1.5)*(1-ease((age-2.3)/1.65)))
    elif part==2 and n%16>=12:
        meet = max(meet,.87*go)
    v["join"] += (meet-v["join"])*(1-np.exp(-b/.31))
    join = v["join"]
    # The sides of the pack fan open on the clap. Each offbeat hat
    # catches the exposed tips of a different set of cards.
    i,d = v["deck"],v["d"]
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else k%1.
    hat = max(0.,1-abs(phase-.52)*5)*min(1.,e.air*3.2)
    spread = min(1.8,.38+1.21*bass+.36*big)
    depth = d/spread
    plies = depth*(4 if n//16%2 else 3)+.24*v["side"]*v["hand"]
    lines = abs(plies-np.rint(plies))
    spread_now = max(.18*go,1-abs(min(1.3,clap)-.43),.9*big)
    cards = (lines<.154)&(depth<spread_now)
    pink = v["high"] ^ bool((n//8)%2)
    light(rgb,i,c["rose"],cards*pink*(.23+.47*go))
    light(rgb,i,c["lagoon"],cards*~pink*(.19+.38*go))
    light(rgb,i,c["pearl"],(lines<.077)*(depth<1.)*hat*.67)
    edge = abs(d-2.34*clap)
    light(rgb,i,c["pearl"],(edge<.16)*go*.61)
    if big or (v["deal"] and go>.45 and part==1):
        # A card cut from the bottom turns in the opposite direction.
        a = abs(arc(v["reverse"]+pivot))
        light(rgb,v["back"],c["velvet"],((a<.76)|(a>3.24))*(.43+.45*big))
    # Corner pips have a crossed heart. The kick opens one pair, the bass
    # sets the size of the skirts and the hats light the opposing laces.
    i = v["pips"]
    pip = v["pair"]==bool(n%2)
    light(rgb,i,c["rose"],pip*(~v["slash"])*(.23+.77*strike)*go)
    light(rgb,i,c["lagoon"],(~pip)*v["slash"]*hat*go*.65)
    # Each gown wraps well round one corner. Its folds open towards
    # the other queen, exchanging colours as the two pass face to face.
    i = v["face"]
    jewels = np.zeros(len(i),np.float32)
    # In the breakdown only one queen wears the robe. The other crown
    # waits in silhouette. On the turn the two long sashes unfurl together.
    unfurl = 1-ease((age-1.2)/2.4)
    for q in (0,1):
        sign = 1-2*q
        swap = pair and age>2.1
        silk,hem = (("rose","velvet"),("lagoon","sea"))[q^int(swap)]
        head = pivot+4*q+sign*(1.51*join+.28*e.crack*go)
        distance = arc(v["u"]-head)
        length = (1.24+.72*bass+.55*big)*f.knob["train"]*(1-.42*join)
        if q and (opening or s.calm>6):
            length *= .18
        tail = distance*(1 if n//16%2 else -1)
        r = (tail-.61)/length
        pleat = (r*3.2-.23*np.sin(t*2.6+q)+.18*v["tap"]+.11*v["lip"])
        fold = abs(pleat-np.rint(pleat))
        train = (r>0)&(r<1)&(fold<.24+.25*unfurl)
        if unfurl:
            light(rgb,i,c[silk],(r>0)*(r<.88)*unfurl*.49)
        hemline = (r>.85)&(r<1.04)
        light(rgb,i,c[hem],train*(.54+.33*go))
        light(rgb,i,c[silk],((train & (fold<.16))|hemline)*(.42+.43*go))
        # Three crown points with black slots and a continuous narrow circlet.
        point = distance/.385
        tooth = np.clip(np.rint(point),-1,1).astype(int)
        gap = abs(point-tooth)
        tip = v["gems"][q,tooth+1]
        pin = (gap<.32+.12*tip)&((tooth==0)|v["outer"]|v["lip"])
        band = (abs(distance)<.54)&~v["lip"]
        light(rgb,i,c[silk],(pin|band)*(.74+.21*go))
        stone = (gap<.154+.17*tip)&v["lip"]
        if q and (opening or s.calm>6):
            tip *= .55
        jewels = np.maximum(jewels, stone*(.32+.91*tip+.15*big))
        # A whole crown answers at the pitch and side of a sung accent.
        if v["sing"]%2==q and h.on:
            light(rgb,i,c[silk],(abs(distance)<.56)*h.level*.29)
    rgb *= s.light*(.23+.77*max(0.,min(1.,s.togo/8)))
    light(rgb,i,c["pearl"],jewels*s.hero_light)
    rgb *= min(1.,.18+3.2*f.energy)
