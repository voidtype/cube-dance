"""A frontman's chrome mic stand. He kicks its base away, lets the head fall
and hooks it back with his foot. The lemon and violet scarf slings past the
catch a beat late. Each vocal attack bites into the grille. At the drop he
twirls the stand above his head over a big red mouth singing the bass. On the
return it tumbles end over end in front and the two tails come untied."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "ØUT ØF THE WØRLD", "artist": "Marten Hørger", "bpm": 123.89, "seconds": 199}
SWATCHES = {"grille": "#fff6d8", "steel": "#98badf", "lemon": "#ffda00",
            "silk": "#7200fc", "lip": "#ff0a15", "ruby": "#a90020"}
KNOBS = {"scarf": Knob(1., .45, 1.5), "swing": Knob(1., .45, 1.35)}
PADS = {"toss": Pad("fire", "lemon"), "kiss": Pad("hold", "lip")}


def ring(cube, u, v, mask):
    # Quarter turns, with zero at the top left and one at the top right.
    i = np.flatnonzero(mask)
    a,b = u[i],v[i]
    x,y = (a,b)/np.maximum(abs(a),abs(b))
    p = np.where(abs(x)>abs(y),np.where(x>0,1.5-.5*y,3.5+.5*y),
                 np.where(y>0,.5+.5*x,2.5-.5*x))
    return i,p.astype(np.float32),np.maximum(abs(a),abs(b))>.93,cube.diagonals[i]


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    front = z>.76
    door = ring(cube,x,y,front)
    roof = ring(cube,x,-z,y>.76)
    i = np.flatnonzero((abs(y)>.76) & (abs(z)>.76))
    j = np.flatnonzero(cube.rails & (abs(z)<=.76))
    return dict(hero=Hero("voice",310,770), bass=Hero("bass",48,223), score=Score(),
                door=door,roof=roof,mouth=(i,x[i],y[i]>0,z[i]>0,cube.diagonals[i]),
                cable=(j,z[j],np.sign(x[j]),y[j]>0), side=1, target=0., pos=0.,
                kick=99.,snap=99.,note=99.,toss=99.,clock=0.,jaw=.1,
                lag=.2,start=0,second=False,flip=-1,voice=.5)


def paint(rgb,i,tone,power):
    j = np.flatnonzero(power>.02)
    rgb[i[j]] += power[j,None]*tone


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",310,770),bass=Hero("bass",48,223),kick=99.,snap=99.,
                 note=99.,toss=99.,lag=.2,start=0,second=False,pos=0.,target=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    b,e = f.dt/s.span,s.ear
    low = v["bass"].hear(f.audio,e,f.dt,s.span)
    if s.drop:
        v.update(start=e.beats,second=s.drops>1)
        if f.track and f.track.phrase:
            v["second"] = sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                              for k,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))>1
    n = e.beats-v["start"]
    act = (s.scene+int(v["second"]))%3
    v["toss"] = 0. if s.drop or f.pad["toss"].pressed else v["toss"]+b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["flip"] *= -1
    v["note"] += b
    if h.note:
        v.update(voice=h.pitch,note=0.)
    v["clock"] += b
    t,air = v["clock"],v["toss"]
    shout = max(np.exp(-v["note"]/.4),h.level*.85)
    peak = min(1.,max(0.,(10-air)/2))
    go = max(peak,s.drive)
    build = .21+.79*min(1.,s.togo/8)
    # The base drags across the stage every four or eight beats. A kick
    # loosens the stand. The catch arrests its fall with an elastic rebound.
    if e.beat and n%(4 if go>.6 else 8)==0:
        v["target"] = 1-v["target"]
    v["pos"] += (v["target"]-v["pos"])*(1-np.exp(-b/.31))
    v["side"] = 1 if v["pos"]<.5 else -1
    k = min(1.,v["kick"])
    fallen = (k/.63)**2 if k<.63 else (1-(k-.63)/.37)**3
    arc = (.1+.48*fallen*go+.1*shout)*f.knob["swing"]
    aim = v["pos"]+v["side"]*(arc+.07*np.sin(t*.72))
    v["lag"] += (aim-v["lag"])*(1-np.exp(-b/.72))
    # The low synth articulates the two lips independently of the voice.
    v["jaw"] += (.13+.46*low.level+.23*e.rumble-v["jaw"])*(1-np.exp(-b/.13))
    mouth = max(.075+.22*go+.31*s.storm,peak,float(f.pad["kiss"].held))
    i,x,top,front,cross = v["mouth"]
    half = np.abs(x+.12*np.sin(t*1.35))
    width = .055+v["jaw"]*.65+.39*peak
    cut = np.where(top,.063+.16*low.pitch,.025)
    pout = np.clip((width-half)*18,0,1)*np.clip((half-cut)*25,0,1)
    weight = np.where(front,1.,.05+.31*peak)*mouth
    paint(rgb,i,c["lip"],pout*weight)
    paint(rgb,i,c["ruby"],(half>width)*cross*weight*max(peak,.18*s.storm))
    # Kick slides a boot toe along the floor to hook the base back.
    foot = (2*v["pos"]-1)*(.82-1.19*fallen)
    boot = np.clip((.34-abs(x-foot))*24,0,1)*~top*front
    paint(rgb,i,c["steel"],boot*go*(.4+.6*e.thump))
    # The coiled cable cracks down the side on the snare. Hats catch its ridges.
    j,z,side,high = v["cable"]
    wave = z-.81+2.5*v["snap"]
    coils = np.cos(z*16-6*t+side*3)>.15
    stroke = np.clip((.51-abs(wave))*8,0,1)
    paint(rgb,j,c["silk"],stroke*go*(.09+.91*(side==v["flip"])))
    paint(rgb,j,c["lemon"],coils*high*(side!=v["flip"])*go*e.air*(.4+.6*stroke))
    rgb *= build*s.light

    # Above the stage for one full turn, then back down to the singer.
    # On the second throw the stand somersaults across the doorway instead.
    tossing = air<8
    ceiling = tossing and not v["second"] and air<4
    i,p,outer,lacing = v["roof"] if ceiling else v["door"]
    if tossing:
        spin = (1 if not v["second"] else -1)*air
        if ceiling:
            head = 3+spin
        else:
            head = (spin if air<4 else (spin-4)*(.5 if act==0 else 1))
        direction = -1 if v["second"] else 1
        length = 1.12
    else:
        head = aim
        direction = v["side"]
        length = .97-.22*fallen*go+.11*e.crack
    distance = (head-p)*direction
    d = distance-4*np.rint(distance*.25)
    pole = (d>.115) & (d<length-.07) & ~outer
    base = abs(d-length)<.078
    level = build*s.light
    paint(rgb,i,c["steel"],pole*(.57+.19*go)*level)
    paint(rgb,i,c["steel"],base*(.52+.46*e.thump)*level)
    # Silk tied at the neck. One tail stretches after the head, the other
    # flies forward and flicks back, with short gold fringes at each end.
    lag = .43 if tossing else min(.65,abs(v["lag"]-aim))
    for tail,tone in ((1,"silk"),(-1,"lemon")):
        reach = (.39+lag+.17*np.sin(2.3*t+tail)+.13*go)*f.knob["scarf"]
        if tail<0:
            reach *= .57 if not tossing else .85
        q = (d-.13)*tail
        fold = np.sin(14*q-3.8*t+tail)
        stripe = outer if tail==1 else ~lacing
        fabric = (q>0)&(q<reach)&stripe
        ripples = .51+.47*fold
        paint(rgb,i,c[tone],fabric*ripples*level)
        paint(rgb,i,c["lemon"],(abs(q-reach)<.045)*level*(.53+.37*go))
    # When the bass is up the loose cable whips round the opposite post.
    # The low note tightens its loop. A snare flicks it high enough to kink.
    if go>.35 and not ceiling:
        height = 3.99-p if v["side"]<0 else p-1
        loop = .86-.44*low.level-.32*e.crack
        if n//8%2:
            loop = 1-loop
        gap = abs(height-loop)
        upright = (height>0)&(height<1)
        paint(rgb,i,c["silk"],upright*(gap<.19+.12*low.pitch)*go*level*.87)
        paint(rgb,i,c["lemon"],upright*(gap<.054)*e.crack*level)
    # Hold a bright grille at the singer's mouth through the overhead trick.
    i,p,outer,lacing = v["door"]
    if ceiling:
        # The tips drag across the two uprights as the stand passes above.
        along = np.where(p>2.5,4-p,p-1)
        length = .32+.27*np.cos(air*np.pi+np.where(p>2.5,0.,np.pi))
        trail = (along>0)&(along<length)
        paint(rgb,i,c["silk"],trail*level)
        paint(rgb,i,c["lemon"],(abs(along-length)<.067)*level)
    mic = .5+.39*(v["voice"]-.5) if ceiling else head
    u = p-mic
    gap = abs(u-4*np.rint(u*.25))
    grille = gap<.105+.082*shout
    rgb[i[grille]] *= .13
    paint(rgb,i,c["grille"],grille*(.62+.55*shout)*s.hero_light)
    paint(rgb,i,c["silk"],(abs(gap-.19)<.044)*s.hero_light)
    rgb *= min(1.,.16+3.4*f.energy)
