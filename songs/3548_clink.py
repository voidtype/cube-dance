"""Deep Throat. A silver blade goes down a carmine throat a notch at
a time. A gulp arrests it and a bright ring chases the tip. Underneath,
the kick works a row of tobacco footlights. The clap parts the curtains.
The hilt meets the lips on the drop. Clink. The next kick whips the blade
clear across the proscenium. Two swords trade places on the second drop.
On the last, the blades meet overhead and slide out through the wings."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Deep Throat - Original Mix","artist":"Claude VonStroke","bpm":124.0,"seconds":426}
SWATCHES = {"velvet":"#bb0014","throat":"#ff1e0c","steel":"#81b4da",
            "edge":"#ecfaff","bulb":"#e0590c","brass":"#ffb52b"}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    side = np.sign(x)
    long = cube.rails & (abs(x)>abs(z))
    flat = cube.rails & ~long
    arch = np.flatnonzero((cube.posts | (flat & (y>0)) | (cube.corners & (y>0))) & (z>0))
    # In sword lengths from the left lip. The tip can be drawn all the
    # way back up one jamb, across the lintel and into the other jamb.
    path = np.where(cube.posts, np.where(x<0,y*.63-.50,1.50-y*.63),
                    np.where(cube.corners,(side+1)*.5,.50+.63*x)).astype(np.float32)
    return dict(hero=Hero("bass",63,245),score=Score(),arch=arch, p=path[arch],
                bright=(z[arch]>.89), pillar=cube.posts[arch],
                floor=np.flatnonzero((y<0) & cube.rails & (z>-.76)),
                rail=np.where(long,z,x),roof=np.flatnonzero((y>0)&long),
                curtain=np.flatnonzero((z<0)&cube.posts),
                x=x,y=y,z=z,side=side,diag=cube.diagonals,
                tick=0.,kick=8.,snap=8.,gulp=8.,first=0,act=0,grip=.25,hold=.25,
                turn=0,swallow=0,draw=20.,wait=False,low=0.,voice=0.,blow=0)


def paint(rgb,i,c,a):
    j = np.flatnonzero(a>.01)
    if j.size:
        px,w = i[j],a[j].astype(np.float32,copy=False)
        for k in range(3):
            rgb[px,k] += c[k]*w


def slab(d,r):
    return np.clip(.5+(r-abs(d))*48,0,1)


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("bass",63,245),kick=8.,snap=8.,gulp=8.,first=0,act=0,
                  grip=.25,hold=.25,turn=0,swallow=0,draw=20.,wait=False,low=0.,voice=0.,blow=0)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    st["tick"] += dt
    st["kick"] = 0. if e.kick else st["kick"]+dt
    st["snap"] = 0. if e.snap else st["snap"]+dt
    st["gulp"] += dt
    st["draw"] += dt
    if e.snap:
        st["blow"] += 1
    if h.note:
        st["gulp"],st["swallow"] = 0.,st["swallow"]+1
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-dt/.14))
    if s.drop:
        st.update(first=e.beats,act=s.drops,draw=20.,wait=True,hold=.98,grip=.98)
        if f.track and f.track.phrase:
            st["act"] = max(s.drops,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                 for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.25*s.span))
    n = e.beats-st["first"]
    act,scene = st["act"],n//32%4
    echo,mirror = n//8%2,n//16%2
    if st["wait"] and s.since>.45 and (e.kick or e.beat or s.since>1.45):
        st["wait"],st["draw"] = False,0.
    if e.beat and not st["wait"] and n%4==0:
        # Once the throat is full, pass the trick to the other side.
        if st["hold"]>.90 and s.togo>16:
            st["turn"] ^= 1
            st["hold"] = .18
        else:
            st["hold"] = min(.94,st["hold"]+(.15 if scene==1 else .091))
    if s.togo<16:
        st["hold"] = max(st["hold"],.98-.04*max(0.,s.togo))
    if st["gulp"]>.22:
        st["grip"] += (st["hold"]-st["grip"])*(1-np.exp(-dt/.18))
    k,a,g,t = st["kick"],st["snap"],st["gulp"],st["tick"]
    low,depth = float(st["low"]),float(st["grip"])
    fan = min(1.,max(0.,(10-s.since)/2))
    go = max(s.drive,fan)
    bright = .37+.46*go+.34*fan
    ring = max(h.level,np.exp(-g/.47))
    change = st["turn"] ^ (act==2)
    # Scalloped footlights light in banks from the heel on each kick.
    i = st["floor"]
    d = st["rail"][i]*.63
    if scene==2 or mirror:
        d = abs(d)-.25
    travel = d*(1 if echo else -1)+.52-min(1.,1.4*k)
    b = d*(6 if scene!=3 else 9)
    bulbs = slab(b-np.rint(b),.157+.063*low)
    kick = slab(travel,.14+.09*low)*max(0.,min(1.,(1.-k)*3))
    near = abs(st["x"][i])<abs(st["z"][i])
    foot = np.where(near,1.,.65*go*((st["side"][i]>0)==bool(echo))).astype(np.float32)
    paint(rgb,i,c["bulb"],bulbs*foot*(.44+.52*go)*near)
    paint(rgb,i,c["brass"],kick*foot*go)
    # The red curtains gather at different heights. The clap pulls
    # one up by its cord, and sends its gold tassel down a roof rail.
    i = st["curtain"]
    lift = st["side"][i]*(1 if st["blow"]%2 else -1)
    opening = .54*np.cos(.43*t)+lift*(.13+.52*max(0.,1.-a*1.4))
    hem = st["y"][i]-opening
    paint(rgb,i,c["velvet"],slab(hem,.12+.12*low)*go*.6*((lift>0)|(fan>.1)))
    paint(rgb,i,c["bulb"],slab(hem+.17,.038)*go*.62*(lift>0))
    j = st["roof"]
    z,side = st["z"][j],st["side"][j]
    sweep = z+.78-min(1.,a*1.58)*1.65
    paint(rgb,j,c["brass"],slab(sweep,.22)*max(0.,min(1.,(1.-a)*3))*go)
    paint(rgb,j,c["velvet"],slab(sweep+.36,.15)*go*(a<.76)*((side>0)==bool(st["blow"]%2)))
    # A red constriction on the selected side, a reflected swallow
    # opposite. The ring begins at the lip with every bass attack.
    i = st["arch"]
    p = 1-st["p"] if change else st["p"]
    throat = np.maximum(-p,p-1.)
    other = p>.5
    pos = .16+min(1.,g*1.35)*.72
    if scene==3 and echo:
        pos = 1.-pos
    red = slab(throat-.53-.13*np.sin(t*1.2),.10+.16*low)
    paint(rgb,i,c["velvet"],red*bright*(other | (fan>.1)))
    pinch = slab(throat-pos,.069+.076*h.level)
    paint(rgb,i,c["throat"],pinch*ring*bright*(.53+.55*other))
    # The snare cracks the valance open from its central notch.
    valance = slab(abs(p-.5)-.69*min(1.,a*1.64),.085+.032*low)
    paint(rgb,i,c["throat"],valance*go*max(0.,1.-a))
    guard = max(fan,.52*e.crack*go if e.crack>.46 else 0.)
    if guard>.02:
        length = .22+.73*guard
        paint(rgb,j,c["brass"],(z>.78-length)*guard*((side>0)==bool(change) if act<2 else 1))
        paint(rgb,i,c["brass"],slab(p,.28*guard)*guard)
    shade = .21+.79*min(1.,max(0.,s.togo/8))
    rgb *= shade*s.light*(1.-.17*h.shine)
    # The blade occupies the outside strips. Its narrow cutting edge
    # and travelling highlight show how deep the tip has gone.
    draw = st["draw"]
    twin = (act==2 and (fan or echo)) or (act>=3 and fan) or (scene==3 and mirror)
    for copy in range(1+int(bool(twin))):
        u = 1.-p if copy else p
        tip = -depth
        if draw<7:
            if act==1:
                tip = -.98+1.82*min(1.,draw*1.65)-1.33*max(0.,min(1.,(draw-2.)/4))
            elif act==2:
                tip = -.98+1.74*min(1.,max(0.,draw-(.6 if copy else 0.))*1.9)
                tip -= 1.38*min(1.,max(0.,(draw-2.)/4))
            else:
                tip = -.98+1.48*min(1.,draw*1.6)-1.31*min(1.,max(0.,(draw-1.7)/.8))
                tip += .21*np.sin(draw*3)
        elif scene==2:
            tip += .29*np.sin(t*1.4)
        if copy and draw>=7:
            tip = depth-1.
        blade = u-tip
        width = .67 if not twin else .49
        steel = (blade>0)&(blade<width)&(st["bright"] | (fan>.5))
        bevel = slab(blade-.038,.049)
        glint = slab(blade-.04-min(1.,g*1.6)*width,.065+.075*ring)
        power = (.59+.31*go+.22*fan)*s.hero_light*(.41+.59*shade)
        paint(rgb,i,c["steel"],steel*power)
        paint(rgb,i,c["edge"],np.maximum(bevel,glint*ring)*power)
        paint(rgb,i,c["brass"],slab(blade-width-.045,.044)*power)
    if fan and act>=3:
        # Brass caps on the two handles, opening in opposite directions.
        split = abs(p-.5)
        paint(rgb,i,c["brass"],slab(split-.36,.102)*fan*s.light)
    rgb *= .16+.84*min(1.,3*f.energy)
