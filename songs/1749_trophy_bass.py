"""A stuffed singing bass, on a polished redwood plaque above the DJ.
The olive tail beats with the sub. A glass eye rolls forward as the words
open a black wedge between two silver lips. The screws jump on the kick.
The first drop rips the whole thing off the wall. It flops down to the floor,
leaving lime tail prints and copper dents. The next time it sails backwards
and lands belly up, then cartwheels between the upper and lower rails.
In the break it hangs by one screw until the bass starts up again."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Day 7: Gretchen Bass", "artist": "Hugh Hardie", "bpm": 175.0, "seconds": 310}
SWATCHES = {"oak": "#b73312", "brass": "#ff6827", "scale": "#88941a",
            "belly": "#74abc2", "glass": "#e4fcff", "slime": "#acff16"}
KNOBS = {"jaw": Knob(1.,.3,1.55), "tail flick": Knob(1.,.3,1.6)}
PADS = {"flop": Pad("fire","slime"), "belly up": Pad("toggle","belly")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    side = abs(x)>abs(y)
    # Unwrap the wall clockwise, zero above the DJ. Use separate strips for
    # the belly and back so the eye sits above the jaw even going round a bend.
    rim = np.where(side, np.where(x>0,1-y*.5,-1+y*.5),np.where(y>0,x*.5,2-x*.5))
    i = np.flatnonzero(z>.80)
    depth = np.flatnonzero((abs(z)<=.80) & (abs(x)>.76) & (abs(y)>.76))
    return dict(score=Score(),hero=Hero("voice",390,1040), fish=i, u=rim[i],
                outer=np.maximum(abs(x[i]),abs(y[i]))>.934, front=z[i]>.934,
                wood=(.73+.2*np.sin(37*rim[i]+5*g.lane[i])).astype(np.float32),
                depth=depth,z=z[depth],low=y[depth]<0,side=x[depth]>0,
                grit=g.grain[depth],marks=[],time=0.,kick=9.,slap=9.,call=9.,
                jump=9.,last=0., bass=0., tail=0.,jaw=0.,start=0,face=1,
                where=0.,release=0.,roll=0.,hit=0,drop=0)


def paint(rgb,i,tone,a):
    j = np.flatnonzero(a>.01)
    if j.size:
        rgb[i[j]] += tone*a[j,None]


def wrap(q):
    return q-4*np.rint(q*.25)


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(marks=[],kick=9.,slap=9.,call=9.,jump=9.,tail=0.,start=0,
                  where=0.,release=0.,jaw=0.,drop=0,hit=0)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    st["time"] += b
    for key in ("kick","slap","call","jump"):
        st[key] += b
    if s.drop:
        st.update(start=e.beats,drop=s.drops,jump=0.,face=1,hit=0)
        if f.track and f.track.phrase and f.track.elapsed is not None:
            st["drop"] = max(1,sum(p.kind=="chorus" and (not m or f.track.phrases[m-1].kind!="chorus")
                                    for m,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed))
    n = e.beats-st["start"]
    act = (n//32)%3
    left = n//8%2
    drop = st["drop"]
    big = min(1.,max(0.,(11-s.since)/3))
    go = max(s.drive,big)
    loose = bool(drop and (s.calm<5 or big))
    if e.kick or s.drop:
        st["kick"] = 0.
        st["hit"] += 1
    if e.snap:
        st["slap"] = 0.
    if f.pad["flop"].pressed:
        st["jump"] = 0.
        st["face"] *= -1
    if h.note or (h.on and abs(h.pitch-st["last"])>.18 and st["call"]>.35):
        st.update(call=0.,last=h.pitch)
    st["jaw"] += (max(h.level,np.exp(-st["call"]/.27))-st["jaw"])*(1-np.exp(-b/.085))
    st["bass"] += (min(1.,1.2*e.rumble)-st["bass"])*(1-np.exp(-b/.135))
    bass = st["bass"]
    st["tail"] += b*(.56+1.35*bass+.98*go)
    flick = f.knob["tail flick"]*bass*np.sin(st["tail"]*2.9)
    jaw = f.knob["jaw"]*st["jaw"]
    # Rips off at the head first. A hanging fish swings through a quarter turn.
    kick,slap = st["kick"],st["slap"]
    airborne = st["jump"]<3.5
    way = -1 if drop==2 else 1
    st["release"] += (float(loose or airborne)-st["release"])*(1-np.exp(-b/.6))
    free = st["release"]
    swing = .36*np.sin(.52*st["time"]) if drop else .11*np.sin(.5*st["time"])+.32*go*st["jaw"]*st["face"]*(-1 if left else 1)
    pos = swing+.095*flick
    if airborne:
        u = min(1.,st["jump"]/2.1)
        pos = way*(2*u*u-.36*np.sin(max(0.,st["jump"]-2.1)*2.24))
    elif loose:
        arc = np.sin(min(1.,kick/1.16)*np.pi)
        if drop>=3 or act==2:
            pos = 2+np.sin(np.pi*s.since/4)*1.77
        elif act==1:
            pos = 2+(.94 if left else -.94)*(.8+.34*arc)
        else:
            pos = 2+(.72 if left else -.72)*np.sin(s.since*1.57)*(.5+.6*arc)
    st["where"] += float(wrap(pos-st["where"]))*(1-np.exp(-b/.11))
    centre = st["where"]
    flip = (drop==2 and loose) ^ f.pad["belly up"].active
    direction = st["face"]*way*(-1 if n//16%2 else 1)
    i,u = st["fish"],st["u"]
    along = wrap(u-centre)*direction
    outside = st["outer"] ^ flip
    # Redwood swings clear of the fish, still held at one end. Two loose
    # brass screws skip towards each other at each low hit.
    offset = (.12+.47*free)*np.sin(1.82*st["time"])*free
    plank = abs(wrap(u-centre+offset))
    board = (plank<.87)*st["wood"]*(~st["front"] | (plank>.57))
    paint(rgb,i,c["oak"],board*(.75+.28*bass))
    screw = abs(plank-(.755-.53*min(1.,kick*1.5)**2))
    paint(rgb,i,c["brass"],((screw<.087)*(kick<.8)+(abs(plank-.79)<.052)*.45)*(.51+.49*go))
    # Kicks leave a tail print impressed in the wood. A snare knocks a
    # second one free and throws scales down the depth rails.
    if e.kick or s.drop or f.pad["flop"].pressed:
        st["marks"] = st["marks"][-3:]+[[centre-direction*.57,0.]]
    for m in st["marks"]:
        m[1] += b
        d = abs(wrap(u-m[0]))
        stamp = ((d<.16) & (abs(d-.067)>.022))*(d>.02)
        paint(rgb,i,c["slime"],stamp*np.exp(-m[1]/1.13)*free*.8)
    st["marks"] = [m for m in st["marks"] if m[1]<3.4]
    j,z = st["depth"],st["z"]
    floor = st["low"] if not flip else ~st["low"]
    wet = (.66+.34*go)*(.72+.28*free)
    wave = abs(z-.8+min(2.3,1.9*slap))
    paint(rgb,j,c["belly"],np.clip((.41-wave)*4,0,1)*wet*(st["grit"]>.24))
    dent = abs(z-.85+min(2.3,kick*2.4))
    paint(rgb,j,c["brass"],(dent<.35)*floor*(.34+.66*go))
    print_at = .41*np.sin(st["tail"]+2*st["side"])
    paint(rgb,j,c["slime"],(abs(z-print_at)<.12+.24*bass)*floor*wet)
    if big:
        paint(rgb,j,c["oak"],(abs(z+.1)<.62)*(~floor)*big*.84)
    # The wet mark of the singing fish on the floor. Its mouth opens in
    # reverse and its tail splits in two each time it hits the plaque.
    puddle = wrap(u-2.+.21*flick)
    wet_tail = abs(abs(puddle)-(.39+.18*bass))
    ripple = np.clip((.16+.11*bass-wet_tail)*9,0,1)
    paint(rgb,i,c["scale"],ripple*(1-free)*(.66+.31*go))
    glint = abs(puddle)<(.26-.11*jaw)
    paint(rgb,i,c["belly"],glint*(1-free)*(.47+.39*go)*st["outer"])
    # The two screw holes split. Light streaks out to the ends of the
    # posts on the backbeat and recoils inwards on the kick.
    post = abs(abs(u)-1.)
    kickline = abs(post-.49+min(1.,kick*.92))
    spray = abs(post-.68*slap)
    paint(rgb,i,c["brass"],(kickline<.19)*(.30+.52*go))
    paint(rgb,i,c["belly"],(spray<.18)*(.34+.48*go)*st["front"])
    if free>.1:
        print_edge = abs(z-.46*np.cos(3*st["time"]+st["side"]*2))
        paint(rgb,j,c["slime"],(print_edge<.19+.19*bass)*(~floor)*free*.57)
    # On the opposite rail a wet silhouette is left on the wall.
    ghost = abs(wrap(u-centre-2.))
    paint(rgb,i,c["oak"],(ghost<.48+.22*bass)*free*st["wood"]*.7)
    paint(rgb,i,c["slime"],(abs(ghost-.54)<.14)*free*(.32+.56*e.crack+.21*big))
    rgb *= s.light*(.17+.83*min(1.,max(0.,s.togo/8)))
    # Dark separation around the head, then olive scales and a cold silver
    # belly. The split tail shortens on one rod while it fans out on the other.
    body = (along>-.38)&(along<.34)
    tail = (-along-.39)*(1+.23*flick*np.where(outside,1.,-1.))
    fin = (tail>0)&(tail<.25+.12*bass)&(abs(tail-.12)>.026)
    scale = .54+.31*np.square(np.sin(19*along+st["tail"]))
    lip = .43+.13*jaw
    mouth = abs(along-lip)<.044+.018*jaw
    eye = abs(along-.21)<.055
    # The black mouth actually opens in the silhouette as the singer calls.
    rgb[i] *= np.where((along>.14)&(along<lip+.07),.07,.76)[:,None]
    power = (.65+.21*go+.2*big)*s.hero_light*(.28+.72*min(1.,max(0.,s.togo/6)))
    paint(rgb,i,c["scale"],(body&outside)*scale*power)
    paint(rgb,i,c["belly"],(body&~outside)*power*.87)
    paint(rgb,i,c["slime"],fin*power*(.54+.46*bass))
    paint(rgb,i,c["glass"],(eye&outside)*power*(1.+.55*jaw))
    paint(rgb,i,c["brass"],mouth*power*(.44+jaw))
    paint(rgb,i,c["glass"],mouth*outside*power*jaw)
    rgb *= min(1.,.25+3*f.energy)
