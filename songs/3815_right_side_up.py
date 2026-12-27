"""Help Me. A stranded plum beetle rocks along the sill, kicking three apricot
legs on either side. Kelis catches one toe on the frame and holds it up there.
The first drop rolls it over and peels the two cases apart. Gold concertina
wings come out and beat against the posts. In the long break it lands upside
down again. Next time it flies all the way up and hangs from the ceiling."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Help Me (feat. Kelis)", "artist": "Timo Maas/Kelis", "bpm": 125.01, "seconds": 280}
SWATCHES = {"shell":"#7405c2", "bloom":"#d534ff", "leg":"#ff7431",
            "wing":"#ffb305", "hook":"#fff0bf"}


def setup(cube):
    x,y,z = (cube.xyz / 1.3).T
    # Unfold each half of the doorway, from the floor centre to the roof.
    u = np.where(cube.posts, 2+y, np.where(y<0, abs(x), 4-abs(x)))
    u = np.where(cube.corners, np.where(y<0, 1., 3.)+.38*(abs(x)-abs(y))*np.sign(-y),u)
    side = np.sign(x)
    face = cube.posts | cube.corners | (cube.rails & (abs(z)>abs(x)))
    front = np.flatnonzero(face & (z>0))
    back = np.flatnonzero(face & (z<0))
    return dict(score=Score(), hero=Hero("voice",285,965), front=front, back=back,
                u=u, side=side, z=z, diag=cube.diagonals, roof=np.flatnonzero(~face & (y>0)),
                sill=np.flatnonzero(~face & (y<0)), t=0., reach=0., hand=1, toe=0,
                kick=8., snap=8., note=9., rise=0., flight=0, start=0, flutter=0., low=0.)


def band(d,w):
    return np.clip((w-np.abs(d))*25+.5,0,1)


def paint(rgb,i,tone,a):
    j = np.flatnonzero(a>.008)
    if j.size:
        here,v = i[j],a[j].astype(np.float32,copy=False)
        for k in range(3):
            rgb[here,k] += tone[k]*v


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(t=0., reach=0., hand=1, toe=0, kick=8., snap=8., note=9.,
                  rise=0., flight=0, start=0, flutter=0., low=0., hero=Hero("voice",285,965))
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    st["t"] += dt
    if s.drop:
        st["start"] = e.beats
        st["flight"] = s.drops
        if f.track and f.track.phrase:
            st["flight"] = max(s.drops,sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                                  for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)))
    n = e.beats-st["start"]
    act,flip,pair = n//32%4, n//8%2, n//16%2
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+dt
    st["snap"] = 0. if e.snap else st["snap"]+dt
    st["note"] += dt
    if h.note:
        st["hand"] *= -1
        st["toe"] = (st["toe"]+1+int(h.pitch>.52))%3
        st["note"] = 0.
    st["reach"] += (max(float(h.on),h.level)-st["reach"])*(1-np.exp(-dt/.29))
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-dt/.13))
    launch = min(1.,max(0.,(10-s.since)/2))
    go = max(launch,s.drive)
    flying = (s.drops or s.opened>12 and s.togo>32) and (go>.42 or s.calm<4)
    st["rise"] += (float(bool(flying))-st["rise"])*(1-np.exp(-dt/(.58 if flying else 2.5)))
    up,t,k,snap = st["rise"],st["t"],st["kick"],st["snap"]
    low,hold = st["low"],st["reach"]
    st["flutter"] += dt*(.7+go*(1.7+1.6*low))
    voice = max(h.level,np.exp(-st["note"]/.41))
    hang = (st["flight"]==2) ^ (act==2)
    # The kick strikes the ground, shoots back under the shell. The clap
    # snaps the wing hinges from back to front, first one, then both.
    for i,a,high in ((st["sill"],k,False),(st["roof"],snap,True)):
        d = st["z"][i] * (1 if high else -1)
        stagger = (st["side"][i]>0) ^ bool(flip)
        gap = d+.77-min(1.,a*1.25)*1.65 + .32*stagger*pair
        power = max(0.,min(1.,(1.-a)*3))*go
        paint(rgb,i,c["leg" if high else "bloom"],band(gap,.265+.10*low)*power)
        paint(rgb,i,c["wing" if high else "shell"],band(d-.39*np.sin(3*t),.11+.095*low)*up*.58*stagger)
    up,hold,low,voice = map(float,(up,hold,low,voice))
    dim = (.22+.78*min(1.,max(0.,s.togo/8)))*s.light
    rgb *= dim
    for is_front,i in ((True,st["front"]),(False,st["back"])):
        u,side = st["u"][i],st["side"][i]
        bright = 1. if is_front else .5*up
        if bright<.02:
            continue
        # The polish slips across the dome as its centre of gravity shifts.
        tilt = .22*np.sin(1.45*t)+st["hand"]*hold*(.57+.28*h.pitch)
        rest = np.abs(u*side-tilt)
        bend = side*(.24*np.sin(1.56*t) if act==1 else (.13 if flip else -.13))
        if pair:
            bend *= np.cos(t*1.6)
        lift = .36*np.sin(t*(.72 if act==3 else 1.55)) if act!=0 else 0.
        centre = 1.53+lift+bend+.40*e.thump
        if hang:
            centre = 4-centre
        if not is_front:
            # Only the gold ribs throw a reflection behind the beetle.
            ref = u-(4-centre)
            rib = band(ref,.55+.21*launch)*band(ref*2.25-np.rint(ref*2.25),.23)
            paint(rgb,i,c["wing"],rib*bright*dim*(side==(1 if flip else -1) if launch<.9 else 1))
            continue
        case = u-centre*up
        shell = (1-up)*band(rest,.76+.18*low) + up*band(case,.34+.225*low+.12*launch)
        shine = (1-up)*band(rest-.49,.078)+up*band(case+.31*np.sin(t*2+side),.095)
        strength = bright*dim*(.60+.23*go+.32*launch)
        paint(rgb,i,c["shell"],shell*strength*(1-.34*voice))
        paint(rgb,i,c["bloom"],shine*strength)
        # One clap flings the top tips together. The kick breaks the seam
        # at the bottom. Their arcs run in opposite directions.
        for a,d,tone in ((snap,4-u,"leg"),(k,u,"bloom")):
            if a<1:
                arc = d-(.23+1.67*a)
                paint(rgb,i,c[tone],band(arc,.19)*go*bright*dim*min(1.,(1-a)*2))
        # Pleats open out of the cases. A staggered pair turns into a
        # fan, then the strokes cross. Only the diagonal laces catch gold.
        if up>.03:
            dist = case*(-1 if hang else 1)
            beat = np.sin(st["flutter"]+side*(1.6 if flip else .25))
            span = .83+.34*beat+.38*low+.6*launch
            fold = dist*(2.25 if act!=3 else 3.)-.31*beat
            gold = band(fold-np.rint(fold),.206+.04*launch)
            gold *= (dist>.17)&(dist<span)&((abs(u-np.rint(u))>.12)|st["diag"][i])
            paint(rgb,i,c["wing"],gold*bright*dim*up*(.72+.45*launch))
        # Three articulated legs on each side. Their feet reach out one
        # per syllable. A sustained call keeps that foot on the rim.
        feet = np.zeros_like(u)
        toe = np.zeros_like(u)
        for j in range(3):
            chosen = (j==st["toe"]) & ((side==st["hand"]) | (launch>.1))
            stretch = .17*np.sin((1.8+j*.59)*t+side*(j+1))*(.45+go)
            end = .98+.57*j+stretch+chosen*hold*(.44+.31*h.pitch)
            end += up*(.52+(.22 if pair else -.12)*side)
            if hang:
                end = end+up*(4-2*end)
            d = u-end
            feet = np.maximum(feet,band(d,.097+.035*go)*(1-.74*up)*(1-up*(j==1)))
            toe = np.maximum(toe,band(d,.135+.11*voice)*chosen)
        paint(rgb,i,c["leg"],feet*bright*dim*(.57+.34*go))
        paint(rgb,i,c["hook"],toe*bright*(.23+voice)*s.hero_light)
        if launch:
            # A hook takes the weight. On the return flight the streak
            # forks so both ends arrive together.
            reach = min(1.,s.since/2.2)
            trail = u-(.28+3.38*(1-(1-reach)**2))
            if hang:
                trail = np.minimum(abs(trail),abs(4-u-(.28+3.38*reach)))
            paint(rgb,i,c["wing"],band(trail,.24)*bright*launch*s.light)
    rgb *= .15+.85*min(1.,3*f.energy)
