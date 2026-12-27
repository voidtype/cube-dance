"""Ask Yourself. An orange diver and a mint reflection hang head to head.
Every stab sends a hollow OK sign out of the diver's hand. The echo falls
behind, then answers with a flat palm. At the break in the glass they trade
places. The second exchange crosses the two posts, the last pulls the mirror
down through the water, leaving the swimmers on opposite sides of a seesaw.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Ask Yourself (Midland Remix)", "artist": "Julio Bashmore", "bpm": 126.0, "seconds": 343}
SWATCHES = {"tank":"#ff5304", "mask":"#ffcc65", "twin":"#00ffbb",
            "glass":"#c7ffef", "deep":"#00685f", "current":"#00b398"}
KNOBS = {"buoyancy": Knob(0., -.25, .25), "echo": Knob(1., .25, 2.)}
PADS = {"exchange": Pad("fire","tank"), "palm": Pad("hold","glass")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Each plate has its own pivot on the outer rim.
    u = np.where(abs(x)<abs(z), x, np.sign(x)*(2-z))
    pivot = (np.floor((u+.24)/.48)*.48).astype(np.float32)
    post = np.flatnonzero(cube.posts & (z>0))
    front = np.flatnonzero(z>.79)
    circles = {(side,up):np.hypot(x[front]-side,y[front]-.39*up)
               for side in (-1,1) for up in (-1,1)}
    return dict(rings=circles, rim=front, score=Score(), lead=Hero("stab",340,1100), x=x,y=y,z=z,u=u,
                ceiling=np.flatnonzero(y>.8), floor=np.flatnonzero((y<-.79)&(z>-.85)&(~cube.corners|cube.diagonals)),
                pivot=pivot[y>.8], arm=(u-pivot)[y>.8], post=post,
                trim=~cube.corners | cube.diagonals, weight=np.where(z>.77,1.,.38).astype(np.float32),
                time=0., kick=9., slap=9., tilt=1, swap=99., number=0,
                calls=[], hand=1, tide=0., beat=0, roll=0., thrust=0., manual=0)


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(lead=Hero("stab",340,1100), kick=9., slap=9., swap=99., number=0,
                  calls=[], beat=0, tide=0., thrust=0., manual=0)
    h = st["lead"]
    s = st["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    st["time"] += b
    st["swap"] += b
    if s.drop:
        number = s.drops
        if f.track and f.track.phrase:
            pp = f.track.phrases
            number = max(number, sum(p.kind=="chorus" and (not i or pp[i-1].kind!="chorus")
                                     for i,p in enumerate(pp) if p.time <= (f.track.elapsed or 0)))
        st.update(swap=0., number=number, beat=e.beats, manual=0, calls=[])
    elif f.pad["exchange"].pressed and st["swap"]>1.8:
        st.update(swap=0., manual=1-st["manual"])
    if e.snap:
        st["tilt"] *= -1
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["slap"] = 0. if e.snap else st["slap"]+b
    k,a,t = st["kick"], st["slap"], st["time"]
    n, age = e.beats-st["beat"], st["swap"]
    act = st["number"]
    big = min(1.,max(0.,(10-age)/2))
    go = max(s.drive,big)
    st["tide"] += (e.rumble-st["tide"])*(1-np.exp(-b/.21))
    low = st["tide"]
    st["roll"] += b*(.35+.81*go+.54*low)
    x,y,z,u = st["x"],st["y"],st["z"],st["u"]
    w = st["weight"]
    def light(name, mask):
        mask = mask.astype(np.float32,copy=False)
        for j,v in enumerate(c[name]):
            rgb[:,j] += mask*v

    # A floor of slow interlocking caustics. Bass bends the filaments out
    # of the way of the kick, which exhales two bubbles from the feet.
    roll = st["roll"]
    floor = st["floor"]
    uf = u[floor]
    caustic = abs(np.sin(5.6*uf+roll)+.64*np.sin(9.3*uf-1.52*roll+2.1*low))
    bed = (caustic<.34+.32*low)*(.62+.3*go)
    foam = (caustic<.17)*(.15+.62*low)*w[floor]
    kick = (abs(abs(uf)-1+1.55*k)<.22)*go*w[floor]
    rgb[floor] += bed[:,None]*c["deep"]+foam[:,None]*c["current"]+kick[:,None]*c["twin"]
    wake = abs(y+1-.87*min(2.,k)**.73)
    bubble = (abs(x)>.8) & (abs(z)>.78) & (wake < .12+.09*low)
    light("current",bubble*min(1.,max(0.,1.35-k))*(.25+.85*go)*w)
    # At the clap the water surface fractures. Every piece swings on its
    # own hinge. Loud hats catch the very ends as they turn edge on.
    pivot, arm = st["pivot"],st["arm"]
    tilt = st["tilt"]*(-1 if n//8%2 else 1)
    angle = t*.42+tilt*pivot*2.6+min(a,1.)*2.1
    if age<10:
        angle = age*2.65+np.sign(pivot)*age*(.35+.2*act)+pivot*1.47
    span = (.055+.116*abs(np.cos(angle)))*(.68+.22*go+.25*big)
    roof = st["ceiling"]
    ur = u[roof]
    plate = st["trim"][roof] & (abs(arm)<span) & (abs(ur)<1.12+.87*go)
    silver = np.clip(.36+.42*np.sin(angle)+.24*big,.07,1.)
    glint = (abs(arm)>.195)*(z[roof]>-.1)*min(1.,e.air*2.)*.72
    rip = abs((ur*tilt+.95)-min(a,1.2)*2.4)
    glint += (rip<.37)*max(0.,1-a)*(.4+.67*go)
    rgb[roof] += (plate*silver*w[roof]+glint)[:,None]*c["glass"] + (plate*(1-silver)*w[roof])[:,None]*c["current"]
    # When the reflection takes over, broken pieces rain down and rock
    # on the rear posts. On the last exchange they surface from below.
    if act or age<10:
        sway = (1 if act!=3 else -1)*y+.24*x*np.sin(roll*.63)+.68*roll+.13*z
        cut = abs(sway-np.rint(sway))
        shard = (cut<.08+.075*big) & (abs(x)>.8) & (z<.76)
        light("current",shard*go*(.39+.42*big))
        light("glass",shard*(cut<.046)*go*(.26+.62*big))
    # The arms describe two arcs on the front. In the build, one goes
    # out of time. The flat refusal replaces just the answering ring.
    if h.note or s.drop:
        st["hand"] *= -1
        delay = (.17+(.68 if s.togo<16 or n//8%4==3 else 0.))*f.knob["echo"]
        st["calls"] = st["calls"][-2:]+[[0.,st["hand"],delay,s.togo<8 or f.pad["palm"].held]]
        st["thrust"] = 1.
    st["thrust"] *= np.exp(-b/.37)
    side = 1 if n//16%2 else -1
    rim = st["rim"]
    calls = np.zeros(len(rim),np.float32)
    replies = np.zeros_like(calls)
    for call in st["calls"]:
        call[0] += b
        for echo in (0,1):
            d = call[0]-echo*call[2]
            if d<0 or d>1.4:
                continue
            hand = call[1]*(1-2*echo)

            if echo and (call[3] or f.pad["palm"].held):
                shape = (y[rim]>.8) & (abs(u[rim]-.32*hand)<.72)
            else:
                distance = st["rings"][hand,1-2*echo]
                shape = abs(distance-.16-d*(.72+.29*go))<.104+.045*big
            field = replies if echo else calls
            field[shape] = np.maximum(field[shape],1-d/1.4)
    if st["calls"]:
        rgb[rim] += calls[:,None]*c["tank"] + replies[:,None]*c["glass"]
    st["calls"] = [call for call in st["calls"] if call[0]<call[2]+1.4]
    if age<9:
        # A moving cut through the ceiling, then the two halves fold down.
        reflected = abs(x) if act==2 else x
        swing = age*np.pi/2 + (np.pi if act>=3 else 0.)
        cut = abs(y-.87*np.cos(swing)-.34*reflected*np.sin(swing))
        light("twin",(cut<.17)*(z>-.81)*(.72+.26*e.thump)*w)
    rgb *= s.light*(.23+.77*min(1.,max(0.,s.togo/8)))
    # Two helmets, tanks, black belts and fins. The diver lunges up and
    # the mirror image continues the motion on the other side of the seam.
    i = st["post"]
    left, up = np.sign(x[i]), y[i]
    seam = f.knob["buoyancy"]+.10*np.sin(t*.47)
    lean = (.08+.16*go)*np.sin(roll*.73)*side
    if act>=3:
        lean += .13*np.sin(t*1.6)
    plane = seam+left*lean
    extent = .42+.09*np.sin(t*.83)+.085*low-.14*st["thrust"]
    crossing = -np.cos(np.pi*min(1.,age/(1.55 if act==2 else 1.1))) if age<2 else 1.
    order = (-1 if (act+st["manual"])%2 else 1)*crossing
    swimmers = rgb[i]
    for sign,body,head in ((-1,"tank","mask"),(1,"twin","glass")):
        delta = up-plane-sign*order*extent
        shift = .10*left*sign*np.sin(t*1.43) if act==2 or n//16%2 else 0.
        d = delta*sign*(1 if order>=0 else -1)-shift
        helmet = abs(d+.15)<.092
        tank = (d>-.015) & (d<.195)
        fin = (d>.257) & (d<.34+.06*e.thump)
        # First one pair, then two, then separate across the frame.
        bank = sign*side if (n//8%2 or act==2) else side
        other = .06+.64*big if n//16%2==0 else .15+.46*go
        power = np.where(left==bank,1.,other)
        power *= (.78+.26*st["thrust"]+.18*big)*s.hero_light
        swimmers *= np.where(((abs(d)<.37) & (power>.22))[:,None],.13,1.)
        swimmers += (helmet*power)[:,None]*c[head]+((tank|fin)*power)[:,None]*c[body]
    rgb[i] = swimmers
    rgb *= min(1.,.1+f.energy*3.3)
