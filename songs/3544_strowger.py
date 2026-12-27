"""Operator Ring Ring. A Strowger switch counts up a ten-contact bank, tests
the line, then falls back through a red busy signal. Each ringing note moves
the wiper and taps its own pair of bells. At the drop all four switches engage.
First the lines connect straight across, then via opposite floors, then calls
queue behind one engaged number. On the last drop two calls cross in flight."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Operator Ring Ring", "artist": "Chris Lake/Dances With White Girls", "bpm": 125.0, "seconds": 361}
SWATCHES = {"brass":"#c27727", "busy":"#c00236", "bell":"#ff2752",
            "steel":"#e8edff", "mint":"#13ff9a", "wire":"#05ae61"}
KNOBS = {"travel":Knob(1,.45,1.6), "line length":Knob(1,.45,1.65)}
PADS = {"connect":Pad("fire","mint"), "engaged":Pad("hold","busy")}


def setup(cube):
    x,y,z = cube.xyz.astype('f').T
    # Index zero and one are the subscribers on the left and right out front.
    phone = (x>0).astype(int)+2*(z<0)
    p = np.flatnonzero(cube.posts)
    j = np.flatnonzero(cube.corners)
    r = np.flatnonzero(cube.rails)
    across = abs(x[r])<1.06
    rail = np.where(across,x[r],z[r])
    height = np.clip((y[p]+1)*5,0,9.999)
    return dict(hero=Hero("lead",320,945),score=Score(),p=p,j=j,r=r,
                phone=phone[p],height=height,contact=abs(height%1-.5)<.19,
                inside=abs(x[p])<1.16,front=z[p]>0, jack=phone[j],
                cross=cube.diagonals[j],up=y[j]>0,rail=rail,upper=y[r]>0,
                main=across & (z[r]>0), across=across, left=x[r]<0,
                inner=abs(y[r])<1.16, bank=np.array([0,4,1,7]), arm=np.zeros(4),
                hot=np.zeros(4), reset=np.zeros(4), start=0, clock=0., kick=9.,
                snap=9., ring=9., side=0, shot=9., pulse=0, act=0, pitch=.5,
                low=0., manual=9., call=0, answer=0, step=0)


def stamp(rgb,i,c,x):
    j = np.flatnonzero(x>.008)
    if j.size:
        rgb[i[j]] += c*x[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",320,945),kick=9.,snap=9.,ring=9.,shot=9.,
                 manual=9.,step=0,act=0,start=0,clock=0.,low=0.,pulse=0)
        for key in ("hot","reset","arm","bank"):
            v[key].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,act=s.drops,step=0,shot=0.,side=0)
        if f.track and f.track.phrase:
            v["act"] = sum(q.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,q in enumerate(f.track.phrases) if q.time<=f.track.phrase.time)
        v["bank"][:] = (9,9,0,0) if v["act"]%2 else (0,9,9,0)
        v["hot"][:] = 1.
    v["clock"] += b
    for name in ("ring","shot","manual","kick","snap"):
        v[name] += b
    v["hot"] *= np.exp(-b/.55)
    v["reset"] *= np.exp(-b/.78)
    if f.pad["connect"].pressed:
        v["manual"] = v["shot"] = 0.
    busy = f.pad["engaged"].held
    n = e.beats-v["start"]
    mode,flip,swap = (v["act"]+n//32)%4, n//8%2, n//16%2
    slam = max(0.,min(1.,(10-s.since)*.5))
    live = (s.storm>.58 and s.drops>0) or v["manual"]<2
    go = max(s.drive,slam)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.16))
    low = v["low"]
    if e.kick or s.drop:
        v["kick"] = 0.
        v["step"] += 1
    if e.snap:
        v["snap"] = 0.
        v["answer"] ^= 1
    k,snap = v["kick"],v["snap"]
    # The two ringing pitches keep separate selectors. Repeated notes still
    # throw the other hammer, even if the contact number has not changed.
    note = h.note or (h.on and v["ring"]>.32 and abs(h.pitch-v["pitch"])>.205)
    if note:
        v.update(pitch=h.pitch,ring=0.,call=v["call"]+1)
        v["side"] = int(h.pitch>.43) if v["call"]%2 else 1-v["side"]
    side = v["side"]
    if note or e.kick or e.snap:
        v["pulse"] += 1
        move = np.array([note and side==0, note and side==1, e.snap, e.kick],bool)
        if e.kick:
            move[(v["step"]+flip)%2] = True
        if live and mode==0:
            move[2:] |= move[:2][::-1]
        if live and mode==3:
            move[1]=False
        v["bank"][move] += (2 if swap and not note else 1)
        v["hot"][move] = 1.
        end = v["bank"]>=10
        v["reset"][end] = 1.
        v["bank"][end] = 0
        if (live and (e.kick or (note and mode==0))) or (note and v["shot"]>1.65):
            v["shot"] = 0.
    # Climb with a short mechanical overrun, free fall after a busy line.
    v["arm"] += (v["bank"]-v["arm"])*(1-np.exp(-b*f.knob["travel"]/.088))
    ring = max(np.exp(-v["ring"]/.45),h.level*.79)
    i,u,ph = v["p"],v["height"],v["phone"]
    front = v["front"]
    gain = np.where(front,1.,.10+.24*live).astype('f')
    if s.opened<8 and not s.drops:
        gain *= np.where(ph==side,1.,.14)
    dist = abs(u-v["arm"][ph]-.5)
    tooth = v["contact"] & (dist>1.06) & front
    on = (u<v["arm"][ph]+.5)
    # Red coils wind up from the bass, leaving the brass tips exposed.
    coils = (u<1.0+7.8*low) & (~v["contact"]) & (dist>1.15) & v["inside"] & front
    stamp(rgb,i,c["busy"],coils*gain*(.27+.72*low)*go)
    stamp(rgb,i,c["brass"],tooth*gain*(.35+.47*on+.16*live))
    stamp(rgb,i,c["bell"],(abs(u-9.4+9*k)<1.23)*front*gain*go)
    if busy or mode==3:
        stamp(rgb,i,c["busy"],(ph==1)*(.45+.45*low)*(~v["inside"]))
    stamp(rgb,i,c["bell"],v["reset"][ph]*gain*front*(~v["inside"]))
    # At each corner the clapper crosses the stationary outline of the bell.
    j,jack = v["j"],v["jack"]
    up = v["up"]
    active = (jack==side) ^ up
    clapper = (jack<2) & v["cross"] & (up==bool(v["call"]%2))
    stamp(rgb,j,c["busy"],(jack<2)*(~v["cross"])*active*(.18+.76*low)*go*(up | (v["step"]%2==1)))
    stamp(rgb,j,c["bell"],clapper*(.23+.77*ring))
    stamp(rgb,j,c["mint"],(jack<2)*(~active)*(~v["cross"])*slam*.82)

    # A backbeat sends the test current out on the floor. The offbeat hat
    # picks out the insulators along the opposite side of the exchange.
    r,q,main,top = v["r"],v["rail"],v["main"],v["upper"]
    across = v["across"]
    far = np.where(main,1.,np.where(across,.06,.16+.24*live)).astype('f')
    test = q*(1-2*v["answer"])+1.03-2.72*snap
    stamp(rgb,r,c["bell"],(abs(test)<.37)*(~top | swap)*main*(.23+.75*go))
    hat = min(1.,e.air*2.6)*max(0.,1-abs(f.audio.beat-.52)*5)
    stamp(rgb,r,c["steel"],(abs(q*4-np.rint(q*4))<.11)*top*far*hat)
    # The long kick bar splits into two plugs. When they reach the posts
    # each one leaves a length of green wire connected to the switch.
    plug = abs(q)-min(1.,k*1.85)
    stamp(rgb,r,c["busy"],(abs(plug)<.245)*(k<.94)*main*go*(top==bool(flip)))
    if not busy:
        age = v["shot"]
        turn = 1-2*((v["step"]+swap)%2)
        directed = q*turn
        if mode==2:
            directed = np.where(top,directed,-directed)
        elif mode==0:
            directed = 2*abs(q)-1
        distwire = 3.15*age-directed-.92
        which = (top==bool((v["step"]//2+flip)%2))
        pair = (live and mode in (0,2)) or slam>.01 or v["manual"]<2
        select = (which | pair) & (main | (live & (~across) & (v["left"]==bool(side))))
        tail = f.knob["line length"]*(1.23+.39*low+.71*slam)
        wire = np.clip((tail-distwire)*2,0,1)*(distwire>-.23)*select
        stamp(rgb,r,c["mint"],wire*far*(.55+.52*live))
        stamp(rgb,r,c["steel"],(abs(distwire)<.095)*select*far)
        if live:
            hold = (v["inner"] ^ top) & which & (abs(q)<.25+.7*low)
            stamp(rgb,r,c["wire"],hold*main*.81)
    build = max(.13,min(1.,s.togo/8))
    rgb *= build*s.light*(1-.17*h.shine)
    # Broad steel wiper with a hot tip. The active line is always in front.
    arm = (dist<.73+.29*v["hot"][ph])*gain
    stamp(rgb,i,c["steel"],arm*(.44+.55*v["hot"][ph])*s.hero_light)
    stamp(rgb,i,c["mint"] if not busy else c["bell"],
          (ph==side)*(dist<1.10)*(.49+.62*ring)*s.hero_light)
    stamp(rgb,j,c["steel"],(jack==side)*(up==bool(v["call"]%2))*ring*s.hero_light)
    rgb *= min(1.,.18+f.energy*3.6)
