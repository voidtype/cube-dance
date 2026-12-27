"""I Know. Two friends remember their handshake one move at a time. Tan and plum
palms slap high, slap low, turn over, hook, pull and snap. The bass pulls their
sleeves out and each sung note leaves a gold thumbprint. At the drop they do it
double time, ending on an amber finger click. Next time they change hands midair.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"I Know - Original Mix", "artist":"DJ Marky/XRS/Calibre", "bpm":175.0, "seconds":319}
SWATCHES = {"tan":"#e48345", "plum":"#9c16bf", "silk":"#ea76ff",
            "honey":"#ffac04", "print":"#fff1b5"}
KNOBS = {"Sleeves":Knob(1.,.5,1.44), "Reach":Knob(1.,.55,1.5)}
PADS = {"Click":Pad("fire","print"), "Swap":Pad("toggle","plum")}
# Right and left wrists on the unfolded frame. 0 at twelve, 4 at six.
# Continue through zero for the backhand and cross the wrists on the hook.
POSES = ((.46,-.46),(2.29,-2.29),(3.54,-3.54),(1.67,-1.67),
         (-.48,.48),(-1.46,1.46),(.28,-.28),(2.84,-2.84))


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    side = abs(x)>abs(y)
    u = np.where(side, np.sign(x)*(2-y), np.where(y>0,x,4-x))
    front = np.flatnonzero((z>0)&(cube.corners|cube.posts|(abs(z)>abs(x))))
    along = np.flatnonzero(cube.rails & (abs(x)>abs(z)))
    backs = np.flatnonzero(cube.posts & (z<0))
    return dict(score=Score(), hero=Hero("voice",490,960), front=front, u=u[front],
                lining=(np.maximum(abs(x),abs(y))>.92)[front], along=along,
                back=backs, x=x, y=y, z=z, clock=0., start=0, age=0., kick=9.,
                slap=9., click=9., bass=0., swap=0, old=-1, prints=[], stamps=[])


def paint(rgb, i, tone, power):
    j = np.flatnonzero(power>.009)
    rgb[i[j]] += tone*power[j,None]


def dist(u, at):
    d = u-at
    return d-8*np.rint(d*.125)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",490,960), start=0, clock=0., age=0., kick=9.,
                 slap=9., click=9., old=-1, prints=[], stamps=[], swap=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, age=0., clock=0., old=-1, prints=[], stamps=[])
    v["age"] += dt
    v["clock"] += dt
    if e.beat and not s.drop:
        v["age"] = 0.
        v["clock"] = round(v["clock"])
    n = max(0,e.beats-v["start"])
    # Freewheel between detected beats, relock on the beat grid.
    beat = n+v["age"] if e.beats else v["clock"]
    big = max(0., min(1.,(10-s.since)*.5))
    go = max(s.drive,big)
    fast = big or (s.storm>.62 and go>.44)
    steps = beat*(2 if fast else .5 if s.calm>6 else 1)
    length = 8 if fast else min(8,2+n//16)
    move = int(steps)%length
    t = steps%1
    pair = n//8%2
    turn = n//16%2
    act = (s.scene+max(0,s.drops-1))%4
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["slap"] = 0. if e.snap else v["slap"]+dt
    v["click"] += dt
    if s.drop or f.pad["Click"].pressed or (move!=v["old"] and move==7):
        v["click"] = 0.
    if move!=v["old"] and move==4 and s.drops>=2:
        v["swap"] ^= 1
    v["old"] = move
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-dt/.16))
    bass = v["bass"]
    k,slap,click = v["kick"],v["slap"],v["click"]
    # A short dwell at contact, then accelerate into the next move.
    reach = min(1.,max(0.,(t-.12)/.87))
    reach = reach*reach*(3-2*reach)
    offset = (0,2,4,-2)[act] if fast else (4 if turn else 0)
    if s.togo<8:
        offset = 0
    right = bool(v["swap"] ^ pair ^ f.pad["Swap"].active)
    palms = []
    i = v["front"]
    u = v["u"]
    for hand in range(2):
        sign = 1-2*hand
        tan = hand==right
        shade = c["tan"] if tan else c["plum"]
        cuff = c["honey"] if tan else c["silk"]
        pos = POSES[move][hand]*(1-reach)+POSES[(move+1)%length][hand]*reach
        orientation = sign*(-1 if pos*sign<0 else 1)
        pos += orientation*(.18*f.knob["Reach"]*np.sin(np.pi*t)-.13*e.crack)
        if turn and fast:
            pos *= -1
            orientation *= -1
        at = pos+offset
        palms.append(at)
        d = dist(u,at)*orientation
        # A palm, a cut-out thumb, a twin band at the cuff and a broad
        # sleeve. The outside strip continues through the crook of the wrist.
        size = .37+.10*go+.07*e.thump
        palm = (abs(d)<size)&((d>-.20)|v["lining"]|(d<-.33))
        wrist = d-size
        band = ((wrist>.06)&(wrist<.17))|((wrist>.23)&(wrist<.29))
        long = (.45+.71*bass+.31*e.thump+.18*big)*f.knob["Sleeves"]
        sleeve = (wrist>.34)&(wrist<.34+long)&(v["lining"]|(wrist<.62))
        paint(rgb,i,shade,sleeve*(.46+.33*bass))
        paint(rgb,i,cuff,band*(.63+.28*go))
        paint(rgb,i,shade,palm*(.94+.25*go+.27*e.crack))
        # Slap sends two bright ridges away from the fingertips.
        line = abs(d+.36-2.25*slap)
        paint(rgb,i,cuff,(line<.22)*max(0.,1-slap)*1.2)
    # Two thumb-shaped afterprints hang where the palms struck. The
    # friends are already pulling apart as the marks wear away.
    if e.snap or s.drop:
        v["prints"] = palms
    if slap<1.1:
        for at,tone in zip(v["prints"],(c["silk"],c["honey"]) if right else (c["honey"],c["silk"])):
            d = abs(dist(u,at))
            outline = (d<.36)&((d>.19)|(~v["lining"]))
            paint(rgb,i,tone,outline*(.57-.44*slap))
    # Kick folds both elbows towards us. Offbeat hat glints on the cufflinks.
    i = v["along"]
    z,x,y = v["z"][i],v["x"][i],v["y"][i]
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else k%1
    hat = max(0.,1-abs(phase-.5)*5)*min(1.,3*e.air)
    high = (y>0)==bool(pair)
    elbow = abs(z-.76+min(1.7,k*2.7))
    for side,tone in ((1,c["tan"]),(-1,c["plum"])):
        on = (x*side>0)
        paint(rgb,i,tone,on*high*(elbow<.36)*(.4+.6*go)*max(0.,1-k))
        paint(rgb,i,tone,on*(~high)*(abs(z-.42)<.13+.31*bass)*(.26+.43*go))
    paint(rgb,i,c["print"],(abs(z-.48)<.11)*hat)
    # In the chorus the reflected arms answer from behind a half step late.
    i = v["back"]
    if fast:
        a = v["y"][i]
        q = np.cos(np.pi*(steps-.5)*.5)*.52
        echo = abs(a-q*np.sign(v["x"][i]))
        paint(rgb,i,c["plum"],(echo<.13+.14*bass)*.61)
        paint(rgb,i,c["tan"],(abs(echo-.51)<.084)*.54*turn)
    rgb *= s.light*(.23+.77*min(1.,max(0.,s.togo/8)))*(1+.31*big)
    # Keep the vocal on top even through a change of hands.
    i = v["front"]
    if h.note:
        hand = int(h.pitch>.48)
        v["stamps"] = v["stamps"][-2:]+[[palms[hand],0.]]
    for a in v["stamps"]:
        a[1] += dt
        r = abs(dist(u,a[0]))
        pulse = np.exp(-a[1]/.61)
        stamp = r<.32+.12*h.level
        rgb[i[stamp]] *= 1-.93*pulse
        paint(rgb,i,c["honey"],stamp*pulse*1.12)
        paint(rgb,i,c["print"],(r<.15)*pulse)
    v["stamps"] = [a for a in v["stamps"] if a[1]<2.]
    if click<1.25:
        r = abs(dist(u,offset+(4 if act%2==0 else 0)))
        flick = abs(r-1.8*click)
        paint(rgb,i,c["honey"],(flick<.31)*(1-click*.66))
        paint(rgb,i,c["print"],(flick<.12)*(1-click*.72))
    rgb *= min(1.,.18+3*f.energy)*s.hero_light
