"""A leopard pretending to sleep. A ringed tail hangs over the front
branch, betraying itself on the snare. Every call opens two green eyes.
At the drop the branch is bare. Broken gold rosettes dive headfirst down
both posts and bound back up, leaving paw prints at the roots. On the
second hunt another pair of eyes tracks it from the opposite direction."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Jungle Cats", "artist": "1991", "bpm": 174.0, "seconds": 258}
SWATCHES = {"bark": "#8d4209", "hide": "#ffaf0d", "sun": "#ffe798",
            "fern": "#008849", "eyes": "#75ff32"}
KNOBS = {"tail": Knob(1,.5,1.4), "spots": Knob(1,.55,1.65)}
PADS = {"pounce": Pad("fire","hide"), "stare": Pad("hold","eyes")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    posts = np.flatnonzero(cube.posts)
    top = np.flatnonzero((y>.74)&(z>.74)&~cube.posts)
    floor = np.flatnonzero((y<-.74)&(z>-.74)&~cube.posts)
    sides = np.flatnonzero((y>.74)&(abs(z)<.77)&cube.rails)
    return dict(score=Score(), hero=Hero("lead",355,800),
                top=top, x=x[top], rim=y[top]>.88, knot=cube.corners[top],
                fork=cube.diagonals[top], sides=sides, along=z[sides], side=x[sides]>0,
                post=posts, left=x[posts]<0, down=(1-y[posts])*.5, face=z[posts]>0,
                strand=(abs(x[posts])>.9).astype(np.float32)+2*(abs(z[posts])>.9),
                floor=floor, root=abs(x[floor])+.57*(1-z[floor]), paw=cube.corners[floor],
                pads=cube.diagonals[floor], bank=x[floor]>0, leaf=y[floor]>-.9,
                look=0., stare=0., aim=0., pitch=.5, flick=9., kick=9., age=99., low=0.,
                clock=0., coil=0., branch=1, start=0, hunt=0, spring=0., direction=1)


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(look=0., stare=0., aim=0., pitch=.5, flick=9., kick=9., age=99., low=0.,
                 clock=0., coil=0., branch=1, start=0, hunt=0, spring=0.,
                 direction=1, hero=Hero("lead",355,800))
    h = a["hero"]
    s = a["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    a["age"] += dt
    a["flick"] = 0. if e.snap else a["flick"]+dt
    a["kick"] = 0. if e.kick or s.drop else a["kick"]+dt
    a["clock"] += dt
    a["low"] += (e.rumble-a["low"])*(1-np.exp(-dt/.16))
    if s.drop:
        a["hunt"] = s.drops
        if f.track and f.track.phrase:
            a["hunt"] = max(s.drops,sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                                       for k,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.14))
        a["branch"] = 1 if a["hunt"]%2 else -1
        a["start"] = e.beats
    if s.drop or f.pad["pounce"].pressed:
        a.update(age=0., coil=0., spring=0., stare=1.)
    n = e.beats-a["start"]
    act, change = s.scene%4, n//8%2
    t,age,low = a["clock"],a["age"],a["low"]
    burst = np.clip((11-age)/3,0,1)
    go = max(s.drive,burst)
    awake = age<12 or (s.storm>.57 and go>.42 and a["hunt"])
    second = a["hunt"]>=2
    k = min(1.,a["kick"])
    flick = min(1.,a["flick"])
    twitch = np.sin(5.6*flick)*(1-flick)**1.4
    a["stare"] *= np.exp(-dt/.61)
    if h.note or (h.on and abs(h.pitch-a["pitch"])>.15 and a["stare"]<.58):
        a["direction"] *= -1
        a.update(stare=1., pitch=h.pitch, aim=(.51-.36*h.pitch)*a["direction"])
    a["look"] += (a["aim"]-a["look"])*(1-np.exp(-dt/.11))
    eyes = max(a["stare"],h.level*.79,float(f.pad["stare"].held))
    # Through the canopy. The bass draws ferns aside in the direction
    # of the jump. Snare scratches run back along the branch.
    i,z = a["sides"],a["along"]
    z = z*(1 if change else -1)
    comb = np.cos(14*z+1.3*np.sin(t*.84)+a["side"]*2.6)
    rgb[i[comb>.72-.33*low]] += c["fern"]*(.36+.55*go)
    scratch = abs(z+.89-1.86*flick)<.23
    rgb[i[scratch]] += c["hide"]*(1-flick)*(.34+.54*go)
    i,x = a["top"],a["x"]
    if not awake:
        # Black notches leave three crooked limbs and a pair of ears.
        limb = a["rim"] & (np.sin(x*14+.7) > -.71)
        rgb[i[limb]] += c["bark"]*(.81+.16*low)
        perch = (x*a["branch"]<0) & (a["fork"] | (a["knot"] & ~a["rim"] & (eyes>.65)))
        rgb[i[perch]] += c["hide"]*(.45+.37*low)
        rgb[i[a["fork"] & ~perch]] += c["fern"]*(.48*eyes**2)
    elif age>2:
        # The claws clear the top on every return.
        claw = a["knot"] & (a["fork"] | (x*a["direction"]>0)) & (flick<.64 or burst>.1)
        rgb[i[claw]] += c["fern"]*(.36+.51*low)
        slash = (abs(np.sin(x*15+flick*3))>.76)&(abs(x)>.39)
        rgb[i[slash]] += c["hide"]*(1-flick)*go*.72
    # At the roots the kick stamps the heel, then four toes spread.
    i,r = a["floor"],a["root"]
    bank = a["bank"] == bool((n//2)%2)
    toes = (np.sin(23*r-4*k)>.07)&(abs(r-1+.57*k)<.45)
    heel = a["paw"] & (bank | (burst>.2)) & (awake or k<.45)
    rgb[i[heel & ~a["pads"]]] += c["bark"]*(.28+.62*go)
    rgb[i[toes & (bank | awake)]] += c["hide"]*((1-k)*(.42+.47*go))
    rgb[i[heel & a["pads"]]] += c["eyes"]*(.22+.41*(1-k)+.19*burst)*go
    leaves = (np.cos(10*r+2.3*low+t*.88)>.73-.29*low) & a["leaf"]
    rgb[i[leaves]] += c["fern"]*(.25+.67*go)
    # A rosette is a broken black ring with a gold centre, staggered
    # around the four faces of the truss. The tip curls strand by strand.
    i,d,lane = a["post"],a["down"],a["strand"]
    near = a["face"]
    main = a["left"] if a["branch"]>0 else ~a["left"]
    if not awake:
        twine = .14*(1+np.cos(t*.46)) if n//16%2 else 0.
        tip = .59+.16*np.sin(.83*t)+.31*twitch+.06*low-twine
        tip = np.clip(tip*f.knob["tail"]-.37*e.lift,.25,.87)
        u = tip-d+.032*lane*twitch*3
        fur = main & near & (u>0)
        # A reflection of the tail in the leaves, broken by the bass.
        stalk = ~main & near & (d>.78-.38*low)
        rgb[i[stalk & (np.sin(36*d+lane+4*low)>.24)]] += c["fern"]*(.56+.42*go)
        if go>.6 and change:
            rgb[i[(~near)&main&(np.cos(d*21+low*3)>.62)]] += c["bark"]*.63
        head = u<.086
    else:
        # A cat accelerates into its fall, pulls its paws under it,
        # springs back up and crouches. Its mate answers a half leap late.
        if e.kick and age>1.7:
            a["spring"] += .16+.08*low
        jump = a["spring"]*(1-np.exp(-dt/.18))
        a["spring"] -= jump
        a["coil"] += dt*(.31+.095*low+.08*(act==2))+jump
        shift = (.27 if second else .0)+(.36 if change else .0)
        phase = a["coil"] + (~main)*shift + (~near)*.31
        phase = phase-np.floor(phase)
        high = phase<.5
        nose = .17+.69*np.where(high,(2*phase)**1.7,(2-2*phase)**2)
        u = np.where(high,nose-d,d-nose)
        if age<1.5:
            # Keep the long back on the post through the reversal.
            # In the second hunt one side springs from the floor.
            progress = .23+.54*np.sin(np.pi*age/1.5)**2
            pos = np.where(main | (not second), d, 1-d)
            u = progress-pos
            if age>.75:
                u = np.where(pos>progress,pos-progress,progress-pos+.16)
        else:
            turn = np.minimum(abs(phase-.5),np.minimum(phase,1-phase))
            u = np.where((turn<.10)&(u<-.096),-u+.12,u)
        u += twitch*.17*(lane-1.5)
        length = (.33+.19*low+.27*burst)*f.knob["tail"]
        fur = (u>-.096)&(u<length)&(near | ((main==bool(n//16%2)) & (lane<2)) | (burst>.1))
        head = u<.07
        # Leave a green wake where the parted foliage snaps shut.
        wake = (u>length)&(u<length+.16)
        rgb[i[wake]] += c["fern"]*.74
    skin = u*5.7*f.knob["spots"]+.11*np.sin(lane*2.4+u*9)
    spots = abs(skin-np.rint(skin))
    gold = fur & ((spots>.26)|(spots<.086)|(lane==1))
    rgb[i[gold]] = c["hide"]*(.61+.28*go+.13*burst)
    rgb[i[fur & head]] = c["sun"]*(.66+.22*go)
    rgb *= s.light*(.19+.81*np.clip(s.togo/8,0,1))
    # Eyes lock on a new point with each pitched call. They travel with
    # the head during a leap, each iris split by a narrow black pupil.
    if awake:
        eye = fur & near & (abs(u+.012)<.056) & (lane>0)
        rgb[i[eye]] = c["eyes"]*(.6+.56*eyes)*s.hero_light
    if not awake or (second and age>2) or f.pad["stare"].held:
        i = a["top"]
        glance = abs(abs(x-a["look"])-.205)
        iris = (glance<.052+.078*eyes)&(glance>.022)&(a["rim"] | (eyes>.6))
        rgb[i[glance<.022]] = 0
        rgb[i[iris]] = c["eyes"]*(.41+.75*eyes)*s.hero_light
    rgb *= min(1.,.19+f.energy*3.6)
