"""My Name Is. A driver bobs a white card with a felt-tip scrawl above a
red queue barrier. Travellers and their cases file by, ignoring it. Every
syllable adds a stroke or flips the card. A peroxide streak vaults the rope,
takes the sign and eight identical signatures stab out from the corners.
On the next pickup both ends of the queue claim to be him."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "My Name Is", "artist": "Eminem", "bpm": 171.08, "seconds": 268}
SWATCHES = {"rope": "#ef0037", "case": "#b46e43", "coat": "#efbb84",
            "paper": "#fff6ec", "bleach": "#fff000"}
KNOBS = {"marker": Knob(1., .35, 1.45), "queue": Knob(1., .35, 2.)}
PADS = {"flip": Pad("fire","paper"), "vault": Pad("fire","bleach")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # On the front the queue wraps from the left jamb round the lintel
    # to the right jamb. Keep the sill clear for the driver's card.
    gate = (cube.posts & (z>0)) | ((y>0)&(z>.74)&~cube.posts) | (cube.corners & (z>0))
    i = np.flatnonzero(gate)
    u = np.where(cube.posts, np.sign(x)*(2-y), x)
    u = np.where(cube.corners & (y<0),3*np.sign(x),u)
    floor = np.flatnonzero((y<0)&~cube.posts&~cube.corners)
    tile = np.where(abs(x)<abs(z),x,np.sign(x)*(2-z))
    queue = np.flatnonzero(cube.rails & (np.abs(z)<np.abs(x)))
    labels = []
    for axis in (0,1):
        for sign in (1,-1):
            here = (z>.74) & ((y*sign>.74) if axis==0 else (x*sign>.74))
            j = np.flatnonzero(here)
            labels.append((j,(x if axis==0 else y)[j],(y if axis==0 else x)[j]*sign))
    # Distance in from a corner in each of three directions. The
    # signature follows the same pen strokes round a bend.
    d = 1-np.min(np.abs(cube.xyz/1.3),axis=1)
    j = np.flatnonzero(d<.68)
    outer = (abs(cube.xyz)>1.25).sum(axis=1)>=2
    return dict(h=Hero("voice",340,1250),score=Score(),gate=i,u=u[i],floor=floor,
                tile=tile[floor],queue=queue,labels=labels,j=j,d=d[j],outer=outer,diag=cube.diagonals,
                x=x,y=y,z=z,hit=9.,snap=9.,flip=9.,word=9.,vault=99.,call=0,
                start=0, count=0, walk=0., bob=0., side=1, pitch=.5, sign=1)


def paint(rgb,i,tone,power):
    active = np.flatnonzero(power>.008)
    rgb[i[active]] += tone*power[active,None]


def writing(u,n,width):
    # Broad, uneven dry-marker slashes between clean paper margins.
    v = u if n%2 else -u
    dots = (abs(v+.68)<.093*width) | (abs(v+.38)<.16*width)
    tail = (abs(v-.57)<.19*width) | (abs(v-.11)<.082*width)
    if n%4==1:
        tail = (abs(v-.33)<.31*width) | (abs(v-.78)<.04*width)
    elif n%4==2:
        dots = (abs(v+.52)<.255*width)
    return (dots | tail) & (abs(v)<.86)


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(h=Hero("voice",340,1250),hit=9.,snap=9.,flip=9.,word=9.,
                 vault=99.,call=0,start=0,count=0,walk=0.,bob=0.,side=1,pitch=.5,sign=1)
    h = a["h"]
    s = a["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    if s.drop:
        a.update(start=e.beats,count=s.drops,call=0,side=1)
        if f.track and f.track.phrase and f.track.elapsed is not None:
            a["count"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                   for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed+.1*s.span))
    if s.drop or f.pad["vault"].pressed:
        a["vault"] = 0.
    else:
        a["vault"] += b
    n = e.beats-a["start"]
    two = a["count"]>0 and a["count"]%2==0
    a["hit"] = 0. if e.kick or s.drop else a["hit"]+b
    a["snap"] = 0. if e.snap else a["snap"]+b
    if e.snap:
        a["side"] *= -1
    a["word"] += b
    a["flip"] += b
    if h.note or f.pad["flip"].pressed or s.drop:
        pause = a["word"]>1.25
        a["call"] += 1
        a["pitch"] = h.pitch
        a["word"] = 0.
        if a["call"]%4==1 or pause or f.pad["flip"].pressed:
            a["flip"] = 0.
            a["sign"] *= -1
    kick,slap,word,vault = a["hit"],a["snap"],a["word"],a["vault"]
    grab = min(1.,max(0.,(10-vault)/2))
    chorus = bool(grab or (s.drops and s.storm>.68 and s.calm<4 and
                  (not f.track or not f.track.phrase or f.track.phrase.kind=="chorus")))
    go = max(grab,s.drive)
    accent = max(.71*h.level,np.exp(-word/.42))
    a["bob"] += b
    a["walk"] += f.knob["queue"]*(b*(.10+.13*go)+.19*(e.kick or s.drop))
    walk = a["walk"]
    t = a["bob"]
    marker = f.knob["marker"]
    # The rubber feet of the queue posts kick apart and the webbing
    # slaps back into its cassette on the snare.
    i,d = a["floor"],a["tile"]
    near = a["z"][i]>-.45
    separation = .66+.37*np.sin(.62*t)
    foot = abs(abs(d)-separation-.84*min(1.,kick))<.19+.18*e.rumble
    paint(rgb,i,c["rope"],foot*near*go*max(0.,1.2-kick))
    rope = (abs(d)<1.42-.66*e.crack)&a["outer"][i]&near
    paint(rgb,i,c["rope"],rope*(.58+.4*e.rumble))
    # Porters further back on the two side aisles move at half pace.
    if not chorus:
        j = a["queue"]
        steps = (a["z"][j] + .56*walk + .34*a["x"][j] + .57*(a["y"][j]>0))%1.54
        porters = (steps<.29+.12*e.rumble)&(a["z"][j]>-.64)
        paint(rgb,j,c["case"],porters*(.32+.41*go))
        paint(rgb,j,c["rope"],porters*a["outer"][j]*go*.47)
    i,u = a["gate"],a["u"]
    if slap<1.15:
        pull = u*a["side"] if n//8%2 else abs(u)
        strip = abs(pull-2.88+2.6*slap)<.53
        paint(rgb,i,c["rope"],strip*go*min(1.,1.5*(1.15-slap)))
    # Trudging coats with a little suitcase trailing each one. The
    # bass changes the gap and each kick swings the case by its handle.
    left = n//16%2
    row = -u if left else u
    if s.scene%3==2:
        row = abs(row)
    stride = 1.74 if not chorus else 2.42
    q = (row+walk)%stride
    heavy = (.22+.31*e.rumble)
    coat = (q<heavy)&(q>.025)
    luggage = abs(q-.85-.24*e.thump)<.16+.07*go
    power = (.47+.29*go)*(.44 if chorus else 1.)
    paint(rgb,i,c["coat"],coat*power)
    paint(rgb,i,c["case"],luggage*power)
    paint(rgb,i,c["rope"],luggage*a["outer"][i]*go*.7)
    if kick<.9:
        kickup = abs(abs(u)-2.95+1.73*kick)<.40
        paint(rgb,i,c["rope"],kickup*go*max(0.,.92-kick))
    # A flip travels round the lacing. At the hook the same signature
    # appears on all the cards. They jab at themselves in antiphony.
    if chorus:
        j,d = a["j"],a["d"]
        front = a["z"][j]>0
        diag = a["x"][j]*a["y"][j]>0
        me = diag==bool((a["call"]//2+n//8)%2)
        jab = max(0.,1-word/.76)
        size = .28+.19*grab+.17*me*jab+.10*e.thump
        paper = d<size
        ink = writing(2*d/size-1,a["call"]//4,marker)
        bright = np.where(front,.75,.36)*(.59+.32*me+.19*jab)
        show = (front | (vault<4) | (me & (n//8%2==1))) & paper
        rgb[j[show]] *= .06
        paint(rgb,j,c["paper"],show*~ink*bright)
        paint(rgb,j,c["bleach"],show*ink*a["diag"][j]*.74)
        paint(rgb,j,c["rope"],show*(d>size-.081)*.81)
    rgb *= s.light*(.24+.76*min(1.,max(0.,s.togo/8)))
    # A block of paper, with the pen leaving the two outside strips
    # intact. The card goes edge-on before showing the other side.
    label = 1
    if chorus and vault>.78:
        label = (0,2,0,3)[(a["call"]//4+int(two)+n//16)%4]
    elif not chorus and n%16>=12 and a["call"]:
        label = 2+int(n//16%2)
    width = .51+.17*accent+.07*go
    turn = min(1.,a["flip"]/.52)
    width *= .18+.82*abs(np.cos(np.pi*turn))
    offset = (.19*np.sin(t*1.3)+.17*(a["pitch"]-.5)+.095*a["sign"]*accent)
    idx,along,across = a["labels"][label]
    v = (along-offset)/width
    card = abs(v)<1.
    strokes = writing(v,a["call"]//4+int(turn>.5),marker)
    ink = strokes & ((across<.957) | (abs(v)<.62))
    rgb[idx[card]] *= .02
    power = (.56+.34*accent)*s.hero_light
    paint(rgb,idx,c["paper"],card*~ink*(abs(v)<.88)*power)
    paint(rgb,idx,c["rope"],card*(abs(v)>.87)*s.hero_light*.79)
    # Peroxide quiff flying over the queue. After the theft the runner
    # doubles back on the snare, with his twin on later pickups.
    if vault<4 or (chorus and slap<1.0):
        phase = vault/4 if vault<4 else slap
        reach = (abs(u) if two else u*a["side"] if vault>=4 else u)
        head = 2.75-2.75*phase if two else 2.75-5.5*phase
        trail = reach-head
        streak = np.clip(1.19-np.maximum(trail,0)*1.18,0,1)*(trail>-.21)
        rgb[i[streak>.33]] *= .13
        paint(rgb,i,c["bleach"],streak*s.hero_light)
    rgb *= min(1.,.13+3.2*f.energy)
