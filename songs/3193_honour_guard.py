"""The Qemists' honour guard. The lead calls one gloved hand up a banded
scarlet rifle, the bass pulls the stocks back and the kick stamps two heels.
The snare ejects a tumbling brass casing. For the salute both rifles lift
clean out of the gloves and turn across the lintel, tips down on the catch.
The second salute throws them through the two side ranks instead. Between
volleys the guards lower their arms, leaving only the gloves and black bands."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Requiem", "artist": "The Qemists", "bpm": 174.0, "seconds": 254}
SWATCHES = {"coat": "#e7060b", "braid": "#ffa517", "glove": "#fff2c2", "wine": "#990016"}
KNOBS = {"throw": Knob(1., .55, 1.3), "barrel": Knob(1., .72, 1.25)}
PADS = {"salute": Pad("fire","braid"), "shoulder": Pad("toggle","coat")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # One continuous inverted U, measured in half edges, plus its two
    # alternatives folding back at the shoulders. The butt can round a bend.
    paths = []
    for side in (-1,1):
        post = cube.posts & (side*x>0) & (z>0)
        shoulder = cube.corners & (z>0) & (y>0) & (side*x>0)
        for depth in (False,True):
            rail = cube.rails & (y>0) & ((side*x>.8) if depth else (z>.8))
            i = np.flatnonzero(post|shoulder|rail)
            u = np.where(post[i],1+y[i],np.where(shoulder[i],1.91,3-(z[i] if depth else side*x[i])))
            paths.append((i,u.astype(np.float32),cube.diagonals[i]))
    return dict(hero=Hero("lead",410,1370),score=Score(), paths=paths, x=x,y=y,z=z,
                boots=np.flatnonzero(cube.rails & (y<0)), corners=np.flatnonzero(cube.corners & (y<0)),
                guards=np.flatnonzero(cube.posts), cross=cube.diagonals,
                along=np.where(abs(x)<abs(z),x,z), shell=[], beat=0.,kick=9.,hand=9.,
                start=0, time=0., side=1, pitch=.4,throw=99.,bass=0.,turn=1, drop=0,ground=0.)


def add(rgb,i,colour,a):
    j = np.flatnonzero(a>.008)
    rgb[i[j]] += colour*a[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",410,1370),shell=[],beat=0.,kick=9.,hand=9.,throw=99.,start=0,drop=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    v["beat"] = 0. if e.beat else v["beat"]+b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    if s.drop:
        v.update(start=e.beats,drop=s.drops,turn=1)
        if f.track and getattr(f.track,"phrases",None):
            p = f.track.phrases
            v["drop"] = max(s.drops,sum(q.kind=="chorus" and (not j or p[j-1].kind!="chorus")
                                         for j,q in enumerate(p) if q.time<=(f.track.elapsed or 0)+.3*s.span))
    if e.snap:
        v["turn"] *= -1
        v["shell"] = v["shell"][-3:]+[[0.,v["turn"],.58+.34*e.rumble]]
    v["hand"] += b
    if h.note or h.on and abs(v["pitch"]-h.pitch)>.14 and v["hand"]>.28:
        v.update(pitch=h.pitch,side=-v["side"],hand=0.)
    n = e.beats-v["start"]
    phase = n%8+min(v["beat"],1.)
    scene = (s.scene+v["drop"])%4
    other = v["drop"]%2==0 and v["drop"]>0
    v["throw"] = 0. if s.drop or f.pad["salute"].pressed else v["throw"]+b
    t,k = v["throw"],v["kick"]
    volley = np.clip((10-t)/2,0,1)
    go = max(s.drive,volley)
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.12))
    bass = v["bass"]
    x,y,z = v["x"],v["y"],v["z"]
    # Heels pivot from attention to a wide march, two gold studs per boot.
    i = v["boots"]
    u = v["along"][i]
    heel = .31+.25*(n//8%2)+.25*min(1.,k*3)**2
    dist = abs(abs(u)-heel)
    depth = np.where(z[i]>.6,1.,.31*go)
    stamp = max(0.,1-k/1.08)
    add(rgb,i,c["coat"],(dist<.14+.18*bass)*depth*(.29+.66*go))
    add(rgb,i,c["braid"],(dist<.11)*depth*stamp*1.3)
    i = v["corners"]
    select = (x[i]*v["turn"]>0) | (volley>.2)
    add(rgb,i,c["coat"],select*(z[i]>0)*(.14+.65*stamp)*go)
    add(rgb,i,c["glove"],v["cross"][i]*(z[i]>0)*stamp*.49)
    # Rear rank recedes into the dark between drum runs. Three chevrons
    # slide together with the low end, reversing with the next eight bars.
    i = v["guards"]
    v["ground"] += b*(.12+.76*bass)
    a = y[i]*(1 if scene<2 else -1)-.25*np.sign(x[i])
    seam = abs(a-.64*np.sin(v["ground"]+np.sign(x[i])))
    add(rgb,i,c["wine"],(z[i]<0)*(seam<.12+.35*bass)*go*.6)
    add(rgb,i,c["braid"],(z[i]<0)*(seam<.50)*(seam% .18<.065)*go*(.15+.22*bass))
    # Each casing rises, falls, bounces once, then lies on the floor.
    for shell in v["shell"]:
        age,side,height = shell
        shell[0] += b
        q = age/1.55
        high = .05+height*2.1*q-(1.05+height*2.1)*q*q
        if q>1:
            high = -1+max(0.,.29*(1-((q-1.19)/.19)**2))
        tip = abs(y[i]-high)
        glint = (x[i]*side>0)*(z[i]>0)*max(0.,1-age/2.25)
        add(rgb,i,c["braid"],(tip<.17+.09*np.cos(age*11))*glint*1.35)
        add(rgb,i,c["glove"],(tip<.048)*glint)
    v["shell"] = [w for w in v["shell"] if w[0]<2.25]
    # The guns rotate about a moving balance point. Their ends exchange
    # places at the apex, where the only visible part is the brass ferrule.
    tilt = (n//16%2) ^ f.pad["shoulder"].active
    for j,side in enumerate((-1,1)):
        active = v["side"]==side
        if t<8:
            toss = max(0.,t-(.45*j if other else 0.))/ (2 if other else 4)
        elif go>.45:
            toss = (phase+((4*j) if scene in (0,3) else 0))/8
        else:
            toss = 0.
        cycle = toss%1.
        swing = np.sin(np.pi*min(1.,cycle*1.65))**2
        if t>=8:
            swing *= (1 if scene in (1,3) else .56)*go
        depth = other if t<8 else bool((scene+j+n//8)%2)
        i,u,cross = v["paths"][2*j+int(depth)]
        rise = swing*(1.43 if depth else 1.24)*f.knob["throw"]
        centre = .81+.25*go+.21*bass-.25*e.thump+rise
        flip = (int(toss)+int(cycle>.30)+tilt+j*(scene==2))%2
        d = (u-centre)*(-1 if flip else 1)
        size = (.51+.21*go+.15*volley)*f.knob["barrel"]*(1-.40*swing)
        gap = d/size
        body = (abs(gap)<1)&(abs(gap+.36)>.135)&(abs(gap-.55)>.10)
        level = (.47+.49*go+.22*volley)*(1-.27*cross)
        add(rgb,i,c["coat"],body*level)
        add(rgb,i,c["braid"],((gap>.78)&(gap<1.09) | (abs(gap+.67)<.067))*level)
        if volley or e.crack>.06:
            add(rgb,i,c["braid"],(abs(u-1.91)<.13)*cross*max(volley,.63*e.crack)*.78)
        # Lead call. The hand salutes at the pitch of the call and holds there.
        if active:
            place = .38+1.02*v["pitch"]+.25*min(1.,v["hand"]*3)
            bright = max(h.level,np.exp(-v["hand"]/.56))
            palm = abs(u-place)
            rgb[i[palm<.25]] *= .18
            add(rgb,i,c["glove"],((palm<.16)|(abs(palm-.218)<.023))*(.44+.63*bright))
        if t<9 or go>.5:
            # A muzzle report splits out along both branches of the shoulder.
            ii,uu,_ = v["paths"][2*j+int(not depth)]
            radius = abs(uu-1.91)
            delta = abs(radius-(.18+1.48*(1-e.crack)))
            add(rgb,ii,c["coat"],(delta<.20+.14*volley)*(uu>1.91)*(.22+e.crack)*go)
            add(rgb,ii,c["braid"],(radius<.27+.61*volley)*(uu>1.91)*volley*.68)
    build = min(1.,max(0.,s.togo/8)) if s.since>9 else 1.
    # Keep the red tunic separate from the reflections on moving brass.
    np.minimum(rgb, (.98,.83,.68),out=rgb)
    rgb *= min(1.,.15+f.energy*3.3)*s.light*(.14+.86*build)
