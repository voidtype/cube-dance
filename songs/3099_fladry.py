"""Wolf Trap. A wolf paces behind fladry. Its two slit gold eyes track together across the front,
opening on every growl. First one, then three lines of blue cord with blood-red flags bar its way.
It leaps the fence and the knots rip up in succession. The torn cloth snags on the posts,
claws rake down through it and the eyes pursue it. Next time the wolf dives from above."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Wolf Trap", "artist": "Mob Tactics", "bpm": 175.0, "seconds": 333}
SWATCHES = {"rag": "#ff0023", "pine": "#143dda", "fur": "#7996c9",
            "eye": "#ffbb26", "glint": "#fff7b4"}
KNOBS = {"gaze": Knob(1,.55,1.45), "flutter": Knob(1,.15,2.2)}
PADS = {"leap": Pad("fire","eye"), "snarl": Pad("hold","rag")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    axis = abs(cube.xyz).argmin(1)
    front = np.flatnonzero((z>.71) & ((axis!=2) | cube.corners))
    # Signed distance along the top, or the inverted bottom U. Both include the posts.
    post = cube.posts[front]
    side = np.sign(x[front])
    ridge = np.where(post,side*(2-y[front]),x[front])
    den = np.where(post,side*(2+y[front]),x[front])
    fence = np.flatnonzero((cube.posts & ((z>0) | ((z<-.92) & (abs(x)>.92)))) |
                           (cube.diagonals & (z>0)))
    rail = np.flatnonzero(cube.rails & ((z>.69) | ((axis==2) & (abs(y)>.92))))
    return dict(score=Score(), hero=Hero("bass",65,255), front=front, post=post,
                ridge=ridge, den=den, y=y[front], side=side, outer=z[front]>.93,
                fence=fence, up=y[fence], tree=np.sign(x[fence]), near=z[fence]>0,
                crossed=cube.diagonals[fence], rail=rail, high=y[rail]>0,
                across=np.where(axis[rail]==0,x[rail],np.sign(x[rail])*(2-z[rail])),
                lane=abs(y[rail])>.93, face=z[rail]>.7, clock=0., paw=9., claw=9.,
                leap=99., begin=0, pace=0., gust=0., low=0., growl=0., sniff=1, step=0.)


def edge(x,half):
    return np.clip((half-abs(x))*43+.5,0,1)


def add(rgb, where, paint, alpha):
    k = np.flatnonzero(alpha>.01)
    idx, a = where[k], alpha[k].astype(np.float32)
    for ch in range(3):
        rgb[idx,ch] += paint[ch]*a


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",65,255), paw=9.,claw=9.,leap=99.,begin=0,low=0.,growl=0.,step=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(begin=e.beats,pace=0.,gust=0.,dive=s.drops>=2)
        if f.track and f.track.phrase:
            v["dive"] = sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                            for k,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))>=2
    v["leap"] = 0. if s.drop or f.pad["leap"].pressed else v["leap"]+b
    v["claw"] = 0. if e.snap else v["claw"]+b
    v["paw"] = 0. if e.kick or s.drop else v["paw"]+b
    if h.note:
        v["growl"],v["sniff"] = 1.,-v["sniff"]
    if e.kick:
        v["step"] += 1
    v["low"] += (max(e.rumble,h.level)-v["low"])*(1-np.exp(-b/.17))
    v["growl"] *= np.exp(-b/.46)
    n = e.beats-v["begin"]
    inverted = bool(s.drops and v.get("dive",False))
    face = (s.scene + 2*inverted)%4
    switch = 1-2*(n//8%2)
    age,kick,claw = v["leap"],v["paw"],v["claw"]
    leap = min(1.,max(0.,(10-age)/2))
    go = max(s.drive,leap)
    loose = max(leap,go*(s.drops>0 and s.calm<3))
    snarl = f.pad["snarl"].held
    low = max(v["low"],float(snarl))
    v["clock"] += b
    v["pace"] += b*(.33+.37*go+.36*low)
    v["gust"] += b*(.12+.36*loose+.28*e.air)*f.knob["flutter"]
    t,wind = v["clock"],v["gust"]
    build = min(1.,max(0.,s.togo/8))
    # Red cloth suspended at knee height. Additional cords above, tied at different
    # levels until the wolf comes close. After the jump, each one flies independently.
    i,y,side = v["fence"],v["up"],v["tree"]
    reach = np.where(v["near"],1.,.19+.22*go).astype(np.float32)
    ropes = 1+int(s.opened>14 or e.lift>.2)+int(s.opened>40 or e.lift>.58)
    if loose>.25:
        ropes = 3
    for r in range(ropes):
        drift = .09*np.sin(1.8*wind+side*1.8+r*2.3)
        height = -.59+r*.54 + drift
        move = wind*(1+r*.18)+r*1.97 + side*(1.2 if face in (1,2) else .13)
        arc = .77*np.sin(move*1.65+np.where(v["near"],0.,1.4))
        if face==3:
            arc = side*switch*(.14+r*.29)*(1-1.55*e.thump)
        free = loose*min(1.,max(0.,age-.78*r))
        y0 = height+(arc-height)*free
        d = y-y0
        cloth = edge(d+.035*side,.086+.055*low+.055*leap)
        cord = edge(d-.147,.033+.018*low)
        add(rgb,i,c["rag"],cloth*reach*(.62+.31*low+.29*leap))
        add(rgb,i,c["pine"],cord*reach*(.63+.2*go))
    # Pawprints across the floor. The two back paws land late and wider apart.
    j,x = v["rail"],v["across"]
    roof = v["high"]
    tail = x*(1-2*(v["step"]%2))
    stamp = edge(abs(tail+.24)-(.26+1.13*min(kick,1)),.28)*max(0.,1-kick)
    flag = np.sin(12*x + 1.7*np.sin(3.2*x+wind) - switch*wind*(1+3*loose))
    scraps = (flag>.13+.26*(1-go)) & (v["face"] | v["lane"])
    fly = np.where(roof,loose*(.3+.58*e.air),.58+.29*low)
    add(rgb,j,c["rag"],scraps*fly*(1+.5*leap))
    add(rgb,j,c["pine"],(~roof)*stamp*(.44+.68*go))
    add(rgb,j,c["pine"],(~roof)*v["face"]*(~v["lane"])*(.39+.3*go))
    # A snare rakes down one trunk and up the other. On the next phrase they match.
    rake = y*(side*switch if n//16%2 else 1)-.85+2.45*claw
    slits = edge(abs(rake)-.21,.093) + edge(rake,.063)
    add(rgb,i,c["fur"],slits*reach*max(0.,1-claw)*(.48+.68*go))
    add(rgb,i,c["pine"],v["crossed"]*reach*(.23+.72*e.crack)*go)
    if leap:
        # Each severed end of rope whips round a different corner.
        rip = abs(x)-.08-(age%2)*1.61
        add(rgb,j,c["rag"],edge(rip,.49)*leap)
        add(rgb,j,c["fur"],edge(rip+.37,.08)*leap)
    rgb *= s.light*(.22+.78*build)
    # Eyes. Cut away all cloth inside the silhouette, including a dark vertical slit in each iris.
    j = v["front"]
    turn = np.sin(v["pace"])
    gaze = (.31*turn+.055*v["sniff"]*v["growl"])*f.knob["gaze"]
    apart = .221+.06*low+.04*h.pitch
    on_top = (not inverted) if s.drops else False
    if age<2.4:
        progress = min(1.,age/2.4)
        rise = progress*progress*(3-2*progress)
        u = v["ridge"] if not inverted else v["den"]
        path = np.where(v["post"],abs(u),np.where((v["y"]>0)!=inverted,abs(u),4-abs(u)))
        distance = path-(3.68-3.36*rise)
    else:
        if loose>.35 and face in (1,3):
            on_top = (n//8%2==0)
        u = v["ridge"] if on_top else v["den"]
        distance = np.where(v["post"] | ((v["y"]>0)==on_top),abs(u-gaze)-apart,8.)
    heat = max(v["growl"],.78*h.level,float(snarl),leap)
    width = .124+.073*heat
    mask = abs(distance)<width+.16
    rgb[j[mask]] *= .025
    fur = edge(abs(distance)-width-.105,.029)
    iris = edge(distance,width)*(abs(distance)>.032)
    add(rgb,j,c["fur"],fur*(.44+.38*heat)*s.hero_light)
    add(rgb,j,c["eye"],iris*(.81+.52*heat)*s.hero_light)
    add(rgb,j,c["glint"],iris*v["outer"]*(distance<-.111)*(.33+.34*heat)*s.hero_light)
    rgb *= min(1.,.14+3.8*f.energy)*(.48+.52*build+.15*leap)
