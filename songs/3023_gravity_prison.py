"""Trapdoor. Two green hazard-striped hatch leaves shake underfoot. Each call
pulls a bright bolt out. The drop tears the floor in two. A prisoner with a
long purple scarf falls through and comes straight back through the roof.
Gravity inverts at the next release. At the last one both hatches give way."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Trapdoor - Original Mix", "artist": "Feed Me, Hadouken!", "bpm": 170.0, "seconds": 233}
SWATCHES = {"hazard": "#aaff00", "spring": "#409500", "scarf": "#8c0aff",
            "fold": "#530da4", "pin": "#e6ceff"}
KNOBS = {"gravity": Knob(1.,.45,1.8), "scarf": Knob(1.,.4,1.65)}
PADS = {"release": Pad("fire","hazard"), "invert": Pad("toggle","scarf")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T
    i = np.flatnonzero((cube.posts | (cube.rails & (abs(z)>1.01))) & (z>0))
    # A half leaf unfolds round each hinge. The perimeter coordinate is
    # measured in half edges from the centre of the floor to the ceiling.
    post = cube.posts[i]
    path = np.where(post,2+y[i],np.where(y[i]<0,abs(x[i]),4-abs(x[i])))
    rail = np.flatnonzero(cube.rails & (abs(z)<1.01))
    hinges = np.flatnonzero(cube.corners & (z>0) & ~cube.diagonals & (np.abs(y)>1.15))
    aft = np.flatnonzero(cube.posts & (z<0))
    return dict(score=Score(),hero=Hero("voice",330,1080),growl=Hero("bass",55,235),
                i=i,path=path,post=post,right=x[i]>0,
                slant=.21*(z[i]>1.17)+.12*(abs(x[i])+abs(y[i])>1.55),
                rail=rail,d=.5-.5*z[rail],top=y[rail]>0,east=x[rail]>0,
                hinges=hinges,upper=y[hinges]>0,outer=x[hinges]>0,tip=abs(x[hinges])>1.15,
                aft=aft,v=.5-.5*y[aft],
                fall=0.,time=0.,age=99.,act=0,kick=9.,snap=9.,note=9.,pitch=.5,
                bolt=0,first=0,force=0.,strain=0.,twitch=0.,hook=0)


def block(d,width):
    return np.clip((width-np.abs(d))*42+.5,0,1)


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("voice",330,1080),growl=Hero("bass",55,235),
                 age=99.,act=0,kick=9.,snap=9.,note=9.,fall=0.,time=0.,first=0,
                 bolt=0,force=0.,strain=0.,twitch=0.,hook=0)
    h = a["hero"]
    s = a["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    bass = a["growl"].hear(f.audio,e,f.dt,s.span)
    a["time"] += b
    a["age"] += b
    a["note"] += b
    a["kick"] = 0. if e.kick or s.drop else a["kick"]+b
    a["snap"] = 0. if e.snap else a["snap"]+b
    if s.drop or f.pad["release"].pressed:
        a.update(age=0.,fall=0.,first=e.beats,act=max(1,s.drops),hook=0)
        if s.drop and f.track and f.track.phrase:
            a["act"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                 for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed+.12))
    if h.note or (h.on and a["note"]>.4 and abs(h.pitch-a["pitch"])>.2):
        a.update(note=0.,pitch=h.pitch,bolt=(a["bolt"]+1)%4)
    if bass.note:
        a["twitch"] = 1.
    if e.snap:
        a["hook"] ^= 1
    a["twitch"] *= np.exp(-b/.39)
    a["force"] += (max(.72*bass.level,e.rumble)-a["force"])*(1-np.exp(-b/.13))
    a["strain"] += (bass.pitch-a["strain"])*(1-np.exp(-b/.27))
    t,k,r,g = a["time"],a["kick"],a["snap"],a["age"]
    blast = max(0.,min(1.,(12-g)/3))
    go = max(blast,s.drive)
    n = e.beats-a["first"]
    act = a["act"]
    twin = act>=3 and (g<16 or n//16%2==0)
    reverse = (act==2) ^ f.pad["invert"].active
    cell = (s.scene+act)%3
    low,whip = a["force"],a["twitch"]
    attack = np.exp(-a["note"]/.48)
    tension = max(0.,1-s.togo/16)
    freed = blast or (act and s.calm<5 and s.togo>12 and go>.42)
    # The frame starts hinged shut. A kick knocks the lip in, and the low
    # growl shakes alternate planks in opposite directions. At the drop the
    # two halves break round their hinges and lodge against the posts.
    i,post,right = a["i"],a["post"],a["right"]
    path = 4-a["path"] if reverse else a["path"]
    y = (3-path)*.5
    loose = right==bool(a["hook"])
    shudder = (.06+.08*go)*whip*(loose*2-1)
    if freed:
        angle = min(1.,g*1.55)
        pushed = 1-(1-angle)**3
        opening = pushed*(1.03+.22*low+.18*e.thump+.09*np.sin(t*3.14))
        if g>8 and n//8%2:
            opening = .37+.87*low+.3*e.thump
    else:
        opening = .21*e.thump+.15*low+.11*tension
    leaf = path-opening-shudder
    if twin:
        leaf = np.minimum(path,4-path)-opening-shudder
    teeth = leaf*(3.2+.74*(cell==1))+a["slant"]+.33*a["strain"]
    planks = (leaf>=0)&(leaf<1.04)
    paint = planks & (abs(teeth-np.rint(teeth))<.30)
    ink = np.zeros((3,len(i)),np.float32)
    def draw(value,tone):
        for ch in range(3):
            ink[ch] += value*tone[ch]
    draw(paint*(.63+.29*low+.19*blast),c["hazard"])
    draw((block(leaf-.018,.052)*(.56+.42*go)),c["pin"])
    # The roof carries the faller's shadow. Four retaining bolts are
    # withdrawn one by one, then reappear as lengths of chain on the snare.
    top = 4-path
    if not twin:
        bolts = block(top-(.17+.37*(a["bolt"]//2)+.27*(1-attack)),.125+.09*h.level)
        bolts *= (right==bool(a["bolt"]%2))
        draw((bolts*(.64+.46*attack)),c["pin"])
        roof = block(top-.51,.25)*(np.sin(14*top+right*3.14+t*.7)>.05)
        draw((roof*(.54+.49*go)),c["scarf"])
    if r<1.35:
        chain = block(y-.94*r,.14+.065*go)*post*loose
        draw((chain*min(1.,1.35-r)*(.48+.51*go)),c["scarf"])
        draw((block(y-.94*r,.046)*post*loose*max(0.,1-r)),c["pin"])
    # Winch pays out on the bass, recoils on every kick. The prisoner
    # hangs between two lengths of purple silk until the floor opens.
    if not freed:
        hanging = .37+.22*np.sin(t*.63)+.14*low+.075*(right*2-1)
        band = block(y-hanging,.108+.056*go)*post
        draw((band*(.68+.28*h.level)),c["scarf"])
        mark = block(y-hanging+.14,.054)*post*(right==bool(a["bolt"]%2))
        draw((mark*(.52+.68*attack)),c["pin"])
        if k<1.1:
            draw((block(path-1-1.55*k,.22)*post*go*min(1.,(1.1-k)*2)),c["hazard"])
    else:
        # Speed increases during each free fall. On the return the scarf
        # comes through the hole last. A fresh vocal hit knots it in white.
        a["fall"] += b*f.knob["gravity"]*(.30+.12*low+.12*e.thump+.085*(cell==2))
        q = a["fall"]%1
        if twin:
            y = np.where(right,1-y,y)
        elif n//8%2:
            y = y+.17*right
        head = .21*q+.79*q*q
        behind = head-y
        behind -= np.floor(behind+.11)
        length = (.25+.18*low+.11*attack+.13*blast)*f.knob["scarf"]
        scarf = np.clip(1-behind/max(.12,length),0,1)*(behind>.045)*post
        knot = block(behind-.07-.25*a["pitch"],.036+.035*attack)*post
        ink *= 1-.95*block(behind-.022,.14)*post
        ink *= 1-.65*scarf
        draw((scarf*1.35),c["scarf"])
        draw((knot*(.34+.66*attack)),c["pin"])
        draw((block(behind,.07)*post),c["pin"])
        if k<1:
            bang = block(top-.94+.85*k,.31)
            draw((bang*(1-k)),c["hazard"])
        if blast:
            # The open shaft glows from below without filling its centre.
            lip = block(path-.85,.11+.09*low)
            draw((lip*blast),c["scarf"])
    rgb[i] = ink.T
    # Side tracks hold the spring and two sliding counterweights. The
    # snare shoots a pin backwards, hats knock against the stops.
    j,d = a["rail"],a["d"]
    floor = a["top"]==reverse
    spring = d*(4 if n//16%2 else 3)+.55*low+.28*whip
    coil = (abs(spring-np.rint(spring))<.14)*floor
    rgb[j] += (coil*(.45+.6*go))[:,None]*c["spring"]
    weight = block(d-.83+.57*low-.13*(a["east"]==bool(a["hook"])),.104+.09*blast)
    rgb[j] += (weight*(~floor)*(.48+.48*go))[:,None]*c["scarf"]
    if r<1:
        rgb[j] += (block(d-r,.11)*(.3+.6*go)*min(1.,(1-r)*2))[:,None]*c["pin"]
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else k%1
    hat = max(0.,1-5*abs(phase-.5))*e.air
    rgb[j] += ((d<.16)*hat)[:,None]*c["hazard"]
    j = a["hinges"]
    base = a["upper"]==reverse
    lock = (~base) & a["tip"] & (a["outer"]==bool(a["bolt"]%2))
    rgb[j] = (lock*(.31+.68*attack))[:,None]*c["pin"]
    rgb[j] += (base*(a["tip"] | (blast>.1))*(.35+.52*low+.25*blast))[:,None]*c["hazard"]
    if freed:
        j = a["aft"]
        chute = block(a["v"]-1+head,.18+.09*blast)
        rgb[j] += (chute*(.76+.24*blast))[:,None]*c["fold"]
    rgb *= s.light*(1-.84*tension)*min(1.,.23+3*f.energy)
