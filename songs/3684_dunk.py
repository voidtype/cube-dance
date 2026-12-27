"""BIS CO. A scalloped oat biscuit goes into strong tea on a long bass groove.
Each pluck chips the rim and rolls the row of holes on one place. Each dip
leaves a higher brown stain. The last one bends, hangs, breaks. The wet half
falls in and one great caramel splash climbs the four posts. Next time the
splash comes back from the opposite wall, then the whole biscuit goes in."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "BIS CO", "artist": "Markus Homm, Mihai Popoviciu, Jay Bliss", "bpm": 125.0, "seconds": 430}
SWATCHES = {"oat": "#ffba36", "tea": "#bb3406", "soaked": "#e5680a", "milk": "#fff3bc"}
KNOBS = {"dunk": Knob(1, .2, 1.48), "splash": Knob(1, .4, 1.48)}
PADS = {"snap off": Pad("fire","oat"), "milk": Pad("hold","milk")}
TAU = 2*np.pi


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    side = cube.rails & (abs(z)<abs(x))
    face = np.flatnonzero((z>.74)&~side)
    floor = np.flatnonzero(cube.rails & (y<0))
    wall = np.flatnonzero(cube.posts | cube.corners)
    roof = np.flatnonzero(side & (y>0))
    return dict(score=Score(), hero=Hero("lead",280,515), face=face, x=x[face], y=y[face],
                floor=floor, edge=np.where(side,z,x)[floor], near=z[floor]>.7, far=z[floor]<-.74,
                wall=wall, lace=cube.diagonals[wall] | cube.posts[wall], height=y[wall], across=x[wall], depth=z[wall],
                roof=roof, length=(1-z[roof])*.5, right=x[roof]>0,
                age=99., beat=0, clock=0., down=0., stain=0., low=0., kick=9., crack=9.,
                strike=9., roll=0., target=0., side=1, batch=0, pitch=.4, chip=1)


def add(rgb,i,col,weight):
    j = np.flatnonzero(weight>.01)
    rgb[i[j]] += weight[j,None]*col


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(age=99., beat=0, clock=0., stain=0., kick=9., crack=9., strike=9.,
                 low=0., down=0., batch=0, hero=Hero("lead",280,515))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop or f.pad["snap off"].pressed:
        v.update(age=0., beat=e.beats, batch=v["batch"]+1, stain=0., clock=0.)
        if s.drop and f.track and f.track.phrase:
            v["batch"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases) if p.time<=f.track.phrase.time)
    else:
        v["age"] += b
    age = v["age"]
    batch = (v["batch"]-1)%3
    n = e.beats-v["beat"]
    flip = (-1 if n//8%2 else 1)
    act = (s.scene+v["batch"])%4
    big = min(1.,max(0.,(10-age)/2))
    go = max(big,s.drive)
    build = np.clip(1-s.togo/10,0.,1.)
    power = s.light*(1-.76*build)
    v["clock"] += b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.18))
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["crack"] = 0. if e.snap else v["crack"]+b
    if e.snap:
        v["side"] *= -1
    t,low,k,a = v["clock"],v["low"],v["kick"],v["crack"]
    v["strike"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.22 and v["strike"]>.26):
        v.update(strike=0., target=v["target"]+flip*(.54+h.pitch), pitch=h.pitch, chip=-v["chip"])
    v["roll"] += (v["target"]-v["roll"])*(1-np.exp(-b/.14))
    tick = np.exp(-v["strike"]/.5)
    # Two short dunks, a long one and a side dip. It stops just before it breaks.
    period = (8,4,16,8)[act]
    stroke = (.5-.5*np.cos(TAU*t/period))**(1.7 if n//16%2 else .75)
    v["down"] += (stroke*(1-build)+.89*build-v["down"])*(1-np.exp(-b/.36))
    dip = v["down"]*f.knob["dunk"]
    if e.beat and dip>.54:
        v["stain"] = min(1,v["stain"]+.048)
    stain = max(build,v["stain"])
    # Tea in the bottom square. Kicks send a ripple from the centre to the
    # walls. A bass note rocks the water line up one side and down the other.
    i,q = v["floor"],v["edge"]
    ripple = np.abs(abs(q)-1.27*k)
    milk = float(f.pad["milk"].held)
    curl = np.cos(6*q + 1.6*t + .8*low)
    froth = (ripple<.19)*max(0,1-k)*(.42+.58*go)
    pool = (curl>.61-.38*low)*(.28+.42*go+.32*low)
    light = np.where(v["near"],1.,.40 if go>.35 else .07)
    light[v["far"]] = .055
    add(rgb,i,c["tea"],pool*power*light)
    add(rgb,i,c["milk"] if milk else c["soaked"],(froth*light+.61*big*(curl<-.72))*power)
    i,y,x,z = v["wall"],v["height"],v["across"],v["depth"]
    crest = -.88+.27*low+.10*dip+(.10+.17*low)*np.sin(1.57*t+x*1.54+.8*z)
    under = crest-y
    wet = np.where(z>0,1.,.41 if go>.45 else .08)*v["lace"]
    add(rgb,i,c["tea"],((under>0)&(under<.24))*(.43+.45*go)*wet*power)
    add(rgb,i,c["milk"] if milk else c["soaked"],(abs(under)<.056+.05*low)*wet*power*(.57+.4*go))
    # The splash is ballistic. The back wall returns a shorter wave.
    if age<10:
        delay = .13+.17*(z<0)+.27*(x>0)*(batch==1)
        arc = np.maximum(0.,age-delay)/3.5
        height = 4*arc*(1-arc)
        if batch==1:
            rebound = np.maximum(0.,age-3.2-.28*(z>0))/2.5
            height = np.maximum(height,3.2*rebound*(1-rebound))
        lip = -.85+1.92*height*f.knob["splash"]+.1*x
        spray = lip-y
        add(rgb,i,c["soaked"],((spray>0)&(spray<.88))*big*1.06)
        add(rgb,i,c["milk"],(abs(spray)<.13)*big*.88)
        drops = (.5+.5*np.cos(9*y+3*t+2*x+z))**6
        add(rgb,i,c["oat"],drops*(y>lip)*big*.75)
    # Snare knocks crumbs off the back of the biscuit, hat catches the sugar.
    i,d = v["roof"],v["length"]
    crumb = abs(d-1.12*a)<.18
    grain = abs(d*6-np.rint(d*6))<.11
    hat = max(0.,1-abs(f.audio.beat-.5)*6)*min(1.,e.air*4)
    add(rgb,i,c["oat"],crumb*np.where(v["right"]==(v["side"]>0),1.,.39)*go*power)
    add(rgb,i,c["milk"],grain*hat*go*power)
    # The biscuit cuts a disc across the front. A soft seam sinks faster at
    # the unsupported end. Leave the broken top hanging for two beats.
    i,x,y = v["face"],v["x"],v["y"]
    tilt = (.19+.26*stain)*np.sin(.32*t)+.24*flip*(act==3)
    mid = .98-.91*dip-.18*low+.095*tick
    if age<3:
        mid = .18 if batch!=2 else .24
    local = y-mid+tilt*x
    torn = (local<-.07+.085*np.sin(10*x)) | (batch==2)
    if age<3:
        local = local + torn*(.24+2.55*age**2)
    else:
        local += np.maximum(0.,-local)*(.09+.18*stain)*np.square(.7+.46*x)
    dx = x-(.17+.20*(act in (1,3)))*np.sin(.54*t)*(1-build)
    angle = np.arctan2(local,dx)
    notch = angle*(14/TAU)+v["roll"]+.21*t
    radius = np.sqrt(dx*dx+local*local)
    rim = 1.055+.05*np.cos(TAU*notch)-radius
    holes = (abs(notch-np.rint(notch))<.195)&(rim>.038)
    biscuit = (rim>0)&~holes&((rim<.45)|(age<1))
    if age<3:
        biscuit &= (y>-.84)&((age<1.7)|torn)
    else:
        biscuit &= (y>-.61)&(local>-.87)
        biscuit &= ~((x*v["chip"]>.56)&(local>.18)&(tick>.42))
    line = -.8+.85*stain
    dry = local>line
    sugar = (rim<.093) | (abs(local-line)<.036)
    bite = (abs(x-v["chip"]*(.32+.54*v["pitch"]))<.21)&(y>.64)
    hero = s.hero_light*(1-.53*build)*(.72+.21*go+.34*big)
    add(rgb,i,c["oat"],biscuit*dry*hero*(.72+.28*h.level))
    add(rgb,i,c["soaked"],biscuit*~dry*hero)
    add(rgb,i,c["milk"],biscuit*sugar*hero*(.34+.44*tick))
    add(rgb,i,c["milk"],bite*(.045+tick)*s.hero_light)
    rgb *= min(1.,.22+f.energy*3)
