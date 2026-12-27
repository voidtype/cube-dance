"""Vertigo. Two yellow shoes feel their way across a frosted observation
deck, toe then heel with the synth. A kick clears a pane for a glimpse
of orange streets far below. The drop takes the whole deck away, leaving
the shoes stranded in midair. Banks of lit windows fly up past them and
the parapet shrinks towards a vanishing point. On the last bass return
the tower rolls over, one side climbing as the other plunges."""
import numpy as np
from cube_dance.songkit import Score, Hero
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Vertigo", "artist": "curbi", "bpm": 128.0, "seconds": 167}
SWATCHES = {"shoe": "#ffe000", "toe": "#fff6a0", "glass": "#94c3d8",
            "mist": "#688295", "street": "#ff5400", "lamp": "#ffae19"}
KNOBS = {"stride": Knob(1., .5, 1.45), "gravity": Knob(1., .22, 2.)}
PADS = {"plunge": Pad("fire","street"), "tiptoe": Pad("hold","shoe")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    post = np.flatnonzero(cube.posts)
    floor = np.flatnonzero(cube.rails & (y<0))
    top = np.flatnonzero(cube.rails & (y>0))
    corner = np.flatnonzero(cube.corners)
    u = np.where(abs(x)<abs(z),x,z)
    lane = np.where(abs(x)<abs(z),abs(z),abs(x))
    return dict(hero=Hero("lead",330,970), score=Score(), x=x,y=y,z=z, p=post, floor=floor,
                top=top, corner=corner, u=u, lane=lane, front=(z[floor]>.77),
                skyline=np.where(z[post]>0,1.,.33).astype(np.float32),
                storey=(y[post]+.86)/1.72, left=x[post]<0, near=z[post]>0,
                glass=cube.rng.random(len(floor)).astype(np.float32), feet=[-.57,-.27],
                step=0, way=1, kick=9., snap=9., note=9., age=99., high=0.,
                clock=0., scroll=0., base=0, pitch=.5, fall=0., count=0, last=False, pane=0)


def paint(rgb,i,tone,amount):
    j = np.flatnonzero(amount>.006)
    if j.size:
        rgb[i[j]] += amount[j,None]*tone


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",330,970), kick=9.,snap=9.,note=9.,age=99.,clock=0.,
                 scroll=0.,base=0,fall=0.,count=0,last=False,feet=[-.57,-.27],step=0,way=1)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["clock"] += dt
    v["age"] += dt
    v["note"] += dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    if e.kick:
        v["pane"] = (v["pane"]+3)%5
    # The last full-force passage is labelled 'outro' on the deck.
    end = bool(f.track and f.track.phrase and f.track.phrase.kind=="outro")
    again = end and not v["last"] and (e.kick or (e.beat and e.rumble>.3))
    if again:
        v["last"] = True
    if not end:
        v["last"] = False
    if s.drop or again or f.pad["plunge"].pressed:
        v.update(age=0., base=e.beats, count=2 if again else v["count"]+1, scroll=0.,fall=1.)
    age = v["age"]
    n = e.beats-v["base"]
    leftward, twin, act = n//8%2,n//16%2,n//32%3
    surge = min(1.,max(0.,(12-age)/3))
    goal = max(surge,float(age<64 and (s.storm>.56 or s.drive>.55 or end)))
    v["fall"] += (goal-v["fall"])*(1-np.exp(-dt/1.5))
    fall = v["fall"]
    go = max(s.drive, surge)
    bass = min(1.,max(e.rumble,f.audio.bass))
    t = v["clock"]
    v["scroll"] += dt*f.knob["gravity"]*(.12+.54*fall+.45*bass+.34*e.thump)*(.24+.76*go)
    k,a = v["kick"],v["snap"]
    # Alternate feet, with a heel pivot when the other foot is over the lip.
    if h.note or (h.on and v["note"]>.25 and abs(h.pitch-v["pitch"])>.21):
        v.update(note=0.,pitch=h.pitch,step=v["step"]+1)
        if fall<.35 and not f.pad["tiptoe"].held:
            foot = v["step"]%2
            planted = v["feet"][1-foot]
            stride = .31+(.03+.11*h.pitch)*f.knob["stride"]
            if abs(planted+stride*v["way"])>.68:
                v["way"] *= -1
            v["feet"][foot] = planted+v["way"]*stride
    note = max(np.exp(-v["note"]/.42),h.level*.8)
    # A frosted deck ruled into five panes, each knock clearing one.
    floor = v["floor"]
    u = v["u"][floor]
    front = v["front"]
    outer = v["lane"][floor]>.91
    panel = 3*(u+.84)
    tile = panel.astype(int)
    crack = (tile==v["pane"]) | ((tile==4-v["pane"]) & bool(twin))
    clear = crack & (k<.76)
    ice = (abs(panel-np.rint(panel))>.084) & ~clear
    view = np.where(front,1.,.65*(v["z"][floor]>-.18)*outer)
    frost = (.38+.16*v["glass"]+.27*outer)*view*ice*(1-fall)
    paint(rgb,floor,c["glass"],frost)
    street = abs(u-(1.72*min(k,1.)-.86)*(1-2*leftward))
    paint(rgb,floor,c["street"],((street<.16)*(k<.94)*go+(clear*outer*.68))*(1-fall)*(v["z"][floor]>0))
    # Reflections of passing traffic in the two side panes. They recede
    # rapidly as the deck clears, leaving a completely black floor.
    depth = v["z"][floor]
    traffic = abs(depth+.54*np.sin(t*1.35+v["x"][floor]))<.19+.18*bass
    paint(rgb,floor,c["lamp"],traffic*(abs(depth)<.82)*(.31+.34*go)*(1-fall))
    # Perspective foreshortens successive rows. Each bass push adds
    # height to the buildings, each kick fires an express lift.
    i = v["p"]
    left,near = v["left"],v["near"]
    height = v["storey"]
    if v["count"]>=2:
        height = np.where(left==bool(leftward),height,1-height)
    if act==1:
        height = 1-abs(height*2-1)
    lanes = abs(v["x"][i])>.90
    level = 1.1+3.3*height+1.6*height**2
    ride = level-v["scroll"]+(~near)*.54+left*(.5 if twin else .16)
    windows = abs(ride-np.rint(ride))
    skyline = .12+.35*go+.31*bass+.17*np.sin(t*.83+left*2.4)
    show = (height<skyline) | (fall>.32)
    width = .075+.051*go+.078*fall
    gold = (near | ((fall>.45)&lanes))*show*(windows<width)*v["skyline"]*(.42+.34*go+.25*fall)
    paint(rgb,i,c["street"],gold)
    paint(rgb,i,c["lamp"],gold*(windows<.082)*lanes*.78)
    if k<1:
        lift = height-1.32*k**.79
        express = (abs(lift)<.092)*(.24+.76*go)*v["skyline"]*(near|bool(fall>.4))
        paint(rgb,i,c["glass"],express)
    # On a note a bank of windows is picked out in shoe yellow.
    stop = .13+.73*v["pitch"]
    hit = (abs(height-stop)<.095)*near*((left==bool(v["step"]%2))|bool(twin))
    paint(rgb,i,c["shoe"],hit*note*(.3+.7*fall))
    # Looking up. The roof pulls in from both ends. A clap sends the
    # perspective lines straight back out, the hats light the crossbars.
    i = v["top"]
    across = abs(v["u"][i])
    edge = v["lane"][i]>.91
    crown = .26+.27*np.cos(t*.84)+.25
    limit = max(.095,.86-.69*min(age/3,1)) if age<5 else crown
    rim = abs(across-limit)<(.063+.065*go)
    facing = np.where(v["z"][i]>.7,1.,.48*edge*((fall>.35)|(v["z"][i]>0)))
    paint(rgb,i,c["mist"],rim*facing*(.61+.39*go))
    if a<.94:
        split = abs(across-a*1.18)<.21
        paint(rgb,i,c["glass"],split*facing*(.92-a)*(.52+.48*go))
    paint(rgb,i,c["lamp"],(across<limit)*edge*facing*fall*.65)
    i = v["corner"]
    hat = min(1.,3*e.air)*max(0.,1-5*abs(f.audio.beat-.5))
    pair = (v["x"][i]>0)==bool(leftward)
    paint(rgb,i,c["street"],(v["y"][i]>0)*pair*fall*(v["z"][i]>0)*(.48+.47*bass))
    paint(rgb,i,c["glass"],f.cube.diagonals[i]*hat*(v["z"][i]>0)*(.43+.54*go))
    paint(rgb,i,c["mist"],(v["y"][i]<0)*(v["z"][i]>0)*(f.cube.diagonals[i]|(pair & (bass>.33)))*(1-fall)*(.43+.35*e.thump))
    rgb *= s.light*(.24+.76*min(1.,max(0.,s.togo/8)))*(1+.27*surge)
    # Leave the shoes suspended where they were as the glass disappears.
    for x in v["feet"]:
        rgb[floor[front & (abs(u-x)<.199)]] = 0.
    for j,x in enumerate(v["feet"]):
        active = j==v["step"]%2
        tip = (u-x)*v["way"]
        up = max(float(f.pad["tiptoe"].held),note*active)
        shoe = front & (tip>-.11) & (tip<.112+.03*up)
        rgb[floor[shoe]] = c["shoe"]*(.72+.36*up)*s.hero_light
        toe = shoe & (tip>.045) & (v["y"][floor]>-.91)
        rgb[floor[toe]] = c["toe"]*(.62+.58*up)*s.hero_light
    rgb *= .13+.87*min(1.,4*f.energy)
