"""A fence seen through four panes. Each pale picket has a foot and a
matching tip, except where a seed in the old front pane bends the image.
Every clear tone catches in its double rim. Sunlight through the flaw lays
a gold net on the sill and floor, then climbs the jamb on its return."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Imperfections (Interlude)", "artist":"Technimatic", "bpm":89.09, "seconds":115}
SWATCHES = {"sage":"#5cb783","putty":"#a9c594","honey":"#ffa925","sun":"#ffe997"}
KNOBS = {"warp":Knob(1.,.1,1.9), "focus":Knob(1.,.55,1.45)}
PADS = {"ripple":Pad("fire","sun"), "sunset":Pad("hold","honey")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Match the intercepts of each upright on the top and bottom rail.
    i = np.flatnonzero(cube.rails | cube.corners)
    j = np.flatnonzero(cube.posts | cube.corners)
    across = np.abs(z[i])>=np.abs(x[i])
    u = np.where(across,x[i],z[i])
    here = (z[i]>.76) | ((x[i]<-.76)&(z[i]>-.55))
    glass = np.clip((z[i]+.15)*1.7,0,1)*np.clip((.46-x[i])*1.3,0,1)
    depth = (np.maximum(abs(z[i]),abs(x[i]))-.92)*6
    return dict(score=Score(fade=False), hero=Hero("lead",395,980),
                gain=np.where(cube.corners,.58,1.).astype(np.float32), second=False,
                rail=i, post=j, y=y[j], side=np.sign(x[j]), front=z[j]>0,
                left=(x[j]<0)&(z[j]>0), seam=cube.diagonals[j],
                plane=(np.abs(z[j])-.91)*7, u=u, top=y[i]>0, depth=depth,
                glass=glass, here=here, ahead=z[i]>.76, z=z[i], x=x[i],
                tick=0., eye=0., speed=0., chord=0., age=99., kick=8.,
                crack=8., pearl=0., pitch=.45, low=.0, glint=0., drift=0.)


def stripe(x,half):
    return np.clip((half-np.abs(x-np.rint(x)))*28+.45,0,1)


def paint(rgb,i,tone,a):
    m = np.flatnonzero(a>.008)
    if len(m):
        j,w = i[m],a[m].astype(np.float32)
        for k in range(3):
            rgb[j,k] += w*tone[k]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",395,980),age=99.,kick=8.,crack=8.,chord=0.,
                 pearl=0.,pitch=.45,low=0.,glint=0.,second=False)
    h = v["hero"]
    s = v["score"].follow(f,h)
    b,e = f.dt/s.span,s.ear
    def glide(key,goal,time):
        v[key] += (goal-v[key])*(1-np.exp(-b/time))
        return v[key]

    if s.drop:
        v.update(age=0.,chord=.84)
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["crack"] = 0. if e.snap else v["crack"]+b
    v["age"] = 0. if f.pad["ripple"].pressed else v["age"]+b
    if h.note:
        v["pitch"] = h.pitch
        v["glint"] = 1.
    v["glint"] *= np.exp(-b/.56)
    t = v["tick"] = v["tick"]+b
    low = glide("low",e.rumble,.29)
    lift = max(0.,min(1.,(8-s.togo)/8))
    rise = max(0.,min(1.,(14-s.since)/5))
    force = max(rise,s.drive)
    intro = f.track and f.track.phrase and f.track.phrase.kind=="intro"
    if intro:
        force *= .24
    sun = glide("chord",max(float(f.pad["sunset"].held), rise,
                            (.36+.6*low)*force*float(s.drops>0)),1.65)
    # Walk past the window, pausing on the long chord. Each pass takes
    # a different angle. The rays through the other panes stay parallel.
    walk = glide("speed",(.14+.26*force+.11*low)*(1-.67*lift),2.)
    v["eye"] += b*walk
    eye = v["eye"]
    drift = glide("drift",np.sin(eye*.48),.65)
    glint = max(h.level*.64,v["glint"])
    pearl = glide("pearl",.49*np.sin(.56*eye)+.52*(v["pitch"]-.5),.44)
    if s.drop and f.track and f.track.phrase and f.track.elapsed is not None:
        seq = f.track.phrases
        v["second"] = sum(p.kind=="chorus" and (i==0 or seq[i-1].kind!="chorus")
                     for i,p in enumerate(seq) if p.time<=f.track.elapsed)>=2
    second = s.drops>=2 or v["second"]
    act = (s.scene+int(second))%3
    warp = f.knob["warp"]*(.48+.4*low+.32*glint)
    power = (.18+.82*min(1.,4*f.energy))*(1-.7*lift)

    # Narrow the gaps on the concave side of the bubble. The convex
    # side opens out. Each of the truss's four strips gets its own ray.
    i,u,top = v["rail"],v["u"],v["top"]
    x,z = v["x"],v["z"]
    flaw = v["glass"]
    centre = -.58+.34*drift
    r = x-centre+.19*np.where(top,-pearl,pearl)
    lens = np.exp(-r*r*4.7)*flaw
    bow = warp*lens*(.81*r+.115*v["depth"]+.13*np.sin(5*r+t*.52))
    bend = np.where(top,1.,-.72)*bow
    slide = .41*drift+.08*np.sin(eye*1.14)
    pitch = 2.36 if act!=1 else 1.78
    ray = (u+slide+bend)*pitch
    width = (.066+.030*force+.049*lens)*f.knob["focus"]
    fence = stripe(ray,width)
    lead = stripe(ray-width*.73,.034)
    near = np.where(v["ahead"],1.,np.where(v["here"],.7,.45))
    shade = (1-.82*sun*(~top)*v["here"])*near
    paint(rgb,i,c["sage"],fence*shade*(.54+.37*force))
    paint(rgb,i,c["putty"],lead*shade*(.21+.17*h.level))
    # The clap tips the pickets with a travelling glint. The kick casts
    # their shadows out from the bottom left into the depth of the frame.
    slap = np.clip(1-v["crack"]*1.4,0,1)
    kick = np.clip(1-v["kick"]*1.25,0,1)
    paint(rgb,i,c["putty"],stripe(ray-.35+.35*slap,.14)*slap*force*top*near*.87)
    paint(rgb,i,c["honey"] if s.drops else c["sage"],stripe(ray+.38*kick,.18)*kick*force*~top*near*.77)

    # The old pane alone projects a moving net. The most intense spots
    # are where two families of rays pinch into one another.
    if sun>.015:
        dist = (1-z)+.68*(x+1)
        wobble = np.sin(dist*5-eye*1.7+v["depth"]*.68)
        reach = np.clip((.65+v["age"]*1.32-dist)*4,0,1)
        a = (dist+.16*wobble*warp)*1.83-.42*eye
        b2 = dist*2.5+.12*v["depth"]+.31*eye+.16*np.cos(4*x+eye)
        mesh = stripe(a,.145+.058*low)
        caustic = stripe(b2,.105+.038*glint)
        pool = sun*reach*(~top)*v["here"]
        paint(rgb,i,c["honey"],mesh*pool*1.12)
        paint(rgb,i,c["sun"],caustic*pool*(.51+.62*mesh))
        if second:
            paint(rgb,i,c["honey"],top*mesh*flaw*sun*.77)

    # Viewed edge-on the seed has a dark centre between asymmetrical lips.
    # The bass stretches the reflection across the jamb opposite it.
    i,y = v["post"],v["y"]
    left,front = v["left"],v["front"]
    q = y-pearl+.096*v["plane"]
    d = np.abs(q)*np.where(q>0,.84,1.16)
    size = .23+.19*low+.11*glint
    ring = np.abs(d-size)
    wake = np.abs(d-.12-v["age"]*.64)
    flute = stripe(y*(1.36+.2*low)+v["side"]*slide+.11*drift,.076+.039*low)
    reflection = np.where(front,.78,.31)*(.24+.76*force)
    paint(rgb,i,c["sage"],flute*reflection*(~left|(d>.54)))
    paint(rgb,i,c["putty"],v["seam"]*front*force*(.13+.18*low))
    paint(rgb,i,c["honey"],(wake<.19)*left*max(sun, np.exp(-v["age"]))*.8)
    paint(rgb,i,c["sage"],left*np.clip((.24-ring)*7,0,1)*.86)
    paint(rgb,i,c["sun"],left*(ring<.082)*(.49+.72*glint))
    paint(rgb,i,c["putty"],left*(np.abs(q-.045)<.047)*(.39+.62*glint))
    if second or act==2:
        paint(rgb,i,c["honey"],(np.abs(y+pearl)<.18+.22*low)*front*(~left)*sun*.91)
    # Shade the mitres so the bright spot belongs to the glass.
    gain = v["gain"]*power
    for k in range(3):
        rgb[:,k] *= gain
