"""Faith. A glassy blue rim and a tin cup wait diagonally across from the pouring mug.
Tea stretches round the front elbow of the truss, sometimes just one copper thread.
The pitched call sends cream down it. The kick tips the mug and the snare kicks foam
back out of the catch. At the drop both cups fly and trade places, leaving two loops
of tea. The return throw turns the other way with the lower cup a beat behind."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Faith", "artist": "Camo & Krooked", "bpm": 175.0, "seconds": 292}
SWATCHES = {"tea":"#db3403", "honey":"#ffa020", "cream":"#fff3bf",
            "tin":"#225aff", "lip":"#c2e6ff"}
KNOBS = {"pour": Knob(1., .24, 1.7), "stretch": Knob(1., .45, 2.)}
PADS = {"toss": Pad("fire","lip"), "froth": Pad("hold","cream")}


def setup(cube):
    x,y,z = cube.xyz01.T
    side = cube.rails & (abs(z-.5)<abs(x-.5))
    # A single continuous measure round the face, starting at the left spout.
    i = np.flatnonzero(~side & (z>.5))
    u = np.where(cube.posts, np.where(x>.5,2-y,3+y), np.where(y>.5,x,3-x))
    u = np.where(cube.corners,np.where(x>.5,2-y,3+y),u)
    u = np.where(cube.corners & (y>.5),np.where(x>.5,1+(1-y)-(1-x),x-(1-y)),u)
    u = np.where(cube.corners & (y<.5),np.where(x>.5,2-y+(1-x),3+y-x),u)
    return dict(score=Score(), hero=Hero("lead",340,680), face=i, u=u[i],
                lane=(z[i]>.93), cross=cube.diagonals[i], side=np.flatnonzero(side),
                z=z[side], outlet=np.where(x[side]>.5,2-(y[side]>.5),3+(y[side]>.5))%4,
                throw=99., turn=0, flow=0., swap=0, clock=0., cream=[], kick=9., splash=9.,
                start=0, drops=0, bass=0., tip=0., hand=0., strong=0.)


def dist(u):
    return u-4*np.rint(u*.25)


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("lead",340,680), throw=99., turn=0, swap=0, flow=0., clock=0.,
                  cream=[], kick=9., splash=9., start=0, drops=0, bass=0., tip=0., hand=0., strong=0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        st.update(start=e.beats,drops=s.drops)
        if f.track and f.track.phrase:
            st["drops"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                    for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed))
    n = e.beats-st["start"]
    second = st["drops"]>0 and st["drops"]%2==0
    if s.drop or f.pad["toss"].pressed or (e.beat and n%16==0 and s.storm>.65 and st["throw"]>8):
        st.update(throw=0., turn=st["swap"], swap=1-st["swap"])
    st["throw"] += b
    st["clock"] += b
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["splash"] = 0. if e.snap else st["splash"]+b
    st["bass"] += (min(1.,e.rumble)-st["bass"])*(1-np.exp(-b/.15))
    low = st["bass"]
    air = min(1.,max(0.,(8-st["throw"])/2))
    wide = max(air,s.storm if s.drops and s.drive>.42 else 0.)
    go = max(s.drive,wide)
    build = min(1., max(0.,1-s.togo/12))
    power = min(1.,.12+f.energy*3)
    st["strong"] += (go-st["strong"])*(1-np.exp(-b/.45))
    rate = (.17+.29*st["strong"]+.25*low+.27*wide)*f.knob["pour"]
    st["flow"] += b*rate
    st["tip"] += (e.thump-st["tip"])*(1-np.exp(-b/.1))
    # One hand moves out over the rail, the other braces against each impact.
    target = (n//8%2)*.74 if not air else 0.
    st["hand"] += (target-st["hand"])*(1-np.exp(-b/.68))
    sign = -1 if second ^ f.reverse else 1
    spin = min(1.,st["throw"]/(3. if second else 4.))
    follow = min(1.,max(0.,(st["throw"]-1.)/2.)) if second else spin
    bend = .09*np.sin(.78*st["clock"])+.19*st["tip"]
    palm = st["hand"]+bend
    source = st["turn"]*2+sign*(1-np.cos(np.pi*spin))+palm
    catch = st["turn"]*2+2+sign*(1-np.cos(np.pi*follow))+st["hand"]-.11*e.crack
    # A throw changes hands. The return stream follows the other shoulder.
    way = sign*(-1 if (s.scene+st["turn"])%2 else 1)
    u = st["u"]
    a,d = dist(u-source)*way,dist(catch-u)*way
    length = 2+float(dist(catch-source-2))
    along = np.where(a<-.025,a+4,a)
    lane = st["lane"]
    # The inside and outside rods exchange the stream in long curved folds.
    t = st["flow"]
    stretch = f.knob["stretch"]
    pos = along/length
    curl = np.sin(6.283*(pos*stretch-.34*t))
    thread = (lane==(curl>0))
    prime = (along<length) & (along>.08)
    width = np.clip(.04+.17*low+.24*wide-.37*build,0.,1.)
    band = (thread | (abs(curl)<width)) & prime & (~st["cross"] | (air>.5))
    speed = np.sqrt(np.maximum(0,along))
    glint = np.cos(8*(speed-.76*t))**4
    tea = band*(.46+.10*go+.12*low+.33*wide)*(.72+.28*glint)
    # A heavy bolus from the spout on the kick, a separate backspray on the snare.
    head = .17+min(4.,st["kick"]**1.55)*1.35
    surge = np.clip(1.-abs(along-head)/.32,0,1)*prime
    spit = st["splash"]
    reach = .15+1.21*min(1.,spit*(2.-min(2.,spit)))
    spray = np.clip(1-abs(abs(d)-reach)/.17,0,1)*max(0.,1-spit/1.55)
    foam = float(f.pad["froth"].held)
    copper = tea+surge*.44
    gold = glint*tea*.49+surge*.73
    white = spray*(.28+.32*go)+foam*band*glint*.75
    # The second suspended arc breaks into fat falling drops, then runs dry.
    back = (along>length) & (along<3.94)
    pearls = np.cos(6.283*(1.35*along+.81*t))
    loop = back & ((pearls>.05) | ((~thread) & (air>.5)))
    gold += loop*wide*(.65+.31*low)
    white += back*(pearls>.88)*wide*.24
    light = np.empty((len(u),3),np.float32)
    for j in range(3):
        light[:,j] = copper*c["tea"][j]+gold*c["honey"][j]+white*c["cream"][j]
    # The tin reflects onto depth rails only at the two hands.
    gap = np.minimum(abs(dist(st["outlet"]-source)),abs(dist(st["outlet"]-catch)))
    z = st["z"]
    reflect = (gap<.43) & (z>.83-.24*low-.19*air)
    shine = (.52+.35*np.cos(z*8+t*4))*(.19+.56*go)
    reflected = (reflect*shine + air*(z>.53)*(z<.85)*.72)[:,None]*c["tin"]
    reflected += ((abs(z-.83+.62*st["splash"])<.08)*e.air*go)[:,None]*c["cream"]
    rgb[st["side"]] = reflected * (power*s.light*(1-.78*build))
    light *= power*s.light*(1-.78*build)*(1-.21*h.shine)

    light *= .72+.21*air
    # Two mugs, each with a silver lip, dark inset and blue foot.
    for off,scale in ((a,.78+.32*st["tip"]),(d,.74+.37*low)):
        q = off/(scale+.27*air)
        bowl = (q>-.30)&(q<.075)
        rim = (abs(q-.055)<.045) | (abs(q+.27)<.025)
        cut = st["cross"] | lane
        light[bowl] = ((cut[bowl]*.45+.40)[:,None]*c["tin"] + rim[bowl,None]*c["lip"]*.58)*power*s.hero_light*(1-.56*build)
    if h.note or s.drop:
        st["cream"] = st["cream"][-2:]+[[0.,h.pitch]]
    streak = np.zeros_like(u)
    for drop in st["cream"]:
        drop[0] += b*(.52+.5*drop[1]+.32*go)
        at = .13+.87*min(1.,drop[0])**1.55
        blob = np.clip((.14-np.abs(dist(u-source-way*at*length)))*13,0,1)
        bright = max(0.,min(1.,(1.26-drop[0])*4))*(.67+.12*wide)*(1-.78*build)
        streak += blob*bright*s.hero_light*power
    light += streak[:,None]*c["cream"]
    st["cream"] = [p for p in st["cream"] if p[0]<1.26]
    rgb[st["face"]] = np.minimum(light, np.array([.92,.76,1.],np.float32))
