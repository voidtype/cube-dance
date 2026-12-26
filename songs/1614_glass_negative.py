"""The lights on your face. A red lamp, a tilted tray, a portrait coming up
in the silver. Each kick rocks the bath farther across the plate. A snare
slides the two dark slides apart. The voice moves a pair of eyes under
closed lids until daylight turns the negative inside out. The next exposure
pulls the eyes apart and leaves a red afterimage in the silver."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "01. The lights on your face", "artist": "", "bpm": 175.0, "seconds": 208}
SWATCHES = {"lamp": "#ff0715", "bath": "#9c0031", "blush": "#ff4863",
            "bone": "#ffe4bd", "silver": "#fdf7eb"}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.30).T
    eyes = np.flatnonzero((g.edge==10) & ~g.corner)
    lid = y[eyes]>np.median(y[eyes])
    cheek = np.flatnonzero(g.post)
    jaw = np.flatnonzero((g.edge==1) & ~g.corner)
    tray = np.flatnonzero(cube.rails & (y<0) & (z<.8) & (z>-.83))
    top = np.flatnonzero(cube.rails & (y>0) & (z<.8))
    corners = np.flatnonzero(g.corner & (z>0))
    return dict(score=Score(),hero=Hero("voice",385,960),clock=0.,kick=9.,snap=9.,
                tilt=1,look=0.,aim=0.,focus=0.,bass=0.,base=0,history=0.,
                eyes=eyes,x=x[eyes],lid=lid,cheek=cheek,height=(y[cheek]+1)*.5,
                hand=np.sign(x[cheek]),near=z[cheek]>0,inner=np.abs(x[cheek])<.96,
                jaw=jaw,lip=x[jaw],line=y[jaw]>np.median(y[jaw]),
                tray=tray,u=x[tray],v=z[tray],grain=g.grain[tray],
                top=top,slide=(1-z[top])*.5,side=np.sign(x[top]),rear=z[top]<-.8,
                corners=corners,lamp=(x[corners]<0)&(y[corners]>0),
                cross=cube.diagonals[corners],pair=np.sign(x[corners]*y[corners]))


def cut(d,w):
    return np.clip(.5+55*(w-np.abs(d)),0,1)


def ink(rgb,idx,tone,value):
    j = np.flatnonzero(value>.006)
    if j.size:
        i,amount = idx[j],value[j]
        for k in range(3):
            rgb[i,k] += tone[k]*amount


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(clock=0.,kick=9.,snap=9.,focus=0.,look=0.,aim=0.,bass=0.,base=0,
                  hero=Hero("voice",385,960),history=0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    st["clock"] += dt
    if e.kick or s.drop:
        st["tilt"] *= -1
        st["kick"] = 0.
    else:
        st["kick"] += dt
    if s.drop:
        st["base"] = e.beats
    n = e.beats-st["base"]
    flip = 1 if n//8%2 else -1
    reverse = n//16%2
    double = s.drops > 0 and s.drops%2 == 0
    act = (s.scene+double)%4
    t,side = st["clock"],st["tilt"]
    st["snap"] = 0. if e.snap else st["snap"]+dt
    st["bass"] += (e.rumble-st["bass"])*(1-np.exp(-dt/.13))
    k,a,b = st["kick"],st["snap"],st["bass"]
    if h.note:
        st["history"] = st["look"]
        st["aim"] = np.clip((h.pitch-.45)*.44,-.18,.18)
        st["focus"] = 1.
    st["look"] += (st["aim"]-st["look"])*(1-np.exp(-dt/.09))
    st["focus"] *= np.exp(-dt/.52)
    breath = max(h.level,st["focus"])
    live = min(1., f.energy*4)
    reveal = min(1.,.08+t/25)
    punch = np.clip((11-s.since)/3,0,1)
    develop = max(punch,s.storm**1.65)
    beat = max(s.drive*min(1.,.22+t/12),develop)
    light = min(1.,.14+.86*max(0.,s.togo)/8)
    # The safelight and two opposing registration marks on the glass.
    lamp = st["lamp"]
    marks = (st["pair"]==side)*st["cross"]
    ink(rgb,st["corners"],c["lamp"],lamp*(.46+.38*e.voice)*(1-.75*develop))
    ink(rgb,st["corners"],c["bone"],marks*beat*(.27+.31*e.thump+.12*punch))
    # Liquid on the floor. The bright meniscus pivots around the center,
    # then overshoots and rebounds from the far wall of the tray.
    rock = np.sin(np.pi*t/6)*.72
    recoil = np.exp(-k*1.55)*np.cos(k*4.6)
    tilt = rock*(1-.6*beat)+side*beat*recoil
    u,v = st["u"],st["v"]
    depth = tilt*u+.46*v+.12*np.sin(4*u+.6*t)+.16+.21*b
    film = np.clip(depth*12,0,1)*(.58+.42*st["grain"])
    ink(rgb,st["tray"],c["bath"],film*(.43+.36*beat))
    ink(rgb,st["tray"],c["blush"],cut(depth,.077)*(.55+.35*beat))
    if k<1.45:
        wave = side*u+.28*v+1.2-2.16*k
        ink(rgb,st["tray"],c["bone"],cut(wave,.18)*beat*.76)
    # Cheekbones. Silver comes up in separate steps at the high-water mark.
    y,hand,front = st["height"],st["hand"],st["near"]
    tide = .14+.29*b+.20*hand*tilt
    chin = y-tide
    strip = np.where(st["inner"],1.,.58)
    ink(rgb,st["cheek"],c["lamp"],cut(chin,.059+.076*b)*strip*beat*np.where(front,1.,.52*(hand==flip)))
    # In negative the line is pale. In daylight it cuts a dark shape out of a broad cheek.
    line = .60+.12*hand*st["look"]+.07*np.sin(t*np.pi/4)+.09*e.thump
    if act==2:
        line += .16*hand*flip
    if act==3:
        line = 1-line
    etch = cut(y-line,.058+.04*breath)
    positive = cut(y-line,.185+.04*b)*(1-etch)
    face = (1-develop)*etch*.54+develop*positive*.64
    ink(rgb,st["cheek"],c["bone"],face*front*reveal)
    if double:
        ghost = cut(y-1+line,.08)*(~front)
        ink(rgb,st["cheek"],c["blush"],ghost*develop*.54)
    # Kick flings a crest up one cheek. The other takes the returning wave.
    crest = y+.21*(hand!=side)-1.08*k
    if reverse:
        crest = 1-y+.21*(hand!=side)-1.08*k
    ink(rgb,st["cheek"],c["blush"],cut(crest,.123)*beat*(front | ((hand==side) & st["inner"])))
    # Dark slides snap apart from the centre. The pressure leaves a lipstick print.
    x = st["lip"]
    mouth = x-.11*tilt
    opening = .07+.16*breath+.09*develop
    lips = cut(mouth,.255+.16*breath)*(1-cut(mouth,opening)*st["line"])
    ink(rgb,st["jaw"],c["lamp"],lips*reveal*(.54+.46*breath))
    slide = np.abs(x)-1.36*a
    ink(rgb,st["jaw"],c["silver"],cut(slide,.135)*beat*.74)
    edge = st["slide"] if not reverse else 1-st["slide"]
    snap = cut(edge-1.18*a+.09*flip*st["side"],.126)
    ink(rgb,st["top"],c["bone"],snap*beat*(~st["rear"])*.72)
    # As the print is pulled out of the bath, the last red drains down in a line.
    if punch>0:
        drain = (s.since*.25)%1
        surface = y-drain if double else 1-y-drain
        ink(rgb,st["cheek"],c["silver"],cut(surface,.079)*punch*(front | double)*.75)
        ink(rgb,st["top"],c["lamp"],cut(edge-drain,.13)*punch*(~st["rear"]))
    rgb *= s.light*light*(1-.18*breath)

    # Two lids along the top beam. Pitch is the direction of the gaze, level
    # the aperture. The moving black pupil keeps a single pin of silver in it.
    x,upper = st["x"],st["lid"]
    blink = np.clip((a-.02)*4,0,1) if a<.4 else 1.
    aperture = max(.85*punch,blink*(.22*reveal+.78*develop))
    relative = np.abs(x)-(.425+.076*develop*np.sin(np.pi*s.since/4) if double else .425)
    gaze = relative-np.sign(x)*st["look"]
    contour = cut(relative,.235+.094*breath+.04*develop)
    pupil = cut(gaze,.099+.041*breath)
    value = contour*(1-pupil)*np.where(upper, .5+.5*aperture,aperture)
    eye = s.hero_light*(.23+.77*light)
    ink(rgb,st["eyes"],c["bone"],value*(.46+.52*breath+.32*develop)*eye)
    ink(rgb,st["eyes"],c["silver"],cut(gaze-.036,.034)*upper*(.67+.58*breath)*eye)
    old = relative-np.sign(x)*st["history"]
    ink(rgb,st["eyes"],c["lamp"],cut(old,.085)*(~upper)*breath*eye)
    rgb *= live*(1+.16*punch)
