"""Two heads together on the front lintel, a pink cheek pressed to a
caramel shoulder. Sarah's voice lifts her chin. The bass rocks both bodies
in one slow dance, but the shadow behind his back is backing out of the room.
The door slams. A low lamp swings hard and he's paper thin. On the next
slam the shadow cuts between them, on the last she dances out of his arms."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "He Doesn't Love You", "artist": "Sarah McLeod", "bpm": 130.0, "seconds": 387}
SWATCHES = {"cheek":"#ff438a","dress":"#bc095a","coat":"#e4711a",
            "lamp":"#fff1bb","wall":"#55359b"}
KNOBS = {"sway":Knob(1,.3,1.65),"separation":Knob(1,.35,1.65)}
PADS = {"slam":Pad("fire","lamp"),"dance":Pad("hold","cheek")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T.astype(np.float32)
    sides = cube.rails & (abs(x)>abs(z))
    # Unwrap the proscenium from the two heads down to their feet.
    r = np.maximum(abs(x),abs(y)).clip(.1)
    u = np.where(y>=abs(x),x/r,np.sign(x)*np.where(y<=-abs(x),4-abs(x)/r,2-y/r))
    i = np.flatnonzero(~sides & (z>0))
    j = np.flatnonzero(~sides & (z<0) & ~cube.corners & (r>.94))
    k = np.flatnonzero(sides)
    return dict(score=Score(),hero=Hero("voice",310,1040),
                front=(i,u[i],(z[i]>.94)&(r[i]>.94),cube.diagonals[i],cube.corners[i]),
                back=(j,u[j]),side=(k,z[k],y[k]>0,x[k]>0),
                time=0.,thud=9.,clap=9.,breath=9.,slam=99.,bass=0.,step=0,turn=1,
                angle=0.,speed=0.,voice=0.,chin=.5,act=0,old=False,sway=0.)


def paint(rgb,i,col,a):
    n = np.flatnonzero(a>.009)
    q,v = i[n],a[n].astype(np.float32)
    for k in range(3):
        rgb[q,k] += col[k]*v


def blob(u,r):
    return np.clip((r-abs(u))*14+.5,0,1)


def render(f,rgb):
    m,c = f.state,f.colour
    if f.discontinuity:
        m.update(hero=Hero("voice",310,1040),thud=9.,clap=9.,breath=9.,slam=99.,
                 speed=0.,angle=0.,act=0,old=False,bass=0.,step=0,voice=0.,sway=0.)
    h = m["hero"]
    s = m["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    chorus = bool(f.track and f.track.phrase and f.track.phrase.kind=="chorus")
    landing = (s.drop or (chorus and not m["old"] and f.energy>.16)) and m["slam"]>2
    if landing:
        m["act"] = max(1,s.drops)
        if chorus:
            m["act"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                 for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)))
    m["old"] = chorus
    if landing or f.pad["slam"].pressed:
        m.update(slam=0.,angle=0.,speed=1.72,thud=0.,clap=0.)
    m["time"] += b
    m["slam"] += b
    m["thud"] = 0. if e.kick else m["thud"]+b
    m["clap"] = 0. if e.snap else m["clap"]+b
    if e.snap:
        m["turn"] *= -1
    m["breath"] += b
    if h.note:
        m.update(chin=h.pitch,breath=0.,step=m["step"]+1)
    m["bass"] += (e.rumble-m["bass"])*(1-np.exp(-b/.17))
    m["voice"] += (h.level-m["voice"])*(1-np.exp(-b/.15))
    t,slam,act = m["time"],m["slam"],m["act"]
    kick,snap,bass = m["thud"],m["clap"],m["bass"]
    first = min(1.,max(0.,(10-slam)/2))
    go = max(first,s.drive)
    light = max(first,s.light)*(.23+.77*max(0.,min(1.,s.togo/8)))
    energy = min(1.,.22+f.energy*2.7)
    # Damped pendulum. Each backbeat catches the cord on the opposite side.
    if e.snap and slam>1.6:
        m["speed"] += .58*m["turn"]*go
    for _ in range(3):
        m["speed"] -= b/3*(2.43*np.sin(m["angle"])+.49*m["speed"])
        m["angle"] += b/3*m["speed"]
    lamp = .9*np.sin(m["angle"])
    voice = max(m["voice"],np.exp(-m["breath"]/.46))
    m["sway"] += b*(.27+.25*bass+.14*go)
    sway = np.sin(m["sway"])*f.knob["sway"]
    apart = (act>=3 and s.storm>.46) or f.pad["dance"].held
    chin = .14*voice+.16*m["chin"]+.07*(m["step"]%2)
    gap = f.knob["separation"]*(.07+.15*bass+.65*apart+.31*first*(act==2))
    dance = .48*sway + .27*lamp
    girl = dance+.24+chin+gap
    boy = dance-.34-gap
    if apart:
        girl += .39*np.sin(t*1.55)
        boy -= .23*sway

    # The projection is amber light with a man-shaped hole. While the pair
    # sway together his nose and folded arms slide out of register.
    j,v = m["back"]
    drift = .21*act+.28*(e.beats//16%4)+1.3*e.lift
    exit_at = -.45-drift-.85*lamp
    if slam<16:
        exit_at = -1.-min(5.,slam*2)
    shadow = blob(v-exit_at,.47)+blob(v-exit_at+.99,.32)
    pool = blob(v+.92+lamp*1.4,.93+.23*bass)
    paint(rgb,j,c["wall"],pool*np.maximum(0.,1-shadow)*(.41+.36*go)*light)
    # A slice of light through the door closes from back to front.
    k,z,above,right = m["side"]
    door = np.clip(1.9-abs(z+1.-3.1*snap)*4.3,0,1)
    paint(rgb,k,c["coat"],door*(right==(m["turn"]>0))*light*go)
    if first:
        beam = blob(z-.8*lamp*np.where(above,1,-1),.43)
        paint(rgb,k,c["lamp"],beam*first*.69)
    # Kick throws the light up both legs. His sleeve, suddenly hollow,
    # keeps only a line of caramel along the outermost tube.
    i,u,outer,lace,corner = m["front"]
    feet = 4-abs(u)
    floor = np.where(u>0,4-u,-4-u)
    paper = max(first,s.storm if act and s.calm<3 else 0.)
    motion = (1.12+.56*bass)*(.55+.45*go)
    for sign,head,col in ((-1,boy,c["coat"]),(1,girl,c["dress"])):
        along = (u-head)*sign
        shoulder = blob(along-.96,.31)
        arm = blob(along-1.64-.36*sway*sign-.32*e.crack,.175+.15*bass)
        hip = blob(along-2.41+.27*sway*sign,.16+.15*bass)
        body = np.maximum(shoulder,np.maximum(arm*.84,hip*.72))
        if sign<0:
            body *= 1-max(paper,.94*(s.scene%3==1))*(~outer)*.98
        else:
            body *= 1-.96*lace
        body *= ~corner | (outer & (sign==m["turn"]))
        paint(rgb,i,col,body*light*motion*(.55+.27*first))
    ray = blob(feet-2.95*kick-.32,.34)*max(0.,1-kick)*(~corner|lace)
    paint(rgb,i,c["coat"],ray*light*go*1.1)
    # A swinging footlight with a black space round the filament.
    lamp_gap = abs(floor-lamp)
    rgb[i] *= (1-.98*blob(lamp_gap,.4))[:,None]
    paint(rgb,i,c["lamp"],blob(lamp_gap,.14+.12*e.thump)*light*(.8+.43*go))
    paint(rgb,i,c["coat"],blob(lamp_gap-.42,.04+.052*bass)*light*(.55+.42*go))
    # Slam travels along his outline, then the shadow cuts across the
    # embrace. On the last drop only her pink silhouette comes back.
    if first:
        split = abs(u+1.74*np.cos(1.56*slam))
        cut = blob(split,.44+.18*bass)
        if act==2:
            rgb[i] *= (1-cut*.97)[:,None]
        paint(rgb,i,c["cheek"] if act>=3 else c["lamp"],first*blob(split-.59,.17)*.94)
        paint(rgb,i,c["cheek"],first*blob(u-girl-1.7,.67)*.74)
    strike = blob(abs(u)-.16-3.8*snap,.41)*max(0.,1-snap)*(~corner|lace)
    paint(rgb,i,c["cheek"],strike*light*go)
    # His shadow leaves the wall and crosses him on its way to the door.
    shade = u + 1.18 + .83*np.sin(.32*t) - .76*lamp
    if slam<4:
        shade = u + min(4.,slam*1.35)
    rgb[i] *= (1-.97*blob(shade,.34+.13*go))[:,None]
    paint(rgb,i,c["wall"],blob(shade+.32,.063)*light*.74)
    # The heads. Each syllable lifts a bright cheek off his shoulder.
    face = blob(u-girl,.32+.12*voice)
    rim = blob(u-boy,.31)*(1-.94*paper*(~outer))
    # When a face reaches the corner it takes the whole square.
    # Between faces leave the two crossed braces dark.
    rgb[i] *= (1-.8*np.maximum(face,rim))[:,None]
    paint(rgb,i,c["coat"],rim*.97*s.hero_light)
    paint(rgb,i,c["cheek"],face*(.66+.52*voice)*s.hero_light)
    paint(rgb,i,c["lamp"],blob(u-girl+.13,.075+.10*voice)*voice*s.hero_light)
    rgb *= energy
