"""The Time Is Now. Only the instant the nib touches the paper is gold.
A line on the high rail dries to plum. The singer leans on the pen, each
syllable leaving its own fat pool in the downstroke. At the drop the nib
splits, flooding both sides of the page. The second time the two tines
write in contrary motion, cross and throw ink onto the next line."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The Time Is Now", "artist": "Never Dull", "bpm": 124.0, "seconds": 218}
SWATCHES = {"plum":"#68069f", "ink":"#ae12f9", "leaf":"#ffac03",
            "gloss":"#fff3bd", "sepia":"#c34204"}


def perimeter(x,y):
    # Clockwise in edge lengths, zero halfway along the upper bar
    u = np.where(abs(y)>abs(x), np.where(y>0,x,4-x),np.where(x>0,2-y,6+y))
    return (u*.5%4).astype(np.float32)


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    page = np.flatnonzero(z>.79)
    top = np.flatnonzero(y>.83)
    feet = np.flatnonzero((y<-.82)&(z<.8))
    tips = np.flatnonzero(cube.posts)
    lane = (g.lane-.5).astype(np.float32)
    return dict(hero=Hero("voice",300,790),score=Score(),page=page, top=top, feet=feet,
                posts=tips, line=perimeter(x[page],y[page]), ring=perimeter(x[top],z[top]),
                x=x,y=y,z=z,lane=lane,grain=g.grain, clock=0.,base=0,pen=0.,run=0.,
                beat=9.,snap=9.,load=0.,note=9.,press=0.,low=0.,pool=[],chapter=0)


def paint(rgb,idx,colour,power):
    j = np.flatnonzero(power>.008)
    rgb[idx[j]] += power[j,None]*colour


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice",300,790),clock=0.,base=0,pen=0.,run=0.,beat=9.,
                  snap=9.,load=0.,note=9.,press=0.,low=0.,pool=[],chapter=0)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        chapter = s.drops
        if f.track and f.track.phrase:
            chapter = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                          for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0))
        st.update(base=e.beats,pen=.28,run=0.,load=0.,pool=[],chapter=chapter)
    st["clock"] += b
    n = e.beats-st["base"]
    later = st["chapter"]>=2
    style = (s.scene+2*later)%4
    answer = n//8%2
    cross = n//16%2
    flood = min(1.,max(0.,(10-s.since)/2))
    go = max(s.drive,flood)
    active = s.drops and s.storm>.55 and s.calm<5
    st["beat"] = 0. if e.kick or s.drop else st["beat"]+b
    st["snap"] = 0. if e.snap else st["snap"]+b
    st["note"] += b
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-b/.17))
    low,k,q = st["low"],st["beat"],st["snap"]
    if h.note:
        st["load"] += .14+.18*h.pitch
        st["press"],st["note"] = 1.,0.
    st["press"] = max(st["press"]*np.exp(-b/.41),.67*h.level)
    push = st["load"]*(1-np.exp(-b/.14))
    st["load"] -= push
    # Never reverse the hand. Bass pressure lengthens the downstroke,
    # the quick pull after a consonant makes a hairline.
    st["run"] += b*(.12+.29*go+.18*e.thump)+push*.32
    speed = (.40,.30,.57,.36)[style] if active else .28
    st["pen"] += b*(.096+speed*go+.10*low+.29*flood)+push
    wet = st["press"]
    hour = st["clock"]
    i = st["top"]
    age = (st["run"]-st["ring"]+.045*st["lane"][i])%4
    width = .10+.12*wet+.07*e.air
    tail = .90+.76*go
    paint(rgb,i,c["plum"],(age<tail)*(age>=width)*(.83-.37*age/tail))
    paint(rgb,i,c["leaf"],(age<width)*(.76+.24*wet))
    paint(rgb,i,c["gloss"],(age<.065)*(.66+.32*e.air))
    # The kick rocks the inkwell. A meniscus leaps up the front of
    # the bottle and two outriders of ink slip along its base.
    i = st["feet"]
    z,x = st["z"][i],st["x"][i]
    travel = np.where(abs(x)>abs(z),.5-.5*z,1.5+.5*x*(1-2*answer))
    rise = .09+.51*low+.13*np.sin(hour*1.57)*np.sign(x)
    paint(rgb,i,c["plum"],(travel<rise)*go)
    paint(rgb,i,c["ink"],(abs(travel-1.73*k)<.24)*go*max(0.,1-k))
    i = st["posts"]
    z,x,y = st["z"][i],st["x"][i],st["y"][i]
    arc = -1+1.57*min(1.,k*2.3)
    jump = abs(y-arc-.17*x*(1-2*answer))
    paint(rgb,i,c["ink"],(jump<.33)*(z>0)*go*max(0.,1.-k))
    # The downstrokes pool along the lower margin and climb the
    # fibres on the next bass note. Leave a gap between ink and gold.
    capillary = y+1-.68*low-.21*st["lane"][i]
    paint(rgb,i,c["plum"],(capillary<0)*(z<0)*go*.85)
    paint(rgb,i,c["leaf"],(abs(capillary-.09)<.068)*(z>0)*go*.83)
    if flood:
        # A deep spill in two halves. The first drops straight down,
        # the other hangs from the opposite shoulder on the return.
        run = min(1.,s.since*.54)
        fill = y*np.where((x<0)&later,-1.,1.)-1.05+1.87*run
        fill += .19*st["lane"][i]+.23*np.sin(3.14*s.since+x)
        paint(rgb,i,c["ink"],(fill>-.39)*(fill<.55)*(z>0)*flood*.81)
        paint(rgb,i,c["leaf"],(abs(fill)<.17)*(z>0)*flood)
        paint(rgb,i,c["gloss"],(abs(fill)<.055)*(z>0)*flood)
    # A snare flicks the nib. Big spatters separate into satellites.
    tick = .86-2.55*q+.18*st["lane"][i]
    gap = abs(y-tick)
    spatter = (gap<.30)*(st["grain"][i]>.23+.36*min(q,1.))
    paint(rgb,i,c["leaf"],spatter*(x*(1-2*cross)>0)*max(0.,1.-q)*go)
    rgb *= s.light*(.12+.88*min(1.,s.togo/8))*(1-.28*wet)
    # Split steel nib. A slit down the wet stripe, then two tapering
    # tines. The lower tine catches up on the syncopated second eight.
    i,u = st["page"],st["line"]
    lean = st["lane"][i]
    pen = st["pen"]
    paired = active and (flood or style!=1 or cross)
    scale = s.hero_light*(.19+.81*min(1.,s.togo/7))
    if h.note:
        st["pool"] = [[pen%4,0.,h.pitch]]+st["pool"][:3]
    for j,spot in enumerate(st["pool"]):
        pos,age,pitch = spot
        spot[1] += b
        if age>2.4:
            continue
        d = abs(u-pos)
        d = np.minimum(d,4-d)
        r = (.105+.13*pitch)*min(1.,(2.4-age)*.9)
        paint(rgb,i,c["ink"],(d<r)*(.77-.24*age)*scale)
        paint(rgb,i,c["gloss"],(abs(d-r)<.055)*np.exp(-age/.26)*scale)
    for j in range(1+int(bool(paired))):
        point,way = pen,1
        if j:
            if style==0:
                point = pen-.45-.46*low
            elif style==1:
                point = pen-2.
            else:
                point,way = -pen+(2*cross if style==2 else 1+answer),-1
        if j and flood:
            point,way = -pen,-1
        split = .12*flood+.06*wet
        lag = (way*(point-u)+lean*(split+.05))%4.
        long = (.87+.55*go+.32*low)*(.76 if paired else 1.)
        sheen = .20+.21*wet+.08*e.thump+.46*flood
        if j:
            sheen *= .78
        length = max(long,sheen+.32)
        dry = (lag<length)&(lag>sheen+.045)
        thread = (lag<sheen)&(lag>.04)
        nick = abs(lag-.45*sheen)<.031
        tone = c["sepia"] if j else c["leaf"]
        paint(rgb,i,c["plum"],dry*(1.1-.50*lag/length)*scale)
        paint(rgb,i,tone,thread*(~nick)*(.72+.27*wet+.18*flood)*scale)
        bead = lag<.083+.083*wet+.06*flood
        paint(rgb,i,c["gloss"],bead*scale*(.87+.38*wet))
    rgb *= min(1.,.19+3.4*f.energy)
