"""The names beside the doorbell. Plucks send a finger along the pavement
and up a column of tea-yellow labels. It keeps missing the double name.
At the first chorus the bell goes in, every window but theirs wakes and
one name slides away. A blue voice answers from across the street. On the
last chorus both rows of shutters fly open, but the two never answer at once."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Somebody That I Used To Know", "artist": "Gotye/Kimbra", "bpm": 129.0, "seconds": 244}
SWATCHES = {"tea":"#ffb544", "bulb":"#ffe6a6", "night":"#2755ac",
            "answer":"#65aeeb", "paper":"#fffaf0", "brick":"#df4b19"}
KNOBS = {"Shutters":Knob(1.,.55,1.45), "Stride":Knob(1.,.6,1.5)}
PADS = {"Buzz":Pad("fire","bulb"), "Reply":Pad("hold","answer")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Seven flats on each post. Both names live on the fifth floor.
    rows = []
    for side in (-1,1):
        i = np.flatnonzero(cube.posts & (z>0) & (side*x>0))
        u = (y[i]+.84)*7/1.68
        rows.append((i,np.floor(u).astype(int),u%1,y[i],z[i]>.95))
    rails = cube.rails
    length = np.where(np.abs(x)<np.abs(z),x,z)
    top = np.flatnonzero(rails & (y>0))
    bottom = np.flatnonzero(rails & (y<0))
    far = np.flatnonzero(cube.posts&(z<0))
    curb = np.flatnonzero((rails&(y<0)&(z>np.abs(x))) |
                          (cube.posts&(x<0)&(z>0)) | (cube.corners&(x<0)&(z>0)&(y<0)))
    walk = np.where(cube.posts[curb], 2+y[curb],np.where(cube.corners[curb],1.,-x[curb]))
    return dict(hero=Hero("lead",315,940),voice=Hero("voice",340,1310),score=Score(),
                x=x,y=y,z=z,rows=rows,top=top,bottom=bottom,far=far,curb=curb,walk=walk,
                length=length,corner=np.flatnonzero(cube.corners&(z>0)),cross=cube.diagonals,
                time=0.,count=0,step=0.,aim=-.67,attack=9.,kick=9.,snap=9.,bell=99.,
                side=0,lit=0.,flat=0,start=0,low=0.,pitch=.5,act=0,breath=9.,knock=0)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",315,940),voice=Hero("voice",340,1310),time=0.,count=0,
                 step=0.,aim=-.67,attack=9.,kick=9.,snap=9.,bell=99.,side=0,lit=0.,
                 flat=0,start=0,low=0.,pitch=.5,act=0,breath=9.,knock=0)
    h,a = v["hero"],v["voice"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    a.hear(f.audio,e,f.dt,s.span)
    v["time"] += b
    v["attack"] += b
    v["breath"] += b
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["bell"] += b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.17))
    if s.drop or f.pad["Buzz"].pressed:
        v.update(bell=0.,step=2.24,aim=2.24,start=e.beats)
    # Count actual chorus entries so a cue into the reply gets her side.
    if f.track and getattr(f.track,"phrases",None) and (s.drop or e.beat or f.discontinuity):
        ph = f.track.phrases
        v["act"] = sum(p.kind=="chorus" and (j==0 or ph[j-1].kind!="chorus")
                       for j,p in enumerate(ph) if p.time<=(f.track.elapsed or 0)+.1*s.span)
    act = max(v["act"],s.drops)
    n = e.beats-v["start"]
    age,t,low = v["bell"],v["time"],v["low"]
    fan = max(0.,min(1.,(12-age)/3))
    go = max(s.drive,fan)
    second = act>=2
    duet = act and (second or age>13) or f.pad["Reply"].held
    shift = n//8%2
    # The pluck moves the finger in short, unequal steps. Before she
    # answers it stops one space below the button and starts over.
    note = h.note or (h.on and v["attack"]>.24 and abs(h.pitch-v["pitch"])>.16)
    if note:
        v["attack"],v["pitch"] = 0.,h.pitch
        v["count"] += 1
        travel = (0.,.24,.41,.58,.76,.92,1.,.92,.46,.17)
        p = travel[v["count"]%len(travel)]
        v["aim"] = min(2.04,-.74+2.58*p*f.knob["Stride"]+.24*h.pitch)
    if age<.62:
        v["aim"] = 2.24
    if v["attack"]>3:
        v["aim"] = -.74
    v["step"] += (v["aim"]-v["step"])*(1-np.exp(-b/.115))
    if a.note or note:
        v["knock"] += 1
        v["breath"] = 0.
        v["flat"] = (int(6.9*a.pitch)+v["knock"]%3)%7
        if v["flat"]==4:
            v["flat"] = 3 if shift else 5
        v["side"] = (v["knock"]+shift)%2 if duet else 0
    if f.pad["Reply"].held:
        v["side"] = 1
    sing = max(a.level,np.exp(-v["breath"]/.64))
    # Windows above the street, the first lit from inside on the snare.
    # Staggered shutters pull apart, then close from opposite sides.
    i = v["top"]
    r = v["length"][i]
    front = v["z"][i]>.78
    room = (r+.84)*4.15
    j = np.floor(room)
    gap = np.abs(room-j-.5)
    width = (.14+.10*low+.052*fan)*f.knob["Shutters"]
    choice = ((j+shift+n//2)%3==0) | ((v["snap"]<.54)&front) | (fan>0)
    wake = np.where(front,.37+.19*go,.07+.23*go)
    if not act and age>12:
        wake *= np.where(front,.43,.06)
    lamp = (gap<width)*choice*wake
    rgb[i] += lamp[:,None]*c["answer" if second and shift else "tea"]
    split = np.abs(gap-.48*min(1.,v["snap"]*1.74))
    rgb[i] += c["bulb"]*((split<.081)*max(0.,1.-v["snap"])*(.20+.31*go)*np.where(front,1.,.34))[:,None]
    i = v["far"]
    window = (v["y"][i]+.84)*4.15
    blink = (np.abs(window%1-.5)<.18)&((np.floor(window)+n//4)%3!=1)&(np.floor(window)!=4)
    rgb[i] += c["night" if duet else "brick"]*(blink*(.08+.34*go+.18*fan))[:,None]
    # Bass stretches the pools of sodium light. The kick stamps a pair
    # of steps across the pavement and up to the brass corner plate.
    i = v["bottom"]
    r = v["length"][i]
    close = v["z"][i]>.75
    pool = np.cos(8.8*r+.5*np.sin(t*.78)+shift*1.2)>.82-.47*low
    weight = np.where(close,.31+.38*low,.05+.28*go)
    rgb[i] += c["brick"]*(pool*weight)[:,None]
    heel = np.abs(r*(1-2*shift)-.63+v["kick"]*1.92)
    rgb[i] += c["tea"]*((heel<.24)*(.22+.49*go)*np.where(close,1.,.33))[:,None]
    i = v["corner"]
    metal = np.where(v["y"][i]<0,e.thump,e.crack)*go
    rgb[i] += c["tea"]*(metal*(~v["cross"][i])*.41)[:,None]
    rgb[i] += c["answer"]*(v["cross"][i]*fan*.55)[:,None]
    rgb *= s.light*(.2+.8*min(1.,max(0.,s.togo/8)))
    # Two isolated panels. Only one occupant speaks at a time, even
    # during a held note. The torn corner grows across successive verses.
    for side,(i,row,q,y,outer) in enumerate(v["rows"]):
        active = side==v["side"]
        ink = c["answer" if side else "tea"]
        if side and not (duet or fan):
            continue
        calling = (row==v["flat"])*active*sing
        size = (.17+.04*go+.041*fan+.064*calling)*f.knob["Shutters"]
        label = (np.abs(q-.49)<size)&(row!=4)
        level = (.32+.12*go+.24*fan+.25*calling) if not side else (.26+.14*go+.26*fan+.36*calling)
        rgb[i] += ink*(label*level*s.light)[:,None]
        rgb[i] += c["paper"]*(calling*label*.31*s.hero_light)[:,None]
        if not side:
            peel = min(.16,n//32*.026+.066*e.lift)
            pair = ((q>.09)&(q<.39))|((q>.54)&(q<.91-peel))
            if not act and age>12:
                rgb[i] += c["bulb"]*((row==4)*pair*(.6+.18*a.shine)*s.hero_light)[:,None]
            else:
                # The old strip drops away. A single name slips in
                # from the roof, then goes dark behind its closed blind.
                if age<4.5:
                    pos = .24-.94*min(1.,age/1.45)**2
                    slip = .24+.64*max(0.,1.-age/2.4)**2
                    rgb[i] += c["tea"]*((np.abs(y-pos)<.061)*(age<1.46)*.73)[:,None]
                    rgb[i] += c["paper"]*((np.abs(y-slip)<.058)*min(1.,4.5-age)*.88)[:,None]
                rgb[i] += c["paper"]*((row==4)*(np.abs(q-.5)<.139)*outer*.54*s.hero_light)[:,None]
    # The fingertip is distinct from its fading cuff.
    i = v["curb"]
    d = v["step"]-v["walk"]
    pulse = max(.28,h.level,np.exp(-v["attack"]/.51))
    finger = (np.abs(d)<.115)*pulse
    cuff = (d>.17)&(d<.51)
    rgb[i] += (finger[:,None]*c["paper"]+cuff[:,None]*c["night"]*.78)*s.hero_light
    rgb *= min(1.,.2+3.3*f.energy)
