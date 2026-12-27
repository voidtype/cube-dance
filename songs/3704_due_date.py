"""5.23.19. An old return slip, its yellow paper ruled across both front
posts. Bass turns the little rubber date wheels. Sharp notes pick out one
wheel after another, the kick drives the handle and the clap feeds the slip
one line. In the break only tape and fading ink. The stamp jams on 5.23.19
and prints through the book in violet. The next impression fans the pages
apart, the last one bleeds back from the other cover."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "5.23.19", "artist": "Mono/Poly", "bpm": 129.99, "seconds": 210}
SWATCHES = {"paper": "#e2bf78", "glue": "#a57326", "ink": "#7114ff",
            "carbon": "#3a08bb", "type": "#dfcfff"}
KNOBS = {"pressure": Knob(1,.4,1.55), "feed": Knob(1,.45,1.6)}
PADS = {"overdue": Pad("fire","ink"), "jam": Pad("hold","type")}
DATE = np.array([5,2,3,1,9],np.float32)


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    side = cube.rails & (abs(x)>abs(z))
    edge = np.flatnonzero(cube.rails & ~side)
    posts = np.flatnonzero(cube.posts)
    pages = np.flatnonzero(side)
    ends = np.flatnonzero(cube.corners)
    # Five wheels and two narrow stops on each metal bar. The end stops
    # don't move even when the rubber bands between them spin.
    q = (x[edge]+.78)/1.56
    marks = (abs(q-.21)<.023)|(abs(q-.61)<.023)
    u = (q-.044*(q>.21)-.044*(q>.61))*(5/.912)
    cell = np.clip(np.floor(u).astype(int),0,4)
    row = (y[posts]+.79)*5+.19*(abs(x[posts])>.94)+.13*(x[posts]>0)
    idx = np.clip(row.astype(int),0,7)
    frac = row-idx
    digits = (np.where(y[edge]>0,cell,4-cell),cell)
    wheels = [(d,.19+.058*DATE[d],((1+.12*d)*np.sign(y[edge])).astype(np.float32))
              for d in digits]
    return dict(row=idx, frac=frac, rule=(frac<.14)&(abs(z[posts])>.94),
                column=(x[posts]>0).astype(int), wheels=wheels, score=Score(), hero=Hero("lead",310,1210), bass=Hero("bass",48,195),
                edge=edge, digit=u-cell, dot=marks, front=z[edge]>0, upper=y[edge]>0,
                lane=(abs(y[edge])>.94).astype(np.float32), posts=posts, y=y[posts],
                right=x[posts]>0, rear=z[posts]<0, skew=(abs(x[posts])>.94).astype(np.float32),
                paper=abs(z[posts])>.94, pages=pages, d=(.78-z[pages])/1.56,
                top=y[pages]>0, side=x[pages]>0, ends=ends, upper_end=y[ends]>0,
                nearest=z[ends]>0, cross=cube.diagonals[ends], right_end=x[ends]>0,
                ink=np.zeros((2,8),np.float32), line=0, feed=0., hand=0, kick=9., clap=9.,
                note=9., gear=0., speed=0., wheel=2, pitch=.5, clock=0., first=0,
                press=99., edition=0, amount=0.)


def add(rgb,i,tone,value):
    j = np.flatnonzero(value>.012)
    if j.size:
        pixels = i[j]
        amount = value[j].astype(np.float32,copy=False)
        for channel in range(3):
            rgb[pixels,channel] += tone[channel]*amount


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",310,1210), bass=Hero("bass",48,195), kick=9., clap=9.,
                 note=9., gear=0., speed=0., line=0, feed=0., first=0, press=99., edition=0)
        v["ink"].fill(0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    bass = v["bass"].hear(f.audio,e,f.dt,s.span)
    if s.drop or f.pad["overdue"].pressed:
        v.update(press=0., first=e.beats, edition=v["edition"]+1, line=0, feed=0.)
        if s.drop and f.track and f.track.phrase:
            v["edition"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                               for j,p in enumerate(f.track.phrases) if p.time<=f.track.phrase.time)
        v["ink"][:,::2] = .98
    else:
        v["press"] += b
    age = v["press"]
    full = min(1., max(0.,(10-age)*.5))
    go = max(s.drive,full)
    build = np.clip(1-s.togo/8,0.,1.)
    power = (1-.82*build)*s.light
    n = e.beats-v["first"]
    reverse = n//8%2
    mirror = n//16%2
    act = (s.scene+v["edition"])%4
    edition = v["edition"]%3
    v["clock"] += b
    t = v["clock"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["note"] += b
    v["amount"] += (bass.level-v["amount"])*(1-np.exp(-b/.15))
    k,a,low = v["kick"],v["clap"],v["amount"]
    if h.note or (h.on and v["note"]>.24 and abs(h.pitch-v["pitch"])>.19):
        which = min(4,int(h.pitch*5))
        if which==v["wheel"]:
            which = (which+(-1 if reverse else 1))%5
        v.update(note=0., wheel=which, pitch=h.pitch)
    note = max(.72*h.level,np.exp(-v["note"]/.46))
    # Each low syllable advances the number bands. At the slam, fast free
    # spin decelerates to the five digits. The ink stays put for two bars.
    if bass.note:
        v["speed"] += (1.15+.75*bass.pitch)*(-1 if reverse else 1)
    v["speed"] *= np.exp(-b/.32)
    if not f.pad["jam"].held:
        v["gear"] += b*(v["speed"]+(.13+.63*low)*(-1 if reverse else 1))
    gear = v["gear"]
    if age<8 or f.pad["jam"].held:
        gear = 3.5*max(0.,1-age/1.25)**2 if not f.pad["jam"].held else 0.
    # A clap pulls the card through the type. A stamp remains behind at
    # a slight angle and fades, with the previous column on the other side.
    v["ink"] *= np.exp(-b/(7 if go>.4 else 2))
    if e.snap and go>.24:
        v["line"] += 1
        if v["line"]%8==0:
            v["hand"] ^= 1
    if e.kick or s.drop:
        v["ink"][v["hand"],v["line"]%8] = 1.
        if mirror or full:
            v["ink"][1-v["hand"],7-v["line"]%8] = .86
    v["feed"] += (v["line"]-v["feed"])*(1-np.exp(-b*f.knob["feed"]/.13))
    i,y,right = v["posts"],v["y"],v["right"]
    frac = v["frac"]
    history = v["ink"][v["column"],v["row"]]
    depth = np.where(v["rear"],.085+.39*full,1.)
    rule = v["rule"]
    tape = abs(y-.28*np.sin(.54*t+right*2))<.065
    paper = (.44+.2*np.cos(3*y+t*.33))*(.62+.38*go)
    add(rgb,i,c["paper"],rule*paper*power*depth)
    add(rgb,i,c["glue"],tape*v["paper"]*(1-go)*power)
    ink = (frac>.24)&(frac<.56+.18*low)
    add(rgb,i,c["ink"],ink*history*depth*power*(.68+.49*go)*f.knob["pressure"])
    # Handle descends from the top, rebounds to the currently selected row.
    target = (v["feed"]%8+.4)*.195-.78
    target = np.where(right!=bool(v["hand"]),-target,target)
    travel = min(1.,k*4)
    head = .8+(target-.8)*travel**2+.16*np.sin(min(1.,max(0,k-.25)*4)*np.pi)
    strike = abs(y-head)
    hammer = (strike<.14+.09*low)*(.34+.66*max(0.,1-k))
    # The first strike leaves one continuous crooked violet stripe through
    # the margins. Later strikes split it and work in from both ends.
    if age<8:
        travel = min(1.,(age%2)*1.42)
        height = .68-1.36*travel
        if edition==2:
            height = np.where(right,-height,height)
        if edition==0:
            height = abs(height)
        gap = abs((abs(y) if edition==0 else y)-height-.06*v["skew"])
        block = (gap<.245)*np.where(v["rear"],.07,1.)
        add(rgb,i,c["ink"],block*1.15)
        add(rgb,i,c["type"],block*(gap<.07)*.76)
    add(rgb,i,c["ink"],hammer*depth*power*(.38+.78*go))
    add(rgb,i,c["type"],(strike<.057)*depth*power*go*max(0.,1-k))
    # Carriage and springs on the crossed braces.
    i = v["ends"]
    spring = v["cross"] & (v["upper_end"]==(k<.28))
    click = (~v["cross"]) & (v["right_end"]==bool(v["hand"]))
    near = np.where(v["nearest"],1.,.1+.57*full)
    add(rgb,i,c["carbon"],spring*near*power*(.28+.56*low)*go)
    add(rgb,i,c["ink"],click*near*power*go*max(0.,1-1.7*a))
    # The date on the top rail. On the bottom rail the ink comes off the
    # type backwards. The longest stroke is the 9, the shortest the 1.
    i,u = v["edge"],v["digit"]
    top,front = v["upper"],v["front"]
    digit,size,rate = v["wheels"][mirror]
    shift = gear*rate
    pos = (u+shift+.10*v["lane"]*(1-full))%1-.5
    printed = (abs(pos)<.5*size)&~v["dot"]
    depth = np.where(front,1.,.06+.54*full*top)
    wet = np.where(top,.65+.26*low,.35+.56*go)
    # In the verses the carriage runs between the two rails, leaving
    # the new line in ink only after the head has passed.
    if age>=8:
        along = np.where(reverse,4-digit,digit)
        count = (n%8) if act!=2 else (7-n%8)
        show = along<=count
        if mirror:
            show = abs(digit-2)<=count*.5
        printed &= np.where(top,show | (act==0),~show | (act==3))
    add(rgb,i,c["paper"],printed*top*depth*power*wet*(1-.66*full))
    add(rgb,i,c["ink"],printed*depth*power*wet*(~top | (full>.1))*(.54+.67*go))
    add(rgb,i,c["type"],v["dot"]*depth*power*(.4+.48*full))
    # The selected wheel snaps into focus on each pitched attack.
    chosen = (digit==v["wheel"])&front&~v["dot"]
    add(rgb,i,c["type"],chosen*note*s.hero_light*np.where(top,1.,.52))
    # Fanned pages on the four depth rails. A snare flicks the corners,
    # bass curls the leaves and hats pick out their pale edges.
    i,d = v["pages"],v["d"]
    page = np.where(v["side"],1.,-1.)
    flex = d+.11*low*page*(1-d)+.065*np.sin(1.57*t+page)
    ridge = abs(flex*5-np.rint(flex*5))
    clap = abs(d-a*1.65)<.195
    hat = max(0.,1-abs(f.audio.beat-.5)*5)*min(1.,4*e.air)
    add(rgb,i,c["ink"],clap*power*go*(.5+.48*(v["top"]==bool(reverse))))
    add(rgb,i,c["paper"],(ridge<.084)*power*hat)
    add(rgb,i,c["carbon"],(ridge<.135)*(v["side"]==bool(act%2))*power*go*low)
    if full:
        delay = d
        if edition==2:
            delay = d*(1+.44*page)
        elif edition==0:
            delay = np.minimum(d,1-d)*2
        edge = (age%4)*.51-delay
        bands = (abs(d*5-np.rint(d*5))<.204)
        add(rgb,i,c["ink"],(edge>0)*bands*full*f.knob["pressure"])
        add(rgb,i,c["type"],(abs(edge)<.095)*full)
    rgb *= min(1.,.21+3*f.energy)
