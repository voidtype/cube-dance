"""The hull is listing. Three watertight doors hang one behind the next.
Each high metallic note throws the red lamp across the foremost door.
Kick drums drive it down its guides, the bass banks up the green sea and
the snare shears rivets off its hinges. The last seal sticks just short
of the deck at the drop. A white blade jets through, then splits, climbs
the guides and comes back over the roof when the ship rolls."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Exigence","artist":"KOAN Sound","bpm":172.0,"seconds":296}
SWATCHES = {"sea":"#00be94","foam":"#cafff3","iron":"#7386a1","lamp":"#ff1803","hot":"#ffb49a"}
KNOBS = {"list":Knob(1,0,1.8),"pressure":Knob(1,.4,1.6)}
PADS = {"jam":Pad("fire","foam"),"siren":Pad("hold","lamp")}


def setup(cube):
    x,y,z = cube.xyz.T/1.3
    # Each pair of rails is unfolded from the centre of the forward door.
    rims = []
    for high in (False,True):
        i = np.flatnonzero(cube.rails & (cube.top==high))
        side = abs(x[i])>abs(z[i])
        u = np.where(side,(2-z[i])*np.sign(x[i]),np.where(z[i]>0,x[i],4-x[i]))
        ribs = np.minimum(abs(u),abs(4-u))
        steel = (abs(ribs-.49)<.38)&(z[i]>0)
        lash = (abs(abs(u)-1.58)<.16)|(abs(abs(u)-2.43)<.13)
        rims.append((i,u.astype('f'),steel,lash,x[i],z[i],side))
    i = np.flatnonzero(cube.posts)
    j = np.flatnonzero(cube.corners & (z>0))
    return dict(score=Score(), lead=Hero("lead",310,770), rims=rims,
                posts=(i,cube.xyz01[i,1],np.sign(x[i]),z[i]>0,abs(x[i])>abs(z[i])),
                corners=(j,x[j]>0,y[j]>0,cube.diagonals[j]),
                clock=0.,slam=9.,weld=9.,breach=99.,wave=0.,heel=0.,start=0,
                last=.5,lens=0.,target=0.,hit=9.,side=1,hinge=-1,weight=0.)


def add(rgb,i,tone,a):
    active = np.flatnonzero(a>.008)
    loc = i[active]
    power = a[active]
    for k in range(3):
        rgb[loc,k] += tone[k]*power


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(lead=Hero("lead",310,770),slam=9.,weld=9.,hit=9.,breach=99.,
                 target=0.,lens=0.,weight=0.,start=0)
    h = v["lead"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    for k in ("clock","slam","weld","breach","hit"):
        v[k] += b
    if s.drop or f.pad["jam"].pressed:
        v.update(breach=0.,start=e.beats,slam=0.,weld=0.)
    if e.kick:
        v["slam"] = 0.
        v["side"] *= -1
    if e.snap:
        v["weld"] = 0.
        v["hinge"] *= -1
    if h.note or (h.on and abs(v["last"]-h.pitch)>.19 and v["hit"]>.3):
        v["last"] = h.pitch
        v["target"] = (1 if v["target"]<=0 else -1)*(.22+.72*h.pitch)
        v["hit"] = 0.
    n = e.beats-v["start"]
    act = s.scene%4
    t,kick,snap,age = v["clock"],v["slam"],v["weld"],v["breach"]
    split = n//8%2
    surge = min(1.,max(0.,(12-age)/4))
    go = max(surge,s.drive)
    v["weight"] += (e.rumble-v["weight"])*(1-np.exp(-b/.21))
    bass = v["weight"]
    v["wave"] += b*(.33+1.65*go*bass)
    v["heel"] += b*(.36+.55*go)
    roll = .135*np.sin(v["heel"])*f.knob["list"]
    flash = max(np.exp(-v["hit"]/.48),h.level*.77,float(f.pad["siren"].held))
    v["lens"] += (v["target"]-v["lens"])*(1-np.exp(-b/.11))
    spot = v["lens"]+.17*np.sin(1.2*t)
    if f.pad["siren"].held:
        spot = .85*np.sin(3*t)
    jam = surge or (s.drops and act==1 and n%8<3 and go>.5)
    inverted = s.drops and (act==2 or act==3 and split) and go>.6 and not surge
    # The leading plate falls under gravity, rebounds once and winds
    # back slowly. A broken guide lets the two ends fall out of step.
    i,y,x,front,outside = v["posts"]
    if inverted:
        y = 1-y
    delay = .19*(~front)+.22*(x==v["side"])*split
    phase = np.maximum(0,kick-delay)
    close = np.minimum(1.,(phase*2.25)**2)*np.clip(1.45-phase*.94,0,1)
    if jam:
        close = .95+.044*e.thump
    gate = .83-(.44+.32*go)*close
    mask = np.where(front,1.,.11*go+.25*surge).astype("f")
    above = y-gate
    # A heavy bar with a dark gasket and two narrow guide rails.
    bar = (above>=0)&(above<.13+.055*go)
    rail = (above>.185)&outside&(above<.49)&(front | (surge>.5))
    add(rgb,i,c["iron"],mask*(bar*(.59+.39*e.thump)+rail*.34))
    # Pressure piles on the side catching the kick. Foam traces only
    # the surface. At the jam the jet punches through and runs upwards.
    rise = .10+roll*x+.095*np.sin(v["wave"]+1.9*x)
    rise += go*(.22*bass+.20*(x==v["side"])*e.thump)*f.knob["pressure"]
    if jam:
        rise += .36*min(age/3,1)
    wet = rise-y
    body = np.clip(wet*13,0,1)*np.clip((.30-wet)*8,0,1)
    add(rgb,i,c["sea"],mask*body*(.48+.47*bass))
    lip = (abs(wet)<.044+.03*surge)*(.20+.26*go)
    shard = (abs(y-(.96-snap*1.17))<.13)*(x==v["hinge"])*max(0.,1-snap)
    add(rgb,i,c["foam"],mask*(lip+.76*shard*go))
    if jam:
        jet = (abs(y-.12-.78*(age%2)/2)<.084)*front
        add(rgb,i,c["foam"],jet*.85)
    # Roof and floor. The kick passes through the three door slots in
    # sequence. A snare tears a strip of red down the chosen hinge.
    floor,roof = v["rims"][::(-1 if inverted else 1)]
    j,u,slab,ribs,xx,zz,side = roof
    latch = np.clip(1-abs(1-zz-2*kick)*1.3,0,1)
    plate = slab*(.20+.24*go)*(1-.78*e.thump)+ribs*(.11+.61*latch*go)
    add(rgb,j,c["iron"],plate)
    scrape = abs(u*v["hinge"]-.76-2.14*snap)<.42
    add(rgb,j,c["lamp"],scrape*max(0.,1-snap)*(.53+.47*go))
    l,d,_,_,a,z,flank = floor
    across = d if not split else abs(d)
    wave = np.sin(3.3*d+v["wave"]+roll*6)+.55*np.sin(6*d-v["wave"]*1.4)
    water = np.clip((wave-.06+go*.23)*4,0,1)
    rush = abs(abs(d)-kick*2.8)<.36+.16*bass
    power = np.where(z>.6,1.,.11+.23*go+.25*surge).astype("f")
    add(rgb,l,c["sea"],water*power*(.49+.38*bass))
    add(rgb,l,c["sea"],rush*power*go*max(0.,1-kick*.83)*.75)
    # The later, louder passage has lost the door on one side. Each
    # backbeat forces the red light down the whole exposed guide.
    if s.drops and act in (2,3) and go>.5:
        tear = (front & (x==v["hinge"]) & outside & (y>max(.1,1-2.8*snap)))
        add(rgb,i,c["lamp"],tear*max(0.,1.1-snap)*.86)
    if jam:
        edge = abs(across-(0 if age<1 else 1.78*np.sin((age-1)*1.56)))
        blade = (edge<1.03+.18*bass)*(.89-.29*min(1.,age/1.1))
        add(rgb,l,c["foam"],blade)
    # Only the hinge that failed burns red. Lower crosses mark contact.
    m,right,up,wire = v["corners"]
    caught = right==(v["hinge"]>0)
    add(rgb,m,c["lamp"],up*caught*(wire | (snap<.36))*(.24+.71*e.crack))
    add(rgb,m,c["sea"],(~up)*(wire | (surge>.2))*(.35+.52*e.thump))
    rgb *= s.light*(.14+.86*np.clip(s.togo/8,0,1))
    # Each pitched attack swings the lamp. Its reflection breaks off
    # on the opposite side of the listing water.
    lens = abs(u-spot)
    beacon = np.clip((.26+.22*flash-lens)*9,0,1)
    add(rgb,j,c["lamp"],beacon*(.56+.56*flash)*s.hero_light)
    add(rgb,j,c["hot"],(lens<.12)*flash*s.hero_light*.75)
    glint = (abs(d+spot+roll)<.22)&(wave>-.34)
    add(rgb,l,c["lamp"],glint*flash*.61*s.hero_light)
    rgb *= min(1.,.17+3*f.energy)
