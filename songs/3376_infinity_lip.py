"""A swimmer and its reflection, separated by a line of jade along the front lip
of an infinity pool. Each clear piping note is a stroke and each stroke leaves
two silver creases. The kick rocks the tiled bottom. In the long quiet stretches
the sea and pool become one. At the drops the lip dissolves and the swimmer goes
over, down first one side, then both, under the water and up the other way."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Infinity", "artist":"Matthias Meyer", "bpm":124.0, "seconds":479}
SWATCHES = {"pool":"#00ed92", "sea":"#004da2", "foam":"#dbfff3", "glass":"#15bfb3"}
KNOBS = {"Current":Knob(1.,.3,1.9), "Depth":Knob(1.,.4,1.5)}
PADS = {"Spill":Pad("fire","pool"), "Backstroke":Pad("toggle","foam")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Distance from the middle of the lip, continuing down the posts to the floor.
    crown = (y>0) & (cube.rails | cube.corners)
    front = (z>.76) & (abs(x)<.78)
    roof = np.flatnonzero(crown)
    legs = np.flatnonzero(cube.posts | cube.corners)
    base = np.flatnonzero(cube.rails & (y<0))
    runs = np.where(abs(x)>abs(z), z, x)
    side = abs(x[roof])>abs(z[roof])
    along = np.where(side, (2-z[roof])*np.sign(x[roof]),x[roof])
    lip = np.flatnonzero((z>.76) & (cube.posts | cube.corners | front))
    track = np.where(cube.posts,np.sign(x)*(2-y),np.where(y>0,x,np.sign(x)*4-x))
    return dict(hero=Hero("lead",335,495), score=Score(), roof=roof, u=along, side=side,
                face=z[roof]>.76, edge=y[roof]>.92, far=z[roof]<-.76, leg=legs,
                down=1-y[legs], near=z[legs]>0, bank=np.sign(x[legs]), lane=abs(x[legs])>.92,
                base=base, tile=runs[base], low=z[base]>.76, floor=z[base]>.05,
                track=track[lip], lip=lip, t=0., water=0., swimmer=.0, stroke=0.,
                onset=9., kick=9., slap=9., extra=99., flip=1, fall=0., order=0,
                bass=0., ripples=[], start=0)


def soft(d,w):
    return np.clip(.5+32*(w-np.abs(d)),0,1)


def dye(rgb,i,c,w):
    j = np.flatnonzero(w>.01)
    rgb[i[j]] += w[j,None]*c


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(t=0.,swimmer=0.,fall=0.,order=0,stroke=0.,kick=9.,slap=9.,extra=99.,
                 ripples=[],hero=Hero("lead",335,495),start=0,onset=9.,bass=0.,water=0.)
    h=a["hero"]
    s=a["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop:
        number=s.drops
        if f.track and f.track.phrase:
            number=sum(p.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                       for i,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.13) or number
        a.update(order=number,start=e.beats)
    n=e.beats-a["start"]
    scene,answer,turn = n//32%4, n//8%2, n//16%2
    order=a["order"]
    a["extra"]=0. if f.pad["Spill"].pressed else a["extra"]+b
    age=min(a["extra"],s.since)
    fan=min(1.,max(0.,(10-age)/2))
    # Leave the long, quiet approach to the lip to the swimmer.
    build = bool(f.track and f.track.phrase and f.track.next_phrase and
                 f.track.next_phrase.kind=="chorus" and f.track.phrase.kind!="chorus")
    go=max(s.drive*(.23 if build and s.togo>12 else 1.),fan)
    a["kick"]=0. if e.kick or s.drop else a["kick"]+b
    a["slap"]=0. if e.snap else a["slap"]+b
    a["onset"]=0. if h.note else a["onset"]+b
    a["bass"]+=(e.rumble-a["bass"])*(1-np.exp(-b/.22))
    bass=min(1.,a["bass"])
    a["t"]+=b
    t=a["t"]
    a["water"]+=b*f.knob["Current"]*(.14+.27*go+.19*bass)
    w=a["water"]
    lift=min(1.,max(0.,1-s.togo/16))
    spill=max(fan,min(1.,max(0.,(s.storm-.48)*2.4))*go)
    a["fall"]+=(spill-a["fall"])*(1-np.exp(-b/(.16 if spill else 2.)))
    fall=a["fall"]
    # The swimmer coasts between strokes. The last sixteen beats bring it
    # to one end, where the lip gives way. Later crossings reverse gravity.
    if h.note:
        a["stroke"]+=.25
    pull=a["stroke"]*(1-np.exp(-b/.42))
    a["stroke"]-=pull
    a["swimmer"]+=(b*(.066+.073*go)+pull)*f.knob["Current"]
    if age<.01:
        a["flip"]=(-1 if order in (2,4) else 1)
        a["swimmer"]=0.
        a["ripples"].clear()
    way=-1 if f.pad["Backstroke"].active else 1
    here=(1-abs(a["swimmer"]%4-2))*(1-lift)+lift*(-1 if order%2 else 1)
    if fall>.38 or fan:
        here=a["flip"]*(1+a["swimmer"]*1.66)
    here*=way
    if h.note or age<.01:
        a["ripples"]=a["ripples"][-3:]+[[here,0.]]
    # Surface seen edge on. The ocean strip sits one truss thickness
    # below the lip. At rest they line up exactly, the beat breaks them up.
    i,u=a["roof"],a["u"]
    chop=np.sin((4.3+scene)*u+1.25*w+.45*np.sin(2.3*u-w))
    openwater=(a["face"] | (a["side"] & (abs(u)<1.21+.49*go)))
    line = openwater & (a["edge"] | (chop>.91-.22*bass))
    wet = (1-.84*fall)*(.46+.23*go+.08*h.level)
    dye(rgb,i,c["pool"],line*wet)
    seam = a["far"] & a["edge"]
    dye(rgb,i,c["glass"],seam*(.22+.12*go)*(1-.68*fall))
    # The snare pulls the water apart from the centre, then the hat
    # catches the little ridges on the side rails.
    j=a["slap"]
    crest=soft(abs(u)-(j*2.63),.19+.11*fall)*min(1.,max(0.,(1.25-j)*2))
    dye(rgb,i,c["glass"],crest*(~a["far"])*(.20+.56*go))
    teeth=soft(chop-.91,.12)*a["side"]
    dye(rgb,i,c["glass"],teeth*min(1.,3*e.air)*(.48+.42*answer))
    # Submerged tiles. The bass changes the refractive spacing, the kick
    # sends two hard-edged arcs all the way across the bottom.
    i,v=a["base"],a["tile"]
    k=a["kick"]
    shift=(.35*np.sin(t*.41) if scene in (1,3) else 0.)
    arc=soft(abs(v-shift)-(.05+1.18*k),.18+.09*bass)*max(0.,1-k)*go
    tile=(1.48+.43*turn)*v+.33*np.sin(4*v-w)+w*.35
    glint=soft(tile-np.rint(tile),.065+.085*bass)
    floor=(.065+.19*a["floor"]+.66*a["low"]+.05*fan)
    dye(rgb,i,c["sea"],glint*floor*(.13+.86*go))
    dye(rgb,i,c["pool"],arc*floor*1.3)
    if fan:
        dye(rgb,i,c["glass"],soft(v,.63)*a["low"]*fan*.85)
    # The meniscus rises on both posts. At the break it sheet-flows down
    # in separate lanes, with a rolled silver leading edge. Subsequent
    # spills split, well up from below, cant sideways and finally cross.
    i,d=a["leg"],a["down"]
    bank,near=a["bank"],a["near"]
    y = 2-d if order==3 else d
    if order==5:
        y=np.where(bank>0,d,2-d)
    delay=0. if order in (2,3,5) else (.45 if order==1 else .91)*(bank<0)
    reach=.12+.22*bass+.093*np.sin(.52*t+bank*1.6)
    reach=reach*f.knob["Depth"]*(1-fall)+fall*np.clip((age-delay+.12)*1.26,0,2.15)
    lane=a["lane"]
    ripple=(.88+.32*answer)*y-w+.15*lane+.21*bank*(1 if turn else np.sin(.42*t))
    texture=soft(ripple-np.rint(ripple),.155+.07*fan)
    cover=np.clip((reach-y)*14,0,1)
    weight=(.06+.94*near+.16*fan*(~near))
    dye(rgb,i,c["sea"],cover*(1-texture)*weight*(.06+.47*lane+.16*fan))
    dye(rgb,i,c["pool"],texture*cover*weight*(.51+.31*go+.23*fan))
    dye(rgb,i,c["foam"],soft(y-reach,.062+.08*fan)*weight*(.18+.41*fall))
    # Underwater reflection follows a tide, then separates into droplets.
    shadow=1.55+.32*np.sin(.24*t+bank*(.5+scene))-.32*bass
    dye(rgb,i,c["glass"],soft(d-shadow,.06+.133*bass)*near*(.25+.48*go)*(1-fall))
    rgb *= s.light*(1-.75*lift**2)
    # Keep the swimmer visible against jade by cutting a dark notch.
    i,q=a["lip"],a["track"]
    if order==3 and (fall>.38 or fan):
        q=4-q
    for r in a["ripples"]:
        r[1]+=b
        sep=abs(q-r[0])
        sep=abs(sep-8*np.rint(sep/8))
        dye(rgb,i,c["foam"],soft(sep-.36*r[1],.034)*max(0.,.41-.18*r[1])*s.hero_light)
    a["ripples"]=[r for r in a["ripples"] if r[1]<3]
    gap=q-here
    gap=abs(gap-8*np.rint(gap/8))
    if order in (2,5) and fall>.38:
        gap=np.minimum(gap,abs(q+here-8*np.rint((q+here)/8)))
    surge=max(h.level,np.exp(-a["onset"]/.48))
    rgb[i]*=(1-.94*soft(gap,.27+.09*surge))[:,None]
    dye(rgb,i,c["foam"],soft(gap,.08+.066*surge)*(.84+.38*surge)*s.hero_light)
    rgb*=min(1.,.16+3*f.energy)
