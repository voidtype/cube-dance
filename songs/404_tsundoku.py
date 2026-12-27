"""Tsundoku. Unread books land flat on four increasingly crooked piles.
The melody picks out a gilt title, with a raspberry bookmark dangling from
it. The kick bumps the bottom book sideways, the snare shakes loose a leaf
and bass makes the stacks buckle. At the drop they topple into a great
open book with pages riffling from hand to hand. Next time it opens overhead."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "03. Sili - Tsundoku", "artist": "", "bpm": 172.0, "seconds": 196}
SWATCHES = {"indigo":"#4d50e3", "linen":"#00b6bb", "berry":"#eb2668", "gold":"#ffbf4c", "page":"#fff6df"}
KNOBS = {"Wobble": Knob(1.,0.,1.8), "Fan width": Knob(1.,.5,1.45)}
PADS = {"Topple": Pad("fire","page"), "Bookmark": Pad("hold","berry")}


def setup(cube):
    x,y,z=(cube.xyz.astype(np.float32)/1.30).T
    p=np.flatnonzero(cube.posts)
    r=np.flatnonzero(cube.rails)
    corner=np.flatnonzero(cube.corners)
    depth=abs(x[r])>abs(z[r])
    shelf=np.where(depth,z[r],x[r])
    column=(x[p]>0).astype(int)+2*(z[p]<0)
    # Every book has its own thickness, lean and cover, fixed until it falls.
    sizes=np.array([.128,.089,.148,.101,.114,.133,.092,.135,.111],np.float32)
    breaks=np.stack([np.cumsum(np.roll(sizes,j)) for j in (0,3,7,5)])
    outer=np.abs(x[p])+np.abs(z[p])
    return dict(score=Score(),hero=Hero("lead",395,1250), x=x,y=y,z=z, posts=p,rails=r,
                edge=corner,diag=cube.diagonals,depth=depth,along=shelf, col=column,
                up=(y[p]+1)*.5, lane=(outer-1.82)*4, cuts=breaks,
                binding=np.array([[0,1,2,1,0,2,0,1,0],[1,0,1,2,1,0,2,1,2],
                                  [2,0,2,1,0,1,2,0,1],[0,1,0,2,1,0,1,2,0]]),
                count=np.array([2,1,1,1]), time=0., beat=0., fall=8., stack=0, age=99.,
                kick=9., snap=9., low=0., note=9., pitch=.4, pick=0, way=1, start=0,
                chorus=False, tilt=0., leaves=[], flip=0, turn=1, bars=0)


def ink(rgb,i,col,w):
    j=np.flatnonzero(w>.009)
    if not j.size:
        return
    value=w[j].astype(np.float32,copy=False)
    targets=i[j]
    for k in range(3):
        rgb[targets,k]+=col[k]*value


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",395,1250), beat=0.,fall=8.,age=99.,kick=9.,snap=9.,
                 low=0.,note=9.,start=0,leaves=[],flip=0,bars=0,chorus=False,tilt=0.)
        v["count"][:]=[2,1,1,1]
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["time"]+=b
    v["beat"] = 0. if e.beat else v["beat"]+b
    v["fall"]+=b
    v["age"]+=b
    v["note"]+=b
    # The quieter refrain can start a beat before the drum detector.
    # Count refrain entries on the deck too, so a cue into the second
    # stack still opens the book upside down.
    song=f.track if f.track and f.track.phrase else None
    chorus=bool(song and song.phrase.kind=="chorus")
    entry=chorus and not v["chorus"] and f.energy>.08
    v["chorus"]=chorus
    drop=(s.drop or entry) and v["age"]>12
    v["kick"]=0. if e.kick or drop else v["kick"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    if drop or f.pad["Topple"].pressed:
        v.update(age=0.,start=e.beats,flip=v["flip"]+1,leaves=[],fall=8.)
        if drop and song:
            v["flip"]=max(1,sum(p.kind=="chorus" and (not j or song.phrases[j-1].kind!="chorus")
                                for j,p in enumerate(song.phrases) if p.time<=(song.elapsed or 0)+.15))
        v["count"][:]=[7,7,4,4]
    t,k,a,age=v["time"],v["kick"],v["snap"],v["age"]
    n=e.beats-v["start"]
    back=n//8%2
    invert=v["flip"]%2==0 and v["flip"]>0
    spread=min(1.,max(0.,(11-age)/3))
    go=max(s.drive,spread)
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.11))
    low=v["low"]
    count=v["count"]
    if e.beat and n%4==0 and age>=8:
        if age<12:
            count[:]=[3,3,1,1]
        slot=(0,1,2,0,1,3,1,0)[v["bars"]%8]
        v.update(stack=slot,fall=0.,bars=v["bars"]+1)
        count[slot] = count[slot]+1 if count[slot]<7 else 2
    new=h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["note"]>.26)
    if new and not f.pad["Bookmark"].held:
        v.update(note=0.,pitch=h.pitch,pick=1-v["pick"])
    if e.snap:
        v["turn"]*=-1
    # A fresh leaf tears loose on every backbeat. When both covers
    # come down, a whole signature of leaves comes out of the gutter.
    if drop or f.pad["Topple"].pressed or e.snap or (spread and e.beat):
        v["leaves"]=v["leaves"][-3:]+[[0.,v["turn"],bool(spread)]]
    voice=max(.84*h.level,np.exp(-v["note"]/.56),float(f.pad["Bookmark"].held))
    # Four piles. Look up the actual book at each LED after bending the pile.
    p=v["posts"]
    col=v["col"]
    y=1-v["up"] if invert else v["up"]
    lane=v["lane"]
    front=col<2
    depth=np.where(front,1.,.33*go*(col==2+back))
    v["tilt"]+=(low*v["turn"]-v["tilt"])*(1-np.exp(-b/.39))
    sway=.022*np.sin(t*.86+col*2.1)+.048*v["tilt"]+.055*np.exp(-a*3)*np.sign(v["x"][p])
    bend=sway*y*lane*f.knob["Wobble"]
    shove=np.sin(8*k)*np.exp(-k*3)*go
    crush=min(1.,age/2)*spread
    u=(y-.082-.093*shove+bend)/(1-.72*crush)
    book=np.zeros(p.size,int)
    for cut in v["cuts"].T:
        book+=u>cut[col]
    book=np.minimum(book,8)
    bottom=np.where(book==0,0.,v["cuts"][col,book-1])
    top=v["cuts"][col,book]
    local=(u-bottom)/(top-bottom)
    cover=v["binding"][col,book]
    active=(book<count[col]) & (local>.03) & (local<.84)
    landing=v["fall"]<1.55
    if landing:
        active &= ~((col==v["stack"]) & (book==count[col]-1))
    cloth=np.stack([c["indigo"],c["linen"],c["berry"]])
    power=active*depth*(.51+.32*go+.16*low)*(1-.38*spread)
    rgb[p]=cloth[cover]*power.astype(np.float32)[:,None]
    raised=(local>.62) & (local<.72)
    ink(rgb,p,c["gold"],raised*power*.77)
    if landing:
        slot=v["stack"]
        fall=min(1.,v["fall"]/1.55)
        dest=.082+v["cuts"][slot,count[slot]-1]-.065
        d=y-(.95+(dest-.95)*fall**2)-lane*.05*(1-fall)
        ink(rgb,p,cloth[v["binding"][slot,count[slot]-1]],(col==slot)*(abs(d)<.056)*.92)
        ink(rgb,p,c["page"],(col==slot)*(abs(d+.038)<.012)*.9)
    # Two facing pages hinge at the middle, always presenting the
    # thin paper edge to the crowd. Unequal rates make a folding fan.
    r=v["rails"]
    floor=(v["y"][r]>0)==invert
    x=v["along"]
    side=v["depth"]
    near=v["z"][r]>0
    reach=np.where(near,1.,.36*go*side)
    press=abs(x)+.08*np.sign(x)*v["tilt"]
    width=.26+.46*low+.2*go
    bookend=(press<width) & (press>.06) & floor
    ink(rgb,r,c["indigo"],bookend*reach*(.55+.42*go))
    seam=abs(press-width)<.053
    ink(rgb,r,c["berry"],seam*floor*reach*.93)
    foot=abs(press-.87*max(0.,1-k*1.6))<.23
    ink(rgb,r,c["linen"],foot*floor*reach*go*max(0.,1-k))
    if spread:
        # The first page opens in two halves from the spine.
        crease=abs(press-.82*min(1.,age*.82))
        ink(rgb,r,c["page"],(~floor & near & ~side)*(crease<.19)*max(0.,1.2-.64*age))
        ink(rgb,r,c["berry"],floor*(~side | near)*reach*spread*(press<.84))
        spill=abs(y-.77+.61*min(1.,age/2))<.16
        ink(rgb,p,c["linen"],spill*spread*depth*.83)
    for leaf in v["leaves"]:
        leaf[0]+=b
        progress,way,full=leaf
        if progress>1.75:
            continue
        w=way*(-1 if back else 1)
        arc=1.08*np.cos(progress*2.12)
        offset=x*w-arc
        gaps=np.abs(offset-.048*np.sign(v["y"][r])-.13*side)
        fan=abs(gaps-.17)<.047*f.knob["Fan width"]
        face=(~floor | full) & (near | side)
        amount=max(0.,min(1.,(1.75-progress)*3))*(.34+.56*go)
        ink(rgb,r,c["page"],face*((gaps<.08) | fan)*amount)
        if full or n//16%2:
            sweep=abs(y-(1.-progress*.69)-.19*w*v["x"][p])
            ink(rgb,p,c["page"],(sweep<.069)*depth*amount)
    v["leaves"]=[leaf for leaf in v["leaves"] if leaf[0]<1.75]
    i=v["edge"]
    base=(v["y"][i]>0)==invert
    hinge=(v["x"][i]>0)==bool(back)
    ink(rgb,i,c["indigo"],base*(v["z"][i]>0)*(.41+.53*low))
    ink(rgb,i,c["linen"],(~base)*hinge*v["diag"][i]*go*(.38+.53*e.crack))
    ink(rgb,i,c["page"],(~base)*~v["diag"][i]*(v["z"][i]>0)*spread*.74)
    rgb*=max(spread,s.light*min(1.,.13+.105*s.togo))*(1-.19*voice)
    # Gilt title on the chosen spine. As the pile tips, the bookmark
    # flips to the other side and hangs free above the open book.
    chosen=v["pick"]
    j=min(count[chosen]-1,int(v["pitch"]*count[chosen]))
    target=.025+v["cuts"][chosen,j]
    target=target*(1-crush)+crush*(.46+.31*v["pitch"])
    mark=(col==chosen)
    tag=(y<target) & (y>target-.33) & (lane>.35)
    ink(rgb,p,c["berry"],tag*mark*.86*s.hero_light)
    ink(rgb,p,c["gold"],(abs(y-target)<.063)*mark*(.55+.72*voice)*s.hero_light)
    ink(rgb,p,c["page"],(abs(y-target)<.023)*mark*voice*s.hero_light)
    rgb*=min(1.,.15+4*f.energy)
