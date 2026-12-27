"""Ayo! A white hood paces below the flats. Each call climbs a front post and wakes
a wrong window. The bass rattles the kerb, boots split the paving and a snare
bangs the sash overhead. When the right light comes on, a rolled sock full of keys
falls two storeys at a time, bounces and wakes the block. Next time he throws it
back across the roof. On the last drop the neighbours all throw theirs too."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Ayo Ft. Redders (Ivy Lab Remix)", "artist": "Sam Binga", "bpm": 84.9, "seconds": 291}
SWATCHES = {"lamp": "#ffa609", "tv": "#00b699", "hood": "#fff3d4",
            "sock": "#ff1103", "key": "#d4ffff", "stone": "#46586e"}
KNOBS = {"gravity": Knob(1., .48, 2.), "windows": Knob(1., .35, 1.65)}
PADS = {"chuck": Pad("fire", "sock"), "wake": Pad("hold", "lamp")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    p = np.flatnonzero(cube.posts)
    floor = np.flatnonzero(cube.rails & (y<0))
    roof = np.flatnonzero(cube.rails & (y>0))
    # Four sashes per post. Each has a sill, two panes, and a black crossbar.
    side = (x>0).astype(int)+2*(z<0)
    storey = np.clip((y[p]+.84)*4/1.68,0.,3.999)
    flat = side[p]*4+storey.astype(int)
    pane = storey%1
    along = np.where(np.abs(x)<np.abs(z),x,z)
    flags = along[floor]*3.3
    return dict(hero=Hero("voice",295,940), score=Score(), x=x,y=y,z=z, p=p,
                flat=flat, side=side, pane=pane, floor=floor, roof=roof, along=along,
                paving=(np.abs(flags-np.rint(flags))<.395), lamp=np.zeros(16,np.float32),
                glass=((np.arange(16)*7//3)%2==0), level=0., hand=0, step=0.,
                sock=90., mode=0, calls=[], feet=0., aim=0., kick=8., snap=8.,
                start=0, door=1, crack=99., foot=0.,  time=0.,
                jamb=np.flatnonzero(cube.corners), diag=cube.diagonals,
                walls=[np.flatnonzero((side==j)&(cube.posts|cube.corners)) for j in range(4)])


def draw(rgb, i, colour, amount):
    j = np.flatnonzero(amount>.012)
    rgb[i[j]] += colour*amount[j,None]


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice",295,940), sock=90., calls=[], kick=8., snap=8.,
                  crack=99., level=0.,  start=0, time=0., feet=0., aim=0.)
        st["lamp"][:] = 0.
    h=st["hero"]
    s=st["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop:
        st.update(start=e.beats, mode=(s.drops-1)%3, door=s.drops%2)
    n=e.beats-st["start"]
    block=(n//8)%4
    act=(n//32+s.drops)%3
    big=min(1.,max(0.,(12-s.since)/4))
    go=max(s.drive,big)
    st["time"]+=b
    st["level"]+=(e.rumble-st["level"])*(1-np.exp(-b/.14))
    sub=st["level"]
    st["kick"]=0. if e.kick or s.drop else st["kick"]+b
    st["snap"]=0. if e.snap else st["snap"]+b
    k,snap=st["kick"],st["snap"]
    if e.kick:
        st["foot"]=st["feet"]
        st["step"]+=1
    if e.snap:
        st["hand"]=1-st["hand"]
    st["crack"]+=b
    # The second throw goes back up, crosses the lintel, then falls on the other side.
    if s.drop or f.pad["chuck"].pressed or (s.drops and e.snap and st["sock"]>7 and go>.55 and n%8 in (0,1)):
        st["sock"]=0.
        if not s.drop:
            st.update(door=1-st["door"],mode=(act+block)%3)
    st["sock"]+=b*f.knob["gravity"]
    age,door,mode=st["sock"],st["door"],st["mode"]
    fly=age-(2. if mode==1 else 0.)
    if fly-b*f.knob["gravity"] < 2 <= fly:
        st.update(crack=0.,foot=.87*(door*2-1))
        st["lamp"][:]=1.
    wake=max(big*(.43 if fly<2 else .8), min(1.,max(0.,3-st["crack"])),float(f.pad["wake"].held))
    x,y,z=st["x"],st["y"],st["z"]
    # Every syllable has a destination. Its answer stays lit after the shout is gone.
    if h.note:
        floor=min(3,int(h.pitch*4))
        side=st["hand"] if block in (1,3) else len(st["calls"])%2
        if st["calls"]:
            side=1-st["calls"][-1][0]
        st["calls"]=st["calls"][-3:]+[[side,floor,0.]]
        st["aim"]=(2*side-1)*(.24+.44*h.pitch)
    st["feet"]+=(st["aim"]-st["feet"])*(1-np.exp(-b/.55))
    lamp=st["lamp"]
    lamp*=np.exp(-b/(1.15+1.5*go))
    if e.beat and go>.38:
        # The two sides take turns answering. Later a whole floor gets up together.
        row=(n if block<2 else 3-n)%4
        lamp[4*(n%2)+row]=1
        lamp[4*(1-n%2)+(row+2)%4]=.83
        lamp[8+4*(n//2%2)+(3-row)]=.48
        if act==2:
            lamp[row::4]=1.
    for call in st["calls"]:
        call[2]+=b
        if call[2]>.54:
            lamp[4*call[0]+call[1]]=1.
    st["calls"]=[call for call in st["calls"] if call[2]<.84]
    i=st["p"]
    u,flat=st["pane"],st["flat"]
    lit=np.maximum(lamp[flat],wake) * np.where(z[i]>0,1.,.18+.31*wake)
    lit=np.maximum(lit,(flat==11)*.64)
    # Kick jolts the blinds. Slamming a sash exposes the bright underside.
    blind=.70+.10*e.thump-.28*e.crack*(st["side"][i]==st["hand"])
    panes=(u>.09)&(u<blind)&(abs(u-.45)>.043)
    glow=panes*lit*f.knob["windows"]*(.72+.16*sub)
    amber=st["glass"][flat] ^ bool(block//2)
    draw(rgb,i,c["lamp"],glow*amber)
    draw(rgb,i,c["tv"],glow*~amber)
    draw(rgb,i,c["stone"],(abs(u-.08)<.039)*(.63+.35*go)*(z[i]>0))
    # Pavement in broken slabs. The kick cracks out from the foot that came down.
    i=st["floor"]
    u=st["along"][i]
    ground=st["paving"]
    r=np.hypot(x[i]-st["foot"],z[i]-1)
    heave=(np.abs(u+.29*np.sin(st["time"]*2))<.15+.76*sub)
    draw(rgb,i,c["tv"],ground*heave*(.20+.42*go)*(z[i]>-.46))
    draw(rgb,i,c["stone"],ground*(z[i]>.8)*(y[i]<-.92)*.55)
    for elapsed,tone,speed in ((k,c["lamp"],3.1),(st["crack"],c["key"],2.2)):
        if elapsed<1.6:
            gap=speed*elapsed-r
            impact=np.clip((.47-np.abs(gap))*15,0,1)*min(1.,1.6-elapsed)
            draw(rgb,i,tone,impact*(.38+.35*go))
    # Snare bangs a sash up, hats rattle a line of small hooks behind it.
    i=st["roof"]
    u=st["along"][i]*(2*st["hand"]-1)
    bang=(np.abs(u-.85+min(1.72,snap*3.7))<.41)*max(0.,1-1.4*snap)
    draw(rgb,i,c["lamp"],bang*(.47+.32*go)*(z[i]>-.35))
    draw(rgb,i,c["tv"],(np.abs(u*3-np.rint(u*3))<.13)*(.29+.7*e.air)*(.28+.72*go)*(z[i]>.05))
    i=st["jamb"]
    lit=((st["side"][i]==door)|(mode==2))&(y[i]>0)
    draw(rgb,i,c["lamp"],lit*(age<3)*(.4+.5*e.crack))
    draw(rgb,i,c["tv"],st["diag"][i]*(y[i]<0)*(z[i]>0)*go*(.36+.38*sub))
    rgb*=s.light*(.19+.81*min(1.,max(0.,s.togo/8)))
    # Chalk hood with a cut-out face, leaning back before each shout.
    i=st["floor"]
    gap=x[i]-st["feet"]-.08*np.sin(st["step"]*np.pi/2)
    hood=(abs(gap)<.14+.08*h.level)&(z[i]>.81)
    rgb[i[hood]]=c["hood"]*s.hero_light
    rgb[i[hood & (abs(gap)<.055) & (y[i]>-.91)]]=0
    for side,row,t in st["calls"]:
        i=st["walls"][side]
        height=-.91+min(1.,t/.55)*(.28+.42*row)
        g=height-y[i]
        bracket=((g>-.07)&(g<.075))|((g>.075)&(g<.38)&(z[i]>.94))
        draw(rgb,i,c["key"],bracket*min(.8,(.84-t)*4)*s.hero_light)
    # Sock, heel and three cold teeth. The loose keys lag on the way down.
    if age<4.9:
        if -1<fly<0:
            i=st["roof"]
            d=x[i]-(door*2-1)*(1+2*fly)
            draw(rgb,i,c["sock"],(abs(d)<.24)*(z[i]>.8)*1.3)
        for side,delay in ([(door,0.),(1-door,.59),(door+2,.32)] if mode==2 else [(door,0.)]):
            t=fly-delay
            if t<0 and not (-2<=t<=-1 and mode==1):
                continue
            if t<0:
                side=1-side
                height=1-2*(t+1)**2
            elif t<2:
                height=.98-1.96*(t/2)**2
            else:
                height=-.98+.53*abs(np.sin((t-2)*4.8))*np.exp(-1.65*(t-2))
            i=st["walls"][side]
            d=y[i]-height
            rgb[i[(d>-.38)&(d<.63)]]*=.05
            hot=abs(d)<.245
            rgb[i[hot]]=c["sock"]*1.05
            draw(rgb,i,c["hood"],hot*(abs(d-.16*np.cos(t*8))<.054)*.87)
            teeth=(d>.23)&(d<.59)&(np.sin(51*d-8*t)>.06)
            draw(rgb,i,c["key"],teeth*1.05)
    if 0 <= s.togo < .38:
        # Sash lifts just before the first kick clears the deck.
        i=st["jamb"]
        draw(rgb,i,c["lamp"],(y[i]>0)*(z[i]>0)*(st["side"][i]==(s.drops+1)%2)*(1-s.togo/.38))
    np.minimum(rgb, 1., out=rgb)
    rgb*=min(.93,.18+f.energy*3)
