"""One Night at a mahjong table. Ivory faces turn towards a small lamp.
Two tiles at a time leave the jade walls and climb the front posts into a hand.
At the drop all four walls fall flat. Eight palms wash the tiles in circles
before the hands stand up again. Next time the wash runs up onto the ceiling
and the lamp goes rose pink as the sun comes up."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"One Night","artist":"Soulji","bpm":124.0,"seconds":257}
SWATCHES = {"felt":"#016454","jade":"#00da88","ivory":"#ffe9aa",
            "lamp":"#ffab35","dawn":"#ff657c","pip":"#fffce6"}
KNOBS = {"shuffle":Knob(1.,.28,2.),"tiles":Knob(1.,.65,1.24)}
PADS = {"wash":Pad("fire","jade"),"pong":Pad("hold","ivory")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    rails = np.flatnonzero(cube.rails)
    a,b = x[rails],z[rails]
    # East, south, west, north, with the dealer at the front.
    seat = np.where(abs(b)>abs(a),np.where(b>0,0,2),np.where(a>0,1,3))
    u = np.choose(seat,(a,-b,-a,b))
    row = np.maximum(abs(a),abs(b))>.94
    post = np.flatnonzero(cube.posts)
    trim = np.flatnonzero(cube.corners)
    return dict(ear=Score(),lead=Hero("lead",350,690),rails=rails,u=u,seat=seat,
                row=row,top=y[rails]>0,post=post,height=y[post],side=x[post]>0,
                near=z[post]>0,rod=(abs(x[post])>.94).astype('f')-(abs(z[post])>.94).astype('f'),
                trim=trim,high=y[trim]>0,face=z[trim]>0,right=x[trim]>0,lace=cube.diagonals[trim],
                **fresh())


def fresh():
    return dict(t=0.,slide=0.,order=0,pick=9.,value=2,low=0.,clap=9.,kick=9.,
                wash=99.,base=0,hand=0,day=False,pitch=.5,wind=0)


def tile(x,half):
    return np.clip(.5+24*(half-abs(x-np.rint(x))),0,1)


def set_lights(rgb,i,col,w):
    j = np.flatnonzero(w>.009)
    rgb[i[j]] += w[j,None]*col


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(**fresh(),lead=Hero("lead",350,690))
    h = st["lead"]
    s = st["ear"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    st["t"] += b
    st["pick"] += b
    st["wash"] += b
    st["kick"] = 0. if e.kick else st["kick"]+b
    st["clap"] = 0. if e.snap else st["clap"]+b
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-b/.14))
    if s.drop or f.pad["wash"].pressed:
        st.update(wash=0.,base=e.beats,slide=0.,kick=0.,hand=0)
        if s.drop:
            st["day"] = s.drops>1
            if f.track and f.track.phrase:
                st["day"] = any(p.kind=="chorus" and p.end<f.track.phrase.time for p in f.track.phrases)
    if h.note or (h.on and st["pick"]>.24 and abs(h.pitch-st["pitch"])>.19):
        st.update(pick=0.,value=min(6,int(h.pitch*7)),order=st["order"]+1,pitch=h.pitch)
    if e.kick:
        st["hand"] += 1
    if e.snap:
        st["wind"] = (st["wind"]+1)%4
    t,k,cl,low = st["t"],st["kick"],st["clap"],st["low"]
    n = e.beats-st["base"]
    shift,reverse,act = n//8%2,n//16%2,n//32%3
    age,day = st["wash"],st["day"]
    wash = max(0.,min(1.,(12-age)/4))
    go = max(wash,s.drive)
    dawn = c["dawn"] if day else c["lamp"]
    voice = max(h.level,np.exp(-st["pick"]/.47))
    size = f.knob["tiles"]
    way = (1-2*(reverse^f.reverse))*(not f.freeze)
    st["slide"] += b*way*f.knob["shuffle"]*(.035+.21*low+.34*e.thump+.65*wash)
    slide = st["slide"]
    # A pair disappears from the end of each wall in turn. On the drop
    # two rows on each edge are swept by eight independent hands.
    i,u,seat,top = st["rails"],st["u"],st["seat"],st["top"]
    row = st["row"]
    dealer = seat==0
    reach = ((st["hand"]-seat)%16)//4
    left = (u+.81)*4.85
    q = left if not reverse else 8-left
    held = (q<8-1.65*reach)
    palm = np.sin(3.14*(seat*.5+row*.35)+1.39*t)
    drift = slide*(1-2*row.astype('f'))
    flat = (top==day) if wash else ~top
    # While shuffling, the tile backs replace their faces. The second
    # deal splits the two rows in opposite directions.
    motion = drift+wash*.48*palm
    offset = motion if wash or (go>.5 and act==1) else .55*e.thump*np.sign(u)
    place = q+offset
    cuts = tile(place-.48,.267*size)
    wall = cuts*(held|bool(wash))*flat*(dealer|row|(seat==st["wind"]))
    face = row^bool(shift)
    weight = np.where(dealer,.95,.48+.32*go)
    set_lights(rgb,i,c["jade"],wall*(face|bool(wash))*weight*(.48+.30*low+.19*wash))
    set_lights(rgb,i,c["ivory"],wall*(~face)*weight*(.43+.31*e.thump)*(1-wash))
    # A kick pushes a pair home across the bottom, the clap throws a
    # discard across the opposite row. Hats expose the short engraved pips.
    d = abs(abs(u)-.79*max(0.,1-1.56*k))
    set_lights(rgb,i,dawn,(d<.19)*flat*(dealer|(seat==st["wind"]))*max(0.,1-k)*(.22+.65*go))
    dish = abs(u*(1-2*(st["wind"]%2))-(1.68*min(1.,cl*1.45)-.84))
    set_lights(rgb,i,c["jade"],(dish<.265)*(~flat)*(dealer|(seat==st["wind"]))*max(0.,1-cl)*(.24+.67*go))
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else k%1
    hat = max(0.,1-abs(phase-.5)*5)*min(1.,3*e.air)
    set_lights(rgb,i,c["pip"],tile(left,.078)*top*(~dealer)*hat*.61)
    if wash:
        set_lights(rgb,i,dawn,(~flat)*(dealer|(seat==st["wind"]))*tile(q-motion,.19)*wash*.68)
    # Lamp above the table, with a short fringe. After the first wash
    # the hand keeps a small set of tiles concealed on either side of it.
    a = abs(u-.13*np.sin(t*.43))
    shade = (a<.17+.21*voice)
    set_lights(rgb,i,dawn,top*dealer*shade*(.58+.34*voice))
    set_lights(rgb,i,c["ivory"],top*dealer*(a<.072)*.68)
    set_lights(rgb,i,c["felt"],top*dealer*(a>.41)*tile(q,.23)*(.52+.46*go))
    # The four winds are stamped on the corner blocks. Change the player
    # on the clap, keeping the wall on the front edge in view.
    i = st["trim"]
    front,high,right = st["face"],st["high"],st["right"]
    winner = (right==bool(st["wind"]%2))^(high&bool(shift))
    mark = st["lace"]^bool(reverse)
    set_lights(rgb,i,c["jade"],mark*front*(winner|(~high))*(.31+.47*low))
    set_lights(rgb,i,dawn,(~mark)*winner*front*(.29+.44*e.crack+.18*wash))
    # On the posts, stacks spring up at different heights. Each rod in
    # the fan leads the next one. All are knocked flat at the release.
    i,y,near,side = st["post"],st["height"],st["near"],st["side"]
    rod = st["rod"]
    up = -y if day and (wash or act==2) else y
    fall = min(1.,age*2.3)*max(0.,min(1.,(6-age)/2))
    order = side==bool(st["order"]%2)
    height = -.52+.47*go+.43*low+.31*e.thump+.27*order
    height += .12*rod*(1 if shift else -1)+.15*np.sin(t*.75+2*side)
    height = height*(1-fall)-.67*fall
    gap = height-up
    grid = gap*4.18-.43
    stack = tile(grid,.29*size)*(gap>0)
    set_lights(rgb,i,c["jade"],stack*near*(.45+.31*low))
    set_lights(rgb,i,c["felt"],stack*(~near)*go*(side==bool(shift))*.23)
    set_lights(rgb,i,c["ivory"],(gap>0)*(gap<.145)*near*(.46+.33*e.thump))
    if wash:
        curl = np.sin(4.5*up+st["slide"]*4+side*2+rod*.6)
        set_lights(rgb,i,c["jade"],(curl>.33)*wash*near*.86)
        set_lights(rgb,i,dawn,(curl<-.62)*near*wash*.77)
    rgb *= s.light*max(.12,min(1.,s.togo/8))*(1-.21*voice)
    # The lead draws two linked ivory tiles, their place in the hand
    # set by pitch. Holding pong shows the third match across the table.
    v = st["value"]
    target = -.50+.16*v
    p = min(1.,st["pick"]*2.9)
    centre = target-(target+.68)*(1-p)**3
    delta = abs(y-centre-.055*rod)
    pair = (delta>.037)&(delta<.23*size)
    show = near&(order|f.pad["pong"].held|bool(wash))
    rgb[i[show&(delta<.27)]] *= .1
    set_lights(rgb,i,c["ivory"],pair*show*(.67+.31*voice)*s.hero_light)
    set_lights(rgb,i,dawn,(delta<.055)*show*voice*s.hero_light)
    set_lights(rgb,i,c["pip"],(abs(delta-.145)<.04)*show*voice*.5*s.hero_light)
    np.minimum(rgb,1.,out=rgb)
    rgb *= min(.93,.24+f.energy*3.7)
