"""The manager walks past. A grey spreadsheet, an absurdly busy cursor
and a game still running behind it. A stab selects a cell. The boss joins
in at the drop and selected cells shoot back. Kicks launch from the foot
of the sheet, snares send scarlet return fire and the bass steps the
barricades sideways. On the next round the rows become columns."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"03 Boss Mode","artist":"","bpm":176.0,"seconds":229}
SWATCHES = {"cell":"#9a9eb2","cursor":"#fffbdf","player":"#00ffd8","boss":"#ff1129"}
KNOBS = {"pixels":Knob(1,.55,1.36),"velocity":Knob(1,.55,1.8)}
PADS = {"panic":Pad("hold","cell"),"salvo":Pad("fire","player")}


def setup(cube):
    x,y,z = cube.xyz01.T
    # Eight banks of eight addressable cells, four visible and four
    # foreshortened behind them. Keep the corner indicators separate.
    side = (abs(z-.5)<abs(x-.5)) & cube.rails
    keep = cube.edges & (side | (z>.5))
    i = np.flatnonzero(keep)
    bank = np.where(side,4+2*(y>.5)+(x>.5),
                    np.where(cube.posts,2+(x>.5),1*(y>.5)))[i]
    along = np.where(side,1-z,np.where(cube.posts,y,x))[i]
    q = np.clip((along-.105)*8/.79,0,7.999)
    corners = np.flatnonzero(cube.corners & (z>.5))
    addr = 2*(y[corners]>.5)+(x[corners]>.5)
    return dict(score=Score(), hit=Hero("stab",300,1670), low=Hero("bass",48,200),
                i=i,cell=bank*8+q.astype(int),dist=abs(q%1-.5),front=bank<4,
                corners=corners,addr=addr,wire=cube.diagonals[corners],
                row=np.arange(8),aim=3,bank=0,old=0,phase=0,invade=0,dir=1,
                play=0.,rounds=0,age=99.,time=0.,start=0,fire=9.,returning=9.,
                select=9.,bonus=9.,fast=0.,slow=0.,peak=.001,quiet=0.,ready=False,
                shots=[],damage=np.zeros((4,8),'f'),keys=np.zeros(4,'f'))


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(fire=9.,returning=9.,bonus=9.,select=9.,age=99.,play=0.,rounds=0,
                 shots=[],start=0,fast=0.,slow=0.,peak=.001,quiet=0.,ready=False,
                 hit=Hero("stab",300,1670),low=Hero("bass",48,200))
        v["damage"].fill(0)
        v["keys"].fill(0)
    h,low = v["hit"],v["low"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    low.hear(f.audio,e,f.dt,s.span)
    for key in ("time","age","fire","returning","select","bonus"):
        v[key] += b
    # A file without a phrase grid can still switch windows. Listen for
    # a sustained jump in level or a bass return after a real lull.
    wave = f.audio.wave
    loud = float(np.sqrt(np.mean(np.square(wave)))) if wave is not None and len(wave) else f.energy
    v["fast"] += (loud-v["fast"])*(1-np.exp(-b/.76))
    v["slow"] += (loud-v["slow"])*(1-np.exp(-b/14))
    v["peak"] = max(v["peak"]*np.exp(-b/280),v["slow"])
    ratio = v["fast"]/max(v["peak"],.001)
    v["quiet"] = v["quiet"]+b if ratio<.66 else 0.
    if v["quiet"]>6:
        v["ready"] = True
    enter = (v["ready"] and ratio>1.03 or ratio>1.39 and v["time"]>32)
    if s.drop or (v["age"]>28 and enter and (e.beat or e.kick or h.note)):
        v.update(age=0.,rounds=v["rounds"]+1,start=e.beats,ready=False,play=1.,bonus=0.)
        v["damage"].fill(0)
        v["shots"].clear()
    # The boss takes a turn six beats after the opening shot.
    if v["age"]-b<6<=v["age"] or f.pad["salvo"].pressed:
        v["bonus"] = 0.
    n = e.beats-v["start"]
    act = (n//32)%4
    swap = (v["rounds"]%2==0) ^ (act==1)
    go = s.drive
    entry = min(1.,max(0.,(16-v["age"])/3))
    game = float(v["rounds"]>0 and (go>.4 or ratio>.86) and v["quiet"]<4)
    v["play"] += (max(game,entry)-v["play"])*(1-np.exp(-b/1.6))
    panic = f.pad["panic"].held
    play = 0. if panic else max(v["play"],float(v["bonus"]<2))
    boss,ship = c["boss"],c["player"]
    v["damage"] *= np.exp(-b/2.7)
    v["keys"] *= np.exp(-b/.62)
    if low.note or (e.beat and e.rumble>.48):
        v["invade"] = (v["invade"]+1)%12
    if e.kick or s.drop:
        v["fire"] = 0.
        v["keys"][:2] = (1.,.48) if n//8%2 else (.48,1.)
    if e.snap or s.drop:
        v["returning"] = 0.
        v["dir"] *= -1
        v["keys"][2:] = (.48,1.) if v["dir"]>0 else (1.,.48)
    if h.note or (v["select"]>2 and e.beat):
        v["old"] = v["bank"]*8+v["aim"]
        v["phase"] += 1
        v["bank"] = (0,2,1,3)[v["phase"]%4]
        v["aim"] = min(7,int(h.pitch*8)) if h.note else (v["aim"]+3)%8
        v["select"] = 0.
        if play>.4:
            v["shots"] = v["shots"][-5:]+[[v["bank"],v["aim"],v["dir"],0.]]
    # The spreadsheet. Selection inverts a cell and leaves a short
    # underline at the old address. Damage knocks holes in the grid.
    row = v["row"]
    ink = np.zeros((8,8,3),'f')
    fill = np.full((8,8),.29,'f')
    holes = v["damage"]
    ink[:4] = c["cell"]*(.36-.31*play)*(1-holes[:,:,None])
    fill[:4] -= holes*.15
    if not panic:
        # Behind the window the two fleets carry on. Bass alternately
        # nudges a wide base and its two outriders across the columns.
        centre = 6-abs(6-v["invade"])
        weight = .36+.36*go+.23*entry
        for k in range(2):
            target = centre if k else 7-centre
            tone = boss if k else ship
            fleet = (abs(row-target)<=1) | (abs(row-target)==3)
            bank = k+2*int(swap)
            ink[bank,fleet] = tone*weight*(.47+.53*play)
            fill[bank,fleet] = .27+.15*low.level
            back = 4+2*k+(n//8+k)%2
            ink[back,fleet] = tone*(.28+.26*go)
            ink[back^1,~fleet] = tone*(.12+.23*play)
        # Kick volleys climb both posts, enemy fire steps back down.
        # Every sixteen beats one gun fires late, or they cross.
        for k,age in enumerate((v["fire"],v["returning"])):
            tone = boss if k else ship
            for gun in range(2):
                tick = (age-.18*gun*(n//16%2))*f.knob["velocity"]
                pos = int(np.floor(8*tick))
                if not 0<=pos<=8:
                    continue
                track = gun+2*int(not swap)
                reverse = bool(k) ^ (gun==1 and act==3)
                d = pos-(7-row if reverse else row)
                packet = (d>=0)&(d<2+int(entry>.4))
                ink[track,packet] = tone*(.44+.27*go+.23*play)
                fill[track,packet] = .42
                ink[4+2*k+gun,packet] = tone*(.31+.35*play)
        # Each selected cell becomes a gun itself. The projectile takes
        # the row apart behind it until the spreadsheet repairs itself.
        for shot in v["shots"]:
            track,cell,direction,age = shot
            shot[3] += b*f.knob["velocity"]
            place = (cell+int(age*8)*direction)%8
            holes[track,place] = 1.
            ink[track,place] = (ship if direction>0 else boss)*play
            fill[track,place] = .45
        v["shots"] = [q for q in v["shots"] if q[3]<.94]
        if v["bonus"]<2:
            pos = int(8*v["bonus"])%8
            for k in range(4):
                p = (pos+2*k)%8
                ink[k,[p,(p+1)%8]] = ship if k%2 else boss
                fill[k,[p,(p+1)%8]] = .47
    # In office mode only the recesses give the game away. A ghost
    # of its movement displaces the little grey entries in the sheet.
    if play<1:
        grey = ink[:4].max(axis=2)
        cover = (.16+.24*grey+.13*go*grey)*(.55+.45*min(1.,3*f.energy))
        ink[:4] = ink[:4]*play+c["cell"]*cover[:,:,None]*(1-play)
        fill[:4] = fill[:4]*play+(.17+.22*grey)*(1-play)
    if 6<=v["age"]<14 and not panic:
        step = int((v["age"]-6)*4)%8
        # Four marching blocks start at opposite ends of the columns.
        for track in range(4):
            head = step if track%2 else 7-step
            run = (row-head)%8<3
            ink[track,run] = ship if track in (0,3) else boss
            fill[track,run] = .415
    ink *= s.light*(.4+.6*np.clip(s.togo/8,0,1))
    bright = max(.74,h.level,np.exp(-v["select"]/.46))*s.hero_light
    ink.reshape(-1,3)[v["old"]] += c["cursor"]*(.4*bright)
    ink[v["bank"],v["aim"]] = c["cursor"]*bright
    fill[v["bank"],v["aim"]] = .48
    addr = v["cell"]
    active = v["dist"]<np.minimum(.48,fill.ravel()[addr]*f.knob["pixels"])
    rgb[v["i"][active]] = ink.reshape(-1,3)[addr[active]]
    # The corner Xs keep score. Squares light together for the boss.
    a = v["addr"]
    score = np.where(v["wire"],v["keys"][a],entry*.77)*s.light
    if not panic:
        rgb[v["corners"]] = np.where((a>1)[:,None],boss,ship)*(score*(.21+.79*play))[:,None]
    rgb *= min(1.,.2+3*f.energy)
