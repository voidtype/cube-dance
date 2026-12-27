"""Eyes Down. Five spaces to a line, cream tickets round the booth and a
violet marker. The singer points to a number, each snare stamps it, the
kick rolls the balls and the bass squeezes ink up the sides of the card.
One space stays stubbornly blank until HOUSE. The winning dab blows
through the paper. The next win punches two lines, the last all four.
"""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Eyes Down (Original Mix)", "artist": "Ivy Lab", "bpm": 174.0, "seconds": 235}
SWATCHES = {"ticket": "#ffdda0", "ink": "#7800ff", "wet": "#e336ff", "tube": "#fff9df"}
KNOBS = {"nib": Knob(1.,.55,1.42), "spill": Knob(1.,.5,1.65)}
PADS = {"dab": Pad("fire","wet"), "house": Pad("fire","ink")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    # Four lines on the audience side and one reserve card behind it.
    post=cube.posts
    depth=cube.rails & (abs(x)>abs(z))
    i=np.flatnonzero(cube.edges & ~depth)
    j=np.flatnonzero(depth)
    row=np.where(post,np.where(x>0,1,3),np.where(y>0,0,2))[i]
    u=np.where(post,-y,x)[i]*np.where(row<2,1.,-1.).astype(np.float32)
    u=np.clip(u/.85,-.999,.999)*2.5+2.5
    cell=row*5+u.astype(int)
    corner=np.flatnonzero(cube.corners)
    bank=np.where(y>0,np.where(x<0,0,1),np.where(x>0,2,3))
    return dict(hero=Hero("voice",350,1030), score=Score(), i=i, row=row,
                cell=cell, u=u, off=abs(u%1-.5), front=z[i]>0, face=(z[i]>1.),
                j=j, depth=1-z[j], rail=bank[j], corner=corner, seat=bank[corner],
                diag=cube.diagonals[corner], near=z[corner]>0, grain=cube.rng.random(len(i)).astype(np.float32),
                drawn=np.zeros(20,np.float32), age=np.full(20,99.,np.float32),
                call=0, pick=2, pointer=2, target=2, last=-1, start=0,
                k=9., snap=9., note=9., spill=99., wins=0, bass=0., t=0.)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",350,1030), k=9., snap=9., note=9., spill=99., wins=0,
                 start=0, last=-1, bass=0.,call=0)
        v["age"][:]=99.
        v["drawn"][:]=0.
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["t"]+=b
    v["age"]+=b
    v["spill"]+=b
    v["note"]+=b
    v["k"]=0. if e.kick or s.drop else v["k"]+b
    v["snap"]=0. if e.snap or f.pad["dab"].pressed else v["snap"]+b
    v["bass"]+=(e.rumble-v["bass"])*(1-np.exp(-b/.16))
    if s.drop or f.pad["house"].pressed:
        v.update(spill=0.,start=e.beats,wins=v["wins"]+1)
        if s.drop and f.track and getattr(f.track,"phrases",None):
            v["wins"]=max(1,sum(p.kind=="chorus" and (not a or f.track.phrases[a-1].kind!="chorus")
                                 for a,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.2*s.span))
    n=e.beats-v["start"]
    hit=v["spill"]
    win=max(0.,min(1.,(11-hit)/2))
    power=max(s.drive,win)
    low,k,snap=v["bass"],v["k"],v["snap"]
    marks,age=v["drawn"],v["age"]
    # A new ticket every eight bars, with one missing number. The caller
    # refuses to give it up until the drop, even as the other lines fill.
    if (v["last"]!=s.scene or hit-b<11<=hit) and not win:
        marks[:]=0.
        v.update(last=s.scene,target=(2,17,7,12)[s.scene%4])
    goal=v["target"]
    if s.togo<12:
        line=goal//5*5
        marks[line:line+5]=1.
        marks[goal]=0.
    if h.note:
        choice=int(min(4,max(0,h.pitch*5)))
        v["call"]+=1
        v["pointer"]=5*((v["call"]+n//8)%4)+choice
        v["note"]=0.
    if e.snap or f.pad["dab"].pressed:
        pick=v["pointer"]
        for step in range(20):
            if pick!=goal and not marks[pick]:
                break
            pick=(pick+7)%20
        if pick==goal:
            pick=(pick+3)%20
        if marks.sum()>=18 and s.togo>12 and not win:
            marks[:]=0.
        marks[pick],age[pick],v["pick"]=1.,0.,pick
    if hit==0:
        v["pick"]=goal
        marks[goal],age[goal]=1.,0.
    if hit<9:
        for line in range((1,2,4)[(v["wins"]-1)%3]):
            which=(goal//5+line*3)%4
            marks[5*which:5*which+5]=1.
    i,cell,off,row=v["i"],v["cell"],v["off"],v["row"]
    front,u=v["front"],v["u"]
    def add(idx,tone,amount):
        on=np.flatnonzero(amount>.014)
        loc,much=idx[on],amount[on].astype(np.float32)
        for ch in range(3):
            rgb[loc,ch]+=tone[ch]*much

    # Stock cut into blocks. Bass soaks the lower ends of each row,
    # reaching into an extra square on either side on each low growl.
    ink=marks[cell]
    beat=age[cell]
    pulse=np.clip(1.-beat/1.12,0,1)
    reach=(np.abs(u-2.5)<.36+1.96*low)
    full=(row%2==1) if n//16%2==0 else (row%2==0)
    show=front | (full & (power>.58) & (ink>0) & ((row<2) | (win>.1)))
    edge=.207+.06*power+.035*win
    stock=(off<edge)*show
    paper=(1-ink)*stock*(.33+.16*power)*np.where(v["face"],1.,.57)
    add(i,c["ticket"],paper)
    add(i,c["ink"],ink*stock*np.where(front,.68+.24*low,.23))
    add(i,c["wet"],reach*stock*front*full*(.18+.58*low)*power)
    # A fat irregular thumbprint. As it dries the rim stays wet.
    size=(.28+.77*pulse)*f.knob["nib"]
    stain=np.clip((size-off+.11*(v["grain"]-.5))*12,0,1)
    ring=(abs(off-size*.56)<.115)
    add(i,c["wet"],(stain+.35*ring)*pulse*front)
    add(i,c["tube"],ring*pulse**3*front*.92)
    # On the snare the plunger pushes the neighbours apart. A pair of
    # big wet crescents recoil from the newly stamped number.
    recoil=abs(abs(u-(v["pick"]%5+.5))-2.6*snap)
    wet=front & (row==v["pick"]//5) & (recoil<.46)
    add(i,c["wet"],wet*max(0.,1-snap)*(.45+.55*power))
    # Two balls meet under the ticket before bouncing into the cage.
    bounce=abs(abs(u-2.5)-abs(2.25-4.4*k))
    feet=front & (row==2) & (bounce<.41)
    add(i,c["tube"],feet*max(0.,1-k)*power)
    # Kick rolls a pair of cream balls in from either end. Snare
    # drives the ink plunger along two depth rails and lifts it back.
    j,d,rail=v["j"],v["depth"],v["rail"]
    ball=abs(d-(.15+1.55*min(1.,k)**.65))
    inkjet=abs(d-1.87*min(1.,snap))
    roller=(rail>=2) if n//8%2 else (rail%2==0)
    add(j,c["ticket"],(ball<.31)*roller*max(0.,1.-k)*(.43+.57*power))
    add(j,c["ink"],(inkjet<.42)*(~roller)*max(0.,1.-snap)*(.32+.68*power))
    add(j,c["wet"],(inkjet<.10)*(~roller)*max(0.,1.-snap)*power)
    # The ball cage on the front corners. The tube above it catches hats.
    a,seat=v["corner"],v["seat"]
    cage=((seat+n//2)%2==0) & v["near"]
    add(a,c["ink"],v["diag"]*v["near"]*power*(.6+.38*low))
    add(a,c["ticket"],(~v["diag"])*cage*power*(.24+.69*e.thump))
    add(a,c["tube"],(seat<2)*v["near"]*e.air*min(1.,2*e.crack)*.55)
    # Ink pours right through to the other card. Later wins come in
    # pairs from opposite ends, then all the way round the table.
    if win:
        speed=(hit%4)*.62
        depth=d if v["wins"]%2 else np.abs(d-1.)*2
        bleed=np.clip((.48*f.knob["spill"]-abs(depth-speed))*9,0,1)
        add(j,c["ink"],bleed*win)
        add(j,c["wet"],(abs(depth-speed)<.115)*win)
        add(i,c["wet"],(~front)*stock*ink*win*.64)
        add(a,c["wet"],v["near"]*(seat==(goal//5+int(hit))%4)*win)
    dim=.18+.82*np.clip(s.togo/8,0.,1.)
    rgb*=s.light*dim
    if win:
        # The winning bar loses the dividers entirely. A bright meniscus
        # races from the missing number to both ends and leaves solid ink.
        won=front & (row==goal//5)
        wetedge=np.abs(u-2.5)-(.48+2.42*(hit%2))
        pool=won & (wetedge<0)
        rgb[i[pool]]*=1.-.94*win
        add(i,c["ink"],pool*win*.98)
        add(i,c["wet"],won*(abs(wetedge)<.39)*win)
    # The voice is the caller's pointer. A strip of black on both
    # sides separates the called number from even a completed ticket.
    strength=max(np.exp(-v["note"]/.46),h.level*.7)
    target=goal if s.togo<5 or hit<1.6 else v["pointer"]
    sel=front & (cell==target) & (age[cell]>.45 if hit>1.6 else True)
    rgb[i[sel]]*=.09
    add(i,c["tube"] if hit>1.6 else c["wet"],sel*(off<.34)*(.61+.61*strength)*s.hero_light)
    rgb*=min(1.,.12+3.4*f.energy)
