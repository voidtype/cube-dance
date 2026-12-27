"""Night Time. Headlights through a slit in plum curtains run up the
bedroom wall, fold over the ceiling and slide down the other side.
A second car crosses the first above the bed. At the chorus one stops.
Its lights hold two pale Xs in the corners while the floorboards hum.
On the second stop the reflection takes the Xs down to the floor."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Night Time","artist":"The xx","bpm":121.98,"seconds":216}
SWATCHES = {"plum":"#75164e","silk":"#cb469a","lamp":"#ffe9d8","glass":"#af96fc"}
KNOBS = {"gap":Knob(1.,.46,1.8),"traffic":Knob(1.,.4,2.)}
PADS = {"bus":Pad("fire","lamp"),"park":Pad("hold","glass")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # One continuous surface, unwrapped from left skirting board to right.
    u = np.where(abs(x)>y,np.where(x<0,y+1,5-y),3+x)
    wall = (cube.posts | (cube.rails & (y>0) & (abs(z)>.75)) | (cube.corners & (y>0)))
    i = np.flatnonzero(wall)
    j = np.flatnonzero(cube.rails & (y<0))
    k = np.flatnonzero(cube.corners & (z>0))
    r = np.flatnonzero(cube.rails & (y>0) & (abs(z)<.78))
    # Parallel rows of each truss receive slightly different angles of
    # the same headlight. The rear image lags as the car moves past.
    folded = u[i]+.15*(abs(z[i])-.9)+.13*(z[i]<0)
    return dict(score=Score(fade=False),hero=Hero("voice",380,935),
                wall=(i,folded,z[i]>0,cube.diagonals[i],cube.corners[i]),
                rug=(j,np.where(abs(z[j])>.78,x[j],z[j]),z[j]>.78,x[j]>0),
                window=(k,x[k]>0,y[k]>0,cube.diagonals[k],z[k]>.97),
                ceiling=(r,z[r],x[r]>0),start=0,passage=0.,stop=0.,car=0,
                pitch=.5,wind=0.,bus=99.,pull=9.,snap=9.,turn=1,voice=0.,glint=0.)


def ink(rgb,i,colour,a):
    k = np.flatnonzero(a>.006)
    if k.size:
        rgb[i[k]] += colour*a[k,None].astype(np.float32)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(start=0,passage=0.,stop=0.,car=0,wind=0.,bus=99.,pull=9.,snap=9.,
                 turn=1,voice=0.,glint=0.,hero=Hero("voice",380,935))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop and (not f.track or not f.track.phrase or f.track.phrase.kind=="chorus" or s.togo<.5):
        v.update(start=e.beats,stop=1.,car=s.drops)
        if f.track and f.track.phrase:
            v["car"] = max(1,sum(p.kind=="chorus" and (not n or f.track.phrases[n-1].kind!="chorus")
                for n,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.1))
    n = e.beats-v["start"]
    act = s.scene%4
    v["pull"] = 0. if e.kick or s.drop else v["pull"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["bus"] = 0. if f.pad["bus"].pressed else v["bus"]+b
    v["wind"] += b
    v["voice"] += (h.level-v["voice"])*(1-np.exp(-b/.45))
    v["glint"] *= np.exp(-b/.54)
    if h.note:
        v.update(glint=1.,pitch=h.pitch,turn=-v["turn"])
    # The car stops across the gap, idling. Once it drives off, the same
    # pair of lamps continue to move apart along their respective walls.
    later = v["car"]>=2
    in_song = not f.track or not f.track.phrase or f.track.phrase.kind=="chorus" or s.togo<.5
    parked = (s.since<(24 if later else 14) and in_song) or f.pad["park"].held
    v["stop"] += (float(parked)-v["stop"])*(1-np.exp(-b/(.16 if parked else 2.2)))
    stop = v["stop"]
    drive = max(s.drive,.68*e.rumble,stop)
    t = v["wind"]
    breath = .5+.5*np.sin(t*np.pi/4)
    awake = .34+.66*min(1.,f.energy*3)
    shade = .24+.76*min(1.,max(0.,s.togo/8))
    # The singer opens the chink a little further with each syllable.
    width = f.knob["gap"]*(.11+.12*v["voice"]+.12*v["glint"]+.065*drive)
    pace = (.22+.24*drive+.08*v["voice"])*f.knob["traffic"]
    v["passage"] += b*pace*(1-stop)
    travel = v["passage"]
    lap = int(travel/6)
    sweep = 6-abs(6-travel%12)
    two = .22+.7*drive if n>=16 or v["car"] else .07
    far = min(1.,max(0.,(s.since-6)/5)) if later else 0.
    seat = 1.89-1.76*far
    # The walls stay plum only in the folded shadows trailing a beam.
    i,u,front,diagonal,corner = v["wall"]
    gain = np.where(front,1.,.065+.13*drive)
    lamp = np.zeros_like(u)
    velvet = np.zeros_like(u)
    line = np.zeros_like(u)
    for sign in (1,-1):
        pos = sweep if sign==1 else 6-sweep+.4*np.sin(t*.48)*(act%2)
        hold = seat if sign==1 else 6-seat
        pos = pos*(1-stop)+hold*stop
        big = (lap%4==2 and sign==1) or (act==3 and sign==-1)
        w = width*(1+.79*big)+.12*stop
        d = (u-pos)*sign*(-1 if lap%2 else 1)
        d += .26*(~front)*np.sin(.44*t)
        a = 1. if sign==1 else max(two,stop)
        # A hard leading edge with a second, dimmer, separated beam.
        blade = np.clip((w-abs(d))*16,0,1)
        second = np.clip((.085-abs(d+.23+w))*22,0,1)
        shade_side = np.clip((d+1.04+.33*drive)*1.1,0,1)*(d<-.10)*(d> -1.08-.33*drive)
        np.maximum(lamp,a*(blade+.5*second),out=lamp)
        np.maximum(velvet,a*shade_side,out=velvet)
        np.maximum(line,a*(abs(d+.05)<.047+.035*v["glint"]),out=line)
    if v["bus"]<7:
        np.maximum(lamp,np.clip((.8-abs(u-7+1.17*v["bus"]))*9,0,1),out=lamp)
    ink(rgb,i,c["plum"],velvet*gain*(.71+.42*drive)*~corner)
    # Engine in the floorboards. Two pools recoil away from one another
    # on low hits, and the bass sets the length of the broken reflection.
    j,d,near,right = v["rug"]
    recoil = max(0.,1-v["pull"]/.95)**2
    centre = .27+.38*recoil+.1*np.sin(.6*t)
    edge = abs(abs(d)-centre)
    reflection = np.clip((.09+.23*e.rumble+.1*stop-edge)*18,0,1)
    weight = (.42+.58*near)*(.35+.65*drive)
    ink(rgb,j,c["silk"],reflection*weight*(.45+.44*e.rumble))
    ink(rgb,j,c["lamp"],(edge<.08)*weight*(recoil+.42*far*stop))
    # Sound bouncing off the ceiling, each snap rattles the blind.
    r,z,side = v["ceiling"]
    click = max(0.,1-v["snap"]/1.25)
    slats = abs(z-.54+.96*(1-click)+.16*side)
    ink(rgb,r,c["glass"],(slats<.21)*click*(.34+.48*drive))
    ink(rgb,r,c["plum"],(abs(z-.38*np.sin(t*.3+side))<.19+.13*drive)*(.51+.34*drive))
    rgb *= shade*awake
    # A pair of Xs in the real crossed lacing. A reflection in each lower
    # pane follows the other lamp, even when the sky outside is still.
    k,right,high,cross,out = v["window"]
    down = stop*far
    change = (right==(v["turn"]>0))
    pane = np.where(high,1-far,far)
    spark = (.23+.62*v["glint"]+.15*breath)*change
    tick = .77+.15*e.thump+.08*breath
    ink(rgb,k,c["plum"],~cross*out*(.16+.55*stop)*awake*shade)
    ink(rgb,k,c["glass"],cross*out*(high==bool(act%2))*(.16+.36*drive)*spark*awake*shade)
    ink(rgb,k,c["lamp"],cross*pane*stop*tick)
    ink(rgb,k,c["silk"],~cross*~out*(.21+.31*e.rumble)*((high==change)*drive+down*.48)*(right==bool(n//8%2))*shade*awake)
    # Keep the X legible, leaving black between the two strips of light.
    window = np.where(corner, np.where(diagonal,.46,.08),1.)
    light = gain*window*awake*(.32+.68*shade)
    ink(rgb,i,c["glass"],lamp*light*(.48+.32*v["voice"]+.24*stop))
    ink(rgb,i,c["lamp"],line*light*(.56+.38*v["glint"]+.12*stop))
