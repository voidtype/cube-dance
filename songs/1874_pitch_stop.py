"""A DJ's platter tipped up to face the dance floor. Four rows of silver
timing marks slip past a steady red lamp. The singer puts a finger on the
rim and drags it, the kick punches the start button and the snare slaps
the top edge. At the drop the pitch control hits its stop. A faster row
freezes solid. The second shove spins the two sides against one another."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Push The Tempo", "artist":"Sub Focus/Katy B", "bpm":175.0, "seconds":161}
SWATCHES = {"lamp":"#ff1005", "rubber":"#8a0613", "chrome":"#93b4db",
            "silver":"#f2f8ff", "cue":"#ff4321"}
KNOBS = {"pitch":Knob(1,.25,2), "dot size":Knob(1,.58,1.65)}
PADS = {"brake":Pad("hold","lamp"), "shove":Pad("fire","silver")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    r = np.maximum(abs(x),abs(y))
    # One revolution is four units. Each physical truss chord is a
    # separate row so a stopped row can sit beside a reversing one.
    u = np.where(abs(y)>abs(x), np.where(y>0,x,4-x),
                 np.where(x>0,2-y,6+y))*.5
    row = 2*(r>.9).astype(int)+(abs(z)>.9)
    i = np.flatnonzero((r>.69)&(abs(z)>.71)&~cube.corners)
    corners = np.flatnonzero(cube.corners)
    sides = np.flatnonzero((r>.72)&(abs(z)<.71)&~cube.corners)
    return dict(score=Score(),hero=Hero("voice",365,925),
                rim=(i,u[i],row[i],x[i],y[i],z[i]),
                pads=(corners,x[corners],y[corners],z[corners],cube.diagonals[corners]),
                sides=(sides,x[sides],y[sides],z[sides]),
                turn=np.zeros(4), drag=0., count=0, hand=0., target=0., touch=9.,
                shove=99., kick=9., clap=9., start=0, act=0, low=0., slide=0.,
                speed=0., flip=1, pitch=.5, clock=0.)


def put(rgb,i,col,w):
    a = np.flatnonzero(w>.015)
    rgb[i[a]] += w[a,None]*col


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v["turn"].fill(0.)
        v.update(hero=Hero("voice",365,925),touch=9.,shove=99.,kick=9.,clap=9.,
                 drag=0.,hand=0.,target=0.,count=0,start=0,act=0,low=0.,speed=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    if s.drop:
        v.update(start=e.beats,act=s.drops,shove=0.)
        if f.track and f.track.phrase:
            ph = f.track.phrases
            v["act"] = max(s.drops,sum(p.kind=="chorus" and (not j or ph[j-1].kind!="chorus")
                       for j,p in enumerate(ph) if p.time<=(f.track.elapsed or 0)+.15))
    n = e.beats-v["start"]
    swap, mirror = n//8%2, n//16%2
    reverse = v["act"]>=2
    if f.pad["shove"].pressed:
        v["shove"]=0.
    age = v["shove"]
    v["shove"] += b
    burst = min(1.,max(0.,(12-age)/4))
    intro = 1. if v["act"] else min(1.,s.opened/32)
    go = max(s.drive*(.34+.66*intro),burst)
    brake = float(f.pad["brake"].held)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    if e.snap:
        v["flip"] *= -1
    k, slap = v["kick"],v["clap"]
    v["low"] += (min(1.,e.rumble)-v["low"])*(1-np.exp(-b/.13))
    low = v["low"]
    # A syllable grabs a new piece of the record. Each one tugs the dots
    # beneath it backwards, then lets go with a tiny forward overshoot.
    v["touch"] += b
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.19 and v["touch"]>.37):
        v.update(touch=0.,count=v["count"]+1,pitch=h.pitch)
        site = (0,1,3,0,2,3,1,2)[v["count"]%8]
        v["target"] = site+.52*(h.pitch-.5)
    v["hand"] += ((v["target"]-v["hand"]+2)%4-1)*(1-np.exp(-b/.103))
    touch = max(brake,np.exp(-v["touch"]/.49),.58*h.level)
    v["drag"] += (touch-v["drag"])*(1-np.exp(-b/.18))
    push = np.exp(-k/.36)
    back = np.exp(-slap/.36)
    tension = max(0.,1-s.togo/16)
    locked = (1+v["act"])%4 if s.calm<6 or burst else 1
    if burst:
        locked = 3 if reverse else 2
    # Signed drift relative to the locked row. No lights strobe.
    speed = (.26+.55*go+.24*low+.46*push+.52*burst)*(1-.76*v["drag"])*(1-.89*tension)
    v["speed"] += (speed-v["speed"])*(1-np.exp(-b/.12))
    direction = -1 if (s.scene%2==1) ^ f.reverse else 1
    velocity = (np.arange(4)-locked)*.61
    if mirror:
        velocity[::2] *= -1
    v["turn"] += b*direction*(velocity*v["speed"]*f.knob["pitch"]*(1-brake)
                       + .52*(touch-v["drag"])+2.6*np.exp(-age/.59))
    v["slide"] += b*(.14+low*1.18)*go
    i,u,row,x,y,z = v["rim"]
    front = z>0
    far = np.where(front,1.,(.22+.28*go)*(row%2==swap)*max(burst,.77*intro))
    mark = row==locked
    # The hot lamp reads a different band of the grooves every eight.
    step = u*(5+row+swap*(~mark))
    phase = v["turn"][row]
    if reverse and (burst or mirror):
        phase = np.where(x>0,phase,-phase)
    # hand is centred on the selected edge
    hand = abs((u-v["hand"]+2)%4-2)
    dot = step-phase+.42*v["drag"]*np.maximum(0.,1-hand*3)
    d = abs(dot-np.rint(dot))
    width = (.057+.048*go+.049*burst+.072*mark)*f.knob["dot size"]
    dots = np.clip((width-d)*35+.5,0,1)
    lamp = (abs((u-.91-.19*np.sin(v["slide"])+2)%4-2)<.14+.12*low)
    show = mark | (go>.54) | (row==swap*3)
    put(rgb,i,c["chrome"],dots*show*far*(.38+.33*go)*(~mark))
    put(rgb,i,c["silver"],dots*mark*far*(.66+.31*go))
    put(rgb,i,c["lamp"],lamp*front*(.52+.43*low))
    # Bass cuts fat concentric red grooves, visible in the negative
    # space between dots. The kick splits them from the start button.
    groove = u*(2+mirror)-v["slide"]*.65+row*.12
    red = abs(groove-np.rint(groove))<.032+.105*low
    put(rgb,i,c["rubber"],red*(1-dots)*front*(~mark)*show*(.34+.72*go))
    thud = abs(abs(u-2)-min(1.19,1.4*k))
    put(rgb,i,c["lamp"],(thud<.197)*front*max(0.,1-k)*(.32+.96*go))
    cut = abs((u*v["flip"]+.61-1.57*slap+2)%4-2)
    put(rgb,i,c["cue"],(cut<.223)*front*max(0.,1-slap)*(.27+.92*go))
    if burst:
        # Pitch fader shoots along the post and locks into the new notch.
        fader = abs(y-(-.78+1.47*min(1.,age*1.5)))
        put(rgb,i,c["lamp"],(fader<.21)*(abs(x)>.7)*front*burst)
        put(rgb,i,c["cue"],(d<.38)*(~mark)*front*(row%2==swap)*burst*.7)
    j,px,py,pz,lace = v["pads"]
    left = (px<0)^bool(swap)
    hit = ((py<0)*push+(py>0)*back)
    weight = (pz>0)*(.27+.73*go)
    put(rgb,j,c["lamp"],lace*weight*(.35+.56*low)*((left^(py<0))|bool(burst)))
    put(rgb,j,c["cue"],(~lace)*hit*weight*(left|bool(burst) | (hit>.56)))
    put(rgb,j,c["silver"],lace*weight*burst*(left==(py<0))*.73)
    # Sides are the four fader slots. Hat ticks pick out their numbers.
    j,sx,sy,sz = v["sides"]
    notch = (abs(sz-.94+1.65*low)<.17)
    hat = max(0.,1-abs(f.audio.beat-.5)*5)*min(1.,e.air*3.8)
    put(rgb,j,c["lamp"],notch*(.28+.72*go)*((sx>0)|bool(mirror)|bool(burst)))
    if burst:
        wake = abs(sz-.97+((age*.98)%2))
        put(rgb,j,c["silver"],(wake<.22)*burst*.68)
    put(rgb,j,c["chrome"],(abs(np.sin(sz*14))<.48)*hat*(sy>0))
    rgb *= s.light*(1-.84*tension**2)
    # A nail and a red pad, with a sliver of black between them.
    tip = .082+.092*touch
    grabbed = i[(hand<tip+.17)&front]
    rgb[grabbed] *= 1-min(1.,touch*1.55)
    put(rgb,i,c["lamp"],(hand<tip+.12)*(hand>tip+.03)*front*touch*s.hero_light)
    put(rgb,i,c["silver"],(hand<tip)*front*touch*s.hero_light*1.32)
    rgb *= min(1.,.16+f.energy*2.65)
