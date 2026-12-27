"""Rachel's step sampler. Her syllables push down sea-glass keys on a square
of violet rubber. One bar later a little ivory reader finds her steps again.
The bass bows the two side banks inward. In the break just the recorded keys
hang there. The drops eject the pattern down four rails, rewind it, then
stack all four banks on top of one another to play it as a chord."""
import numpy as np
from cube_dance.songkit import Score, Hero
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Follow The Step - Justin Martin Remix", "artist": "Rachel Row", "bpm": 123.0, "seconds": 377}
SWATCHES = {"rubber": "#6720ed", "glass": "#00edaf", "key": "#dcfff2", "dub": "#3911bc"}
KNOBS = {"key width": Knob(1,.6,1.3), "memory": Knob(1,.3,2)}
PADS = {"overdub": Pad("hold","glass"), "rewind": Pad("toggle","rubber")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T.astype(np.float32)
    # Each corner is a downbeat key. Equal distances per side even on the inner strips.
    big = np.maximum(np.abs(x),np.abs(y))
    u,v = x/big.clip(.01), y/big.clip(.01)
    pos = np.where(v>=abs(u), 2+2*u, np.where(u>=abs(v),6-2*v,
                   np.where(-v>=abs(u),10-2*u,14+2*v))).astype(np.float32)
    side = cube.rails & (abs(z)<abs(x))
    rings = []
    for face in (z>0,(z<=0)&cube.posts&(big>.925)):
        i = np.flatnonzero(face & ~side)
        rings.append((i,pos[i],big[i],cube.posts[i],y[i],x[i],cube.corners[i]))
    i = np.flatnonzero(side)
    return dict(score=Score(), hero=Hero("voice",330,1190), rings=rings,
                depth=(i,(1-z[i])*.5,y[i]>0,x[i]>0), steps=np.zeros(16,np.float32),
                live=np.zeros(16,np.float32), tick=0., first=0, act=0, kick=9., clap=9.,
                l=0., landing=False, last=0, turn=1, phase=0.)


def put(rgb,i,col,a):
    j = np.flatnonzero(a>.008)
    loc, val = i[j],a[j].astype(np.float32)
    for channel in range(3):
        rgb[loc,channel] += val*col[channel]


def render(f,rgb):
    m,c = f.state,f.colour
    if f.discontinuity:
        m["steps"].fill(0)
        m["live"].fill(0)
        m.update(hero=Hero("voice",330,1190),tick=0.,first=0,act=0,kick=9.,clap=9.,l=0.,landing=False,phase=0.)
    h = m["hero"]
    s = m["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    chorus = bool(f.track and f.track.phrase and f.track.phrase.kind=="chorus")
    land = chorus and not m["landing"] and f.energy>.15 and s.since>20
    m["landing"] = chorus
    if s.drop or land:
        m.update(first=e.beats,act=s.drops,tick=0.)
        if f.track and f.track.phrase:
            m["act"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)))
    m["tick"] = 0. if e.beat else m["tick"]+b
    m["kick"] = 0. if e.kick or s.drop else m["kick"]+b
    m["clap"] = 0. if e.snap else m["clap"]+b
    if e.snap:
        m["turn"] *= -1
    m["l"] += (e.rumble-m["l"])*(1-np.exp(-b/.13))
    n = e.beats-m["first"]
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else m["tick"]%1
    hot = 1. if chorus and n<2 else min(1.,max(0.,(10-s.since)/2))
    drive = max(s.drive,hot)
    act = m["act"]
    reverse = (act==2) ^ bool(n//16%2) ^ f.pad["rewind"].active
    chord = (act>=3 and s.storm>.5) or (act and s.scene%3==2)
    sign = -1 if reverse else 1
    shift = 4*(n//8%2) + 8*(s.scene%2)
    reader = (shift+sign*(4*(n%4)+int(4*phase)))%16
    # A held vowel sustains its first key. A new syllable always strikes immediately.
    live,steps = m["live"],m["steps"]
    live *= np.exp(-b/.40)
    if not f.pad["overdub"].held:
        steps *= np.exp(-b/(5.4*f.knob["memory"]))
    if h.note or f.pad["overdub"].held:
        m["last"] = reader
        live[reader] = 1.
        steps[reader] = .72+.28*h.pitch
    if h.on:
        live[m["last"]] = max(live[m["last"]],.85*h.level)
    read = steps[reader]
    low = m["l"]
    build = min(1.,max(0.,s.togo/8))
    power = max(s.light,hot)*(.22+.78*build)
    kick,clap = m["kick"],m["clap"]
    m["phase"] += b*(.6+low)
    for rear,(i,pos,r,post,y,x,corner) in enumerate(m["rings"]):
        if rear and s.storm < .5 and not hot:
            continue
        # A pitch bend on the vertical banks, a split space bar on the kick,
        # and the erase head cutting across the top on the clap.
        bend = .30*low*np.sin(3.8*y+2*m["phase"])*post*drive
        q = pos + bend
        idx = np.rint(q).astype(np.int32)%16
        off = abs(q-np.rint(q))
        slot = (idx+sign*4*rear)%16
        if chord and rear:
            slot = (16-idx)%16
        hit = live[slot]
        pad = steps[slot]
        head = slot==reader
        if chord:
            other = (slot-reader)%4==0
        elif hot or s.storm>.6 or s.scene%3==1:
            other = (slot-reader)%8==0
        else:
            other = head
        width = (.182+.044*low+.095*other+.045*hot)*f.knob["key width"]
        key = np.clip((width-off)*22+.5,0,1)
        bank = np.where((idx%4)==0,.67,np.where((idx+n//8)%2==0,.36,.05))
        gain = (.23+.77*drive)
        if rear:
            gain = .32*hot
        rubber = bank*gain*(1-.73*hit)
        # Blank corners between beats leave room for the next strike.
        rubber *= np.where((idx%4==0)&(idx//4!=reader//4)&(hot==0),.03,1.)
        if not rear:
            key *= ~corner | head | (hit>.22) | ((idx//4-reader//4)%2==0) | (hot>.1)
        put(rgb,i,c["dub"] if rear else c["rubber"],key*rubber*power)
        put(rgb,i,c["glass"],key*pad*(.18+.42*(r>.915))*(.12 if rear else 1.)*power)
        split = abs(abs(x)-min(.88,kick*1.8))
        foot = (~post)&(y<0)&(split<.25+.10*low)
        cut = (~post)&(y>0)&(abs(x*m["turn"]+1.-clap*2.65)<.47)
        put(rgb,i,c["rubber"],(foot*max(0.,1.-kick)+cut*max(0.,1.-clap))*power*drive*(.3 if rear else 1.2))
        if hot and not rear:
            # First release the opposite pair of banks. On rewind turn that shape sideways.
            link = (post == (act%2==1)) & (abs(y if act%2==1 else x)<.77)
            if act>=3:
                link = (abs(x+y)<1.56)&(abs(x+y)>.36)
            put(rgb,i,c["glass"],link*(1-key)*hot*.68)
        put(rgb,i,c["glass"],key*other*(.40+.52*hot+.32*read)*power*(.44 if rear else 1.))
        if not rear:
            # A moving cream rim reads back the stored rhythm over the fresh strikes.
            put(rgb,i,c["key"],key*(hit*1.1+head*(.24+.72*read)*(r>.91))*s.hero_light)
    # Punch a copy out of the sampler. Kick sends the lower two, clap the upper.
    i,d,up,right = m["depth"]
    t = np.where(up,clap,kick)
    if reverse:
        d = 1-d
    gap = d-1.55*t
    tape = np.clip((.195-abs(gap+.08))*18,0,1)
    hat = max(0.,1-abs(phase-.5)*5)*min(1.,3*e.air)
    tooth = abs(4*d-np.rint(4*d))<.16
    put(rgb,i,c["rubber"],tape*drive*power*(.92-.35*(right==(n%2))))
    put(rgb,i,c["key"],tooth*hat*up*power*.73)
    if hot or s.storm>.3:
        move = (d*4-sign*phase*2+right*.5)
        copy = abs(move-np.rint(move))<.12+.075*hot
        put(rgb,i,c["glass"],copy*(.64*hot+.29*s.storm)*power)
    rgb *= min(1.,.22+3*f.energy)
