"""A scarlet macaw sidles up the right post, beak, foot, foot.
Each squeak draws a bent lime feather on the left. Polly copies it
a little higher or lower. On the drop she beats the band to the punch
and spreads her tail over the roof. The second time the echo inverts,
so one bird dives whenever the other one climbs."""
import numpy as np
from cube_dance.songkit import Score, Hero
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Along Came Polly - Original Mix", "artist": "Rebūke", "bpm": 124.0, "seconds": 389}
SWATCHES = {"scarlet": "#ff0720", "lime": "#9cfa03", "beak": "#fff29b", "leaf": "#15ae41"}
KNOBS = {"Tail": Knob(1,.4,1.6), "Reply": Knob(.49,.17,1.25)}
PADS = {"Squawk": Pad("fire","beak"), "Polly first": Pad("toggle","scarlet")}


def setup(cube):
    x,y,z = cube.xyz.T
    post = cube.posts
    cross = cube.diagonals
    front = (z>.95)&(y>-.99)
    i = np.flatnonzero(front)
    # The two perches bend across the top and meet above the DJ.
    along = np.where(post,y+1,np.where(cube.corners,2.,3.-abs(x)))
    # A slanted edge to every feather, with a hook turned back on the tip.
    barb = np.where(post,abs(x),y)>1.16
    hip = np.where(z>1.15,1.,-1.).astype(np.float32)
    foot = np.flatnonzero((y<-.99)&(z>-.72))
    rafters = np.flatnonzero((y>.99)&(z<=.95)&(abs(x)>.98))
    back = np.flatnonzero(post & (z<0))
    return dict(hero=Hero("lead",345,890),score=Score(), perch=i, up=along[i],
                right=x[i]>0, bend=(.083*hip[i]+.095*barb[i]).astype(np.float32),
                lace=cross[i], joint=cube.corners[i], foot=foot,
                floor=np.where(z[foot]>.96,abs(x[foot]),2.-z[foot]), toes=cross[foot],
                roof=rafters, depth=1.-z[rafters], wing=x[rafters]>0,
                back=back, trunk=y[back], far=x[back]>0, steps=0, base=0, voice=9.,
                kick=9.,snap=9.,calls=[], tilt=.5, clock=0., hop=.46, here=.46, head=.46,
                count=0, bass=0., tip=0., squawk=9.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",345,890),steps=0,base=0,voice=9.,kick=9.,snap=9.,
                 calls=[],clock=0.,hop=.46,here=.46,head=.46,count=0,bass=0.,tip=0.,squawk=9.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(base=e.beats,steps=0,calls=[],squawk=0.,hop=2.38)
    v["clock"] += b
    v["squawk"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap or s.drop else v["snap"]+b
    v["bass"] += (e.rumble-v["bass"])*(1.-np.exp(-b/.11))
    n,t = e.beats-v["base"],v["clock"]
    act = s.scene%4
    flip = n//8%2
    split = n//16%2
    show = max(0.,min(1.,(10-s.since)/2))
    go = max(s.drive,show)
    first = bool(s.drops and s.calm<6) ^ f.pad["Polly first"].active
    bass = v["bass"]
    # The bird climbs in threes. Beak first, then belly and trailing foot.
    # She rocks in place in the quiet, and leaps to the top at the drop.
    if e.beat and not s.drop and go>.25:
        v["steps"] += 1
        step = v["steps"]//3
        if act==0:
            perch = (0,1,2,3,4,3,2,1)[step%8]
        elif act==1:
            perch = (4,2,3,1,2,0)[step%6]
        elif act==2:
            perch = (1,4,0,3)[step%4]
        else:
            perch = (0,2,4,2)[step%4]
        if v["steps"]%3==0:
            v["hop"] = .44+.49*perch
    if e.snap and v["hop"]>1.78 and go>.45:
        v["hop"] = 2.6 if v["hop"]<2.18 else 1.93
    v["head"] += (v["hop"]-v["head"])*(1.-np.exp(-b/.12))
    v["here"] += (v["head"]-v["here"])*(1.-np.exp(-b/.49))
    v["tip"] += (v["here"]-v["tip"])*(1.-np.exp(-b/.65))
    v["voice"] += b
    # Keep a short score of live attacks, including pitch turns within
    # a sustained squeak. Each gets an exact copy delayed in beats.
    if h.note or (h.on and abs(h.pitch-v["tilt"])>.17 and v["voice"]>.24) or s.drop or f.pad["Squawk"].pressed:
        v["count"] += 1
        v["voice"],v["tilt"] = 0.,h.pitch
        centre = .4+1.74*h.pitch+.29*(v["count"]%2)
        if flip:
            centre = 2.8-centre
        if f.pad["Squawk"].pressed:
            v["squawk"] = 0.
        v["calls"] = v["calls"][-4:]+[[0.,centre,first,1 if v["count"]%2 else -1]]
    spread = max(show,max(0.,1.-v["squawk"]/2))
    delay = f.knob["Reply"]*(1. if not split else .72)
    # Feet stamp outwards along the floor. In the answering phrase the
    # two halves start at the corners and knock together in the middle.
    j = v["foot"]
    u = v["floor"]
    k = v["kick"]
    step = 2.8*k
    if flip and act!=2:
        step = 1.54-step
    strike = np.clip((.43-abs(u-step))*12,0,1)*max(0.,1.-.72*k)
    talon = abs(u-(.15+.87*bass))<.14+.12*go
    red = (strike*.98+talon*.44)*(.28+.72*go)
    green = (v["toes"]*bass+.6*talon*(1.-strike))*go
    for ch in range(3):
        rgb[j,ch] = red*c["scarlet"][ch]+green*c["lime"][ch]
    # Snare throws the wings back. Hats tick the short coverts between them.
    j = v["roof"]
    d = v["depth"]
    swing = v["snap"]
    rake = np.clip((.45-abs(d-2.7*swing))*12,0,1)*max(0.,1.-.67*swing)
    hat = min(1.,e.air*3.2)*max(0.,1-abs(f.audio.beat-.5)*5.4)
    feathers = ((d*2.6+.35*v["wing"]+.5*flip)%1)<.46
    fan = feathers*spread*(.82+.18*np.cos(d*5.-t*3))
    rgb[j] += c["scarlet"]*(rake*(.24+.76*go)+fan)[:,None]
    rgb[j] += c["lime"]*(feathers*hat*go*.78)[:,None]
    j = v["back"]
    sway = (.24+.43*bass)*(2*v["far"]-1)
    bars = abs(v["trunk"]-sway)<.14+.36*bass
    rgb[j] += c["leaf"]*(bars*go*.65)[:,None]
    # Polly. Her eye is separated from the hooked bill by a black notch.
    j,u = v["perch"],v["up"]
    right = v["right"]
    lean = v["bend"]
    head = v["head"]+.07*np.sin(2.1*t)+.13*h.level
    gap = u-head
    bill = (gap>.14)&(gap<.34+.14*h.level-.6*lean)&right
    eye = (abs(gap-.045)<.046)&right
    belly = (u>v["here"]-.39+lean)&(gap<.095)&right
    tail = (v["tip"]-u+lean)/f.knob["Tail"]
    plume = (tail>.31)&(tail<.94+.36*go)&right
    red = np.maximum(belly*.87,plume*(.32+.44*go))
    green = ((tail>.64)&plume&(lean>0))*.8
    yellow = np.maximum(eye*.92,bill*(.55+.45*h.level))
    # Lime ripples from the throat, with a pale tip. The echo pitches
    # up cheekily. On the second drop it flies down instead.
    dark = (1.-.26*h.shine)*s.light*(.22+.78*min(1.,s.togo/8))
    rgb *= dark
    red *= dark
    green *= dark
    clear = np.maximum(eye,bill).astype(np.float32)
    for call in v["calls"]:
        age,centre,leads,sign = call
        call[0] += b
        for copy in (0,1):
            a = age-copy*delay
            if not 0<=a<1.12:
                continue
            side = right if leads!=bool(copy) else ~right
            perch = (2.85-centre if copy and s.drops>=2 else centre+.19*copy)
            off = (u-perch)*sign-lean
            width = .29+.09*go+.11*spread
            hook = (off>-.19)&(off<width)&side
            notch = (off>width+.07)&(off<width+.26)&side
            power = max(0.,1.-a/1.12)**1.4
            green = np.maximum(green, (hook+.64*notch)*power)
            yellow = np.maximum(yellow, (hook&(off>width-.14))*power)
            clear = np.maximum(clear, side*(abs(off)<width+.11)*min(1.,power*2.))
            red *= 1.-hook*power
    v["calls"] = [q for q in v["calls"] if q[0]<delay+1.12]
    crown = v["joint"]&v["lace"]
    red = np.maximum(red,crown*(.20+.63*e.crack)*go*dark)
    # A giant tail unfurls in bar one, then breaks into separate quills.
    if spread:
        if s.drops<2:
            q = (u*1.65+lean-.72*v["squawk"]*(2*right-1))%1
            fan = spread*(1.-clear)
        else:
            # The second tail parts in large fans from the two shoulders.
            q = (abs(u-2.)*1.12+lean-.62*v["squawk"])%1
            fan = spread*(1.-clear)*np.where(right,.74,1.)
            q = np.where(right,q,1.-q)
        main = (q<.41)*fan*.93
        trim = ((q>.61)&(q<.84))*fan*.8
        red = np.maximum(red,main if s.drops<2 else trim)
        green = np.maximum(green,trim if s.drops<2 else main)
    for ch in range(3):
        rgb[j,ch] = red*c["scarlet"][ch]+s.hero_light*(green*c["lime"][ch]+yellow*c["beak"][ch])
    rgb *= min(1.,.16+3*f.energy)
