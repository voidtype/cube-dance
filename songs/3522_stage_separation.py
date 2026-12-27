"""The radio edit of the launch poll. Twelve desks vote in pairs, with
two giant preview switches on the front. Each syllable throws a switch
and leaves its yellow interlock closed. Bass growls push the jacks up
under the rocket. The stacks take off together, then split on the
second launch, shedding violet clamps in time with the clap.
In the lull the two banks pass a single question back and forth.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Yeah Yeah - D Ramirez Radio Edit", "artist": "Bodyrox, Luciana, D. Ramirez", "bpm": 126.0, "seconds": 165}
SWATCHES = {"call": "#6b13ff", "reply": "#cd6bff", "go": "#ffbf00", "fuel": "#fc5410", "jet": "#fff5bc"}
KNOBS = {"throw": Knob(1.,.38,1.4), "plume": Knob(1.,.35,1.6)}
PADS = {"yeah": Pad("fire","reply"), "ignition": Pad("fire","go")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    # Desk pairs, ordered front to rear. Front pair is split down the
    # middle so either bank can answer even when the active desk is aft.
    i = np.flatnonzero(cube.edges)
    post = cube.posts[i]
    roof = (y[i]>0) & ~post
    along = np.where(post,y[i],np.where(abs(x[i])<abs(z[i]),x[i],z[i]))*1.30
    near = z[i]>.76
    across = ~post & (abs(x[i])<abs(z[i]))
    row = np.where(post,np.where(near,0,4),np.where(across,np.where(near,1,5),np.where(roof,2,3)))
    bank = np.where(across,(y[i]>0),(x[i]>0)).astype(int)
    j = np.flatnonzero(cube.corners)
    return dict(score=Score(),h=Hero("voice",310,950),synth=Hero("bass",70,255),
                edges=(i,along,abs(along),near,post,roof,row,2*row+bank,np.sign(x[i]),across),
                lamp=(j,z[j]>0,y[j]>0,x[j]>0,cube.diagonals[j]),
                ready=np.zeros(12,np.float32),switch=np.zeros(2,np.float32),
                count=0,t=0.,first=0,kick=9.,clap=9.,blast=99.,pitch=.5,low=0.,
                jack=0.,step=1,stage=0,turn=1,air=9.,last=9.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(count=0,first=0,kick=9.,clap=9.,blast=99.,jack=0.,step=1,stage=0,
                 low=0.,air=9.,last=9.,h=Hero("voice",310,950),synth=Hero("bass",70,255))
        v["ready"][:] = v["switch"][:] = 0
    h,bass = v["h"],v["synth"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    bass.hear(f.audio,e,f.dt,s.span)
    v["t"] += dt
    if s.drop:
        v.update(first=e.beats,stage=s.drops,count=0)
        v["ready"][:] = 0
        if f.track and f.track.phrase:
            v["stage"] = max(1,sum(p.kind=="chorus" and (i==0 or f.track.phrases[i-1].kind!="chorus")
                                   for i,p in enumerate(f.track.phrases) if p.time <= f.track.elapsed))
    n = e.beats-v["first"]
    split = v["stage"]>=2
    flip, reverse = n//8%2, n//16%2
    scene = (s.scene+int(split))%3
    age = v["blast"] = 0. if s.drop or f.pad["ignition"].pressed else v["blast"]+dt
    full = max(0.,min(1.,(10-age)/2))
    go = max(s.drive,full)
    kick = v["kick"] = 0. if e.kick or age==0 else v["kick"]+dt
    clap = v["clap"] = 0. if e.snap else v["clap"]+dt
    if e.snap:
        v["turn"] *= -1
    phase = f.audio.beat if f.audio.bpm else v["t"]%1
    v["air"] += dt
    if .43 < phase < .64 and e.air>.12 and v["air"]>.5:
        v["air"] = 0.
    v["low"] += (max(bass.level,e.rumble)-v["low"])*(1-np.exp(-dt/.12))
    low = v["low"]
    if bass.note:
        v["step"] *= -1
    v["jack"] += ((.48*v["step"]+low*.41-.18)-v["jack"])*(1-np.exp(-dt/.11))
    v["ready"] *= np.exp(-dt/(1.55 if reverse else 1.14))
    v["switch"] *= np.exp(-dt/.71)
    v["last"] += dt
    if h.note or f.pad["yeah"].pressed:
        number = v["count"]%12
        station = ((0,2,1,4,3,5) if not flip else (1,3,0,5,4,2))[number//2]
        hand = (number%2)^reverse
        v["ready"][2*station+hand] = 1
        v["switch"][hand] = 1
        v.update(count=v["count"]+1,pitch=h.pitch,last=0.)
    alive = min(1.,.18+f.energy*3)
    dim = alive*s.light*(.18+.82*min(1.,max(0.,s.togo/8)))
    i,u,m,front,post,roof,row,desk,x,across = v["edges"]
    floor = ~roof & ~post
    def put(mask,colour,power=1.):
        rgb[i[mask]] += c[colour]*dim*power

    # A desk has a dark gap between the key and its latching contact.
    a = v["ready"][desk]
    stem = (u if not reverse else -u)
    if scene==2:
        stem = m*2-1
    stop = -.89+1.72*a
    put((a>.21) & (stem<stop-.12) & (front | (go>.42)),"call",.78)
    put((a>.14) & (abs(stem-stop)<.083),"go",.84)
    # Bass moves a two-piece clamp. One pawl holds on each synth attack.
    direction = x if flip else 1.
    height = v["jack"]*direction
    gap = abs(u-height)
    if scene==1 and not full:
        gap = abs(m-abs(height))
    put(post & front & (gap<.14+.18*low) & (full<.6),"call",.38+.62*go)
    put(post & front & (gap<.083) & (full<.6),"reply",.29+.56*low)
    # The kick throws exhaust from the centre round the lower elbows.
    dist = np.where(across,m,2.-u)
    jet = dist-3.55*kick
    put(floor & (row!=5) & (jet<.43) & (jet>-.51*f.knob["plume"]),"fuel",.06+.9*go)
    put(floor & (row!=5) & (abs(jet)<.16),"jet",.06+.8*go)
    # Backbeat pops the bolts. Hats light alternating warning stripes.
    if clap<.84:
        bolt = abs(u*v["turn"]-min(.82,-.95+clap*2.98))
        put(roof & ((row==2) | front) & (bolt<.36),"go",(.3+.63*go)*(1-clap/.84))
    if v["air"]<.4:
        put((row==2) & ((u*3+flip*.5)%1<.34),"reply",(1-v["air"]/.4)*go)

    # The first ignition climbs. At staging the exhaust starts in
    # the middle and the stages pull apart at opposite ends.
    if full:
        flight = (age%2)/2
        track = m*2-1 if split else u
        y = -1+2.3*(1-(1-flight)**2)
        plume = y-track
        put(post & (plume>-.21) & (plume<.84*f.knob["plume"]),"go",full*.88)
        put(post & (abs(plume)<.18),"jet",full)
        put(post & front & (abs(plume-1.38)<.26),"call",full*.93)
        put((row==2) & (abs(u-.54*np.cos(age*np.pi))<.47),"call",full)
        exhaust = (m*2.55-.65*age)%1
        put(floor & (exhaust<.39) & (row!=5),"fuel",full*.93)
        put(floor & front & (exhaust<.21),"jet",full*.87)

    j,near,high,right,diag = v["lamp"]
    selected = right == bool(v["count"]%2 ^ reverse)
    rgb[j[near & (selected==high) & diag]] += c["call"]*dim*.95
    rgb[j[near & (right==(v["turn"]>0)) & ~diag]] += c["go"]*dim*max(0.,1-clap*1.65)*go
    if full:
        rgb[j[near & ~high & diag]] += c["jet"]*dim*full
    # Two big reply switches always visible. They migrate from the
    # lintel down the sides on the second verse. The newest reply has
    # a pale leading edge, and the other stays latched for one syllable.
    on_posts = ((scene==2) ^ bool(reverse)) and not full
    bank = (x>0).astype(int)
    throw = v["switch"][bank]
    newest = bank == ((v["count"]+1)%2 ^ reverse)
    face = front & (post if on_posts else roof)
    key = (u+1)*.5 if on_posts else m
    if flip:
        key = 1-key
    peak = np.maximum(throw,.56*h.level*newest)
    end = np.minimum(.97,.15+(.44+.32*v["pitch"])*peak*f.knob["throw"])
    mask = face & (key<end)
    rgb[i[mask]] = c["reply"]*(alive*s.hero_light*(.46+.64*peak[mask,None]))
    rgb[i[face & (abs(key-end)<.085)]] = c["jet"]*alive*s.hero_light
    put(face & (key>end+.09) & (key<end+.22),"go",.9)
