"""Horizon. Seen over the sea, a mast appears before its tower does.
A guitar phrase brings another roof over the curve of the water. The
kick sends a teal bow wave across the hull and the snare lights the high
clouds from below. At landfall the city lifts clear, throwing copper
reflections all the way to the boat. The next arrivals are from the other
side, then between two banks, and finally under a bridge of sunset."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Horizon", "artist": "Tycho", "bpm": 122.0, "seconds": 249}
SWATCHES = {"sea":"#008e9a", "foam":"#56f5de", "glass":"#ff6b20", "sun":"#ffd295", "copper":"#d44714"}
KNOBS = {"swell":Knob(1,0,2), "height":Knob(1,.5,1.5)}
PADS = {"landfall":Pad("fire","glass"), "high tide":Pad("hold","foam")}


def setup(cube):
    x,y,z = (cube.xyz/1.30).astype(np.float32).T
    pier = np.flatnonzero(cube.posts)
    # Each of the four chords of a post carries its own skyline.
    block = ((x[pier]>0)*4+(abs(x[pier])>.88)*2+(abs(z[pier])>.88)).astype(int)
    row = np.floor((y[pier]+1)*10).astype(int)
    window = cube.rng.uniform(.26,.86,(8,24)).astype(np.float32)
    sea = np.flatnonzero((y<-.75)&(z>-.74))
    sky = np.flatnonzero((y>.75)&(z>.74))
    front = (z[pier]>0)
    return dict(hero=Hero("lead",285,640),score=Score(),x=x,y=y,z=z,p=pier,block=block,
                pane=window[block,row],front=front,sea=sea,sky=sky,
                water=np.where(abs(x[sea])<.76,x[sea],np.sign(x[sea])*(1.76-z[sea])),
                clock=0., tide=0.,boat=0.,approach=0.,lift=0.,arrive=99.,bank=0,
                flare=np.zeros(8,np.float32), pitch=.4, note=9.,hits=0,kick=9.,
                snap=9.,low=0.,start=0,cloud=0., bridge=0.)


def light(rgb,i,tone,power):
    where = np.flatnonzero(power>.007)
    if where.size:
        rgb[i[where]] += tone*power[where,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",285,640),approach=0.,lift=0.,arrive=99.,bank=0,
                 note=9.,hits=0,kick=9.,snap=9.,low=0.,start=0,bridge=0.)
        v["flare"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    t = v["clock"]
    v["arrive"] += b
    if s.drop or f.pad["landfall"].pressed:
        v.update(start=e.beats,arrive=0.,bank=v["bank"]+1,approach=.22)
        if s.drop and f.track and f.track.phrase:
            v["bank"] = max(s.drops,sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                                        for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)))
    age = v["arrive"]
    bank = v["bank"]
    n = e.beats-v["start"]
    first = max(0.,min(1.,(11-age)/3))
    go = max(s.drive,first)
    act = (s.scene+bank)%4
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.21))
    v["tide"] += (float(f.pad["high tide"].held)-v["tide"])*(1-np.exp(-b/1.3))
    low = v["low"]
    v["boat"] += b*(.044+.085*go+.16*low)
    v["note"] += b
    v["flare"] *= np.exp(-b/1.24)
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.15 and v["note"]>.30):
        v.update(note=0.,pitch=h.pitch,hits=v["hits"]+1)
        v["approach"] = min(1.,v["approach"]+.066)
        tower = (v["hits"]%2)*4+min(3,int(4*h.pitch))
        v["flare"][tower] = 1.
        if bank>=3:
            v["flare"][7-tower] = .73
    v["approach"] *= np.exp(-b/39)
    chorus = (f.track.phrase.kind=="chorus" if f.track and f.track.phrase else s.storm>.58)
    target = max(first,float(chorus),.045+.25*v["approach"]+.052*go)
    v["lift"] += (target-v["lift"])*(1-np.exp(-b/(.32 if first else 3.5)))
    lift = v["lift"]
    if not chorus and not first:
        lift *= min(1.,.1+.09*t) if bank==0 else .87
    if s.togo<8:
        lift *= .34+.66*max(0.,s.togo/8)
    v["bridge"] += (float(bank>=4 and chorus)-v["bridge"])*(1-np.exp(-b/1.4))
    flare = max(h.level,np.exp(-v["note"]/.56))
    # From the top down the sun catches the tower shoulders, then the
    # window panes. Different ranks of towers lead on each approach.
    i = v["p"]
    y,x = v["y"][i],v["x"][i]
    front,block = v["front"],v["block"]
    near = np.where(front,1.,.39).astype(np.float32)
    heights = np.array([.56,.95,.73,1.27,.91,.77,1.13,.64],np.float32)
    order = (block+(2 if bank==2 else 0)+n//16%2*4)%8
    if bank==3:
        order = np.minimum(block,7-block)
    sun = v["flare"][block]
    waterline = -.33+.34*v["tide"]+.092*np.sin(.30*t+x*1.88)*f.knob["swell"]
    above = y-waterline
    reach = (heights[order]*lift+.11*sun+.05*low)*f.knob["height"]
    if bank>=4:
        reach += .17*v["bridge"]
    elif bank and chorus:
        # The nearer bank slips past in parallax, revealing a low quay.
        reach *= 1.-.43*np.maximum(0.,np.sin(.39*t+2.2*x+block*.27))*(1-first)
    below = reach-above
    city = (above>.03)&(below>0)&(front | ((abs(x)>.87)&(lift>.67)))
    bars = (y*8.4+.14*block)%1
    windows = (bars<.58+.185*first)
    light(rgb,i,c["glass"],city*windows*v["pane"]*near*(.62+.38*go+.45*first))
    light(rgb,i,c["sun"],city*(below<.11)*near*(.7+.54*sun))
    # A mast and a pinpoint catching the guitar high above the roof.
    spire = (below<0)&(below>-.16-.17*sun)&front
    light(rgb,i,c["copper"],spire*(.30+.60*sun)*(heights[order]>.9))
    light(rgb,i,c["sun"],(abs(below+.15+.17*sun)<.052)*front*(.32+.90*sun))
    # The reflected skyline breaks into separate copper ripples and
    # lengthens on the bass. A rising bow wave overtakes it on the kick.
    ripple = np.sin(37*above+v["boat"]*5+3.2*x)
    reflection = (above<0)&(-above<reach*(.44+.50*low+.46*first))
    light(rgb,i,c["copper"],reflection*(ripple>-.12)*near*(.56+.31*low+.22*first))
    light(rgb,i,c["sea"],(abs(above)<.105)*near*(.65+.36*low))
    wave = abs(above+.59-.92*min(1.,1.85*v["kick"]))
    light(rgb,i,c["foam"],(wave<.12)*front*go*max(0.,1-v["kick"]))
    # Water coming along both sides and breaking across the front.
    i = v["sea"]
    u = v["water"]
    crest = abs(u+.18*np.sin(t*.22))
    wake = crest*1.14+v["boat"]+v["y"][i]*.62
    foam = np.cos(6.283*wake)
    side = np.where(v["z"][i]>.74,1.,.55)
    light(rgb,i,c["sea"],(foam>-.08)*side*(.56+.36*low+.24*first))
    k = v["kick"]
    light(rgb,i,c["foam"],(abs(crest-1.98*min(1,k*1.6))<.33)*go*max(0.,1-k))
    glint = np.cos(11*u+v["boat"]*3+.75*np.sin(u*7-t*.41))
    pour = np.clip((age-.33)*1.3,0,1)
    light(rgb,i,c["glass"],(glint>.25-.62*first)*side*(crest>1.86*(1-pour))*lift*(.63+.55*first))
    # Snare on the cloud edges. On the last approach they close overhead.
    i = v["sky"]
    x = v["x"][i]
    sky = abs(x) if act%2 else x*(1-2*(n//8%2))
    snap = v["snap"]
    line = abs(sky-.92+min(2.,2.6*snap))
    light(rgb,i,c["glass"],(line<.33)*go*max(0.,1-snap))
    light(rgb,i,c["copper"],(abs(x)<.98)*(v['y'][i]<.9)*v['bridge']*1.24)
    if first:
        # A single line of copper reaches the boat before breaking into ripples.
        line = abs(crest-2.57+min(2.57,age*1.66))
        light(rgb,v["sea"],c["glass"],(line<.50)*max(0.,1-age/2.4))
    rgb *= s.light*(.24+.76*np.clip(s.togo/8,0,1))
    # Notes touch successive pieces of the one long, thin sunlit cloud.
    v["cloud"] += (1.32*(v["pitch"]-.5)-v["cloud"])*(1-np.exp(-b/.19))
    gap = abs(x-v["cloud"]-.12*np.sin(.38*t))
    light(rgb,i,c["glass"],(gap<.14+.25*flare)*(.36+.48*flare)*s.hero_light)
    light(rgb,i,c["sun"],(gap<.12+.075*flare)*flare*s.hero_light)
    light(rgb,v['p'],c['sun'],city*windows*front*sun*s.hero_light*.70)
    rgb *= min(1.,.21+3.6*f.energy)
