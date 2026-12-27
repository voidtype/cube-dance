"""Bad Behaviour. A yellow school ruler overhangs the front of a desk. The singer
flicks its red end, throwing a widening fan down the post. A slate-grey shadow
crosses the room and everyone freezes. The drops recruit the back row, first in
unison, then in contrary motion and finally as eight differently tuned springs."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Bad Behaviour", "artist": "Smalltown DJs/Dances/SkiiTour", "bpm": 124.0, "seconds": 200}
SWATCHES = {"wood": "#ffaf09", "ink": "#ff2012", "chalk": "#fff1bb", "slate": "#8294ab"}
KNOBS = {"overhang": Knob(1.,.62,1.32), "spring": Knob(1.,.55,1.5)}
PADS = {"twang": Pad("fire","wood"), "teacher": Pad("hold","slate")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    i = np.flatnonzero(cube.rails)
    cross = np.abs(x[i])<np.abs(z[i])
    row = np.where(cross,2*(z[i]<0),4+2*(x[i]>0))+(y[i]<0).astype(int)
    # Top front, bottom front, both rear, left and right returns.
    u = np.where(cross,x[i],z[i])*.62+.5
    j = np.flatnonzero(cube.posts)
    p = np.flatnonzero(cube.corners)
    return dict(score=Score(),hero=Hero("voice",345,780),i=i,row=row,u=u,
                lane=np.where(np.abs(y[i])>.91,1.,-1.).astype(np.float32),
                j=j, depth=z[j], left=x[j]<0, y=.5+.62*y[j],
                p=p, right=x[p]>0, top=y[p]>0, front=z[p]>0, diag=cube.diagonals[p],
                phase=np.arange(8)*.65,amp=np.zeros(8), pitch=.4, count=0,
                freq=np.array([1.12,.75,.84,1.03,1.24,.64,.91,1.16]),
                length=np.array([.96,.74,.45,.55,.6,.48,.7,.38]),
                tick=0., note=9., kick=9., snap=9., hush=0., bass=0., start=0, drop=0)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v["amp"].fill(0.)
        v.update(note=9.,kick=9.,snap=9.,hush=0.,bass=0.,start=0,drop=0,hero=Hero("voice",345,780))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["tick"] += b
    v["note"] += b
    if s.drop:
        v.update(start=e.beats,drop=v["drop"]+1)
        if f.track and f.track.phrase:
            v["drop"] = max(v["drop"],sum(p.kind=="chorus" and
                (not j or f.track.phrases[j-1].kind!="chorus") for j,p in enumerate(f.track.phrases)
                if p.time<=(f.track.elapsed or 0)+.20*s.span))
        v["amp"][:] = 1.
        v["phase"][:] = 0.
    n,verse = e.beats-v["start"],v["drop"]
    burst = max(0.,min(1.,(10-s.since)/2))
    go = max(s.drive,burst)
    intro = bool(f.track and f.track.phrase and f.track.phrase.kind=="intro")
    if intro:
        go *= .27
    opposite = (n//8+verse)%2
    swap = (n//16+s.scene)%2
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    k,a = v["kick"],v["snap"]
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.115))
    bass = v["bass"]
    # A growing shadow, then dead still on the final beat.
    caught = f.pad["teacher"].held or s.togo<1.6 or (s.calm>5 and n%16>=13)
    v["hush"] += (float(caught)-v["hush"])*(1-np.exp(-b/.16))
    hush = v["hush"]
    twang = f.pad["twang"].pressed
    amp,phase = v["amp"],v["phase"]
    amp *= np.exp(-b*(.79+.71*h.pitch))
    if h.note or twang:
        v.update(note=0.,pitch=h.pitch,count=v["count"]+1)
        amp[0],phase[0] = 1.,0.
        other = 2+v["count"]%6
        amp[other],phase[other] = 1.,0.
        if twang:
            amp[:] = 1.
            phase[:] = 0.
    if e.kick:
        amp[1::2] = 1.
        phase[1::2] = 0.
    if e.snap:
        amp[2::2] = 1.
        phase[2::2] = 0.
    if verse==1 and burst:
        freq = 1.
    elif verse==2:
        freq = np.where(np.arange(8)%2,.74,1.09)
    else:
        freq = v["freq"]
    phase += b*(1-hush)*freq*(.91+.23*v["pitch"])*f.knob["spring"]
    dx = np.sin(phase*2*np.pi)*amp*(1-hush)
    voice = max(h.level,np.exp(-v["note"]/.55))
    # Every fourth mark cuts right across the ruler. The shorter marks are
    # only on the desk side. Leave black woodcuts as it bends across strips.
    i,row = v["i"],v["row"]
    reverse = np.array([swap,opposite,1-swap,1-opposite,0,1,1,0],bool)
    u = np.where(reverse[row],1-v["u"],v["u"])
    bend = dx[row]*v["lane"]*u*u
    reach = v["length"]*(.60+.23*bass+.12*burst)+.105*dx
    reach[0] = .92-.26*v["pitch"]+.07*dx[0]
    reach[1] += .2*np.exp(-k/.34)
    reach[2:] += .07*burst
    if verse>=3:
        # Two banks slide out from opposite ends like a folding rule.
        reach[1::2] *= .74+.23*np.cos(v["tick"]*1.57)
        reach[0::2] *= .84-.16*np.cos(v["tick"]*1.57)
    end = np.clip(reach*f.knob["overhang"],.16,1.)[row]
    along = u+.123*bend
    unit = (along*12+.25)
    cut = unit-np.floor(unit)
    ink = (cut<.31+.22*(v["lane"]>0)+.17*(np.floor(unit)%4==0))
    # A rotating pair of deskmates answers. At the bell all eight are solid.
    desks = np.arange(8)
    active = (desks<2)|((desks+n//4+verse)%3==0)
    if s.scene%3==2:
        active = (desks<2)|((desks%2)==opposite)
    volume = np.where(active,.22+.52*go,.02)+.20*amp*go
    volume[0] = .65+.28*voice
    volume[1] = .07+.67*go
    volume[2:] *= .19+.74*go
    if intro:
        volume[1:] *= .18
    volume = np.maximum(volume,.99*burst)
    board = (along<end)&(along>.018)&(~ink)
    wood = board*volume[row]*(1-hush)
    tip = (np.abs(along-end)<.039)*volume[row]
    chalk = (row==0)*(np.abs(along-end+.076)<.061)*voice
    if a<1:
        # A piece of chalk skids across the short edges and the top rail.
        skate = (np.abs(u-a*1.25)<.106)*(row%2==0)
        chalk += skate*go*(1-a)*.79
    foot = (row%2==1)*(np.abs(u-.98+min(1.,k*1.35))<.089)*max(0.,1-k)*go
    shade = np.clip((v["u"]-min(1.,s.togo/6))*5,0,1) if s.togo<6 else hush
    light = s.light*(.28+.72*min(1.,max(0.,s.togo/8)))
    for d in range(3):
        rgb[i,d] = light*((wood*c["wood"][d]+(tip+foot)*c["ink"][d])*(1-shade)
                          +shade*board*c["slate"][d]*.54)+chalk*s.hero_light*c["chalk"][d]
    # Persistence of the vibrating tips: open fans, compressed by high notes.
    j,y = v["j"],v["y"]
    front = v["depth"]>0
    endside = v["left"]==bool(swap)
    up = 1-y
    fan = (.19+.35*amp[0]+.34*voice)*(1-.48*v["pitch"])*f.knob["overhang"]
    swivel = .24+.16*dx[0]+.09*voice
    streaks = np.cos(up*32+4*dx[0])>.0
    cap = (up<fan)*streaks*(endside|bool(burst or verse>=3))*front
    stroke = np.abs(up-swivel)<.073
    # Bass lengthens the lower ruler's reflection. A kick knocks it loose.
    low = (.055+.27*bass+.07*burst)
    base = (y<low)&(np.sin(y*26+dx[1]*4)>.04)
    knock = (np.abs(y-1.32*k)<.096)*max(0.,1-k)
    slap = (np.abs(up-1.5*a)<.075)*max(0.,1-a)
    weight = np.where(front,1.,.18*go)
    red = (base*(.29+.48*go)+knock*go)*weight
    yellow = cap*(.56+.42*voice)+slap*go*weight
    bright = front*stroke*(endside|bool(burst))*(.21+.75*voice)
    for d in range(3):
        rgb[j,d] = (red*c["ink"][d]+yellow*c["wood"][d])*light*(1-hush)+bright*s.hero_light*c["chalk"][d]
    p = v["p"]
    pin = (v["right"]==bool(swap))&v["front"]&v["top"]
    cross = (v["top"]^v["right"]^bool(opposite))&v["diag"]&v["front"]
    rgb[p] = (pin*(.55+.35*voice))[:,None]*c["ink"]*s.hero_light
    rgb[p] += ((cross*(.09+.63*bass)*go+burst*(~v["diag"])*v["front"]*.72)*light)[:,None]*c["wood"]
    rgb *= min(1.,.19+3.4*f.energy)
