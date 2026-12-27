"""Push the tempo by turning up the heat. Katy pushes a bead of mercury up
the left post. Beyond the glass a cricket rubs two green wings together,
faster for each degree. The breakdown leaves its black bow hanging over the
scale. One drop boils the thread over the roof, waking all eight crickets.
The next cracks the bulb as well, sending a contrary stream round the floor.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Sub Focus & Katy B - Push The Tempo (Extended Mix) (2025)", "artist": "", "bpm": 175.0, "seconds": 194}
SWATCHES = {"mercury": "#fa1004", "ember": "#ff4308", "wing": "#09e64c",
            "glass": "#b6ff91", "hot": "#ffd7a0"}
KNOBS = {"degrees": Knob(0.,-.38,.38), "chirp": Knob(1.,.42,1.75)}
PADS = {"boil": Pad("fire","mercury"), "swarm": Pad("hold","wing")}


def setup(cube):
    x,y,z = cube.xyz01.T
    left = (x<.5)&(z>.5)
    post = np.flatnonzero(cube.posts & left)
    axis = np.abs(cube.xyz).argmin(1)
    rim = np.flatnonzero((axis!=1)&~cube.diagonals)
    u = np.where(axis==0, np.where(z>.5,x,3-x), np.where(x>.5,2-z,3+z))
    near = (x>.5)*4+(y>.5)*2+(z>.5)*1
    # Each corner owns the three half-edges growing out of its socket.
    wing = np.flatnonzero(~(left & cube.posts))
    d = np.linalg.norm(cube.xyz-cube.corner_xyz[near],axis=1)/2.6
    skew = np.where(axis==0,1.,np.where(axis==1,-1.,.45)).astype(np.float32)
    return dict(score=Score(), voice=Hero("voice",330,1010), post=post, height=y[post],
                outside=z[post]>.94, rim=rim, around=u[rim], high=y[rim]>.5,
                wing=wing, side=near[wing], distance=d[wing].astype(np.float32),
                skew=skew[wing], diag=cube.diagonals[wing], corner=cube.corners[wing],
                bulb=np.flatnonzero(cube.corners & left & (y<.5)),
                temp=.21, pulse=9., slap=9., kick=9., boil=99., call=0,
                start=0, phase=np.arange(8)*.13, turn=1, heat=0., second=False)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(voice=Hero("voice",330,1010),temp=.21,pulse=9.,slap=9.,kick=9.,
                 boil=99.,call=0,start=0,phase=np.arange(8)*.13,turn=1,heat=0.,second=False)
    h = v["voice"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop or f.pad["boil"].pressed:
        v.update(boil=0.,temp=1.,start=e.beats,phase=np.zeros(8))
        v["second"] = s.drops>=2
        if f.track and f.track.phrase:
            v["second"] |= sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                               for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.1)>1
    v["boil"] += b
    t = v["boil"]
    flood = max(0.,min(1.,(12-t)/3))
    go = max(s.drive,flood)
    n = e.beats-v["start"]
    mirror = n//8%2
    pair = n//16%2
    act = (s.scene+int(v["second"]))%3
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["slap"] = 0. if e.snap else v["slap"]+b
    if e.snap:
        v["turn"] *= -1
    v["pulse"] += b
    if h.note:
        v["pulse"] = 0.
        v["call"] = (v["call"]+1)%4
        v["heat"] = min(.34,v["heat"]+.12)
    v["heat"] *= np.exp(-b/2.1)
    target = .09+.22*go+.11*h.shine+.61*e.lift+.73*v["heat"]+f.knob["degrees"]
    v["temp"] += (min(1.,max(.08,target))-v["temp"])*(1-np.exp(-b/(.48 if target>v["temp"] else 4.)))
    temp = max(v["temp"],flood)
    # A bow opens on the outstroke and cuts a black notch through the
    # return stroke. Crickets in back answer in slower, unrelated metres.
    ids = np.arange(8)
    front = ids%2==1
    top = (ids&2)>0
    right = ids>3
    free = np.array([.56,.84,.74,1.,.68,1.13,.91,1.])
    rate = (.14+.139*int(5*temp))*f.knob["chirp"]
    v["phase"] += b*rate*(free*(1-flood)+flood)
    phase = v["phase"] + (right^bool(mirror))*.5*pair
    strike = np.abs(2*(phase%1)-1)
    if flood:
        strike = np.abs(2*((phase+.5)%1)-1)
    pulse = np.exp(-v["pulse"]/.52)
    singer = (7,5,3,7)[v["call"]]
    wide = max(flood,float(f.pad["swarm"].held))
    power = np.where(front,.31+.53*go,.04+.38*go)
    power[7] = .86
    power[singer] = 1.
    if act==1:
        power = power*np.where(top^right^bool(mirror),1.,.53)
    elif act==2:
        power = power*np.where(top==bool(mirror),.58,1.)
    power = np.maximum(power,wide*np.where(front,1.,.74))
    reach = .14+.058*go+.058*wide+.046*e.rumble
    reach = reach*(.57+.59*strike)+.09*(ids==singer)*pulse
    reach += .083*e.crack*(top ^ bool(mirror))
    # Far crickets take turns answering, all four sound on the boil.
    reach *= np.where(front,1.,.26+.34*(top^right^bool(mirror))+.36*wide)
    j,who,d = v["wing"],v["side"],v["distance"]
    edge = reach[who]
    slit = .104+(.05+.085*temp)*strike[who]+.048*v["skew"]*v["turn"]
    cut = np.abs(d-slit)
    wing = (d<edge)&(cut>.044)&(~v["corner"] | v["diag"])
    weight = power[who].astype(np.float32)
    rgb[j[wing]] += c["wing"]*(.66*weight[wing,None])
    # A bass note extends a dark red serrated leg behind each green wing.
    leg = (d<edge+.058)&(d>edge)&(v["skew"]<1)
    rgb[j[leg]] += c["ember"]*((.29+.59*e.rumble)*weight[leg,None])
    # Actual snare attack runs from one pair of knees out to the toes.
    snap = np.abs(d-.06-.82*v["slap"])
    scrape = (snap<.062)&(weight>.3)&(v["skew"]*v["turn"]>0)
    rgb[j[scrape]] += c["glass"]*(.51*weight[scrape,None])
    bright = (who==singer)&(d<.141+.195*pulse)&(cut>.032)
    rgb[j[bright]] += c["glass"]*max(.66*pulse,.42*h.level)

    # A kick squeezes the bulb, firing a red pressure wave under the frame.
    i,u,up = v["rim"],v["around"],v["high"]
    distance = np.minimum(u,4-u)
    kick = np.abs(distance-2.15*v["kick"])
    rgb[i[(kick<.21)&~up]] += c["ember"]*(.38+.55*go)
    if flood:
        # The leading end laps the roof, the broken tail goes back into the glass.
        trail = (t*1.23+.31-u)%4
        opening = (u<t*1.23+.58)|(t>3.2)
        red = up & opening & (trail<1.34)
        rgb[i[red]] += c["mercury"]*flood
        rgb[i[up & (trail<.23)]] += c["hot"]*.78*flood
        if v["second"]:
            under = (t*1.63+u)%4
            rgb[i[~up & (under<1.33)]] += c["mercury"]*flood
            rgb[i[~up & (under<.28)]] += c["hot"]*.69*flood
    # The scale and the red meniscus. A syllable throws a hot bead up
    # the unfilled length and it falls back into the column.
    i,y,out = v["post"],v["height"],v["outside"]
    level = .135+.735*temp
    tick = np.abs(y*12-np.rint(y*12))<.112
    rgb[i[tick & (~out | (y>level))]] += c["glass"]*.38
    rgb[i[(y<level)&out&~tick]] += c["mercury"]*(.72+.24*e.rumble)
    rgb[i[np.abs(y-level)<.045]] += c["hot"]*(.44+.49*h.level)
    bead = level+(.9-level)*max(0.,1-(v["pulse"]*2.3-1)**2)
    rgb[i[np.abs(y-bead)<.059]] += c["ember"]*max(pulse,h.shine)
    rgb[v["bulb"]] += c["mercury"]*(.37+.55*e.thump)
    rgb *= min(1.,.21+f.energy*3)*min(1.,.24+.095*s.togo)*max(s.light,.77*s.hero_light)
