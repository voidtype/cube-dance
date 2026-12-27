"""A backyard ultra for The Road Goes On Forever. Each whistle pushes the
mustard vest out in front of a dwindling pack. They wait for the hour in
the near left corner. A long blue afternoon gives way to headlamps.
On the drop only mustard leaves. The miles come back as luminous running
tracks rising behind it. After the second start the track stands on end,
and the runner races its own ghost up the other side of the arch."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Road Goes On Forever", "artist": "High Contrast", "bpm": 173.0, "seconds": 341}
SWATCHES = {"vest": "#ffb900", "brick": "#c53912", "teal": "#00ac94",
            "night": "#094cda", "frost": "#4abfff", "lamp": "#fff2b6"}
KNOBS = {"stride": Knob(1., .35, 1.8), "miles": Knob(1., .48, 1.55)}
PADS = {"whistle": Pad("fire","vest"), "pack": Pad("hold","teal")}


def setup(cube):
    x,y,z = (cube.xyz/1.30).T
    # The start is a short way before the front left corner. Distance in edges.
    u,w = x/np.maximum(abs(x),abs(z)), z/np.maximum(abs(x),abs(z))
    track = np.where(w>=abs(u),1+u,np.where(u>=abs(w),3-w,np.where(-w>=abs(u),5-u,7+w)))*.5
    lo,hi = [np.flatnonzero((cube.rails | cube.corners) & mask) for mask in (y<0,y>0)]
    p = np.flatnonzero(cube.posts)
    front = z>.78
    # Distance along each side of the front arch, from the road to the apex.
    arch = np.where(cube.posts,1+y*.5,np.where(y<0,abs(x)*.5,2-abs(x)*.5))
    a = np.flatnonzero(front)
    return dict(score=Score(), lead=Hero("lead",385,1090), low=lo, high=hi,
                track=track, front=front, side=x>0,
                dist=abs((track-.5+2)%4-2), pennant=track[hi]*6.,
                posts=p, height=.5+.5*y[p]/abs(y[p]).max(), bank=(abs(x[p])-abs(z[p]))*.54,
                arch=arch[a], face=a, time=0., lap=0.,
                pitch=.5, whistle=8., snap=9., kick=9., bass=0., count=0,
                start=0, lane=0., race=0, steps=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(time=0.,lap=0.,whistle=8.,snap=9.,kick=9.,race=0,steps=0.,
                 lead=Hero("lead",385,1090),start=0,bass=0.)
    h = v["lead"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(lap=0.,start=e.beats,lane=0.,steps=0.,race=s.drops)
        if f.track and f.track.phrase:
            v["race"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.08)
    n = e.beats-v["start"]
    burst = min(1.,max(0.,(11-s.since)/2))
    go = max(s.drive,burst)
    solo = bool(s.drops and (s.calm<5 or burst) and s.togo>18 and not f.pad["pack"].held)
    second = v["race"]>=2
    leg = s.scene%4
    v["time"] += b
    v["steps"] += b
    v["whistle"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.18 and v["whistle"]>.3) or f.pad["whistle"].pressed or s.drop:
        v.update(whistle=0.,pitch=h.pitch,count=v["count"]+1)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.24))
    bass = float(v["bass"])
    k,clap,age = v["kick"],v["snap"],v["whistle"]
    whistle = np.exp(-age/.52)
    v["lane"] += b*(.095+.26*go+.12*bass)*f.knob["stride"]
    v["lap"] += b*f.knob["stride"]/(8 if solo and leg%2 else 12 if solo else 16)
    hour = v["lap"]%1
    # The pack compresses to a huddle at the gate, then strings out again.
    spread = 1. if solo else min(1.,hour*8,max(0.,(.94-hour)*8))
    runners = 1 if solo else max(2,30-2*int(v["steps"]/16))
    if s.togo<32:
        runners = 2 if s.togo<12 else 6
    if f.pad["pack"].held:
        runners=30
    night = min(1.,v["steps"]/92) if not s.drops else 1.
    progress = hour if solo else min(1.,hour/.90)
    head = 4*progress+.06+.09*whistle*spread
    on = min(1.,.13+3*f.energy)
    # Old cotton vests, alternately long and short strides. Work in the
    # moving pack's coordinates so each pixel only needs its nearest runner.
    i = v["low"]
    part = np.zeros((len(i),3),np.float32)
    track = v["track"][i]
    front = v["front"][i]
    behind = (head-track+.16)%4-.16
    gap = .016+.091*spread
    if solo:
        # A long striped wake, cut off sharply at the ankles.
        streak = (behind>0)*(behind<.39+.92*bass)*((behind*5)%1<.51)
        part += c["night"]*(streak*(.55+.34*bass))[:,None]
    else:
        runner = np.clip(np.rint(behind/gap).astype(int),0,runners-1)
        space = behind-runner*gap-.012*spread*np.sin(runner*2+v["time"]*5)
        shirts = np.array([c["teal"],c["brick"],c["night"],c["teal"]*.72,c["vest"]*.64])
        body = (abs(space)<gap*.247)*(runner>0)
        part += shirts[runner%5]*(body*(.56+.29*front))[:,None]
        part += c["lamp"]*((abs(space+.023)<.006)*night*(runner>0)*.74)[:,None]
    # Heel strikes launch a pair of curved road markings out of the middle.
    r = v["dist"][i]
    heel = r-min(1.62,k*1.85)
    shoe = (abs(heel)<.155)*(1.-min(1.,k))**.6
    part += c["teal"]*(shoe*go)[:,None]
    part += c["lamp"]*((abs(heel)<.072)*shoe*go*.68)[:,None]
    if s.togo<12:
        head = .13+.16*min(1.,s.togo/7)
        behind = head-track
        part += c["frost"]*((abs(track-.13)<.06)*.92)[:,None]
    runner = (abs(behind)<.095+.09*whistle+.04*solo)
    part[runner] = c["vest"]*(.91+.2*whistle)
    part += c["lamp"]*((abs(behind+.072)<.038)*(.44+.56*night))[:,None]

    rgb[i] = part

    # A new horizon every lap. The backbeat tears a gap in the sky
    # and sends a pair of start lights away from the gantry.
    i = v["high"]
    part = np.zeros((len(i),3),np.float32)
    x = v["track"][i]
    front = v["front"][i]
    sun = abs((x-.5-.38*np.sin(v["time"]*.29)+2)%4-2)
    dawn = (.22+.28*np.cos(6.283*hour))*(1-night)
    beam = (sun<.105+.18*bass)*np.maximum(0.,1-sun*1.22)
    part += (c["night"]*(.51+.32*go)+c["brick"]*max(0.,dawn))*(beam[:,None])
    lane = v["dist"][i]
    split = abs(lane-min(1.8,clap*2.25))
    part += c["frost"]*((split<.19)*max(0.,1-clap)*(.42+.58*go))[:,None]
    part += c["lamp"]*((split<.09)*max(0.,1-1.25*clap)*go*.64)[:,None]
    if solo:
        flags = ((v["pennant"]+v["lane"]*2)%1<.29)*(front | ((x<1.75) & (burst>.0)))
        part += c["teal"]*(flags*(.48+.32*burst))[:,None]

    rgb[i] = part

    # Ghost laps. Each one banks across the four rods on a post. At
    # first they climb in parallel, then fold and pass one another.
    i = v["posts"]
    part = np.zeros((len(i),3),np.float32)
    y,right,front = v["height"],v["side"][i],v["front"][i]
    lane = v["lane"]
    slope = v["bank"]*(1 if n//8%2 else -1)
    if solo and (second or leg==2):
        y = np.where(right,1-y,y)
    if leg==3 and solo:
        y = abs(y-.5)*2
    run = y+slope+(~front)*.18
    marks = (run*(3 if solo else 2)-lane)%1
    wide = (.10+.145*bass+.105*burst)*f.knob["miles"]
    track = (marks<wide)*np.where(front,1.,.10+.28*go)
    part += c["night"]*(track*(.54+.46*go))[:,None]
    part += c["frost"]*(track*(marks<.085)*(.32+.52*go))[:,None]
    if solo:
        rise = (s.since*.62)%1.45
        under = rise-run
        ribbon = (under>0)*(under<.25)*np.clip(1-under*2.7,0,1)
        part += c["teal"]*(ribbon*np.where(front,1.,.28)*(.64+.45*burst))[:,None]
    rgb[i] = part
    rgb *= s.light*(.23+.77*min(1.,max(0.,s.togo/8)))

    # The lead is a gold bib on the arch. Each note jumps it forward,
    # leaving a lit number and a ragged tail. On the return both lanes race.
    i = v["face"]
    part = rgb[i]
    side = v["side"][i] == bool(v["count"]%2)
    u = v["arch"]
    if second and solo:
        u = np.where(side,u,2-u)
    stride = .24+1.15*v["pitch"]+.47*min(1.,age*1.8)
    if burst:
        stride = .14+1.78*((s.since*.51)%1)
    lag = stride-u
    weight = np.where(side,1.,.66 if solo else .06)
    bib = (lag>-.104)*(lag<.14+.085*h.level)
    tail = (lag>.21)*(lag<.50)*((lag*9)%1<.48)
    gold = (bib+.52*tail)*weight*(.49+.39*max(whistle,h.level,burst))
    if s.since<1.7:
        gold = np.maximum(gold,(abs(u-1.12*s.since)<.31)*.95)
    part *= (1-.84*gold[:,None])
    part += c["vest"]*(gold*s.hero_light)[:,None]
    part += c["lamp"]*((abs(lag)<.056)*weight*whistle*.66*s.hero_light)[:,None]
    rgb[i] = part
    rgb *= on*.92
