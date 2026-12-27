"""Maximal Crazy. A gold mass damper swings across the crown of a glass
tower on four thin stays. Each synth attack shoves the tower sideways and
the ball kicks back against it. The drop catches both going the same way.
The ball pounds the end stops, buckling storeys all the way to the ground.
Next it rebounds low, splits into two, then slams from roof to basement."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Maximal Crazy (Radio Edit)", "artist":"Tiësto", "bpm":130.0, "seconds":256}
SWATCHES = {"steel":"#039780", "glass":"#33ffd1", "gold":"#ffa000", "rim":"#fff4b0"}
KNOBS = {"mass":Knob(1.,.55,1.65), "flex":Knob(1.,.15,1.9)}
PADS = {"shove":Pad("fire","gold"), "split":Pad("hold","glass")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    front = z>.75
    post = np.flatnonzero(cube.posts)
    rack = np.flatnonzero(front & (cube.rails | cube.corners))
    edge = np.flatnonzero(cube.rails & (abs(z)<.76))
    return dict(hero=Hero("lead",320,735),score=Score(),x=x,y=y,z=z,front=front,
                face=np.flatnonzero(front),p=post,r=rack,side=edge,
                cord=(abs(x)>.9)&(abs(z)>.9),flip=1.,
                age=99.,pulse=9.,snap=9.,note=9.,pitch=.4,hit=9.,wall=1.,
                beats=0.,swing=0.,speed=0.,force=1.,bow=0.,start=0,drop=0,
                low=0.,count=0,fall=0.,cycle=0.)


def add(rgb,i,tone,light):
    ix = np.flatnonzero(light>.005)
    if ix.size:
        rgb[i[ix]] += tone*light[ix,None]


def weight(v,rgb,c,where,altitude,radius,power):
    # The outer shell is copper gold with a pale cap facing the wind.
    # It slides down the posts at the extremes of its arc.
    i = v["face"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    dx,dy = x-where,y-altitude
    d = np.sqrt(dx*dx+dy*dy+(z-.89)**2)
    body = np.clip((radius-d)*21,0,1)
    shade = np.clip((radius+.105-d)*20,0,1)
    rgb[i] *= (1-.97*shade)[:,None]
    add(rgb,i,c["gold"],body*power*(1.17-.50*d))
    facet = np.clip((.075-abs(d-radius+.088))*18,0,1)
    add(rgb,i,c["rim"],power*body*(.60*facet+.39*(dy>.09)))


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",320,735),pulse=9.,snap=9.,note=9.,hit=9.,age=99.,
                 beats=0.,swing=0.,speed=0.,force=1.,bow=0.,start=0,drop=0,low=0.,
                 flip=1.,count=0,fall=0.,cycle=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    v["beats"] += b
    v["age"] += b
    v["pulse"] = 0. if e.kick or s.drop else v["pulse"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["note"] += b
    v["hit"] += b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.12))
    if s.drop:
        v.update(drop=s.drops,start=e.beats,age=0.,count=0,cycle=0.)
        if f.track and f.track.phrase:
            v["drop"] = max(s.drops,sum(p.kind=="chorus" and (i==0 or f.track.phrases[i-1].kind!="chorus")
                                        for i,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)))
        end = -1. if v["drop"]%2==0 else 1.
        v.update(swing=.88*end,speed=2.3*end,force=end,bow=.85*end,wall=end,hit=0.,
                 fall=float(v["drop"]>=4),flip=end)
    age,drop = v["age"],v["drop"]
    n = e.beats-v["start"]
    act = (s.scene+drop)%4
    gust = np.clip((10-age)*.5,0,1)
    go = max(gust,s.drive)
    low = v["low"]
    storm = max(gust,s.storm if drop else .18*s.drive)
    live = min(1.,.18+3.8*f.energy)
    # A new note means a new load, even when the synth changes pitch
    # without going quiet. The damper has inertia and hard end stops.
    shove = f.pad["shove"].pressed
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.135 and v["note"]>.22) or shove:
        v.update(note=0.,pitch=h.pitch,count=v["count"]+1)
        v["force"] = -v["force"] if v["count"]%4 else (1. if h.pitch>.38 else -1.)
        v["speed"] += v["force"]*(1.25+1.45*h.pitch+2.6*shove)/f.knob["mass"]
    accent = max(.71*h.level,np.exp(-v["note"]/.35))
    v["cycle"] += b*(.165+.10*go+.24*storm+.06*(n//8%2))
    oscillation = np.cos(2*np.pi*v["cycle"])
    load = (.27+.42*go+.67*storm)*oscillation+.32*accent*v["force"]
    if e.kick and storm>.48:
        v["speed"] += (1 if v["speed"]>0 else -1)*1.24
    # Substeps keep the motion stable when a frame arrives late.
    steps = max(1,int(b/.04)+1)
    dt = b/steps
    for _ in range(steps):
        v["speed"] += dt*((load-v["swing"])*12/f.knob["mass"]-2.15*v["speed"])
        v["swing"] += dt*v["speed"]
        if abs(v["swing"])>.93:
            v["swing"] = np.sign(v["swing"])*.93
            if v["hit"]>.26:
                v.update(hit=0.,wall=np.sign(v["swing"]))
            v["speed"] *= -.62
    swing = v["swing"]
    v["bow"] += ((2*storm-1)*swing-v["bow"])*(1-np.exp(-b/.18))
    bow = v["bow"]*f.knob["flex"]
    # Floor diaphragms shear ahead of the footing. Kick compresses
    # them from below, the end stop sends a kink back down the struck side.
    i = v["p"]
    y,x,z = v["y"][i],v["x"][i],v["z"][i]
    struck = x*v["wall"]>0
    kink = np.clip(1-abs(y-.9+2.8*v["hit"])/.40,0,1)*struck
    height = y+.26*x*bow*(1-y*y)+.15*kink+.15*e.thump*(1-y)
    floors = (height*(2.1 if act%2 else 1.5)+.12*np.sign(x)+.18*(z<0))%1
    width = .15+.134*low+.14*gust
    active = v["front"][i] | ((abs(x)>.90)&(y*bow>0)&(go>.4)&(z>-.91))
    power = np.where(z>0,1.,.47)*active*(.39+.52*go+.21*gust)
    add(rgb,i,c["steel"],power*(floors<width))
    add(rgb,i,c["glass"],power*(floors<width*.44)*(.51+.45*low))
    # One stretched cable per post runs down from the top.
    cord = v["cord"][i] & (y>.38-.33*bow*x-.47*storm)
    add(rgb,i,c["glass"],cord*(.30+.36*accent)*np.where(z>0,1.,.54))
    piston = abs(y+.84-1.72*min(1.,v["pulse"]*1.8))
    add(rgb,i,c["glass"],(piston<.21)*(z>0)*go*max(0.,1-v["pulse"])*np.where(z>0,1.,.46))
    add(rgb,i,c["gold"],kink*(.6+.4*storm))
    # Telescoping rams on the sill run towards the middle on bass hits.
    i = v["r"]
    x,y = v["x"][i],v["y"][i]
    dist = abs(x-.34*bow)
    ram = (y<0)&(dist>.85-.48*low-.29*e.thump)
    add(rgb,i,c["steel"],ram*(.36+.61*go))
    add(rgb,i,c["glass"],ram*(dist<.98-.48*low-.29*e.thump)*go)
    # A clap pulls the two cross braces taut. The hats catch their bolts.
    snap = v["snap"]
    cross = f.cube.diagonals[i] & ((x*y>0)==bool(n//8%2))
    add(rgb,i,c["glass"],cross*(.25+.72*e.crack)*go)
    spread = abs(abs(x)-min(1.,snap*2.65))
    add(rgb,i,c["glass"],(y>0)*(spread<.26)*max(0.,1-snap)*go)
    add(rgb,i,c["gold"],(y>0)*(x*v["wall"]>.7)*max(0.,1-2*v["hit"]))
    j = v["side"]
    z = v["z"][j]
    hat = min(1.,e.air*3.)*max(0.,1-abs(f.audio.beat-.5)*5)
    add(rgb,j,c["glass"],((z*3.3)%1<.26)*hat*(v["y"][j]>0))
    add(rgb,j,c["steel"],(abs(z-.55*swing)<.12+.235*low)*go*(v["y"][j]<0))
    if gust:
        add(rgb,j,c["glass"],(abs(z+.6*bow)<.38)*gust)
        add(rgb,i,c["glass"],f.cube.diagonals[i]*gust*.62)
    dim = .18+.82*np.clip(s.togo/8,0,1)
    rgb *= s.light*dim*(1-.23*accent)
    # The first drop hammers the roof. The second runs down one wall,
    # the third has a counterweight, the last inverts the whole mechanism.
    split = f.pad["split"].held or (drop==3 and storm>.51)
    deep = drop==2 and storm>.5
    invert = drop>=4 and n//4%2==0 and storm>.5
    if min(v['fall'],1-v['fall'])<.04:
        v['flip'] = 1. if swing>=0 else -1.
    v["fall"] += (float(bool(invert))-v["fall"])*(1-np.exp(-b/.18))
    altitude = .808-(.73 if deep else .42)*abs(swing)**3
    # The inversion follows the posts around the perimeter, never across air.
    cross = 1-abs(1-2*v["fall"])
    pos = swing+(.88*v['flip']-swing)*min(1.,cross*2.55)
    altitude *= 1-2*v["fall"]
    radius = .318+.106*accent+.065*gust+.058*np.exp(-v['note']/.21)
    power = (.78+.43*accent+.20*gust)*s.hero_light*(.39+.61*dim)
    # In the last storm a trail of gold marks the entire length
    # of the struck ram, then contracts back toward the ball.
    if drop>=4 and storm>.5:
        i = v["p"]
        gap = abs(v["y"][i]-altitude)
        contact = (v["x"][i]*pos>.40)&v["front"][i]
        add(rgb,i,c["gold"],contact*(gap<.44+1.18*max(cross,1-v["hit"]))*power*.78)
    if split:
        weight(v,rgb,c,-pos,-altitude,radius*.89,power*.88)
    weight(v,rgb,c,pos,altitude,radius,power)
    rgb *= live
