"""Catching Plays on a blackboard. Lime O receivers draw routes in chalk
around the purple X defence. Each syllable throws a spiral to the next O.
The kick snaps the line, bass moves the chains and the snare blitzes.
At the drop the chalk comes alive and overruns the end zone. On the
second down the defence intercepts and the whole play runs backwards.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Catching Plays", "artist": "Destructo, Wax Motif, Pusha T, Starrah", "bpm": 128.0, "seconds": 272}
SWATCHES = {"turf":"#71fa0b","chalk":"#f7ffd6","defence":"#a419ff","deep":"#4e00bc"}
KNOBS = {"zip":Knob(1,.45,1.9), "route":Knob(1,.55,1.5)}
PADS = {"throw":Pad("fire","chalk"),"intercept":Pad("toggle","defence")}


def setup(cube):
    x,y,z = cube.xyz.T/1.3
    # Distance around the front and rear diagrams in yards of one edge.
    # Origin bottom left, reading up the left post to the crossbar.
    edge = np.flatnonzero(cube.posts | (cube.rails & (abs(z)>abs(x))))
    depth = np.flatnonzero(cube.rails & (abs(z)<=abs(x)))
    i = edge
    yard = np.where(cube.posts[i],np.where(x[i]<0, .5+.5*y[i],2.5-.5*y[i]),
                    np.where(y[i]>0,1.5+.5*x[i],3.5-.5*x[i])).astype(np.float32)
    j = np.flatnonzero(cube.corners)
    vertex = np.where(x[j]<0,y[j]>0,2+(y[j]<0)).astype(int)
    return dict(hero=Hero("voice",340,1030),score=Score(), edge=edge,depth=depth,
                yard=yard, side=np.floor(yard), post=cube.posts[i], top=y[i]>0,
                front=z[i]>0, line=z[depth]*.5+.5, high=y[depth]>0, left=x[depth]<0,
                corner=j,vertex=vertex, cross=cube.diagonals[j], close=z[j]>0,
                plays=[],target=0, kick=9.,rush=9.,clock=0.,down=0,chain=0.,gain=0.,
                start=0,calls=0,slot=-1)


def mark(rgb,i,col,a):
    for k in range(3):
        rgb[i,k] += a*col[k]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(plays=[],target=0,down=0,chain=0.,gain=0.,kick=9.,rush=9.,
                 start=0,calls=0,slot=-1,hero=Hero("voice",340,1030))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,down=v["down"]+1,plays=[],target=0,chain=0.,gain=0.)
        if f.track and f.track.phrase and f.track.elapsed is not None:
            v["down"] = max(1,sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                                  for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed))
    n = e.beats-v["start"]
    flip = (v["down"]==2) ^ f.pad["intercept"].active
    way = -1 if flip else 1
    formation = (n//16 + v["down"])%4
    switch = n//8%2
    blitz = max(0.,min(1.,(11-s.since)/3))
    go = max(s.drive,blitz)
    v["clock"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["rush"] = 0. if e.snap or s.drop else v["rush"]+b
    k,r = v["kick"],v["rush"]
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else k%1
    slot = int(phase*4)
    if slot!=v["slot"]:
        v["slot"] = slot
        if slot and e.rumble>.22:
            v["gain"] += (.045+.092*e.rumble)*way*(1-2*switch)
    v["chain"] += (v["gain"]-v["chain"])*(1-np.exp(-b/.09))
    # A short pass, an out and up, or a double reverse. Keep the last
    # few throws in flight so the quick calls never erase one another.
    if h.note or f.pad["throw"].pressed or s.drop:
        v["calls"] += 1
        start = v["target"]
        turn = way*(1 if (v["calls"]%4!=0 or formation==0) else -1)
        span = turn*(2 if h.pitch>.56 or s.drop else 1)
        if s.drop:
            span = way*3
        v["target"] = (start+span)%4
        v["plays"] = v["plays"][-3:]+[[0.,start,span]]
    ink,other = (c["defence"],c["turf"]) if flip else (c["turf"],c["defence"])
    i,u = v["edge"],v["yard"]
    front,post = v["front"],v["post"]
    field = np.where(front,1.,.08+.10*blitz).astype(np.float32)
    # The ends run patterns. The first is a deep crossing route. Then
    # a curl back to the line, paired slants, finally a sideline scramble.
    a = u-v["side"]
    if formation==0:
        route = a
    elif formation==1:
        route = 2*abs(a-.5)
    elif formation==2:
        route = np.where(v["side"]<2,a,1-a)
    else:
        route = 1-a
    if switch:
        route = 1-route
    d = route-v["chain"]
    dash = abs(d*5-np.rint(d*5))
    length = (.31+.29*e.rumble+.14*blitz)*f.knob["route"]
    on = (dash<.16+.04*go)&(route<length)
    mark(rgb,i,ink,on*field*(.45+.32*go+.19*blitz))
    # The line of scrimmage snaps apart horizontally. The purple defence
    # arrives from above, wrapping the front corners on the backbeat.
    goal = abs(a-.5)
    snap = abs(goal-.38*min(1.,k*2.1))
    mark(rgb,i,ink,(snap<.104)*(~post)*field*max(0.,1-k)*(.46+.58*go))
    slide = np.where(v["side"]<1,a,1-a)
    strike = abs(slide-.98+min(.89,r*1.55))
    mark(rgb,i,other,(strike<.19)*post*field*max(0.,1.16-r)*(.42+.66*go))
    # A block of tacklers reaches the opposite line at the drop.
    if blitz:
        lane = (u*way-.5*s.since)%2
        if v["down"]>=3:
            lane = (abs(u-2)-s.since*.69)%1
        mark(rgb,i,other,(lane<.32)*field*blitz*.78)
    # The chains move downfield with the low end. Hat taps set the yard markers.
    j = v["depth"]
    yards = v["line"]
    target = .18+.59*e.rumble
    pos = np.where(v["left"]==bool(switch),yards,1-yards)
    mark(rgb,j,c["deep"],(abs(pos-target)<.133)*(.46+.54*go))
    hat = min(1.,e.air*3)*max(0.,1-abs(phase-.5)*5)
    mark(rgb,j,ink,((yards*7)%1<.28)*(.18+.67*hat+.32*blitz)*(v["high"]|bool(switch)))
    if blitz:
        mark(rgb,j,ink,(abs(pos-(s.since*.56)%1)<.14)*blitz*.72)
    j = v["corner"]
    vertex = v["vertex"]
    receiver = ((vertex-v["target"])%2==0)
    active = v["close"] | ((blitz>.5)&(vertex%2==switch))
    mark(rgb,j,ink,active*receiver*(~v["cross"])*(.42+.28*go+.28*e.thump))
    mark(rgb,j,other,active*(~receiver)*v["cross"]*(.55+.45*e.crack))
    rgb *= s.light*(.28+.72*min(1.,max(0.,s.togo/8)))*(1-.28*h.shine)*(.82+.18*blitz)
    # Chalk spiral with a long stitched wake and a bright catch in the O.
    light = s.hero_light*(.47+.53*min(1.,max(0.,s.togo/5)))
    for play in v["plays"]:
        age,start,span = play
        play[0] += b*f.knob["zip"]
        progress = min(abs(span),age*2.7+.09)
        trail = (progress-(u-start)*np.sign(span)+.09)%4
        fade = min(1.,max(0.,(abs(span)/2.7+.48-age)*2.8))
        body = np.clip(1-trail/.61,0,1)*(.23+.46*(np.cos(39*trail)>.0))
        head = trail<.145
        rgb[i[front & (trail<.22)]] *= 1-.94*fade
        mark(rgb,i,c["chalk"],np.where(head,1.,body)*front*fade*light)
        if progress>=abs(span):
            catch = v["close"]&(vertex==(start+span)%4)&(~v["cross"])
            mark(rgb,j,c["chalk"],catch*fade*light)
    v["plays"] = [p for p in v["plays"] if p[0]<abs(p[2])/2.7+.48]
    rgb *= .35+.65*min(1.,3.5*f.energy)
