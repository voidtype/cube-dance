"""Two orange halves of a duck bill hinge at the back. The kick shuts
them, offbeats pry them apart and a clap splays the tips. Each vocal chop
tugs a blue necklace through the gap. On the drop the bill bites through
the cord and a string of bulges races down one cheek. Next time both
cheeks gulp, and later a hiccup sends the whole lot back up."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "aNYway", "artist": "Armand Van Helden, A-Trak, Duck Sauce", "bpm": 128.0, "seconds": 325}
SWATCHES = {"bill":"#ff4400", "tip":"#ff9a00", "bead":"#0060ff",
            "shine":"#98edff", "cord":"#002cc6"}
KNOBS = {"gape": Knob(1,.4,1.4), "pearls": Knob(1,.65,1.35)}
PADS = {"gulp": Pad("fire","bead"), "hiccup": Pad("hold","tip")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T.astype(np.float32)
    # Follow a string from one end of the top lintel round a cheek and
    # out along the floor. Index each way, with a half turn at each bend.
    routes = []
    for side in (-1,1):
        i = np.flatnonzero((z>.78) & ((abs(y)>.79)|(side*x>.78)))
        u = np.where(y[i]>.79, .5+.5*x[i]*side,
                     np.where(y[i]<-.79, 2.5-.5*x[i]*side, 1.5-.5*y[i]))
        routes.append((i,u,abs(x[i])>.94))
    j = np.flatnonzero(cube.posts)
    k = np.flatnonzero(~cube.posts)
    return dict(hero=Hero("voice",420,1410), score=Score(), routes=routes,
                posts=j, y=y[j], z=z[j], sign=np.sign(x[j]), chorus=0,
                rails=k, across=x[k], depth=z[k], high=y[k]>0, rim=abs(y[k])>.91,
                diag=cube.diagonals[k], low=0., chew=.5, slap=9., boom=9., age=90.,
                start=0, pitch=.5, syllable=9., pull=0., slide=0., side=1, toss=1,
                phase=0., swing=0.)


def add(rgb,i,colour,power):
    j = np.flatnonzero(power>.01)
    if j.size:
        rgb[i[j]] += colour*power[j,None].astype(np.float32)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",420,1410), start=0, chorus=0, age=90., slide=0., pull=0.,
                 slap=9., boom=9., syllable=9., swing=0., phase=0., low=0., chew=.5)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v["start"] = e.beats
        v["chorus"] = s.drops
        # A cue into a later refrain should still get its double gulp.
        if f.track and getattr(f.track,"phrases",None):
            phrases = f.track.phrases
            v["chorus"] = max(s.drops, sum(p.kind=="chorus" and
                (not j or phrases[j-1].kind!="chorus") for j,p in enumerate(phrases)
                if p.time<=(f.track.elapsed or 0)+.2*s.span))
    n = e.beats-v["start"]
    turn = (n//8)%2
    act = (s.scene+v["chorus"])%3
    v["boom"] = 0. if e.kick or s.drop else v["boom"]+dt
    v["slap"] = 0. if e.snap else v["slap"]+dt
    if e.snap:
        v["toss"] *= -1
    v["phase"] = 0. if e.beat else (v["phase"]+dt)%1
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else v["phase"]
    v["low"] += (e.rumble-v["low"])*min(1.,dt*6.)
    bass = float(v["low"])
    v["syllable"] += dt
    if h.note or (h.on and v["syllable"]>.32 and abs(h.pitch-v["pitch"])>.18):
        v["pull"] += .255 if h.pitch>.48 else .17
        v.update(syllable=0., pitch=h.pitch)
    v["slide"] += min(1.,dt*8.)*(v["pull"]-v["slide"])
    v["swing"] += dt
    if s.drop or f.pad["gulp"].pressed:
        v.update(age=0., side=1 if v["chorus"]%2 else -1)
    else:
        v["age"] += dt
    age = v["age"]
    gulp = min(1.,max(0.,(11.-age)/2.))
    go = max(gulp,s.drive)
    weight = .25+.75*go
    clap = max(0.,1-1.57*v["slap"])
    kick = max(0.,1-1.82*v["boom"])
    air = min(1.,e.air*2.5)
    off = max(0.,1-abs(phase-.51)*3.5)*(.52+.48*air)
    # Upper and lower jaw travel in opposite arcs, snapping shut just
    # before the necklace is sucked in. The far hinge barely moves.
    yaw = .5+.5*float(np.sin(1.15*v["swing"]))
    want = (.20+.75*off+.12*bass-.24*kick)*go+(.29+.38*yaw)*(1-go)
    if age<.42:
        want = 0.
    elif age<2.5:
        want = .81
    if f.pad["hiccup"].held:
        want = .89
    v["chew"] += (want-v["chew"])*min(1.,dt*9.)
    gape = min(.83,float(v["chew"])*f.knob["gape"])
    i,y,z,side = v["posts"],v["y"],v["z"],v["sign"]
    # Each pair has a bright cutting edge and a fat tangerine back.
    jaw = abs(y-.11*clap*side*v["toss"]-.07*(1 if turn else -1))
    dist = jaw-gape*(.52+.48*z)
    broad = .13+.155*bass+.13*gulp
    blade = (dist>0)&(dist<broad)&(z>0)
    hinge = (z<0)&(jaw<.06+.18*bass+.12*gulp)
    add(rgb,i,c["bill"],(blade|hinge)*weight*np.where(z>0,1.,.54))
    add(rgb,i,c["tip"],blade*(dist<.093)*(.69+.31*kick))
    # The bass stretches the corners of the beak towards the hinge.
    i,x,z,up = v["rails"],v["across"],v["depth"],v["high"]
    end = abs(x)
    length = .16+.58*bass+.89*gulp
    cheek = (end>.78)&(z>.81-length)&(z<.87)
    edge = (z>.8)&(end<.81)
    # A black notch on either side of the tip widens with the snare.
    split = abs(end-(.27+.42*clap))<.095+.085*clap
    which = up if (turn==0) else ~up
    reach = .26+.52*kick+.14*bass
    if act==2:
        reach = .8-reach*.57
    beak = edge & ~split & ((end<reach) | which | (gulp>.2))
    if not gulp and act!=1:
        beak &= (which | (end<.12+.46*kick))
    if gulp:
        # The cut cord lashes back along both side rails as the bill snaps.
        lash = (end>.79) & (abs(z-.76+.48*(age%4))<.32)
        add(rgb,i,c["bead"],lash*gulp)
        add(rgb,i,c["tip"],cheek*gulp*.48)
    add(rgb,i,c["bill"],(beak|cheek)*weight*(.64+.35*bass))
    add(rgb,i,c["tip"],(beak|cheek)*v["rim"]*weight*(.36+.48*kick))
    add(rgb,i,c["tip"],edge*split*which*off*air)
    # The clap whips back through both corners in a pair of wedges.
    corner = (end>.79)&(z>.79)
    add(rgb,i,c["bill"],corner*(which | (clap>.18) | (gulp>.1))*(v["diag"]==which)*weight*(.55+.45*clap))
    fan = (end>.79)&(abs(z-.91+v["slap"]*2.2)<.32)
    add(rgb,i,c["tip"],fan*clap*weight)
    rgb *= s.light*(.19+.81*min(1.,s.togo/8))
    # Blue glass. A moving pin of sky sits just off the centre of each
    # bead. A vocal attack plucks one bead out to twice its neighbours.
    both = (v["chorus"]%2==0 and gulp>0) or (s.storm>.58 and act==0)
    reverse = f.pad["hiccup"].held or (v["chorus"]>=3 and 5<age<9)
    direction = v["side"]*(-1 if n//16%2 and not gulp else 1)
    call = max(float(h.level),max(0.,1-3*v["syllable"]))
    for hand,(i,u,outer) in zip((-1,1),v["routes"]):
        if hand!=direction and not both:
            continue
        if gulp or reverse:
            flow = (age*.73+.21*float(np.sin(age*3.14))) if gulp else v["swing"]
            along = u if not reverse else 3-u
            d = along+(.14 if hand!=direction else 0)-flow
            spacing = .31
            visible = (along>.08+min(1.,age*.53)) & (along<2.68)
            if both:
                visible &= along<2.24
            size = .091
        else:
            if turn:
                u = 3-u
            spacing = .233 if act!=1 else .305
            d = u-v["slide"]-.042*float(np.sin(v["swing"]*2))
            visible = (u<1.02+.30*float(h.pitch)) & (u>.08)
            if both:
                visible &= u>.56
            size = .063
        gap = d-spacing*np.rint(d/spacing)
        hero = abs(u-(.25+(.92 if not gulp else 1.45)*v["pitch"]))<spacing*.56
        radius = (size+.044*call*hero)*f.knob["pearls"]
        ball = (abs(gap)<radius)&visible
        shine = (abs(gap+.32*radius)<.30*radius)&ball
        cord = visible & outer & ~ball
        if not gulp:
            add(rgb,i,c["cord"],cord*.32*s.light)
        if gulp or reverse:
            rgb[i[visible]] *= .07
        else:
            rgb[i[ball]] *= .055
        add(rgb,i,c["bead"],ball*(.66+.38*call+.34*gulp)*s.hero_light)
        add(rgb,i,c["shine"],shine*(.57+.4*call)*s.hero_light)
        add(rgb,i,c["shine"],hero*ball*call*s.hero_light*.67)
    rgb *= min(1.,.16+3*f.energy)
