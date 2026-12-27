"""Hopeless. The voice keeps catching in the eight black ribs of a cheap
blue umbrella. The bass bows the hem, a clap wrenches the shaft sideways,
and rain kicks back off the kerb. The wind turns it inside out, leaving
bare ice-blue prongs. One sail cartwheels loose, then two, then a broken
half, and finally the storm pulls the whole thing apart in opposite spins."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Hopeless", "artist":"No Mana/Feed Me/Bertie Scott", "bpm":126.0, "seconds":223}
SWATCHES = {"cloth":"#3520ee", "crease":"#6615dc", "steel":"#328cff",
            "rain":"#005ae7", "ice":"#c5faff"}
KNOBS = {"gale":Knob(1.,.3,1.85), "canopy":Knob(1.,.68,1.24)}
PADS = {"invert":Pad("fire","ice"), "squall":Pad("hold","rain")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    face = np.flatnonzero((z>.77)&(cube.posts | cube.corners | (abs(x)<abs(z))))
    X,Y = x[face],y[face]
    # An unfolded square with zero at the ferrule. An edge is one unit.
    m = np.maximum(abs(X),abs(Y))
    u = np.where(abs(Y)>abs(X), np.where(Y>0,.5*X/m,2-.5*X/m),
                 np.where(X>0,1-.5*Y/m,3+.5*Y/m))
    side = np.flatnonzero(cube.rails & (abs(z)<abs(x)))
    back = np.flatnonzero(cube.posts & (z<0))
    return dict(hero=Hero("voice",405,1020), score=Score(), face=face, u=u,
                lace=cube.diagonals[face], outer=(m>.961), side=side, back=back,
                x=x,y=y,z=z,
                clock=0., wind=0., spin=0., lean=0., hit=9., clap=9., note=9.,
                pitch=.5, rip=99., turn=1., storm=0, start=0, bass=0., flap=0, gust=0.)


def paint(rgb,i,colour,amount):
    j = np.flatnonzero(amount>.004)
    lit,level = i[j],amount[j].astype(np.float32)
    for k in range(3):
        rgb[lit,k] += colour[k]*level


def wrap(u):
    return u-4*np.rint(u*.25)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",405,1020), clock=0., wind=0., spin=0., lean=0., hit=9.,
                 clap=9., note=9., rip=99., storm=0, start=0, bass=0., flap=0, gust=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    t = v["clock"] = v["clock"]+b
    v["hit"] = 0. if e.kick or s.drop else v["hit"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    if e.snap:
        v["turn"] *= -1
    v["note"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.155 and v["note"]>.26):
        v.update(pitch=h.pitch, note=0., flap=v["flap"]+1)
    if s.drop:
        v.update(storm=s.drops,start=e.beats)
        if f.track and f.track.phrase:
            v["storm"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)) or s.drops
    if s.drop or f.pad["invert"].pressed:
        v.update(rip=0.,spin=0.,gust=1.)
    else:
        v["rip"] += b
    a,n = v["rip"],e.beats-v["start"]
    storm = (v["storm"]-1)%4 if v["storm"] else 0
    act = (s.scene+storm)%4
    direction = -1 if storm in (1,2) else 1
    torn = min(1.,max(0.,(12-a)/3))
    go = max(s.drive,torn,float(f.pad["squall"].held))
    voice = max(h.level,np.exp(-v["note"]/.38))
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.17))
    bass = v["bass"]
    tension = max(e.lift, .62*h.held)
    target = max(torn, s.storm*go if v["storm"] else 0.)
    v["gust"] += (target-v["gust"])*(1-np.exp(-b/1.45))
    gale = v["gust"]
    v["wind"] += b*f.knob["gale"]*(.27+.48*go+.52*bass)
    v["lean"] += (.16*v["turn"]*go+.17*np.sin(1.3*t)+.09*np.sin(3*t)*tension-v["lean"])*(1-np.exp(-b/.29))
    # The shaft buckles in two movements. A stiff reverse snap, then
    # a tumbling turn with a short pause as each new corner catches.
    flip = min(1.,a/.76)
    v["spin"] += direction*b*gale*f.knob["gale"]*(.28+.24*bass+.1*(act==3))*flip**2
    spin = v["spin"]-.075*np.sin(2*np.pi*v["spin"])
    lean = v["lean"]+gale*(direction*2*flip*(2-flip)+spin)
    i,u = v["face"],v["u"]
    arc = wrap(u-lean)
    d = abs(arc)
    width = (1.02+.32*bass+.18*voice-.26*tension)*f.knob["canopy"]
    width = min(1.72,width+.17*torn)
    # Eight panels with real black seams. The clap concertinas the
    # windward half, and the bass bellies the other half right out.
    blow = max(0.,1-v["clap"]/.7)
    hem = d/width + .093*blow*np.sign(arc)*v["turn"] + .04*np.sin(6*arc+3*t)
    fold = 4*hem
    rim = abs(fold-np.rint(fold))
    inside = hem<1.
    cloth = inside & (rim>.153+.098*blow)
    ribs = inside & (rim<.063+.046*torn)
    loose = (np.sin(7*arc+2*spin)>.03) if act in (0,2) else (arc*v["turn"]>0)
    # A rip takes every other panel out, leaving the claw behind.
    hole = loose & (gale>.47) & (a>.46)
    power = (.64+.33*go)*np.where(hole,.0,1.)
    paint(rgb,i,c["cloth"],cloth*power)
    paint(rgb,i,c["crease"],cloth*power*(rim>.32)*.59)
    paint(rgb,i,c["steel"],ribs*(.66+.22*blow)*gale)
    paint(rgb,i,c["ice"],(abs(hem-1)<.033)*(.34+.24*blow+.12*torn))
    # The hooked handle kicks across the opposite rail in the gusts.
    hook = wrap(arc-2-.23*v["turn"]*blow)
    shaft = (abs(hook)<.092+.073*bass) | ((hook>.27)&(hook<.39)&v["outer"])
    paint(rgb,i,c["steel"],shaft*(.36+.46*go))
    paint(rgb,i,c["rain"],(hook>.1)*(hook<.38)*(~v["outer"])*.77)
    # A kick hits the street and splits into two fans of spray which
    # run up both posts even with the umbrella upside down.
    floor = abs(wrap(u-2))
    hit = v["hit"]
    if hit<1.1:
        wave = .12+1.18*min(1.,hit)**.74-floor
        fan = np.clip((.31-abs(wave-.21))*6,0,1)
        paint(rgb,i,c["rain"],fan*go*min(1.,(1.1-hit)*3))
        paint(rgb,i,c["steel"],(abs(wave)<.062)*go*.72)
    # Rain at a slant on the side rails. The far streaks only appear
    # when driven hard. Off-beat droplets run in the gaps between gusts.
    j = v["side"]
    x,y,z = v["x"][j],v["y"][j],v["z"][j]
    sheet = .79*z+.31*y+.22*x-v["wind"]
    rain = abs(sheet-np.rint(sheet))
    depth = np.where(z>-.28,1.,.10+.27*torn)*(.22+.78*go)
    paint(rgb,j,c["rain"],(rain<.067+.058*bass)*depth)
    hat = e.air*max(0.,1-abs(f.audio.beat-.5)*4)
    paint(rgb,j,c["ice"],(abs(rain-.32)<.053)*hat*1.36)
    if v["clap"]<.82:
        gust = abs(z*v["turn"]+1-2.3*v["clap"])<.28
        paint(rgb,j,c["steel"],gust*(y>0)*(.29+.51*go))
    if go>.4:
        j = v["back"]
        stream = v["y"][j]*1.1+.31*v["x"][j]+v["wind"]
        behind = (v["x"][j]*v["turn"]<0) | (torn>.1)
        paint(rgb,j,c["cloth"],behind*(abs(stream-np.rint(stream))<.074+.052*torn)*go*.48)

    # The escaped panels wheel edge over edge, with a torn silver hem.
    if gale>.09:
        count = 2 if storm in (1,3) or n//16%2 else 1
        for j in range(count):
            pos = 2.2-spin*(1.48 if j==0 else -1.12)+j*1.93
            flap = wrap(u-pos)
            span = (.61 if storm==2 else .33)+.10*np.sin(3*t+2*j)
            scrap = (abs(flap)<span)&(np.sin(22*flap+3*t)>-.73)
            rgb[i[scrap]] *= 1-.81*gale
            paint(rgb,i,c["crease"],scrap*gale*1.08)
            paint(rgb,i,c["steel"],(abs(flap+span)<.065)*gale*.76)
        paint(rgb,i,c["ice"],v["lace"]*torn*(.22+.14*e.crack))
    rgb *= s.light
    # A sung syllable catches one seam, from the centre out by pitch.
    # Its white pin stays in the cloth until the next syllable frees it.
    side = -1 if (v["flap"]+n//8)%2 else 1
    eye = abs(arc-side*width*(.125+.25*round(3*v["pitch"])))
    catch = eye<.085+.075*voice
    rgb[i[catch]] *= .14
    paint(rgb,i,c["ice"],catch*(.38+.47*voice)*s.hero_light)
    paint(rgb,i,c["steel"],(eye<.23)*(~catch)*voice*.46*s.hero_light)
    rgb *= (.17+.83*min(1.,max(0.,s.togo/8)))*min(1.,.18+3*f.energy)
