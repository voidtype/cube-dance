"""The first fine day after winter. Behind a wooden gate the Holsteins
shuffle, black patches moving over white hides. On each syllable ears
prick up above a crack of sunshine. The bolt shoots back and the herd
bucks up and over the front fence, heels high in clear blue air.
On the next turnout they come from both ends of the barn at once."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Fine Day", "artist": "Sub Focus", "bpm": 174.0, "seconds": 232}
SWATCHES = {"oak":"#973609","sun":"#ff9127","milk":"#f4faff","nose":"#ff194d",
            "air":"#199cff","grass":"#41da09","leaf":"#bafe34"}
KNOBS = {"Gallop":Knob(1.,.6,1.55),"Pasture":Knob(1.,.35,1.65)}
PADS = {"Buck":Pad("fire","milk"),"Gate":Pad("hold","grass")}


def setup(cube):
    x,y,z = cube.xyz.T
    field = np.flatnonzero((y<0)&(cube.rails | cube.corners)&(z>-.77))
    arch = np.flatnonzero((z>.96)&(cube.posts | ((cube.corners|cube.rails)&(y>0))))
    air = np.flatnonzero(cube.rails & (abs(z)<1.01) & (abs(x)>.99) & (y>0))
    # The visible fence makes an arch. Give the laced corners some length
    # so each patch of hide rolls round the turn instead of blinking on.
    u = np.where(cube.posts,1+y,np.where(cube.corners,2.24+.86*(y-abs(x)),3.48+x))
    path = np.where(x>0,6.96-u,u)
    path = np.where(cube.rails,3.48+x,path)
    flank = .43*np.sin(17*z+3*x)+.27*np.cos(15*y+2*z)
    blade = cube.rng.random(cube.n).astype(np.float32)
    return dict(hero=Hero("voice",405,1050), score=Score(), arch=arch, path=path[arch],
                flank=flank[arch], field=field, air=air, x=x,y=y,z=z, grain=blade[field],
                face=z[field]>1.15, soil=np.where(abs(x)<1.01,x,np.sign(x)*(2.3-z))[field],
                mesh=cube.diagonals[arch], fence=abs(x[arch])>1.13,
                time=0., gust=0., order=0, start=0, side=0, ears=np.zeros(2), pitch=.5,
                hoof=9., skid=9.,  leap=9., herd=[], open=0., low=0., scuff=9.,
                way=1, count=0, call=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",405,1050),time=0.,herd=[],open=0.,start=0,
                 hoof=9.,skid=9.,leap=9.,order=0,scuff=9.,count=0,call=0.)
        v["ears"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    t = v["time"]
    v["hoof"] = 0. if e.kick or s.drop else v["hoof"]+b
    v["skid"] = 0. if e.snap else v["skid"]+b
    v["scuff"] += b
    v["leap"] += b
    v["ears"] *= np.exp(-b/.64)
    v["call"] *= np.exp(-b/.42)
    if s.drop:
        v.update(start=e.beats,herd=[],order=s.drops,count=0)
        if f.track and f.track.phrase:
            v["order"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.15)
    n = e.beats-v["start"]
    mirror, tandem, act = n//8%2, n//16%2, s.scene%4
    again = v["order"]>=2
    note = h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["call"]<.46)
    if note:
        v["side"] ^= 1
        v["call"],v["pitch"] = 1.,h.pitch
        v["ears"][v["side"]] = 1.
        if h.pitch>.48 or tandem:
            v["ears"][1-v["side"]] = .88
    fresh = max(0.,min(1.,(12-s.since)/4))
    turnout = bool(s.drops and s.storm>.58 and (s.drive>.36 or s.since<16))
    want = float(turnout or f.pad["Gate"].held)
    v["open"] += (want-v["open"])*(1-np.exp(-b/(.14 if want else 1.45)))
    if s.drop:
        v["open"] = .92
    out = v["open"]
    go = max(s.drive,fresh)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.14))
    low = v["low"]
    v["gust"] += b*(.27+1.32*low+.37*go)
    k, clap = v["hoof"],v["skid"]
    i,u = v["arch"],v["path"]
    side = (u>3.48).astype(np.int8)
    height = np.minimum(u,6.96-u)
    ears = v["ears"][side].astype(np.float32)
    # Front of the barn. A shut gate, fresh air through a widening chink.
    if out<.99:
        foot = abs(height-1.8*min(k,1.14))
        lunge = (foot<.35)*max(0.,1-k)
        boards = (height<1.95) & (v["fence"] | (height<.66)) & (abs(height-.93)>.21)
        plank = (.25+.39*low+.29*lunge)*boards
        shadow = .41*np.sin(t*.94+side*2.75)+.19*e.thump
        rumple = u*3.6+v["flank"]*1.55-shadow*5
        patch = (np.sin(rumple)+.53*np.sin(2.42*rumple)>.23)&(height<2.28)
        near = .14+.39*(side==mirror)+.13*go
        hide = patch*near*(~v["fence"] | (height>1.08))
        plank *= 1-.87*patch
        gap = abs(height-(1.82+.29*shadow+.18*e.crack))
        stripe = (gap<.07+.12*low)*(.63+.37*go)
        # The call raises a pair of ears above the fence line.
        tip = abs(height-(1.94+.66*ears+.22*h.pitch))
        pink = (tip<.09+.26*ears)*(.18+.82*ears)
        colour = c["oak"]*plank[:,None]+c["milk"]*hide[:,None]
        colour += c["sun"]*(stripe+.72*lunge*go)[:,None]
        colour += c["nose"]*pink[:,None]
        colour += c["milk"]*((tip<.10)*ears)[:,None]
        bolt = abs(u-3.48-.58*np.sin(.35*t))
        colour += c["sun"]*((bolt<.31+.24*e.crack)*(.38+.59*h.level))[:,None]
        rgb[i] = colour*(1-out)

    # The gate comes off the latch. In the air the back legs lag behind
    # the nose, tuck up at the apex and overshoot it on the landing.
    if (out>.42 and (e.kick or (e.beat and n%2==0)) and v["leap"]>1.18) or s.drop or f.pad["Buck"].pressed:
        v["count"] += 1
        v["leap"] = 0.
        way = -1 if mirror ^ (v["count"]%2 if act in (1,3) else 0) else 1
        v["way"] = way
        duration = (2.7 if act!=2 else 3.5)/f.knob["Gallop"]
        v["herd"].append([way,0.,duration,v["count"]*1.91])
        if (again and (not tandem or s.drop)) or f.pad["Buck"].pressed:
            v["herd"].append([-way,-.31,duration*.91,4.6+v["count"]])
    v["herd"] = v["herd"][-5:]
    if out>.01 or v["herd"]:
        herd = np.zeros((len(i),3),np.float32)
        sky = (height>2.12)&((height<2.47)|v["mesh"]|(v["z"][i]<1.16))
        herd += c["air"]*(sky*out*(.19+.28*fresh+.19*h.level))[:,None]
        for cow in v["herd"]:
            direction,age,duration,seed = cow
            cow[1] += b
            if age<0:
                continue
            p = age/duration
            if age<duration<=cow[1]:
                v["scuff"] = 0.
            along = u if direction>0 else 6.96-u
            pos = 6.96*p+.45*np.sin(2*np.pi*p)
            d = along-pos
            heel = .82+.37*np.cos(p*2*np.pi)-.29*e.crack
            kicking = (abs(d+heel)<.126)|(abs(d+heel+.34)<.118)
            width = .89+.23*low+.17*fresh
            shape = abs(d)<width
            spots = np.sin(d*5.6+v["flank"]*2+seed)+.52*np.cos(9.4*d+seed)
            white = shape & ((spots>-.18)|(d>width-.33))
            muzzle = abs(d-width)<.145+.13*h.level
            # Cut the black spots right out of the sky. Keep the leading
            # pink muzzle clear where two cows cross.
            hide = np.maximum(white*.84,kicking*(.62+.32*e.crack))
            herd[shape] = 0
            herd += c["milk"]*hide[:,None]
            herd[muzzle] = c["nose"]*(.86+.32*v["call"])
        v["herd"] = [a for a in v["herd"] if a[1]<1.25*a[2]]
        if clap<.88:
            flick = abs(height-2.19-1.66*clap)
            herd += c["air"]*((flick<.44)*out*max(0.,1-clap))[:,None]
        rgb[i] += herd
        i = v["air"]
        gale = np.sin(5*v["z"][i]+v["gust"]*2+.85*np.sign(v["x"][i]))
        rgb[i] += c["air"]*((gale>-.03)*out*(.51+.37*e.air))[:,None]

    # Gate rails become turf. The kick spreads two hoof marks, the bass
    # rolls the sod and a landing ploughs a groove across the front.
    i,x = v["field"],v["soil"]
    offset = v["way"]*(.57 if tandem else .28)
    hoof = abs(abs(x-offset)-min(2.2,k*2.5))
    stamp = (hoof<.33)*max(0.,1-k)*go
    bar = (abs(x)<1.31)&(v["face"] | ((abs(x)>.94)&(v["z"][i]>1.08)))
    split = abs(abs(x)-.31-1.2*min(.99,clap))
    boards = c["oak"]*(bar*(.37+.38*low))[:,None]
    boards += c["sun"]*((split<.25)*max(0.,1-clap)*(.38+.62*go)+stamp*.73)[:,None]
    boards += c["sun"]*((abs(x-.88*mirror+.44)<.085+.11*h.level)*.83)[:,None]
    wind = .5+.5*np.sin(4.9*x+v["gust"]*2.5+.52*np.sin(15*x))
    grass = (v["grain"]<(.23+.44*wind+.24*low)*f.knob["Pasture"])
    skid = abs(x-v["way"]*(1.28-2.8*v["scuff"]))
    turf = c["grass"]*(grass*(.38+.37*low+.23*fresh))[:,None]
    turf += c["leaf"]*(stamp*.84+(skid<.42)*wind)[:,None]
    rgb[i] += boards*(1-out)+turf*out
    # The two halves pivot apart, the brass latch following the wood
    # from the middle to the hinges and then folding up the posts.
    if s.since<1.9:
        opening = min(1.,s.since/1.64)
        end = 3.06*opening**.78
        beam = abs(x)-end
        gold = 1.-opening**4
        rgb[i] += c["oak"]*((beam>0)*(abs(x)<1.22)*gold)[:,None]
        rgb[i] += c["sun"]*((abs(beam)<.16)*gold)[:,None]
        j = v["arch"]
        reach = end-1.23-height
        rail = (reach>=0)&(reach<1.23)
        rgb[j] += c["sun"]*((abs(reach)<.18)*gold)[:,None]
        rgb[j] += c["oak"]*(rail*gold)[:,None]
    rgb *= s.light*(.16+.84*min(1.,max(0.,s.togo/8)))

    # Pink ear tags follow the voice through the stampede.
    i = v["arch"]
    mark = abs(height-2.26-.29*ears)
    tag = ((mark<.28)*ears*s.hero_light)[:,None]
    rgb[i] = rgb[i]*(1-.88*tag)+c["nose"]*tag*1.14
    rgb *= min(1.,.18+3*f.energy)
