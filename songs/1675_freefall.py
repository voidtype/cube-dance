"""One silver skydiver edges along the rim and falls through a blue horizon.
With the guitar the air gets thick and turns apricot, streaming past his boots.
When the drums break he lands standing on a translucent green wave. The snare
throws the lip over him and a silver wake hangs in the air. The next swell
breaks the other way, inside the first. In the coda only the foam comes ashore."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Dayvan Cowboy", "artist": "Boards of Canada", "bpm": 168.0, "seconds": 300}
SWATCHES = {"silver": "#ecfcff", "earth": "#1162ff", "deep": "#003898",
            "heat": "#ff550b", "cloud": "#ffc997", "sea": "#00e25a", "reef": "#00544b"}
KNOBS = {"swell": Knob(1., .55, 1.6), "glide": Knob(1., .45, 1.65)}
PADS = {"aerial": Pad("fire","silver"), "barrel": Pad("hold","sea")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    m = np.maximum(abs(x),abs(y))
    a,b = x/m,y/m
    # The surfer's contour. Zero at the left waterline, one at the
    # left lip, two at the right lip, three back at the waterline.
    arc = .5*np.where(-a>=abs(b),1+b,np.where(b>=abs(a),3+a,np.where(a>=abs(b),5-b,7-a)))
    front = np.flatnonzero(z>.80)
    lower = np.flatnonzero(y<-.72)
    high = np.flatnonzero(y>.74)
    posts = np.flatnonzero(cube.posts)
    sky = np.flatnonzero((y>.05) & (cube.rng.random(cube.n)<.031))
    # A run of LEDs is a single long filament of air or foam.
    strand = np.empty(cube.n,np.float32)
    for part in cube.runs:
        strand[part] = cube.rng.random()
    return dict(score=Score(),hero=Hero("lead",350,870),x=x,y=y,z=z,
                arc=arc, front=front, lower=lower, high=high, posts=posts, sky=sky,
                lane=strand,grain=cube.rng.random(cube.n).astype(np.float32),
                depth=(1-z)*.5, face=np.where(z>.72,1.,np.where(strand>.49,.4,.11)).astype(np.float32),
                time=0., drift=0., wave=0., turn=0., kick=9., slap=9., side=1.,
                low=0., note=9., jump=9., roll=0., landed=False, chapter=0,
                start=0, descent=0., foam=np.zeros(front.size,np.float32))


def sat(x):
    return np.clip(x,0.,1.)


def lay(rgb,c,amount,where=None):
    j = np.flatnonzero(amount>.01)
    i = j if where is None else where[j]
    w = amount[j].astype(np.float32,copy=False)
    for k in range(3):
        rgb[i,k] += w*c[k]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",350,870),time=0.,drift=0.,turn=0.,wave=0.,
                 kick=9.,slap=9.,low=0.,note=9.,jump=9.,landed=False,chapter=0,
                 start=0,descent=0.,roll=0.)
        v["foam"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["time"] += dt
    t = v["time"]
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.32))
    low = v["low"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["slap"] = 0. if e.snap else v["slap"]+dt
    if e.snap:
        v["side"] *= -1
    if h.note and (v["landed"] or f.pad["barrel"].held):
        v["roll"] += .078+.06*h.pitch
    v["note"] = 0. if h.note else v["note"]+dt
    v["jump"] = 0. if f.pad["aerial"].pressed else v["jump"]+dt
    play = f.pad["barrel"].held
    # Distance down to the first marked chorus. In a mix without phrases
    # let the free fall run in beats until a real return of the bass.
    track = f.track
    if track and track.phrases and track.elapsed is not None:
        peaks = [p.time for j,p in enumerate(track.phrases) if p.kind=="chorus" and
                 (j==0 or track.phrases[j-1].kind!="chorus")]
        if peaks:
            v["descent"] = float(sat(track.elapsed/max(.001,peaks[0])))
            if track.elapsed>peaks[0]+s.span and not v["landed"] and f.energy>.04:
                v["landed"] = True
                v["chapter"] = sum(q<=track.elapsed for q in peaks)
    else:
        v["descent"] = min(1.,v["descent"]+dt/416)
    if s.drop:
        v.update(landed=True,start=e.beats,turn=0.,wave=0.,roll=0.,chapter=v["chapter"]+1)
        v["foam"].fill(0)
    fall = v["descent"]
    late = v["chapter"]>=3
    n = e.beats-v["start"]
    scene = s.scene%4
    surge = min(1.,max(0.,(11-s.since)/3))
    drive = max(s.drive,surge)
    way = -1 if v["chapter"]%2==0 else 1
    v["drift"] += dt*(.06+.12*fall+.18*low)*f.knob["glide"]
    drift = v["drift"]
    kick,slap = v["kick"],v["slap"]
    i,u = v["front"],v["arc"][v["front"]]
    x,y,z = v["x"],v["y"],v["z"]
    lane, depth = v["lane"],v["depth"]
    lift = max(h.level,np.exp(-v["note"]/.57))
    leap = max(0.,1-abs(1-v["jump"]*.95)**2)
    # A blue arc swells out of the bottom rail. As we tip towards it a
    # second, warmer limb appears, then the air starts rushing upwards.
    if not v["landed"] and not play:
        heat = float(sat((fall-.43)*2.3))
        bank = .14*np.sin(.34*drift)+heat*.27*np.sin(.19*drift)
        horizon = y+.97-.67*fall+.23*x*x+.19*depth+x*bank-.13*low
        ocean = sat((.05-horizon)*11)*sat((horizon+.41)*8)
        gleam = sat((.09+.05*h.level-abs(horizon))*20)
        lay(rgb,c["deep"],ocean*v["face"]*(.49+.44*fall+.23*low))
        lay(rgb,c["earth"],gleam*v["face"]*(.58+.35*lift))
        if heat>.01:
            haze = horizon-.195-.18*np.sin(x*2.6+drift*.45)-.13*e.thump
            rim = sat((.21-abs(haze))*9)*heat*v["face"]
            lay(rgb,c["heat"],rim*(.63+.27*drive))
            lay(rgb,c["cloud"],rim*sat((.084-abs(haze-.09))*18)*(.46+.49*lift))
        j = v["sky"]
        twinkle = .5+.46*np.sin(7*lane[j]+t*.24+v["grain"][j]*83)
        lay(rgb,c["silver"],twinkle*(1-.86*heat)*(.35+.3*lift),j)
        j = v["posts"]
        trail = y[j]*.9+lane[j]*2.7-drift*(.52+lane[j])
        streak = trail-np.floor(trail)
        lay(rgb,c["cloud"] if heat>.46 else c["earth"],
            sat(1-streak/(.18+.26*heat))*v["face"][j]*(.42+.45*drive+.21*lift),j)
        # Slip off the top rail, then fall all the way down the left post.
        centre = 1.+.75*max(0.,1-5*fall)**2-.98*max(0.,(fall-.2)/.8)**1.45
        centre += .041*np.sin(.45*t)*h.shine+.33*leap
        wake = u-centre
        wake -= 4*np.rint(wake*.25)
        lay(rgb,c["cloud"],sat(1-wake/(.26+.4*h.held))*(wake>.085)*.7,i)
        # The beat punches through the atmosphere from under the curve.
        j = v["lower"]
        gust = abs(x[j]+.45*np.sin(.38*drift))-.21-1.2*kick
        lay(rgb,c["earth"],sat(1-abs(gust)*3.1)*max(0.,1-kick)*drive,j)
        j = v["high"]
        flare = abs(x[j]-v["side"]*(.78-1.35*slap))<.36
        lay(rgb,c["heat"],flare*v["face"][j]*max(0.,1-slap)*drive*(.19+.78*heat),j)
    else:
        # The lip unrolls from one end of the waterline to the other and
        # back. A note tips the board up. The lip behind him is still falling.
        thrust = v["roll"]*(1-np.exp(-dt/.31))
        v["roll"] -= thrust
        v["turn"] += (dt*(.129+.16*drive+.105*low)+thrust)*f.knob["glide"]
        v["wave"] += dt*(.26+.24*low+.28*e.thump)*f.knob["swell"]
        run = v["turn"]
        if scene==2:
            run += .42*np.sin(run)
        swing = .5-.5*np.cos(run)
        centre = .13+2.74*swing
        if way<0:
            centre = 3-centre
        sign = way*(1 if np.sin(run)>=0 else -1)
        centre += (.13*lift+.49*leap)*sign*min(1.,v["turn"]*1.4)
        curl = (.52+.43*low+.24*surge)*f.knob["swell"]
        delay = depth*(.91+.37*np.cos(v["wave"]))+.068*lane
        crest = centre-sign*(delay+curl*depth*depth)
        gap = sign*(crest-v["arc"])
        gap -= 4*np.rint(gap*.25)
        length = .69+.53*low+.37*surge+.32*play
        body = sat((length-gap)*6)*sat((gap+.10)*12)
        light = (v["face"]+.19*surge*(z<.7))*(.64+.25*drive+.24*surge)
        # Thin the back of the wave into veils and cut a notch under the curl.
        body *= 1-.81*sat((.155-abs(gap-.66*length+.13*lane))*11)*low
        lay(rgb,c["reef"],body*light)
        lay(rgb,c["sea"],sat(1.21-gap/length)*body*light*(.68+.32*np.sin(gap*6+lane)))
        pearl = .061+.057*e.crack+.036*v["grain"]
        lay(rgb,c["silver"],sat((pearl-abs(gap))*23)*light*.82)
        if v["chapter"]==2 or scene==3 or play:
            counter = abs(gap+.69+.38*np.sin(run+depth*3))
            lay(rgb,c["earth"],sat((.22-counter)*9)*light*.83)
        # The impact throws a hollow breaker up the two front uprights.
        # The far lip lags, then overtakes the board and folds over it.
        if surge:
            j = v["posts"]
            bank = x[j]*way
            height = -.55+1.21*(1-np.exp(-s.since*1.65))
            wall = height-.39*bank*np.cos(v["wave"])-.16*lane[j]-y[j]
            green = sat((wall+.06)*9)*sat((1.21+.42*low-wall)*4)
            weight = surge*np.where(z[j]>0,1.,.43*(lane[j]>.53))
            lay(rgb,c["sea"],green*weight*(.62+.21*e.thump),j)
            lay(rgb,c["silver"],sat((.14-abs(wall))*11)*weight*.83,j)
        # Bass hollows the tube, leaving long dark troughs under the spray.
        j = v["lower"]
        beach = x[j]+.38*np.sin(v["wave"]-2*depth[j])
        lace = sat((.31+.23*low-abs(beach))*8)
        lay(rgb,c["sea"],lace*v["face"][j]*(.51+.49*low),j)
        boom = abs(beach)-kick*1.4
        lay(rgb,c["silver"],sat(1-abs(boom)*3.9)*max(0.,1-kick)*drive*v["face"][j],j)
        wash = u-centre
        wash -= 4*np.rint(wash*.25)
        spray = abs(wash)-.13-1.4*slap
        mist = sat(1.24-abs(spray)*5.1)*(.31+.69*(v["grain"][i]>.44))
        lay(rgb,c["silver"],mist*max(0.,1-slap)*drive,i)
        v["foam"] *= np.exp(-dt/(.74+.38*low))
        np.maximum(v["foam"],sat((.11-abs(wash))*15),out=v["foam"])
        lay(rgb,c["silver"],v["foam"]*(.21+.45*v["grain"][i]),i)
        if late:
            rgb *= .56+.44*drive
    rgb *= s.light*(.21+.79*min(1.,max(0.,s.togo/10)))
    # The same little man at either altitude, with a dark space just ahead.
    d = u-centre
    d -= 4*np.rint(.25*d)
    rgb[i[abs(d)<.164]] *= .035
    lay(rgb,c["silver"],(abs(d)<.058+.027*lift)*s.hero_light*(.77+.39*lift),i)
    lay(rgb,c["heat"],(abs(d+.119)<.019)*s.hero_light*(.58+.33*lift),i)
    rgb *= .16+.84*min(1.,3.8*f.energy)
