"""I need you. Each syllable finds a new hold up the left post. A cream
belayer at the other foot hauls the slack over two violet pulleys on the
snare. The climber slips at the drop, hauling the belayer clear of the
ground. They bounce on opposite ends of one rope. The next fall swaps
their jobs and sends a shower of rock down the two side faces."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "I Need You", "artist": "Delta Heavy", "bpm": 174.0, "seconds": 261}
SWATCHES = {"coral": "#ff1856", "chalk": "#fff1bc", "granite": "#4317ba",
            "rope": "#d884ff", "ice": "#7143ff"}
KNOBS = {"bounce": Knob(1, .25, 1.5), "grip": Knob(1, .55, 1.45)}
PADS = {"slip": Pad("fire", "coral"), "belay": Pad("hold", "chalk")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    j = np.flatnonzero(cube.posts & (z>0))
    r = np.flatnonzero((y>.74)&(z>.74)&~cube.posts)
    b = np.flatnonzero((y<-.74)&~cube.posts)
    cliff = np.flatnonzero((cube.posts & (z<0)) | (cube.rails & (abs(z)<.77) & (y>0)))
    return dict(hero=Hero("voice",315,1160), score=Score(),
                j=j, height=y[j], left=x[j]<0, outer=abs(x[j])>.89, edge=z[j]>.88,
                r=r, across=x[r], cord=(y[r]>.89)&(z[r]>.89), pulley=cube.corners[r],
                brace=cube.diagonals[r], b=b, foot=x[b], front=z[b]>.74,
                fault=(abs(x[b])+.51*(1-z[b])), crack=cube.diagonals[b],
                cliff=cliff, strata=(np.where(cube.posts[cliff],y[cliff],z[cliff]+2)),
                ridge=x[cliff]>0, claw=0., target=-.61, rise=-.61, clock=0.,
                snare=8., kick=8., fall=99., swing=0., speed=0., rock=0., pull=0.,
                start=0, swap=False, notch=0, pitons=np.zeros(9,np.float32))


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(claw=0., target=-.61, rise=-.61, clock=0., snare=8., kick=8., fall=99.,
                 swing=0., speed=0., rock=0., pull=0., start=0, swap=False, notch=0,
                 hero=Hero("voice",315,1160))
        v["pitons"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["clock"] += dt
    v["fall"] += dt
    v["claw"] *= np.exp(-dt/.47)
    v["pitons"] *= np.exp(-dt/4)
    v["snare"] = 0. if e.snap else v["snare"]+dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["rock"] += (e.rumble-v["rock"])*(1-np.exp(-dt/.14))
    if s.drop:
        number = s.drops
        if f.track and f.track.phrase:
            number = max(number,sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                                    for k,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.16))
        v.update(swap=number%2==0, start=e.beats, target=-.61, notch=0)
    if s.drop or f.pad["slip"].pressed:
        v.update(fall=0., swing=.67, speed=0., rise=-.61)
    n = e.beats-v["start"]
    age, t = v["fall"], v["clock"]
    catch = np.clip((11-age)/3,0,1)
    go = max(catch,s.drive)
    hanging = age<12 or (s.storm>.61 and s.drops>0)
    snatch = max(0.,1-v["snare"]/.77)
    if h.note:
        v["claw"] = 1.
        if not hanging:
            v["notch"] = (v["notch"]+1)%9
            v["pitons"][v["notch"]] = 1.
            v["target"] = -.61+.154*v["notch"]
        elif age>1.2:
            v["speed"] += (.35+.52*h.pitch)*(1 if v["swing"]<0 else -1)
    v["rise"] += (max(v["target"],1.27*e.lift-.61)-v["rise"])*(1-np.exp(-dt/.16))
    # Arrest the free fall. The rope carries the same displacement up
    # the other post. A snare pulls one end and kicks sustain the swing.
    if hanging:
        if age<.78:
            v["swing"] = .67-1.02*(age/.78)**2
            v["speed"] = -2.1
        else:
            rate = (3.3,4.1,2.7)[s.scene%3]
            if e.kick:
                v["speed"] += (.78 if n//8%2 else -.78)*go
            if e.snap:
                v["speed"] += (.85 if v["swing"]<0 else -.85)
            for _ in range(3):
                v["speed"] -= (rate**2*v["swing"]+.98*v["speed"])*dt/3
                v["swing"] += v["speed"]*dt/3
            if abs(v["swing"])>.68:
                v["swing"] = np.sign(v["swing"])*.68
                v["speed"] *= -.63
        a = np.clip(v["swing"]*f.knob["bounce"],-.67,.67)
        b = -a
    else:
        a,b = v["rise"],-.67+.12*snatch
    if f.pad["belay"].held:
        a,b = .53,-.54
    v["pull"] += (.32*snatch+.15*e.lift-v["pull"])*(1-np.exp(-dt/.15))
    call = max(v["claw"],h.level)
    # The cliff is seen in narrow bands behind the rope. The rock face
    # breaks at different heights as the sub rolls beneath it.
    j = v["cliff"]
    low = v["rock"]
    tilt = np.where(v["ridge"],1.,-1.)
    z = v["strata"]*(1.35+.41*(n//16%2))+.25*tilt+(.28+.23*go)*t+.33*low*tilt
    band = abs(z-np.rint(z))
    rgb[j[band<.044+.09*low+.043*catch]] += c["granite"]*(.29+.62*go)
    if v["swap"] and hanging:
        rgb[j[(band>.28)&(band<.37)]] += c["coral"]*(.25+.39*low)
    # Kick sends cracks from both boots into the ledges underneath.
    j,d = v["b"],v["fault"]
    k = min(1.,v["kick"])
    # When both leave the ground the ledges fall away under them.
    ground = (not hanging) or k<.42
    ledge = v["front"] & (abs(v["foot"])>.74-.44*low) & ground
    if not hanging and k>.48:
        ledge &= (v["foot"]>0) ^ v["swap"]
    rgb[j[ledge & ~v["crack"]]] += c["granite"]*(.43+.59*go)
    wave = abs(d-1+.93*k)
    rgb[j[wave<.135+.19*go]] += c["ice"]*((1-k)*(.29+.42*go))
    load = v["crack"] & v["front"] & ((v["foot"]>0) ^ v["swap"] ^ bool(n//8%2))
    rgb[j[load]] += c["coral"]*(.10+.47*low+.27*catch)*(1-.65*k)
    if catch:
        rgb[j[(abs(d-1.58)<.31)]] += c["granite"]*catch
    # Pulleys and rope. The snare takes a moving loop all the way from
    # one harness to the other. A second knot comes back on the rebound.
    i,x = v["r"], v["across"]
    travel = x*(-1 if v["swap"] else 1)
    loaded = travel*a>0
    drum = v["pulley"] & (v["brace"] | ((travel>0) & (snatch>.54)) | (loaded & hanging))
    rgb[i[drum]] += c["granite"]*(.53+.42*go)
    rgb[i[v["cord"]]] = c["rope"]*(.39+.3*snatch+.18*call)
    knot = abs(travel+1.15-2.6*min(1.,v["snare"]))
    rgb[i[knot<.28]] += c["chalk"]*(.62*snatch)
    loop = abs(travel-.87+3*v["pull"])
    rgb[i[(loop<.045+.51*v["pull"])&~v["pulley"]]] += c["coral"]*(.36+.52*call)
    if hanging:
        web = (np.cos(12*x+5*a+2*t)>.24)&~v["pulley"]
        rgb[i[web & ~v["cord"]]] += c["ice"]*(.43+.34*catch)
    # The long rope and the hands meeting it. The rope crosses between
    # inner and outer strands of each post as they swing past each other.
    i,y = v["j"],v["height"]
    left = v["left"] ^ v["swap"]
    at = np.where(left,a,b)
    strand = v["outer"] if not hanging or v["speed"]<0 else ~v["outer"]
    line = strand & v["edge"] & (y>at)
    rgb[i[line]] = c["rope"]*(.54+.28*snatch)
    if not hanging:
        idx = (y+.61)/.154
        grip = v["pitons"][np.clip(np.rint(idx).astype(int),0,8)]
        dots = left & ~strand & (abs(idx-np.rint(idx))<.22)
        rgb[i[dots]] += c["coral"]*(.17+.55*grip[dots,None])
    else:
        echo = abs(y-at+.33*np.sign(v["speed"])*np.where(left,1,-1))
        rgb[i[echo<.115]] += c["ice"]*(.38+.42*catch)
    rgb *= s.light*(.23+.77*np.clip(s.togo/8,0,1))
    for person,tone,accent,level in ((left,"coral","chalk",call),(~left,"chalk","coral",snatch)):
        gap = y-at
        size = (.105+.052*level+.037*go+.038*catch)*f.knob["grip"]
        body = person & (abs(gap)<size)
        reach = person & (gap>size+.045)&(gap<size+.13+.14*level)&(~strand)
        rgb[i[body]] = c[tone]*s.hero_light*(.73+.3*level+.15*catch)
        rgb[i[reach]] = c[accent]*s.hero_light*(.45+.48*level)
    rgb *= min(1.,.14+3.45*f.energy)
