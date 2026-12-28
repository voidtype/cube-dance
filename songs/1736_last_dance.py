"""Hour ninety of the dance marathon. Two dancers lean in under a bare bulb.
Each sung syllable pulls their hands together, the bass buckles one knee and
straightens the other. Shoes scuff the boards on kicks and a snare flicks
both sleeves out behind them. The band strikes up and they whirl right over
the top of the frame. Next time they break hold and cartwheel past one another."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Hold Me Close", "artist": "Fourward", "bpm": 172.0, "seconds": 249}
SWATCHES = {"peach":"#ff8052", "moss":"#79c536", "bulb":"#fff3ba", "floor":"#cc4d1c"}
KNOBS = {"sway":Knob(1,.2,1.6), "stride":Knob(1,.4,1.45)}
PADS = {"twirl":Pad("fire","peach"), "embrace":Pad("hold","bulb")}


def setup(cube):
    x,y,z = cube.xyz.T / 1.3
    # Unfold the proscenium, measuring from the lamp along either shoulder.
    m = np.maximum(abs(x),abs(y))
    a,b = x/m, y/m
    loop = np.where(b>=abs(a),a,np.where(-b>=abs(a),4-a,np.sign(a)*2-np.sign(a)*b))
    side = (abs(z)<np.minimum(abs(x),abs(y))) & ~cube.corners
    i = np.flatnonzero(~side & ((z>0) | (cube.posts & (x*y>0))))
    j = np.flatnonzero(side)
    return dict(score=Score(), voice=Hero("voice",310,1000),
                i=i, u=loop[i].astype('f'), front=z[i]>0, seam=(cube.corners & ~cube.diagonals)[i],
                j=j, depth=(1-z[j])*.5, top=y[j]>0, right=x[j]>0,
                time=0., step=0, shoe=9., sleeve=9., turn=9., pull=0.,
                weight=0., hand=1, start=0, repeat=False)


def band(d,w):
    return np.clip((w-np.abs(d))*25+.5,0,1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(step=0,shoe=9.,sleeve=9.,turn=9.,pull=0.,weight=0.,start=0,
                 voice=Hero("voice",310,1000), repeat=False)
    h = v["voice"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["time"] += dt
    for name in ("shoe","sleeve","turn"):
        v[name] += dt
    if s.drop:
        v.update(start=e.beats,step=0,repeat=s.drops%2==0)
        if f.track and f.track.phrase:
            entrances = sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                            for k,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.2*s.span)
            if entrances:
                v["repeat"] = entrances%2==0
    n = e.beats-v["start"]
    act = s.scene%4
    opening = np.clip((10-s.since)/2,0,1)
    go = max(s.drive,opening)
    if s.drop or f.pad["twirl"].pressed or (e.beat and n%16==12 and go>.6 and s.storm>.5):
        v["turn"] = 0.
    if e.kick or s.drop:
        v["step"] += 1
        v["shoe"] = 0.
    if e.snap or s.drop:
        v["sleeve"] = 0.
    if h.note:
        v["hand"] *= -1
    v["pull"] = max(float(h.note or f.pad["embrace"].held), h.level*.65, v["pull"]*np.exp(-dt/.51))
    pull = v["pull"]
    v["weight"] += ((1 if v["step"]%2 else -1)-v["weight"])*(1-np.exp(-dt/.19))
    dip = (.22+.48*e.rumble)*go*v["weight"]
    t = v["time"]
    sway = (.27*np.sin(t*np.pi/(4 if go>.6 else 8))+.35*dip)*f.knob["sway"]
    apart = v["repeat"] ^ (act==2)
    spin = min(1.,v["turn"]/(3 if apart else 4))
    angle = 8*spin*spin*(3-2*spin)*(1 if n//16%2==0 else -1)
    # Break apart immediately on the second call. Hold the exchanged
    # places for four beats after the first spin before stepping home.
    if apart and v["turn"]<3:
        angle = 8*(1-(1-spin)**1.55)
    elif not apart and v["turn"]<9:
        angle += 4*min(1.,spin*2,9-v["turn"])
    i,u,front = v["i"],v["u"],v["front"]
    rear = .41*opening + .27*go*(act==1)
    light = np.where(front,1.,rear).astype('f')
    beat = min(1.,v["shoe"]*1.45)
    flick = v["sleeve"]
    # Their hands touch at the lamp. Left and right are linked through
    # the same moving pivot, even when the dancers trade places.
    pivot = sway+angle
    folds = np.where(v["seam"],.0,1.).astype("f")
    mass = [np.zeros_like(u) for _ in range(3)]
    for sign,tone in ((1,c["peach"]),(-1,c["moss"])):
        centre = sway-angle if apart and sign<0 else pivot
        d = ((u-centre)*sign+4)%8-4
        lean = dip*sign
        reach = .68-.63*pull+.13*lean
        shoulder = 1.18+.38*lean+.17*np.sin(t*.7+sign)
        hip = 2.02+lean
        knee = 2.71+.38*lean
        # A long slope to the shoulder, a short dark belt and a bent leg.
        torso = band(d-(shoulder+hip)*.5, max(.14,(hip-shoulder)*.32)+.035*go)
        arm = band(d-(shoulder+reach)*.5,max(.04,(shoulder-reach)*.28))
        skirt = band(d-knee,.145+.18*e.rumble*go+.07*opening)

        if act==3 or n//8%2 and go>.55:
            skirt *= .32+.68*(np.cos(18*(d-knee)+sign*beat*3)>-.25)
        strength = (.46+.21*go+.16*opening+.16*max(0,-lean))*(1-.24*pull)
        body = np.maximum(torso,np.maximum(arm*(.5+.5*pull),skirt))
        paint = body*strength*folds
        # The shoe turns toe first, with the heel following a fraction late.
        axis = sign*v["weight"]*(-1 if n//8%2 else 1)
        toe = 3.46+axis*f.knob["stride"]*(.55-beat*.64)
        shoe = band(d-toe,.125+.11*e.thump+.06*opening)
        skid = band(d-toe+axis*.43,.18)*max(0,1-beat)
        paint += (shoe+.5*skid)*(.10+.47*go+.38*e.thump)
        gleam = band(d-reach,.085+.105*pull)*pull*(1.06 if sign==v["hand"] else .59)
        if flick<1:
            gleam += band(d-.97-1.85*flick,.23)*.69*go*(1-flick)
        for k in range(3):
            mass[k] += paint*tone[k]+gleam*c["bulb"][k]
    for k in range(3):
        rgb[i,k] = np.minimum(mass[k],.92)*light
    # Backward kick and a ribbon tugged out by the backbeat.
    j,z = v["j"],v["depth"]
    for top,age in ((True,flick),(False,v["shoe"])):
        shift = (v["right"]==(v["step"]%2==1))*.17
        far = z+shift
        flight = band(far-min(1.5,age*1.38),.12+.09*opening)*max(0,1-age*.78)
        echo = band(far-.18-.39*e.rumble,.052+.05*opening)
        lit = (v["top"]==top)*go*(flight+.39*echo)
        tone = c["moss"] if top else c["floor"]
        for k in range(3):
            rgb[j,k] += lit*tone[k]
    rgb *= s.light*(.21+.79*np.clip(s.togo/8,0,1))
    # The bulb swings free of the couple while they turn.
    lamp = .38*np.sin(.84*t)*f.knob["sway"]
    fall = band(u-lamp,.105+.16*h.level)*front
    for k in range(3):
        rgb[i,k] += fall*(.36+.39*pull)*s.hero_light*c["bulb"][k]
    np.minimum(rgb,.92,out=rgb)
    rgb *= min(1.,.16+3*f.energy)
