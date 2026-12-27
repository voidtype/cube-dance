"""Horizon. A black rider on a vermilion board waits just above a pewter line.
Bass swells lift the line and put it back down. A note paddles the board forward.
On the drop the line stands up into a curling wall, the board tips off its lip,
cuts a black slot down the face and skims the floor to the opposite post.
Two riders cross under a closing barrel on the second break."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Horizon", "artist": "ALOTT", "bpm": 130.0, "seconds": 236}
SWATCHES = {"deep": "#0733bc", "curl": "#009999", "lip": "#d0e4ff",
            "board": "#ff3211", "nose": "#ffada2", "pewter": "#7096be"}
KNOBS = {"swell": Knob(1.,.4,1.45), "spray": Knob(1.,.1,1.8)}
PADS = {"take off": Pad("fire","board"), "tandem": Pad("toggle","lip")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    # Distance round the U, zero halfway across the beach. Keep the lacing
    # continuous where the board turns out of the bottom of the wave.
    post = cube.posts | (cube.corners & (y>0))
    bottom = (~post) & (y<0)
    top = ~(post | bottom)
    q = np.where(np.abs(x)>np.abs(y), np.sign(x)*(2+y),x)
    run = np.zeros(cube.n,np.float32)
    for r in cube.runs:
        run[r] = cube.rng.random()
    return dict(score=Score(),hero=Hero("lead",320,795),x=x,y=y,z=z,run=run,
                q=q, path=(z>.82)&(y<.99), post=post, bottom=bottom, top=top,
                cross=np.where(abs(x)<abs(z),x,z),front=z>.8, grain=cube.rng.random(cube.n),
                clock=0.,low=0.,kick=9.,snap=9.,stroke=9.,pitch=.5,ride=99.,direction=1,
                begin=0, twin=False, paddle=0., set=0.)


def light(rgb,where,tone,power):
    i = np.flatnonzero(where)
    if len(i):
        rgb[i] += tone*(power[i,None] if np.ndim(power) else power)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",320,795),low=0.,kick=9.,snap=9.,stroke=9.,ride=99.,
                 begin=0,twin=False,paddle=0.,set=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    b,e = f.dt/s.span,s.ear
    v["clock"] += b
    v["ride"] += b
    v["stroke"] += b
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.16 and v["stroke"]>.24):
        v.update(stroke=0.,pitch=h.pitch,paddle=v["paddle"]+.17)
    v["paddle"] *= np.exp(-b/.51)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.19))
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if s.drop:
        v.update(begin=e.beats,twin=s.drops%2==0,direction=1)
        if f.track and f.track.phrase:
            v["twin"] |= any(p.kind=="chorus" and p.time < (f.track.elapsed or 0)-16*s.span
                             for p in f.track.phrases)
    n = e.beats-v["begin"]
    act = (n//32+v["twin"])%3
    takeoff = s.drop or f.pad["take off"].pressed
    if takeoff or (e.beat and s.drops and s.storm>.6 and n%8==0 and v["ride"]>6):
        v["ride"] = 0.
        if not takeoff:
            v["direction"] *= -1
    age = v["ride"]
    pair = (v["twin"] and age<8) or f.pad["tandem"].active
    way = v["direction"]
    go = max(s.drive,min(1.,max(0.,9-s.since)))
    wall = max(0.,min(1.,8-age))
    v["set"] += (wall-v["set"])*(1-np.exp(-b/.4))
    wave = max(wall,v["set"])
    if wave<.02:
        wave = 0.
    t,low,k,a = v["clock"],v["low"],v["kick"],v["snap"]
    x,y,z,run = v["x"],v["y"],v["z"],v["run"]
    post,top,floor = v["post"],v["top"],v["bottom"]
    front = v["front"]
    # A line in long period swell. Near shore the crest peaks on one side
    # and breaks along the beam. A backhand ride reverses the peel.
    swell = .5+.5*np.cos(np.pi*(t/(4 if act!=2 else 2)-.62*z))
    thrust = (.11+.19*go)*np.sin(np.pi*min(1.,k))
    still = -.34+.46*swell+.29*low+thrust
    break_at = 1.26+.64*x*way*(1 if act!=1 else -1)+.48*(1-z)
    lip = .99-1.31*np.clip((age-break_at)/3.6,0,1)**1.65 + .2*low
    lip += .48*np.clip((age-5.5)/1.5,0,1)
    sea = np.clip((still*(1-wave)+lip*wave)*f.knob["swell"],-.76,1.07)
    depth = sea-y
    size = (.15+.31*go+.35*low+.74*wave)*f.knob["swell"]
    weight = np.where(front,1.,.46).astype(np.float32)
    face = post & (depth>0) & (depth<size*np.where(front,1.,.18))
    # A hollow pocket eats through the face as the lip rolls over.
    hollow = abs(depth-.56-.14*np.sin(t*1.57+x)) < .29*wave*min(1.,max(0.,age-1))
    light(rgb,face & ~hollow,c["deep"],weight*(.65+.27*go))
    light(rgb,face & (depth<.15+.36*low+.35*wave) & ~hollow,c["curl"],weight*(.7+.26*wave))
    light(rgb,post & (abs(depth)<.052+.05*go+.072*wave),c["lip"] if wave else c["pewter"],weight*.78)
    # A kick rolls in from offshore and fans across the sand. Dark water
    # is left in the trough, then a backwash on alternating sets.
    d = np.where(front,np.abs(x-.32*way),1-z+.95)
    if n//16%2:
        d = 3.25-d
    floor = floor & (front | ((run<.53) & (z>-.79)))
    foam = abs(d-3.25+3.9*k+.16*run)
    light(rgb,floor & (foam<.32),c["lip"],(.15+.49*go)*max(0.,1-.56*k))
    tide = np.cos(4.1*d-t*1.57+low*2.3)
    light(rgb,floor & (tide>.69-.31*low),c["deep"],.48+.42*go)
    light(rgb,floor & (tide>.90),c["pewter"],.25+.48*e.air)
    # The clap blows spray across the overhead rail. Each lead attack
    # cuts a second, coloured stroke out of the spray at its own pitch.
    across = way*v["cross"]
    crest = across+.98-2.42*min(1.,a)+.19*(run-.5)
    if a<1.1:
        light(rgb,top & (z>-.6) & (abs(crest)<.27*f.knob["spray"]),c["lip"],(.26+.44*go)*(1-.72*a)*weight)
    if wave:
        barrel = np.abs(across-.86*np.cos((age-.4)*1.06))
        light(rgb,top & (front | (run<.33)) & (barrel<.53+.18*low),c["curl"],wave*weight)
        light(rgb,top & (barrel<.26) & (v["grain"]<.55*f.knob["spray"]),c["lip"],.62*wave)
    build = .18+.82*min(1.,max(0.,s.togo/8))
    rgb *= s.light*build*(1-.16*h.shine)
    # Board and cutback. A ride runs down, along the trough, then
    # up the other post to wait for the next wave. Notes kick the nose up.
    hit = max(h.level,np.exp(-v["stroke"]/.39))
    if age>=8 and e.beat and n%16==0 and go>.5:
        v["direction"] *= -1
        way = v["direction"]
    wait = 2+float(sea[v["post"] & front & (x*way>0)].mean())-.12
    travel = np.interp(age,[0,.44,2.22,4.72,6.9,8],[2.76,2.78,1.03,-.99,-1.88,-2.18])
    if act==2 and age<6:
        travel += .43*np.sin(age*np.pi)
    if age>=8:
        travel = -wait
    elif age>7:
        travel += (age-7)*(-wait-travel)
    center = np.clip(travel+min(.34,v["paddle"])*(.65+.7*v["pitch"]),-2.61,2.61)
    for sign in ((way,-way) if pair else (way,)):
        q = sign*v["q"]-center
        cut = v["path"] & (q>-.18) & (q<.34)
        rgb[cut] = 0.
        board = v["path"] & (abs(q)<.098+.062*hit)
        light(rgb,board,c["board"],(1.+.38*hit)*s.hero_light)
        light(rgb,board & (q<-.025),c["nose"],hit*s.hero_light)
        trail = v["path"] & (q>.34) & (q<.43+.54*hit+.21*wave)
        light(rgb,trail,c["lip"],(.29+.37*hit)*s.hero_light)
    if v["stroke"]<.65:
        light(rgb,top & front & (abs(across+.64-1.28*v["pitch"]+.6*v["stroke"])<.14),
              c["board"],hit*s.hero_light)
    rgb *= min(1.,.24+3.6*f.energy)
