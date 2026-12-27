"""Shiver on a revolving target. Each high note buries a quivering blade at
a pitch mark on the front. The kick winds the wheel, the snare sets a pair
ringing and the sub shakes violet reflections down the sides. The build
draws the knives back. Eight strike together and carry the outline round
with them. On the return the inner row spins out of the outer one."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Shiver - InContext Remix", "artist": "Moleman, InContext", "bpm": 170.0, "seconds": 253}
SWATCHES = {"steel": "#99adff", "edge": "#fff6e4", "guard": "#ff960d",
            "shadow": "#6810f9", "rim": "#b628ff"}
KNOBS = {"quiver": Knob(1., 0., 1.8), "spin": Knob(1., .15, 2.)}
PADS = {"volley": Pad("fire", "guard"), "split": Pad("hold", "rim")}


def setup(cube):
    x, y, z = (cube.xyz/1.3).T
    i = np.flatnonzero((cube.corners | cube.posts | (abs(z)>abs(x))) & (z>0))
    # Eight equal intervals round the projected wheel. Zero is the top.
    angle = (4/np.pi*np.arctan2(x[i], y[i])).astype(np.float32)
    outer = (np.maximum(abs(x[i]), abs(y[i]))>.90)
    j = np.flatnonzero(cube.rails & (abs(z)<abs(x)))
    return dict(score=Score(), hero=Hero("lead",295,735), front=i, angle=angle,
                outer=outer, bevel=(z[i]>.9).astype(np.float32), cross=cube.diagonals[i],
                sides=j, depth=z[j], high=y[j]>0, left=x[j]<0,
                age=np.full(8,50.,np.float32), heat=np.zeros(8,np.float32),
                turn=0., wind=0., bass=0., pitch=.5, count=0, aim=6, start=0,
                snap=9., kick=9., note=9., release=99., second=False, apart=0., inner=0.,
                rest=0., armed=False, chorus=False, crest=0.)


def render(f,rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",295,735), turn=0., wind=0., bass=0., start=0,
                 snap=9., kick=9., note=9., release=99., second=False, apart=0., inner=0., count=0, aim=6,
                 rest=0., armed=False, chorus=False, crest=0.)
        v["age"][:] = 50.
        v["heat"][:] = 0.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    # The first bridge is only eight beats long. Catch the return of the
    # low end even if it was too short for Score to count as a breakdown.
    chorus = bool(f.track and f.track.phrase and f.track.phrase.kind=="chorus")
    v["crest"] = max(f.energy,v["crest"]*np.exp(-b/96))
    thin = e.drive<.43 or f.energy<.68*v["crest"]
    v["rest"] = v["rest"]+b if thin else 0.
    if v["rest"]>2.4 or (chorus and not v["chorus"]):
        v["armed"] = True
    v["chorus"] = chorus
    return_hit = (v["armed"] and v["release"]>24 and e.beats>24 and
                  (e.beat or e.kick) and e.drive>.74 and not thin and
                  (chorus or not (f.track and f.track.phrase)))
    launch = s.drop or return_hit
    if launch:
        v["armed"] = False
        v.update(start=e.beats, second=s.drops%2==0, turn=0., wind=0., inner=0.)
        if f.track and f.track.phrase and f.track.elapsed is not None:
            v["second"] = any(p.kind=="chorus" and p.time<f.track.elapsed-32*s.span
                              for p in f.track.phrases)
    n = e.beats-v["start"]
    act = s.scene%4
    flip = n//8%2
    v["release"] = 0. if launch or f.pad["volley"].pressed else v["release"]+b
    shot = v["release"]
    fan = min(1.,max(0.,(12-shot)/4))
    sparse = (not s.drops and s.opened<13) or s.calm>5
    go = max(s.drive*(.32 if sparse else 1.),fan)
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.17))
    bass = v["bass"]
    v["kick"] = 0. if e.kick or launch else v["kick"]+b
    v["snap"] = 0. if e.snap or launch else v["snap"]+b
    # A pawl advances on the kick and coasts over the next half beat.
    way = (-1 if (n//16%2) ^ v["second"] else 1)*(-1 if f.reverse else 1)
    if e.kick:
        v["wind"] += .48*go
    step = v["wind"]*(1-np.exp(-b/.21))
    v["wind"] -= step
    speed = (.10,.37,.18,.52)[act]*s.storm + .07*go + .40*fan
    travel = 0. if f.freeze else way*f.knob["spin"]*(step + b*speed)*min(1.,s.togo/12)
    v["turn"] += travel
    split = f.pad["split"].held or (v["second"] and s.storm>.56) or (act==2 and go>.6)
    v["apart"] += (float(split)-v["apart"])*(1-np.exp(-b/.35))
    i = v["front"]
    lane = v["bevel"]
    u = v["angle"] - v["turn"]
    v["inner"] += 2*travel*v["apart"]
    if not split and not f.freeze:
        v["inner"] -= ((v["inner"]+4)%8-4)*(1-np.exp(-b/1.3))
    u = u + (1-lane)*v["inner"]
    index = np.floor(u).astype(int)%8
    q = (u-np.floor(u)-.5)
    age, heat = v["age"], v["heat"]
    age += b
    heat *= np.exp(-b/.85)
    v["note"] += b
    # Map the lead to the nearest upright even as the board turns.
    def mark(p):
        return int(np.floor(p-v["turn"]))%8

    if e.kick and go>.35:
        age[[mark(3.5),mark(4.5)]] = 0.
    if e.snap:
        age[[mark(-.5-flip),mark(.5+flip)]] = 0.
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.17 and v["note"]>.27):
        v.update(note=0., pitch=h.pitch, count=v["count"]+1)
        aim = mark((-1 if v["count"]%2 else 1)*(2.78-1.56*h.pitch))
        v["aim"] = aim
        age[aim], heat[aim] = 0., 1.
        if go>.6 and n//16%2:
            age[aim^4] = 0.
    if shot==0:
        age[:] = 0.
    if h.on:
        heat[v["aim"]] = max(heat[v["aim"]],.88*h.level)

    # Points stay put. The handles overshoot on opposite strips of the truss.
    a, hot = age[index], heat[index]
    length = .73+.12*go+.12*fan
    r = q*(1-2*((index%2)^flip)).astype(np.float32)/length
    r += .22*np.clip(1-4*a,0,1)
    r += (lane-.5)*.38*np.sin(14*a)*np.exp(-a*.97)*np.clip(.6+2*r,0,1)*f.knob["quiver"]
    recent = np.clip(1-a/4,0,1)
    ready = ((index+flip)%4!=0) if act!=3 else ((index//2)%2==flip)
    lit = np.maximum.reduce([recent,hot,(index==v["aim"])*.72,ready*go*.65])
    lit = np.maximum(lit,fan)
    if sparse and not fan:
        lit *= (index==v["aim"]) | (hot>.31) | ((a<.54)&(abs(v["angle"])<1.4))
    elif not fan and (s.storm<.6 or act%2):
        lit *= ready | (a<.69) | (hot>.18) | (index==v["aim"])
    blade = (r>-.40)&(r<.045)&((r>-.25)|v["outer"])
    guard = (abs(r-.10)<.052)
    grip = (r>.17)&(r<.38)&((lane==0)|(r>.31))
    gleam = np.clip(1-abs(r+.38-.46*np.minimum(1.,a*1.55))/.115,0,1)
    rim = ((abs(r)>.41)&v["outer"]) | v["cross"]
    steel = blade*lit*(.58+.16*recent+.14*fan)
    gold = (guard+grip*.77)*lit
    violet = rim*(.11+.45*go+.32*fan)*(.6+.65*bass)
    if not fan:
        violet *= .03 if sparse else ((index%2==flip) | (a<.48))
    gold += (v["cross"] & (lane==1))*fan*.47
    shine = blade*(gleam*.57*recent+.88*hot)
    for k in range(3):
        rgb[i,k] = (c["steel"][k]*steel+c["guard"][k]*gold+c["rim"][k]*violet+
                    c["edge"][k]*shine)
    # The reflections ring in opposite directions, bottom on kick, top on snare.
    j,z = v["sides"],v["depth"]
    elapsed = np.where(v["high"],v["snap"],v["kick"]).astype(np.float32)
    drift = z + (.18+.30*bass)*np.sin(2.5*v["turn"]+v["left"]*np.pi)
    bars = abs(np.sin((4.5+flip)*drift))<.20+.35*bass
    arc = np.clip((.47+.18*fan-abs(z-1+2.1*elapsed))*8,0,1)
    rgb[j] = c["shadow"]*(bars*(.42+.54*bass)*go)[:,None]
    rgb[j] += c["guard"]*(arc*(.23+.64*go))[:,None]
    if sparse and not fan:
        rgb[j] *= .18
    rgb *= (.12+.88*min(1.,f.energy*3.6))*s.light*min(1.,max(.18,s.togo/8))
