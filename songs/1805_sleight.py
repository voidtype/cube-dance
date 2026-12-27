"""WAIT. A pickpocket works under a coat sewn with little silver bells.
A gold finger advances through the gaps in the singing and stops dead
each time the bells stir. The wallet slips out in one piece. A beat
later every bell swings, scattering the change down the sleeves. On
the return the pocket changes sides and the coins run back uphill.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "WAIT", "artist": "Mitekiss", "bpm": 140.0, "seconds": 220}
SWATCHES = {"wool": "#952aba", "lining": "#f15fff", "bell": "#eee2ff",
            "brass": "#ff6200", "coin": "#ffe487"}
KNOBS = {"reach": Knob(1.,.3,2.), "swing": Knob(1.,0.,1.75)}
PADS = {"snatch": Pad("fire","brass"), "jingle": Pad("hold","bell")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Unfold the two sleeves and the shoulders as a six-unit line. Bell
    # centres occupy the same place across all the strips of each truss.
    a = np.maximum(abs(x),abs(y))
    over = np.where(abs(x)>abs(y),np.sign(x)*(2-y/a),x/a)
    depth = cube.rails & (abs(z)<abs(x))
    hem = ~cube.posts & (y<0) & ~depth
    cloth = np.flatnonzero(~hem & ~depth)
    belt = np.flatnonzero(hem & (z>0))
    seam = np.flatnonzero(depth)
    u = over[cloth]
    cell = np.clip(np.rint(2*u).astype(int)+6,0,12)
    return dict(hero=Hero("voice",365,1100), score=Score(), x=x, y=y, z=z, cloth=cloth,
                belt=belt, seam=seam, cross=cube.diagonals, u=u, cell=cell, offset=u-.5*(cell-6),
                front=z[cloth]>0, outer=(z[cloth]>.94), ring=np.full(13,20.),
                periods=np.linspace(.71,1.19,13)[cube.rng.permutation(13)],
                clock=0., pick=0., pause=0., count=0, low=0., palm=1, note=9.,
                kick=9., snap=9., sneeze=99., move=99., since=0, index=0, latest=6)


def dab(rgb,i,tone,light):
    sel = np.flatnonzero(light>.007)
    rgb[i[sel]] += light[sel,None]*tone


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",365,1100),pick=0.,pause=0.,note=9.,kick=9.,snap=9.,
                 sneeze=99.,move=99.,low=0.,count=0,since=0)
        v["ring"][:] = 20.
    h = v["hero"]
    s = v["score"].follow(f,h)
    b,e = f.dt/s.span,s.ear
    v["clock"] += b
    t = v["clock"]
    v["note"] += b
    v["ring"] += b
    v["pause"] = max(0.,v["pause"]-b)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["low"] += (min(e.rumble,1.)-v["low"])*(1-np.exp(-b/.26))
    low = v["low"]
    k,clap = v["kick"],v["snap"]
    if s.drop or f.pad["snatch"].pressed:
        v.update(move=0.,sneeze=-.82,pick=1.,count=v["count"]+1,since=e.beats)
        if s.drop and f.track and f.track.phrase:
            v["count"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.1))
        v["palm"] = 1 if v["count"]%2 else -1
    else:
        v["move"] += b
        v["sneeze"] += b
    age = v["move"]
    n = e.beats-v["since"]
    spill = min(1.,max(0.,(11-age)/3))
    go = max(spill,s.drive)
    free = age<10 or (s.storm>.56 and s.calm<5 and v["count"]>0)
    hand = v["palm"]
    if 0<=v["sneeze"]<b or f.pad["jingle"].pressed:
        v["ring"][:] = 0.
    if e.snap:
        # A snare jerks one sleeve, then the other. The second bell is
        # sympathetic, answering across the coat in the choruses.
        v["index"] += 1
        j = (1,3,11,9,2,10)[v["index"]%6]
        v["ring"][j] = 0.
        if free:
            v["ring"][12-j] = 0.
    if h.note:
        v["note"] = 0.
        v["pause"] = .27+.53*v["pick"]
        j = int(2+8*h.pitch)
        if j==v["latest"]:
            j = 12-j if j!=6 else 7
        v["latest"] = j
        v["ring"][j] = 0.
    # A held syllable is a warning. In a long gap the hand withdraws
    # just before touching the clasp and tries again from the other end.
    if age>8 and v["pause"]<=0 and not h.on:
        v["pick"] += b*.138*f.knob["reach"]
        if v["pick"]>1:
            v["pick"] = 0.
            v["palm"] *= -1
    build = min(1.,max(0.,1-s.togo/16))
    reach = v["pick"]+(1-v["pick"])*build
    tension = max(.12,min(1.,s.togo/8))
    i,u = v["cloth"],v["u"]
    front = v["front"]
    cell = v["cell"]
    drape = abs(u)
    # The overcoat. A collar split at the neck and two pleated sleeves.
    # The low line hauls the cuffs up and down, exposing bright lining.
    cuff = .98+.91*low+.18*np.sin(.69*t+np.sign(u)*1.4)
    if n//16%2:
        cuff += .22*np.sign(u)*np.cos(.73*t)
    pleat = (np.sin(8*u+v["clock"]*.69)>.31) | (v["outer"] & (abs(v["offset"])>.13))
    body = (drape<cuff) & (drape>.27+.18*h.level) & pleat
    roll = abs(drape-cuff)
    weight = front*(.56+.32*go)+~front*(.05*go)
    dab(rgb,i,c["wool"],body*weight)
    dab(rgb,i,c["lining"],(roll<.125)*weight*(.6+.4*low))
    if free:
        rgb[i[front & (abs(v["offset"])<.08)]] *= .32
    # The travelling crease has a distinct point of origin on each hit.
    origin = (1 if v["index"]%2 else -1)*1.92
    fold = abs(abs(u-origin)-clap*3.8)
    dab(rgb,i,c["lining"],(fold<.29)*front*go*max(0.,1-.72*clap))
    if free:
        # Two pours of loose change. The first lands in the cuffs, the
        # next flies back across the shoulders against gravity.
        fall = (age*.87 if hand>0 else -age*.87)
        coins = drape*(1.15+.37*(n//8%2))-fall+.24*np.sign(u)
        gap = abs(coins-np.rint(coins))
        dab(rgb,i,c["brass"],(gap<.128)*(front+.09*spill)*(.71+.21*spill))
        dab(rgb,i,c["coin"],(gap<.048)*front*.74)
    # Thirteen bells. Separate clapper frequencies keep the end of the
    # sneeze ragged even though every clapper starts at once.
    r = v["ring"]
    sound = np.exp(-r/1.43)
    if f.pad["jingle"].held:
        sound = np.maximum(sound,.83)
    travel = .167*f.knob["swing"]*np.sin(5.15*r/v["periods"])*sound
    gap = abs(v["offset"]-travel[cell])
    voice = sound[cell]
    # Leave a black crescent behind the swinging bell.
    rgb[i[front & (gap<.124) & (voice>.09)]] *= .14
    dab(rgb,i,c["bell"],(gap<.034+.055*voice)*front*(.23+.81*voice))
    dab(rgb,i,c["lining"],(gap<.057)*~front*voice*.38*spill)
    if spill:
        dab(rgb,i,c["wool"],(gap>.18)*spill*(front+.37*(u*hand<0))*.54)
    # The kick snaps a hinge shut on all four seams. The top and bottom
    # exchange the fixed and moving end of the hinge every eight beats.
    i = v["seam"]
    z = v["z"][i]
    hinge = np.sign(v["y"][i])*(1-2*(n//8%2))
    jab = abs(z-hinge*(.82-min(1.6,k*2.12)))
    dab(rgb,i,c["wool"],(jab<.25+.16*low)*go*max(0.,1-k))
    dab(rgb,i,c["lining"],(jab<.12)*go*max(0.,1-k*1.25))
    if spill:
        dab(rgb,i,c["brass"],(abs(z-.56*np.sin(age*2.4+hinge))<.26)*spill)
    rgb *= s.light*tension
    # The pocket occupies a single front rail. The fingertip freezes
    # with empty space ahead of it. The bright clasp stays on the wallet.
    i = v["belt"]
    q = v["x"][i]*hand
    tip = -.91+1.29*reach
    lock = .53
    if age<8:
        lock = .53-1.18*min(1.,age/.79)**2
        tip = lock+.32
    wallet = abs(q-lock)
    light = s.hero_light*(.62+.38*tension)
    dab(rgb,i,c["wool"],(wallet<.32)*(wallet>.22)*light*(age>=8))
    dab(rgb,i,c["brass"],(wallet<.224)*light*(.36+.64*(age<8)))
    dab(rgb,i,c["coin"],(wallet<.05)*light)
    dab(rgb,i,c["brass"],(q<tip)*(q>tip-.48)*(wallet>.27)*light*.91)
    dab(rgb,i,c["coin"],(abs(q-tip)<.125)*light)
    warning = max(h.level,np.exp(-v["note"]/.45))
    dab(rgb,i,c["bell"],v["cross"][i]*(q>0)*warning*light)
    rgb *= min(1.,.23+3.2*f.energy)
