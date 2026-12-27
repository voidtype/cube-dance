"""Lassitude. Four unlit candles bend in the afternoon heat. Little pearls
of wax follow the singer down their sides while kick and snare play the
blinds and the bass spreads the puddles. The candles slump right over
at the drop. A draught of blue sets them in loops, tips curling back up
the next post. On later drops they lean in pairs or fall the other way."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Lassitude", "artist": "DJ Fresh", "bpm": 175.0, "seconds": 191}
SWATCHES = {"milk": "#ffcb71", "sage": "#78ce72", "coral": "#ff5331",
            "lilac": "#bc81b6", "air": "#008bff", "wax": "#fff2bb"}
KNOBS = {"heat": Knob(1.,.35,1.65), "slats": Knob(1.,.55,1.55)}
PADS = {"melt": Pad("fire","coral"), "breeze": Pad("hold","air")}
WAX = ("coral","milk","sage","lilac")


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Unwrap each wick's way down the post and along the floor.
    post = cube.posts | (cube.corners & (y<0))
    p = np.flatnonzero(post)
    floor = np.flatnonzero(cube.rails & (y<0))
    top = np.flatnonzero(~post & (y>0))
    who = np.where(z>0,np.where(x<0,0,1),np.where(x>0,2,3))
    along = np.where(abs(x)<abs(z),np.where(z>0,x,-x),np.where(x>0,-z,z))
    edge = np.where(abs(x)<abs(z),np.where(z>0,0,2),np.where(x>0,1,3))
    spread = np.zeros(cube.n,np.float32)
    for run in cube.runs:
        spread[run] = cube.rng.uniform(-1,1)
    # Keep the backs of the candles in shadow. Compute each group
    # in strip order and only write the finished colours once.
    p = p[(who[p]<2) | (spread[p]>.18)]
    floor = floor[(edge[floor]==0) | ((edge[floor]!=2) & (spread[floor]>-.12))]
    top = top[(z[top]>.7) | ((z[top]>-.66) & (spread[top]>.1))]
    return dict(score=Score(), voice=Hero("voice",320,1140), p=p, floor=floor, top=top,
                post=who[p], edge=edge[floor], d=(along[floor]+1)*.5,
                y=(y[p]+1)*.5, dent=spread[p], ripple=spread[floor],
                sun=along[top]+.31*z[top], near=z[top]>.7, angles=spread[top],
                open=np.zeros(4,np.float32), index=np.arange(4),
                front=who[p]<2, hem=edge[floor]==0,
                length=np.array([.82,.96,.64,.77],np.float32),
                sign=who[p].astype(np.float32),
                t=0., age=99., k=99., wind=99., drop=0, bead=0,
                pearls=np.full(4,99.), bass=0., base=0)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(voice=Hero("voice",320,1140),t=0.,age=99.,k=99.,wind=99.,
                 drop=0,bead=0,bass=0.,base=0)
        v["open"].fill(0)
        v["pearls"].fill(99)
    h = v["voice"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    if s.drop or f.pad["melt"].pressed:
        v.update(age=0.,base=e.beats,drop=v["drop"]+1)
        if s.drop and f.track and f.track.phrase:
            ph = f.track.phrases
            v["drop"] = max(s.drops,sum(p.kind=="chorus" and (not k or ph[k-1].kind!="chorus")
                                        for k,p in enumerate(ph) if p.time<=(f.track.elapsed or 0)+.14))
    else:
        v["age"] += b
    v["wind"] = 0. if e.snap or s.drop else v["wind"]+b
    v["k"] = 0. if e.kick else v["k"]+b
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.26))
    t,age,n = v["t"],v["age"],e.beats-v["base"]
    who,edge,p,floor = v["post"],v["edge"],v["p"],v["floor"]
    act = v["drop"]%4
    hot = f.knob["heat"]
    blast = min(1.,max(0.,(12-age)/4))
    go = max(s.drive,blast)
    heat = min(1.,t/38)*hot
    # The shoulders buckle one after another. Staggering the fall gives
    # later choruses different folds without speeding up the wax.
    rank = (v["index"]+act)%4
    wait = (0.,.08,.68,.42)[act]*(rank%2 if act==2 else rank)
    if age<16:
        want = np.clip((age-wait)/2.9,0,1)
    else:
        want = np.clip(heat*(.21+.12*np.sin(.19*t+rank)+.15*e.lift),0,.65)
    v["open"] += (want-v["open"])*(1-np.exp(-b/(.65 if age<16 else 4.5)))
    slump = v["open"]
    length = v["length"]
    shoulder = (length*(1-.84*slump) + .03*np.sin(.47*t+rank)).astype(np.float32)
    y = v["y"]
    head = shoulder[who]+v["dent"]*(.018+.063*slump[who])
    # An unlit dark wick splits the two petals of each sagging tip.
    depth = head-y
    candle = np.clip(depth*44,0,1)
    carve = np.clip((abs(depth-.16-.05*np.sin(.23*t+v["sign"]))-.041)*45,0,1)
    candle *= carve
    candle *= np.where(who<2,.69,.29)*(.82+.18*go)
    candle *= .78+.22*np.sin(9*y+v["dent"]+.5*t)
    tint = np.stack([c[name] for name in WAX])
    face = v["front"]
    # Bass fans a puddle out from each base. The curved lip folds back
    # into the next upright as the room goes cold.
    reverse = act in (0,3)
    d = 1-v["d"] if reverse else v["d"]
    source = (edge+1)%4 if reverse else edge
    run = .065+.18*v["bass"]+.74*slump[source]
    behind = run-d+.041*v["ripple"]*np.sin(t*.67+8*d)
    pool = np.clip(behind*24,0,1)*np.clip((.21+.43*slump[source]-behind)*19,0,1)
    pool *= 1-slump[source]*(abs(behind-.32)<.053)
    pool *= np.where(edge==0,.83,.42)*(.6+.4*go)

    prev = (who+(1 if reverse else -1))%4
    hook = .14+.26*np.cos(t*.38+prev)**2
    curl = (abs(y-hook)<.083)*np.clip((slump[prev]-.68)*4,0,1)
    curl = curl*np.where(face,.78,.32)
    # Blinds. Each kick opens them and a snare tilts the light across them.
    i = v["top"]
    shaft = v["sun"]*(1.65+.5*(n//16%2))+.07*t+.31*e.crack+.15*v["angles"]
    slit = abs(shaft-np.rint(shaft))
    width = (.053+.097*e.thump+.035*e.air)*f.knob["slats"]
    sun = np.clip((width-slit)*30,0,1)*np.where(v["near"],.67,.25)*(.32+.68*go)
    blue = 0.
    air = 0.
    # The draught reaches high first, and runs down to the floor. Each
    # new snare blows a smaller eddy back up off the hardened curves.
    cool = max(blast,float(f.pad["breeze"].held))
    if cool:
        front = abs(y-(.83-.67*np.sin(age*.53+v["sign"]*.31)))
        air = np.clip((.187-front)*18,0,1)*cool
        candle *= 1-air
        curl *= 1-air
        air *= np.where(face,1.,.46)
        blue = (slit>.33)*cool*np.where(v["near"],.76,.25)
    wind = abs(y-.12-.81*v["wind"]+.09*np.sin(v["sign"]+t))
    eddy = np.clip((.14-wind)*16,0,1)*go*np.where(who<2,.72,.25)*(1-.7*cool)
    air += eddy
    ripple = abs(d-1.32*v["k"])
    surge = np.clip((.18-ripple)*18,0,1)*go*.66
    shade = s.light*(1-.76*e.lift**3)*(.87+.13*blast)
    # Two pearls in front for each one in back. The sung note also
    # catches the whole meniscus along the front, even after collapse.
    v["pearls"] += b
    if h.note:
        v["bead"] = (v["bead"]+1)%6
        v["pearls"][(0,1,2,1,0,3)[v["bead"]]] = 0.
    agep = v["pearls"][who]
    pearl = np.clip((.095-abs(depth-.15*agep**2))*33,0,1)
    pearl *= np.where(who<2,1.,.45)
    rim = (abs(depth-.035)<.032)*(who<2)
    sing = max(h.level,np.exp(-h.since/(.44*s.span)))
    lip = np.maximum(pearl,rim*(.44+.53*sing))*s.hero_light
    glint = (abs(behind-.04)<.068)*v["hem"]*(.37+.68*sing)*s.hero_light
    gain = min(1.,.21+3*f.energy)
    for k in range(3):
        dye = tint[:,k]
        post = candle*dye[who] + curl*dye[prev] + air*c["air"][k]
        base = pool*dye[source] + surge*c["coral"][k]
        blind = sun*c["milk"][k] + blue*c["air"][k]
        rgb[p,k] = gain*(shade*post+lip*c["wax"][k])
        rgb[floor,k] = gain*(shade*base+glint*c["wax"][k])
        rgb[i,k] = gain*shade*blind
