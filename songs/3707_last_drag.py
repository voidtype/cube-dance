"""One long cigarette across the lintel. Each bass drag burns another scallop out
of the paper, leaving the grey shell sagging from the end. The kick stirs old
embers in the tray and each snare knocks loose a red fleck. In the lull just the
tip and a curl of smoke hang there. Tap on the drop and the ash falls in one
piece, shatters on the floor and lights the next one end to end. On the second
tap the fall splits between the posts and both ends of the tray catch fire."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "1000 Cigarettes", "artist": "MSTRKRFT, JFK, AL P", "bpm": 127.98, "seconds": 206}
SWATCHES = {"paper": "#fff5d9", "filter": "#cf7723", "coal": "#ff0712", "spark": "#ffbc16",
            "ash": "#888791", "smoke": "#8c7396"}
KNOBS = {"Burn": Knob(1., .35, 2.1), "Draught": Knob(1., .45, 1.7)}
PADS = {"Tap": Pad("fire", "spark"), "Inhale": Pad("hold", "coal")}


def setup(cube):
    x, y, z = cube.xyz.T
    stick = np.flatnonzero((z > .99) & (y > .99))
    chute = np.flatnonzero(cube.posts)
    tray = np.flatnonzero((y < -.99) & ~cube.posts)
    rim = np.flatnonzero(cube.rails & (y > 0) & (z < .99))
    run = np.zeros(cube.n, np.float32)
    for part in cube.runs:
        run[part] = cube.rng.random()
    grain = cube.rng.random(cube.n).astype(np.float32)
    # Progress from the left lip of the tray along the front and around its sides.
    a, b = x[tray]/1.3, z[tray]/1.3
    u = np.where(abs(b) >= abs(a), np.where(b>0, a+1, 5-a), np.where(a>0, 3-b, 7+b))
    return dict(score=Score(), hero=Hero("bass", 73, 267), stick=stick,
                along=(x[stick]+1.3)/2.6, paper=y[stick]>1.17, dust=grain[stick],
                chute=chute, fall=(1.05-y[chute])/2.1, side=x[chute]>0, near=z[chute]>0,
                strand=run[chute], tray=tray, u=u, grit=grain[tray], rim=rim,
                plume=(1.3-z[rim])*.4+abs(x[rim])*.28, haze=run[rim],
                t=0., tip=.10, target=.10, draw=0., way=1, tap=99., last=1, length=.32,
                kick=9., pulls=0, flakes=[], wind=0., count=0, double=False)


def put(rgb, idx, col, a):
    j = np.flatnonzero(a>.008)
    at, gain = idx[j], a[j].astype(np.float32)
    for k in range(3):
        rgb[at,k] += gain*col[k]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass", 73, 267), tap=99., tip=.1, target=.1, flakes=[],
                 draw=0., way=1, kick=9., pulls=0, count=0, double=False)
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    v["t"] += dt
    v["tap"] += dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["pulls"] += dt
    if h.note or f.pad["Inhale"].pressed or (f.pad["Inhale"].held and v["pulls"]>.54):
        v["target"] += (.016+.023*h.pitch)*f.knob["Burn"]*(1+.32*min(2,v["count"]))
        v["pulls"], v["draw"] = 0., 1.
    v["tip"] += (min(.815,v["target"])-v["tip"])*(1-np.exp(-dt/.16))
    # Hold onto the last ash through the build even when the paper has run out.
    tap = s.drop or f.pad["Tap"].pressed
    if tap or (v["tip"]>.803 and e.beat and s.togo>24 and v["tap"]>8):
        v.update(tap=0., last=v["way"], way=-v["way"], length=v["tip"],
                 tip=.085, target=.085, draw=1.)
        if s.drop:
            v["count"] += 1
            if f.track and f.track.phrase:
                v["count"] = max(v["count"], sum(p.kind=="chorus" and
                    (k==0 or f.track.phrases[k-1].kind!="chorus")
                    for k,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.2*s.span))
        v["double"] = tap and v["count"]>=2
    v["draw"] = max(v["draw"]*np.exp(-dt/.55), h.level*.68, float(f.pad["Inhale"].held))
    drag, age = v["draw"], v["tap"]
    burst = np.clip((10-s.since)/2,0,1)
    go = max(s.drive, burst, .65*e.rumble*min(1.,f.energy*2))
    wind = f.knob["Draught"]
    v["wind"] += dt*(.15+.24*go+.29*e.air)*wind
    flip = (e.beats//8)%2
    fold = (e.beats//16)%2
    turn = v["way"]<0
    v["flakes"] = [p for p in v["flakes"] if p[0]<1.44]
    if e.snap:
        v["flakes"].append([0., turn if not fold else not turn, .69+.29*e.air])
    # Smoulder curls up on the post opposite the ash. The shell sags further
    # on the outside strips, a chunk tearing free with every sharp hit.
    j, y = v["chute"], v["fall"]
    lane, near = v["strand"], v["near"]
    ashside = v["side"] == turn
    level = np.where(near,1.,.32*burst + .08)
    curl = y*(1.5+.5*(s.scene%3)) + v["wind"] + .29*np.sin(5*y+lane*4+v["t"]*.67)
    smoke = np.maximum(0.,np.cos(6.283*curl)-.31)
    put(rgb,j,c["smoke"],smoke*level*(.87+.66*go)*np.where(ashside,.48,1.))
    hang = .02+max(0.,v["tip"]-.30)**1.5*(.7+lane*.55)
    put(rgb,j,c["ash"],(y<hang)*ashside*near*(.39+.4*drag))
    for flake in v["flakes"]:
        flake[0] += dt
        p = flake[0]*flake[2]
        gap = p*p+.24*p-y+.06*lane
        side = (v["side"]==flake[1]) | (burst>.5)
        tail = np.clip(1.-gap/.34,0,1)*(gap>0)*side*level
        put(rgb,j,c["coal"],tail*(.25+.76*go))
        put(rgb,j,c["spark"],(abs(gap)<.069)*side*level*(.33+.67*go))
    if age<1.36:
        d = 1.08*age**2+.09*lane-y
        shell = (v["side"] == (v["last"]<0)) | v["double"]
        body = (d>-.19)*(d<.21+.51*v["length"])*shell*level
        put(rgb,j,c["ash"],body)
        put(rgb,j,c["spark"],body*(d<-.035))
    # The tray. A kick blows two hot banks of cinders apart, exposing yellow
    # underneath. A falling cylinder hits the tray one beat after the tap.
    i, grit = v["tray"], v["grit"]
    u = v["u"] if v["last"]>0 else 2-v["u"]
    k = min(1.,v["kick"]*1.5)
    axis = 1. if not fold else .39+1.22*flip
    dist = abs((u-axis+4)%8-4)
    r = abs(dist-(.13+1.53*(1-(1-k)**2)))
    rim = np.where(v["u"]<2.1,1.,.34+.15*burst)
    coal = np.sin(7.85*u+v["wind"]*2)+.53*np.sin(17*u-v["wind"])+.43*grit
    depth = np.clip((coal-.94+.76*e.rumble)*2.6,0,1)
    put(rgb,i,c["coal"],depth*rim*(.24+.66*go)*(.61+.5*grit))
    put(rgb,i,c["spark"],(r<.26)*rim*(.38+.62*grit)*go*max(0.,1-v["kick"]))
    # A brief fan of rebounds as the pieces hit, short ones at the base,
    # one high skipping spark on the post across from the original coal.
    if .91 < age < 2.75:
        t = (age-.91)/1.84
        bounce = 1.-4*t*(1-t)*(.29+.57*lane)
        spark = abs(y-bounce)
        put(rgb,j,c["coal"],(spark<.145)*near*(1.-t))
        put(rgb,j,c["spark"],(spark<.058)*near*(1.-t*t))
    if .75<age<6:
        t = age-.75
        d = abs((u+4)%8-4)
        if v["double"]:
            d = np.minimum(d,abs((u+2)%8-4))
        front = 3.3*(1-np.exp(-t*.86))*(.59+.6*grit)
        put(rgb,i,c["spark"],(abs(d-front)<.48)*min(1.,(6-age)*.65))
        put(rgb,i,c["coal"],(d<front)*(grit>.36)*min(1.,(6-age)*.43))
    i = v["rim"]
    braid = np.cos(11*v["plume"]-v["wind"]*4+v["haze"]*2)
    put(rgb,i,c["ash"],(braid>.72)*(.19+.49*e.air+.38*burst)*go)
    dim = .21+.79*min(1.,max(0.,s.togo/8))
    rgb *= s.light*dim

    # The cigarette itself. Paper and cork never swap until the old one taps out.
    i = v["stick"]
    x = 1-v["along"] if turn else v["along"]
    tip = v["tip"]+.017*(v["paper"]-.5)+.011*v["dust"]
    off = x-tip
    fire = .028+.052*drag+.033*burst
    coat = (off>fire)*(x<.845)*(.63+.22*v["paper"]+.15*burst)
    cork = (x>=.845)*(.80+.2*(x>.912))*(abs(x-.88)>.012)
    ash = (off < -fire)*(.31+.54*v["dust"])*np.where(v["paper"],.72,1.)
    put(rgb,i,c["paper"],coat)
    put(rgb,i,c["filter"],cork)
    put(rgb,i,c["ash"],ash)
    put(rgb,i,c["coal"],(abs(off)<fire+.017)*1.14)
    put(rgb,i,c["spark"],(abs(off)<fire*.77)*drag**2*1.28)
    rgb[i] *= s.hero_light*(.37+.63*dim)
    rgb *= min(1.,.21+3*f.energy)
