"""Velocity. A toothed cord tugs a little mint rotor loose from the lower left socket.
The sustained high sound spins it into a lilac disc, the broken sounds freeze its blades.
At the chorus it breaks through the roof, leaving a shrinking shadow and an empty hub.
It returns in pieces, runs backwards in its reflection, and coasts to a stop in the coda."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Velocity", "artist": "Sweet Trip", "bpm": 120.05, "seconds": 514}
SWATCHES = {"mint": "#40ffc2", "glass": "#ecfffa", "lilac": "#9e4cff", "shade": "#5625d8"}
KNOBS = {"inertia": Knob(1., .35, 2.), "blade": Knob(1., .5, 1.6)}
PADS = {"pull": Pad("fire", "mint"), "stall": Pad("hold", "lilac")}
TAU = 2*np.pi


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    # A projection on the near square, a reflection on the far one.
    face = cube.posts | cube.corners | (np.abs(x)<np.abs(z))
    i = np.flatnonzero(face)
    j = np.flatnonzero(~face)
    return dict(score=Score(), hero=Hero("lead",300,508), i=i, j=j,
                x=x[i], y=y[i], near=z[i]>0, thin=np.maximum(abs(x[i]),abs(y[i]))>.94,
                socket=(x[i]<-.74)&(y[i]<-.74)&(z[i]>0),
                cord=np.where(y[i]<-.74,x[i]+.92,-y[i]-.92), rail=z[j],
                roof=y[j]>0, wing=np.sign(x[j]), stroke=9., lock=9., launch=99.,
                angle=0., spin=.02, height=-.6, pull=0., step=0., tick=0., hit=9.,
                count=0, pitch=.3, bass=0., tooth=0., direction=1.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(stroke=9.,lock=9.,launch=99.,hit=9.,pull=0.,step=0.,spin=.02,
                 bass=0.,hero=Hero("lead",300,508))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    phrase = f.track.phrase.kind if f.track and f.track.phrase else ""
    quiet = phrase in ("bridge","outro","intro")
    v["tick"] += b
    if s.drop or f.pad["pull"].pressed:
        v.update(launch=0.,pull=1.,stroke=0.,direction=-v["direction"])
    else:
        v["launch"] += b
    t,L = v["tick"], v["launch"]
    fly = min(1.,max(0.,(10-L)/2))
    go = max(s.drive,fly)
    if phrase in ("intro","outro"):
        go *= .24
    v["hit"] += b
    if h.note or (h.on and v["hit"]>.34 and abs(h.pitch-v["pitch"])>.24):
        v.update(hit=0.,pitch=h.pitch,count=v["count"]+1)
        v["step"] += .09+.13*h.pitch
    v["stroke"] = 0. if e.kick else v["stroke"]+b
    v["lock"] = 0. if e.snap else v["lock"]+b
    if e.kick:
        v["pull"] = min(1.,v["pull"]+.48)
    v["pull"] *= np.exp(-b/(2.1*f.knob["inertia"]))
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.16))
    k,a,bass = v["stroke"],v["lock"],v["bass"]
    act = (s.scene+2*s.drops)%5
    # The snare catches the ratchet briefly. The torque stored during that
    # pause is released into the next turn. In the bridge teeth slip one by one.
    held = f.pad["stall"].held
    catch = held or (a<.21 and go>.35 and not fly)
    target = .024+.068*go+.10*h.shine+.13*v["pull"]+.105*fly
    if quiet:
        target *= .6
    v["spin"] += (target-v["spin"])*(1-np.exp(-b/(.49*f.knob["inertia"])))
    if not catch:
        slip = v["step"]*(1-np.exp(-b/.15))
        v["step"] -= slip
        # Limit blade passes as the rotor accelerates. Extra speed spreads
        # the rim instead of making flicker on the four-bladed rotor.
        limit = (.40,.295,.40,.232,.295)[act]
        v["angle"] += v["direction"]*min(b*limit,b*v["spin"]+slip)
    turn = v["angle"]
    if (act==3 or quiet) and not fly:
        turn = np.floor(turn*18)/18
    v["tooth"] += b*(.34+1.6*go+4.4*e.thump)
    pull = min(1.,max(0.,1-k*1.27))
    click = min(1.,max(0.,1-a*1.55))
    chime = max(h.level*.72,np.exp(-v["hit"]/.42))
    # At first the axle is low, then the whole bearing tips in the mount.
    want = -.52+.64*go+.19*np.sin(t*.32)+.18*bass
    if quiet:
        want = -.56+.23*np.sin(t*.25)
    if s.togo<8:
        want = -.69
    v["height"] += (want-v["height"])*(1-np.exp(-b/1.4))
    y0 = v["height"]
    if L<10:
        y0 = -.46+1.72*min(1.,L/2)-1.14*max(0.,(L-6)/4)
    i,x,y,near = v["i"],v["x"],v["y"],v["near"]
    wobble = (.10+.19*bass+.09*go)*np.sin(TAU*turn)
    dy = y-y0-wobble*x
    dx = x-.27*np.sin(t*.22)-(.24 if act==4 else 0)
    theta = np.arctan2(dy,dx)/TAU
    blades = (2,3,2,4,3)[act]
    if s.togo<8 or quiet:
        blades = 2
    phi = theta-np.where(near,turn,-turn+.12).astype(np.float32)
    if act==2 and L>10:
        phi = np.where(x>0,theta+turn,phi)
    lag = phi*blades
    lag -= np.floor(lag+.5)
    span = (.078+.026*go+.021*bass+.018*fly)*f.knob["blade"]
    blade = np.clip((span-np.abs(lag))*55+.5,0,1)
    # A second image left hanging just behind the sharp edge on each snap.
    ghost = np.abs(lag+.31)<(.012+.074*click)
    rim = (lag>span)&(lag<span+.074)&v["thin"]
    violet = near*(ghost*(.08+.86*click)+rim*(.5+.4*h.shine))
    mint = blade*np.where(near,.45+.22*go,(.24+.2*bass)*v["thin"]*(1-fly))
    glass = (np.abs(lag-.035)<.029)*near*chime
    # A single blade gets a new silver tip on every pitched attack.
    tip = ((phi*blades+.5)//1-v["count"])%blades==0
    glass += blade*tip*near*chime*.49
    if L<10:
        # An airborne disc over the aperture and a shrinking cutout below it.
        roof = near&(y>.73)&(np.abs(x)<.79)
        shadow = near&(y<-.73)&(np.abs(x)<.78)&(np.abs(x)<.92-.102*L)
        violet = violet*.42+fly*(shadow*.89+.42*roof*v["thin"])
        mint += fly*near*((np.abs(y-y0)<.25)|(roof&(~v["thin"])))*(.43+.34*np.sin(8*x-TAU*turn)**2)
        glass += fly*near*roof*(np.sin(x*7+turn*TAU)>.52)*.42
    # Ripcord: the smooth side retracts up the post, the rack unspools right.
    cord = v["cord"]
    rack = near & ((y<-.76)|((x<-.78)&(y<.62)))
    reach = .58+.84*pull+.46*bass+.16*np.sin(t*.44)
    teeth = rack & (np.abs(cord)<reach) & (np.sin(19*cord-v["tooth"]*4)>.31)
    violet += teeth*(.42+.47*go)
    glass += teeth*pull*.51
    mint += v["socket"]*(.49+.5*pull)*(1-fly)
    # The four depth rails carry the shadow of the turning vanes. Shear
    # the top pair apart on a snap and feed the bottom two out on the kick.
    j,z = v["j"],v["rail"]
    offset = z+v["wing"]*(.35*np.sin(TAU*turn)+.49*bass)
    mark = np.abs(np.sin(offset*3.7+v["tooth"]*1.3))<(.13+.13*go)
    run = np.where(v["roof"],a,k)
    drag = (np.abs(z-.82+run*2.43)<.165)*np.maximum(0.,1-run)
    trail = (mark*(.51+.38*go)+drag*.74)
    rgb[j] = trail[:,None]*c["shade"]+(drag*go)[:,None]*c["lilac"]
    if fly:
        rgb[j] += (v["roof"]*fly*(np.sin(offset*5+turn*TAU)>.22))[:,None]*c["mint"]
    light = s.light*(.22+.78*min(1.,max(0.,s.togo/8)))
    rgb *= light
    for q in range(3):
        rgb[i,q] = (mint*c["mint"][q]+violet*c["lilac"][q])*light+glass*c["glass"][q]*s.hero_light*min(1.,.20+max(0.,s.togo)/3)
    rgb *= min(.90,.19+3.1*f.energy)
