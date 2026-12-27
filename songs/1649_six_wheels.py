"""Quest on a red plain. Six wheels bite into the ground in pairs. Each bass
attack steps the suspension and each snare sends a scan out from the blue eye.
The rover stops to prod a rock on the fills. A storm overtakes it from below
at the drop. When the sand blows off, the blue eye is still looking for a way."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Quest", "artist": "Andy C", "bpm": 176.96, "seconds": 141}
SWATCHES = {"plain": "#cf1905", "rust": "#ff4909", "sand": "#ff9661",
            "eye": "#009dff", "signal": "#9aedff"}
KNOBS = {"suspension": Knob(1,.4,1.6), "range": Knob(1,.52,1.48)}
PADS = {"storm": Pad("fire","rust"), "probe": Pad("hold","eye")}


def setup(cube):
    x,y,z = cube.xyz.T.astype(np.float32)/1.3
    floor = np.flatnonzero(~cube.posts & (y<0))
    shafts = np.flatnonzero(cube.posts)
    roof = np.flatnonzero(~cube.posts & (y>0))
    # Parallax of the two wheel tracks as they pass from front onto side rails.
    tread = np.where(z>.79, x, np.sign(x)*(1.96-z))
    row = (y<-.93).astype(np.float32)
    lane = np.empty(cube.n,np.float32)
    for run in cube.runs:
        lane[run] = cube.rng.random()
    return dict(hero=Hero("bass",48,270), score=Score(),
                floor=(floor,tread[floor],row[floor],z[floor]),
                legs=(shafts,x[shafts],y[shafts],z[shafts]),
                roof=(roof,x[roof],z[roof]), dust=y+.46*x-.25*z+.24*lane,
                wind=x+.34*y+.56*z, front=z>0, grit=cube.rng.random(cube.n).astype(np.float32),
                kick=9., snare=9., note=9., storm=99., stop=9., angle=0., aim=0.,
                side=-1, axle=0., step=0., odometer=0., clock=0., pitch=.4, ticks=0)


def add(rgb,i,c,a):
    j = np.flatnonzero(a>.012)
    rgb[i[j]] += a[j,None]*c


def render(f,rgb):
    w,c = f.state,f.colour
    if f.discontinuity:
        w.update(hero=Hero("bass",48,270), kick=9., snare=9., note=9., storm=99.,
                 stop=9., step=0., axle=0., angle=0., aim=0., ticks=0)
    h = w["hero"]
    s = w["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    w["clock"] += b
    w["stop"] += b
    w["note"] += b
    w["storm"] = 0. if s.drop or f.pad["storm"].pressed else w["storm"]+b
    w["kick"] = 0. if e.kick else w["kick"]+b
    w["snare"] = 0. if e.snap else w["snare"]+b
    n = e.beats
    if e.snap and (n%16>=14 or (w["kick"]>1.6 and s.drive>.5)):
        w["stop"] = 0.
    if f.pad["probe"].held:
        w["stop"] = .57
    t = w["clock"]
    storm = w["storm"]
    fog = max(0.,min(1.,(12-storm)/4))
    go = max(s.drive,fog)
    approach = min(1.,max(0.,s.togo/8))
    stop = w["stop"]<1.32
    way = (-1 if n//16%2 else 1)*(-1 if f.reverse else 1)
    if h.note or (h.on and abs(h.pitch-w["pitch"])>.17 and w["note"]>.3):
        w.update(note=0.,pitch=h.pitch,ticks=w["ticks"]+1)
        if not stop:
            w["step"] += way*(.062+.108*h.pitch)
        w["aim"] = (h.pitch*2-1)*.91 + (.23 if w["ticks"]%2 else -.23)
    if e.kick and not stop:
        w["step"] += .13*way
    if e.snap and n//8%2:
        w["aim"] *= -1
    if e.beat and n%8==0:
        w["side"] *= -1
    speed = 0. if stop or f.freeze else b
    w["odometer"] += speed*way*(.036+.13*go*e.rumble)
    w["axle"] += (w["step"]-w["axle"])*(1-np.exp(-speed*12))
    w["angle"] += (w["aim"]-w["angle"])*(1-np.exp(-b*4))
    scan = w["angle"]*f.knob["range"]
    dist = w["axle"]+w["odometer"]
    k,clap = w["kick"],w["snare"]
    bite = max(np.exp(-w["note"]/.41),.66*h.level)
    spring = f.knob["suspension"]
    # Two dotted ruts persist far down the sides. Three independent bogies
    # each carry two bright rims with black hubs, all visible from the front.
    i,u,row,z = w["floor"]
    path = (u-dist)*3.4+.41*row
    trail = (abs(path-np.rint(path))<.135)&(abs(u)<2.34)&(abs(u)>.78)
    add(rgb,i,c["plain"],trail*(.4+.42*go))
    mid = .21*np.sin(dist*2.4)
    a = (u-mid)*1.83
    pair = np.rint(a)
    flex = spring*(.036*row+.062*np.sin(4*dist+pair*2.1)*bite)
    rim = abs(abs(a-pair)-.246+flex)
    tyre = (abs(pair)<=1)&(rim<.121+.022*e.thump)
    rgb[i[tyre]] *= .12
    add(rgb,i,c["rust"],tyre*(.78+.3*bite))
    add(rgb,i,c["sand"],tyre*(rim<.053)*(.65+.38*e.thump))
    if stop:
        rock = abs(u-w["side"]*.76)
        add(rgb,i,c["signal"], (rock<.16)*max(0.,1-abs(w["stop"]-.57)*1.4))
    # The kick throws regolith off the front tyres. A line of softer dunes
    # is visible behind them, moving the other way as the rover pitches.
    i,x,y,z = w["legs"]
    front = z>0
    upright = x*w["side"]>0
    dune = -.64+.26*np.sin(dist*2.15+x*1.4+z)+.21*e.rumble
    add(rgb,i,c["plain"],(abs(y-dune)<.112+.076*e.rumble)*(.26+.52*go))
    if k<1.28:
        spray = -1+spring*(2.67*k-1.96*k*k)+.21*x*way
        add(rgb,i,c["rust"], (abs(y-spray)<.32)*(1-k/1.3)*go*np.where(front,1.,.42))
    # A telescoping blue mast. On fills the tip dives to touch the rock.
    dip = min(1.,max(0.,1-abs(w["stop"]-.57)*1.74))
    top = min(.74,.24+.49*scan+.23*np.sin(t*.77)+.13*bite)
    top = top*(1-dip)-.82*dip
    mast = front & upright
    rod = mast & (abs(x)>.94)&(y<top)&(y>-.76)
    add(rgb,i,c["eye"],rod*.47)
    eye = mast & (abs(y-top)<.113+.074*bite)
    if clap<1.45:
        ring = abs(abs(y-top)-clap*1.24)
        add(rgb,i,c["eye"], (ring<.166)*front*go*max(0.,1-clap*.62))
    # The moving footprint of the scan on the roof. The far return is broken.
    j,xr,zr = w["roof"]
    toe = xr-.69*scan-.3*w["side"]*(1-zr)
    focus = abs(toe)<.16+.15*bite
    add(rgb,j,c["eye"],focus*(zr>.32)*(.47+.48*bite)*(1-dip))
    if clap<1.22:
        sweep = abs(toe)-1.42*clap
        add(rgb,j,c["signal"], (abs(sweep)<.22)*(zr>-.18)*(.97-.72*clap)*(.33+.67*go))
    if s.scene%2 or fog:
        add(rgb,j,c["plain"], (abs(zr-.38*np.sin(dist*3))<.23)*(.4+.42*e.air)*go)
    rgb *= s.light*(.19+.81*approach)
    # A rolling dust front. Most of the frame stays black between the
    # billows. Dust veils the rover, then comes apart in long wind streaks.
    if fog:
        gust = w["dust"]-.23*np.sin(w["wind"]*3.6-2*storm)
        lip = min(2.1,-.14+1.68*storm)
        wave = lip-gust
        drift = np.sin(5.6*gust+storm*2.6+.52*w["grit"])
        wall = (wave>0)&((drift>.04)|(wave<.33))
        rgb *= 1-.92*fog*max(.34,1-storm/7)
        mask = wall & (w["grit"]>.17) & (w["front"] | (drift>.62))
        rgb[mask] += c["rust"]*fog*(.68+.29*e.rumble)
        rgb[wall & (wave<.35)] += c["sand"]*.94*fog
        if storm<1.5:
            rgb[(wave>.35)&(wave<1.36)&w["front"]] += c["rust"]*(1-storm/1.5)
    blink = max(.23,1-.37*storm) if storm<3 else 1.
    if 5<storm<29:
        echo = (storm-5)%4
        blink = .34+.66*max(0.,1-echo,1-abs(echo-1.35)*2)
        radius = abs(y-top)-.88*echo
        add(rgb,i,c["eye"],front*(abs(radius)<.17)*max(0.,1-echo*.46))
        if echo<1.7:
            add(rgb,j,c["eye"],(zr>.7)*(abs(abs(xr)-echo*.72)<.13)*.84)
    rgb[i[eye]] *= .08
    add(rgb,i,c["eye"],eye*blink*(.8+.36*bite)*s.hero_light)
    add(rgb,i,c["signal"],eye*(abs(y-top)<.068)*blink*bite*s.hero_light)
    rgb *= min(1.,.12+3.4*f.energy)
