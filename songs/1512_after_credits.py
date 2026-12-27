"""The names roll in pairs up a plum screen, a solo billing over the audience
for each high note. The gaps grow, then the credits run out. A hot peach window
blows open in the middle of the screen. First a glimpse, then twin shutters
cut the film into strips, and finally one frame tears loose and tips end over end."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Finale (Netsky Remix)", "artist": "Madeon", "bpm": 173.0, "seconds": 295}
SWATCHES = {"plum": "#8b16d4", "peach": "#ff5432", "paper": "#fff4ec", "gold": "#ffac73"}
KNOBS = {"scroll": Knob(1., .25, 2.), "aperture": Knob(1., .6, 1.35)}
PADS = {"cameo": Pad("fire", "peach"), "rewind": Pad("toggle", "plum")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    post = np.flatnonzero(cube.posts)
    frame = np.flatnonzero((~cube.posts)&(np.abs(z)>.77))
    film = np.flatnonzero((~cube.posts)&(np.abs(z)<=.77))
    # Distance from the centre line determines whether a short credit
    # reaches this strip. A long name fills the whole width of a post.
    measure = (np.abs(x[post])-.74)*3.8
    return dict(score=Score(), hero=Hero("lead",335,825), post=post, frame=frame, film=film,
                x=x[post], y=y[post], depth=z[post], measure=measure,
                paper=np.where(z[post]>0,1.,.125).astype(np.float32),
                line=np.array([1.1,.75,.32,1.1,.25,.64,1.1,.38,.95,.3,.62,1.1],np.float32),
                across=x[frame], top=y[frame]>0, cross=cube.diagonals[frame],
                front=np.where(z[frame]>0,1.,.11).astype(np.float32),
                along=z[film], reel=np.sign(y[film]), screen=x[film],
                crawl=0., k=8., clap=8., take=99., pitch=.35, word=8., side=1,
                shot=0, start=0, low=0., head=0., panes=0., cue=0., tick=0.)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(crawl=0., k=8., clap=8., take=99., word=8., start=0, panes=0.,
                 low=0., cue=0., tick=0., shot=0, hero=Hero("lead",335,825))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if s.drop or f.pad["cameo"].pressed:
        v.update(take=0., start=e.beats, shot=v["shot"]+1, cue=0., panes=1.)
    else:
        v["take"] += dt
    take = v["take"]
    n = e.beats-v["start"]
    alt, mirror = n//8%2, n//16%2
    act = (s.scene + max(0,v["shot"]-1))%3
    opening = max(0.,min(1.,(12-take)/3))
    go = max(s.drive,opening)
    v["tick"] += dt
    if e.kick or s.drop:
        v["k"] = 0.
    else:
        v["k"] += dt
    if e.snap:
        v.update(clap=0., side=-v["side"])
    else:
        v["clap"] += dt
    v["word"] += dt
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.135 and v["word"]>.3):
        v.update(word=0., pitch=h.pitch, head=1-v["head"])
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.14))
    k, slap, low = v["k"],v["clap"],v["low"]
    note = max(np.exp(-v["word"]/.46),.84*h.level)
    sign = -1 if f.pad["rewind"].active else 1
    v["crawl"] += dt*sign*f.knob["scroll"]*(.31+.34*go+.21*low)
    v["cue"] += dt*(.47+.51*go)
    roll, cue = v["crawl"],v["cue"]
    target = max(opening, min(1.,s.storm*go*1.25) if v["shot"] else 0.)
    v["panes"] += (target-v["panes"])*(1-np.exp(-dt/1.6))
    show = v["panes"]
    clear = min(1., max(0.,s.togo/12))
    dim = s.light*(.16+.84*clear)
    # The credit list is a continuous roll of type with a blank line
    # between departments. Rows separate as we approach the last name.
    x,y = v["x"],v["y"]
    u = y*(3.35+.37*alt)*(.58+.42*clear) - roll + .65*(v["depth"]<0)
    row = np.floor(u).astype(int)
    length = v["line"][row%12]
    typeface = np.abs(u-row-.48)
    long = (v["measure"]<length) & (row%6!=2)
    name = np.clip((.147-typeface)*24,0,1)*long
    role = (typeface>.29)&(typeface<.38)&(row%3==0)
    credits = (name+.31*role)*(.49+.22*h.level)*(1-.98*show)
    velvet = (typeface<.184)*(.26+.22*go)*(1-.94*show)
    # The kick pulls the next image up from the spool. The clap cuts
    # two opposing pieces out of the screen and splices them together.
    roll_in = np.abs(y+1.14-2.86*k-.13*x*alt)
    pull = np.clip((.25-roll_in)*15,0,1)*max(0.,1.16-k)*(.27+.66*go)
    cut = np.abs(y-v["side"]*x*(.91-2.62*slap))
    splice = np.clip((.165-cut)*24,0,1)*max(0.,1.16-slap)*(.32+.46*go)
    # A slit in the middle becomes a window. Its edges hang a moment,
    # then jump apart with the sub. A new cut every eight bars.
    mid = .31*np.sin(cue*.64)*(x if mirror else 1)
    if act==1:
        window = np.abs(np.abs(y)-.44-.18*x*np.cos(cue))
    elif act==2:
        window = np.abs(y-.59*x*np.cos(cue*1.38))
    else:
        window = np.abs(y-mid)
    aperture = (.15+.27*low+.085*e.thump)*f.knob["aperture"]
    if act==1:
        aperture *= .55
    if take<2:
        window = np.abs(y) if act!=1 else np.abs(np.abs(y)-.46)
        aperture = (.19+.46*min(1.,take*1.5))*(.5 if act==1 else 1.)
    border = window-aperture
    lip = np.clip((.082-np.abs(border))*21,0,1)*show
    pane = np.clip(-border*17,0,1)*show
    # A black leader divides the two halves of the frame.
    pane *= window>.072
    white = credits + splice*(1-.72*pane)
    colour = (white[:,None]*c["paper"] + (velvet+pull)[:,None]*c["plum"] +
              pane[:,None]*c["peach"]*(.67+.26*opening) + lip[:,None]*c["gold"])
    rgb[v["post"]] = colour*(v["paper"]*dim)[:,None]

    # Sprockets on the four film paths. A kick advances the reel and
    # the hats catch only the perforations on the returning strip.
    z, reel = v["along"],v["reel"]
    holes = z*3.2+roll*reel
    track = np.abs(holes-np.rint(holes))
    hat = min(1.,3*e.air)*max(0.,1-abs(f.audio.beat-.5)*5)
    sprocket = (track<.09)*(.17+.42*hat)*go
    reel_lit = (track>.345)*(reel*v["screen"]*(1-2*alt)>0)*(.32+.47*low)*go
    film = (np.abs(z-.8+1.83*k)<.19)*max(0.,1-k)*go
    rgb[v["film"]] = dim*(sprocket[:,None]*c["paper"]*.66 + reel_lit[:,None]*c["plum"]
                           + film[:,None]*c["peach"])
    # Kick spreads an underline. Snare closes the clapper across the roof.
    d, top = v["across"],v["top"]
    line = np.abs(d)
    under = np.clip((.235-np.abs(line-min(1.,1.52*k)))*18,0,1)*max(0.,1.17-k)
    bar = np.abs(d*v["side"]+1.04-min(2.16,slap*3.25))
    clapper = np.clip((.32-bar)*18,0,1)*max(0.,1.1-slap)
    accent = np.where(top,clapper,under)*(.31+.57*go)
    surround = ((line>.93-.27*low)&(~v["cross"]))*show*(.52+.4*opening)
    hinges = v["cross"]*(.25+.34*low)*(top ^ bool(alt))
    frame = (accent[:,None]*c["plum"]+surround[:,None]*c["peach"]+hinges[:,None]*c["gold"])
    frame *= dim
    # Solo billing. Each pitch prints a different length with one gap
    # between given name and surname, then a reflected title below.
    size = .21+.52*v["pitch"]+.15*note
    centre = (v["head"]-.5)*.33
    text = (line<size)&(np.abs(d-centre)>.053)
    echo = (line<size*.66)&(line>.09)&(~top)
    ink = (text*top+echo*(.08+.39*show))*(.17+.72*note)
    frame += ink[:,None]*c["paper"]*s.hero_light*min(1.,max(0.,s.togo/2))
    rgb[v["frame"]] = frame*v["front"][:,None]
    rgb *= min(1.,.18+3.4*f.energy)
