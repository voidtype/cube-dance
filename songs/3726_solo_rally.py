"""Practice table folded up in the middle, navy with a chalk lip. A red bat
kicks across the apron and the voice puts spin on one tangerine ball. It
climbs a post, rebounds off the lip on the clap and skids back down. Then
the wall gives way and a red bat in the dark returns it twice as hard.
The last rally switches to lobs over the top of the table."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "By Myself (feat. XKYLAR)", "artist": "OMNOM/XKYLAR", "bpm": 128.0, "seconds": 236}
SWATCHES = {"rubber": "#ff0712", "edge": "#ff4931", "felt": "#1033b9", "chalk": "#b3d8f6",
            "ball": "#ff8000", "pith": "#fff68c"}


def setup(cube):
    g = Place(cube)
    x, y, z = cube.xyz01.T
    # The court has two banks. On the front a serve starts near centre,
    # rounds a corner, rides a post and turns onto a depth rail.
    rails = cube.rails & (np.abs(g.z)<np.abs(g.x))
    top = g.y > 0
    near = (g.z > 0) & ~rails
    rim = near & (cube.rails | cube.corners) & top
    floor = near & (cube.rails | cube.corners) & ~top
    post = near & g.post
    back = (g.z < 0) & ~rails
    side = np.sign(g.x)
    bank = np.where(rails, 1.5+1-z, np.where(g.post, .5+y,
                    np.where(top, 2-np.abs(x-.5), np.abs(x-.5))))
    bank = np.where(back & g.post, 2.5+1-y, bank)
    bank = np.where(back & g.corner & top, 2.5, bank)
    court = []
    for direction in [-1,1]:
        on = (side == direction) & (floor | post | (top & (rails | g.corner)) | (back & g.post))
        i = np.flatnonzero(on)
        court.append((i, bank[i]))
    wall = np.flatnonzero(rails)
    apron = np.flatnonzero(floor | post)
    roof = np.flatnonzero(rim)
    far = np.flatnonzero(back & (cube.rails | cube.corners | g.post))
    return dict(score=Score(), voice=Hero("voice", 315, 535), court=court,
                wall=wall, depth=1-z[wall], upper=top[wall], 
                apron=apron, line=(x[apron]-.5)+side[apron]*y[apron],
                roof=roof, x=x[roof], rear=far, height=y[far], rear_x=x[far],
                tick=0., kick=4., snap=4., air=0., hat=0., spin=0., fore=0, low=0., hit=0.)


def put(rgb, i, v, colour):
    for j in range(3):
        rgb[i,j] += v * colour[j]


def render(f, rgb):
    t, c = f.state, f.colour
    if f.discontinuity:
        t.update(tick=0., kick=4., snap=4., air=0., hat=0., spin=0., fore=0, low=0.,
                 hit=0., voice=Hero("voice", 315, 535))
    h = t["voice"]
    s = t["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    t["tick"] += dt
    if e.beat and s.drive > .4:
        t["tick"] = round(t["tick"])
    if s.drop:
        t["tick"] = 0.
    tick = t["tick"]
    t["kick"] = 0. if e.kick or s.drop else t["kick"]+dt
    t["snap"] = 0. if e.snap or s.drop else t["snap"]+dt
    t["hat"] = max(0., min(1., (e.air-t["air"])*8), t["hat"]*np.exp(-dt/.22))
    t["air"] = e.air
    t["low"] += (e.rumble-t["low"])*(1-np.exp(-dt/.11))
    t["hit"] *= np.exp(-dt/.43)
    if h.note:
        t["spin"] = (h.pitch-.42)*.55
        t["hit"] = 1.
        t["fore"] += 1
    big = min(1., max(0., (11-s.since)/3))
    drive = max(big, s.drive)
    play = min(1., 3.1*f.energy)
    gain = play*(.32+.68*min(1., max(0., s.togo/8))) * (1+.30*big)
    bass = drive * t["low"]
    kick = max(0., 1-t["kick"]/.68)
    clap = max(0., 1-t["snap"]/.58)
    block = int(tick//8)
    angle = (block//4+s.drops) % 3
    other = s.drops and (s.storm > .65 or big)
    # A serve every two beats. Cut to a beat for the fast exchanges,
    # with four-beat hang time for the unaccompanied voice.
    duration = (1 if (block%4 == 3 or (s.drops>=2 and block%4==1)) else 2) if drive>.45 else 4
    rally = int(tick//duration)
    phase = (tick/duration)%1.
    hand = ((rally if angle!=2 else rally//2) + block//2) % 2
    direction = 2*hand-1
    flight = 1-abs(2*phase-1)
    lob = (angle == 1 or block%2 or s.drops>=3)
    if lob:
        flight = np.sin(flight*np.pi/2)
    flight += t["spin"]*np.sin(2*np.pi*flight)
    flight = min(1.,max(0.,flight))
    through = other and (rally%4==0 or (s.drops>=2 and rally%2==0))
    if s.since < 2:
        flight = 1-abs((.48+s.since*.76)%2-1)
        through = True
    pos = .18 + (2.78 if through else 1.77)*flight

    # Bass rolls the bat from the middle out onto the uprights. The kick
    # snaps the wrist forward, and the next stroke has to catch the return.
    line = t["line"]
    centre = direction*(.18 + .23*bass + .37*kick + (.10 if angle==2 else 0))
    blade = np.abs(line-centre)
    wide = .19+.13*bass+.105*kick+.06*big
    rubber = np.clip((wide-blade)*35,0,1)
    put(rgb,t["apron"],rubber*(.60+.32*kick+.16*drive),c["rubber"])
    put(rgb,t["apron"],(np.abs(blade-wide)<.029)*(.58+.42*bass),c["edge"])
    # The previous stroke leaves a short skid on the opposite post.
    skid = np.abs(line + direction*(.52+.83*min(1.,t["kick"]))) < (.12+.10*bass)
    put(rgb,t["apron"],skid*(.28+.50*kick)*drive,c["rubber"])

    # The folded half-table. Every snare slams its white rim forwards,
    # splitting the navy surface along the crease. The hat ticks off points.
    depth = t["depth"]
    lip = .49 - .26*clap + .055*np.sin(.5*np.pi*tick) * np.where(t["upper"],1,-1)
    behind = lip-depth
    reach = .13+.13*drive+.09*bass+.04*big
    felt = (behind<reach)&(behind>0)&(np.abs(behind-.13)>.022)
    put(rgb,t["wall"],felt*(.44+.36*drive+.17*big),c["felt"])
    put(rgb,t["wall"],(np.abs(behind)<.018+.060*clap)*(.44+.5*clap),c["chalk"])
    x = t["x"]
    points = ((x*8).astype(int) + (block%2)*4)%8
    score = (points <= (t["fore"]%8)) & (np.abs((x*8)%1-.5)<.32)
    put(rgb,t["roof"],score*(.40+.40*drive),c["felt"])
    put(rgb,t["roof"],(points==t["fore"]%8)*(.24+.72*t["hat"]),c["chalk"])
    put(rgb,t["roof"],(np.abs(x-(.5+.32*direction*(1-clap)))<.18)*clap*drive,c["chalk"])

    if other:
        d = np.abs(t["height"]-(.52+.36*np.cos(phase*2*np.pi)))
        opponent = (d < .16+.07*big) & (direction*(t["rear_x"]-.5)>.32)
        put(rgb,t["rear"],opponent*(.53+.46*flight),c["rubber"])
        slit = np.abs(depth-(.55+.40*flight)) < .08+.055*big
        put(rgb,t["wall"],slit*(.47+.39*big)*np.where(t["upper"],1.,big),c["edge"])
        if big:
            put(rgb,t["apron"],(np.abs(line) > 1.16)*(.67*big),c["felt"])
    rgb *= gain * s.light * (1-.18*t["hit"])

    # A pitched syllable makes the ball bite the table. Yellow centre,
    # orange ring, two diminishing skips of spin behind the leading one.
    i, along = t["court"][hand]
    reverse = phase>.5 if s.since>=2 else .48+s.since*.76>1
    delta = (pos-along)*(-1 if reverse else 1)
    rad = .107+.052*t["hit"]+.041*h.level
    # Hollow out a black margin so the ball is never lost on the bat.
    rgb[i[np.abs(delta)<rad+.057]] *= .06
    if pos > 1.48:
        # The lob casts an amber reflection on the front scoring strip.
        cast = .5 + direction*(.46-.32*(pos-1.48))
        shadow = np.abs(x-cast) < (.068+.04*t["hit"])
        rgb[t["roof"][shadow]] *= .1
        put(rgb,t["roof"],shadow*.90*play*s.hero_light,c["ball"])
    ball = np.abs(delta)<rad
    skips = ((abs(delta-.27)<.062) | (abs(delta-.44)<.036))*(.39+.36*h.level)
    put(rgb,i,(ball+skips)*1.18*play*s.hero_light,c["ball"])
    put(rgb,i,(abs(delta)<rad*.45)*(.56+.58*t["hit"])*play*s.hero_light,c["pith"])
