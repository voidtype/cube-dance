"""No One Home. A timer turns on the hall, the landing and the blue TV,
always in the same order. A head moves through their light on the voice,
counting the repeats on the sill. Kicks swing the door, snares throw the
blinds up, bass rolls the picture. At the drop the timer goes haywire and
an unwired window lights violet. On the return it takes over the house."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "No One Home", "artist": "NCT, Diego Torres", "bpm": 174.0, "seconds": 316}
SWATCHES = {"lamp": "#ff8c16", "bulb": "#ffdf89", "tv": "#006aff",
            "glass": "#86dfff", "ghost": "#b032ff"}
KNOBS = {"shade": Knob(1., .56, 1.42), "tracking": Knob(1., .25, 2.)}
PADS = {"intruder": Pad("fire","glass"), "attic": Pad("hold","ghost")}
# Three lit rooms across the front. Upstairs right has no switch.
ORDER = (1, 1, 3, 3, 5, 5, 3, 5)


def setup(cube):
    g = Place(cube)
    # Distance to each lamp, measured along the frame. The back rooms
    # have shorter throws so there's black between them and the facade.
    x, y, z = g.x, g.y, g.z
    low = np.flatnonzero(cube.rails & (y<0) & (z>.77))
    high = np.flatnonzero(cube.rails & (y>0) & (z>.77))
    post = np.flatnonzero(cube.posts)
    return dict(score=Score(), hero=Hero("voice",290,880), near=g.near,
                dist=g.arm.astype(np.float32), diag=cube.diagonals, front=z>.72,
                low=low, high=high, foot=x[low], roof=x[high], post=post, y=y[post],
                side=np.sign(x[post]), strength=np.where(z[post]>0,1.,.23).astype(np.float32),
                rng=cube.rng, rooms=np.zeros(8,np.float32), timer=0., tick=-1,
                pick=1, spare=2, roll=0., kick=9., snap=9., watch=9., pos=-.5, aim=0.,
                step=1, start=0, act=0, bass=0., sidekick=1, swap=1)


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice",290,880), tick=-1, timer=0., roll=0., watch=9.,
                  pos=-.5, aim=0., kick=9., snap=9., start=0, act=0, bass=0.)
        st["rooms"].fill(0)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        st.update(start=e.beats, tick=-1, act=s.drops, timer=0.)
        if f.track and f.track.phrase:
            st["act"] = max(s.drops, sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.2))
    st["timer"] += b
    n = e.beats-st["start"]
    act = st["act"]
    broken = act and s.storm>.6 and s.calm<6
    slam = max(0.,min(1.,(11-s.since)/3))
    drive = max(s.drive, slam)
    shift = n//8%2
    late = act>=2
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["snap"] = 0. if e.snap else st["snap"]+b
    if e.kick:
        st["sidekick"] *= -1
    if e.snap:
        st["swap"] *= -1
    st["bass"] += (e.rumble-st["bass"])*(1-np.exp(-b/.14))
    bass = st["bass"]
    st["roll"] += b*f.knob["tracking"]*(.17+.84*bass)*(-1 if shift else 1)

    # The timers miss by one switch at first, then by whole rooms.
    tick = n//(1 if broken and (shift or late) else 2 if broken else 4)
    if tick != st["tick"]:
        st["tick"] = tick
        if broken:
            st["pick"] = int(st["rng"].choice([r for r in (1,3,5) if r!=st["pick"]]))
            st["spare"] = int(st["rng"].choice([0,2,4,6]))
        else:
            st["pick"] = ORDER[n//4%8]
            st["spare"] = st["pick"]^1
    room = st["pick"]
    target = np.zeros(8,np.float32)
    # Brief gap between leaving one room and entering the next.
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else st["timer"]%1
    target[room] = 1. if broken or n%4+phase<3.38 else 0.
    target[st["spare"]] = .54*drive
    if (broken and n//16%2 and n%4<2) or slam:
        target[room^4 if room!=3 else 1] = .76
    attic = max(float(f.pad["attic"].held), slam, float(broken and (late or shift or n%4<2)))
    target[7] = attic
    light = st["rooms"]
    light += (target-light)*(1-np.exp(-b/np.where(target>light,.065,.52)))
    # The shade cuts a pool of amber with a small incandescent centre.
    # A cold cross shines through the forbidden window.
    near, d = st["near"], st["dist"]
    r = light[near]
    reach = (.55+.115*drive+.16*bass)*f.knob["shade"]
    pool = np.clip((reach*(.58+.42*r)-d)*10,0,1)*r
    pool *= np.where(st["front"],1.,.56)
    pool *= (near%2==1) | (d<.39)
    spectral = (near==7) | ((near==room) & bool(broken and late and n%8<4))
    blue = (near==5) & ~spectral
    power = (.59+.16*drive+.22*slam)
    pool *= power
    for channel in range(3):
        bulb = c["lamp"][channel]+(c["bulb"][channel]-c["lamp"][channel])*(d<.25)*.86
        tv = c["tv"][channel]*(.65+.35*e.air)
        ghost = c["ghost"][channel]+.36*c["glass"][channel]*st["diag"]
        rgb[:,channel] = pool*np.where(spectral,ghost,np.where(blue,tv,bulb))
    # The TV rolls up one post. On a snare the other window's slats
    # whip to the ceiling, and the latch slides along the top rail.
    i, y, side = st["post"], st["y"], st["side"]
    z = st["strength"]
    v = y if s.scene%2==0 else y*side
    scan = v*1.55-st["roll"]
    lines = abs(scan-np.rint(scan)) < .09+.14*bass
    screen = (side==(1 if not broken or not shift else -1))
    snow = (.22+.51*drive+.18*bass)*z*(.6+.4*screen)
    if not broken and room!=5:
        snow *= .22+.63*drive
    a = st["snap"]
    blind = abs(y+.88-1.95*min(1.,a*1.34))<.24
    rgb[i] += (lines*snow)[:,None]*c["tv"]
    rgb[i] += (blind*z*max(0.,1-a)*(.35+.8*drive))[:,None]*c["glass"]
    j, x = st["high"], st["roof"]
    latch = abs(x*st["swap"]+.85-min(1.,a*1.3)*1.7)<.33
    rgb[j] += (latch*max(0.,1-a)*drive)[:,None]*c["bulb"]
    # Downstairs, a shaft of light swings onto the step with each kick.
    j, x = st["low"], st["foot"]
    k = st["kick"]
    swing = .93-1.65*np.sin(np.pi*min(1.,k)*.91)
    door = abs(x*st["sidekick"]-swing)<.26+.38*bass
    rgb[j] += (door*drive*max(0.,1-k)*1.16)[:,None]*c["lamp"]
    # Someone outside marks off each four-beat interval, then ducks into
    # the window. Each syllable relocates the silhouette and its cold rim.
    count = (x+.8)*5
    chalk = (count<n//4%8+1) & (abs(count-np.rint(count))<.095)
    rgb[j] += (chalk*.58)[:,None]*c["glass"]
    st["watch"] += b
    if h.note or f.pad["intruder"].pressed:
        st.update(watch=0., step=-st["step"], aim=1.18*h.pitch-.59)
    st["pos"] += (st["aim"]-st["pos"])*(1-np.exp(-b/.17))
    voice = max(h.level, np.exp(-st["watch"]/.68))
    delta = abs(y-st["pos"]-.09*np.sin(st["timer"]*.77))
    silhouette = (side==st["step"]) & (z>.9)
    halo = silhouette & (delta<.24+.18*voice)
    shade = silhouette & (delta<.13+.13*voice)
    rgb *= s.light*(.21+.79*min(1.,max(0.,s.togo/8)))
    rgb[i[halo]] = c["glass"]*(.26+.83*voice)*s.hero_light
    rgb[i[shade]] *= .035
    # Two glints in the silhouette, on separate uprights of the truss.
    eyes = shade & (abs(y-st["pos"]-.09*np.sin(st["timer"]*.77)-.05)<.027)
    rgb[i[eyes]] += c["glass"]*voice*s.hero_light
    rgb *= min(1.,.18+f.energy*3.5)
