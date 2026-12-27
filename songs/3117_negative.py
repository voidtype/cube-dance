"""NickBee takes the night-market moped through a speed camera. A blue-white
headlamp drags a tangerine tail. Kicks throw it forward, the growl widens
the exhaust and the snare traps a striped negative of the actual ride.
In the lull the negative develops slowly among blue shop awnings. At the
drop the rider doubles back through the photograph, igniting its crossings.
Next time two bikes split out of one lamp and scissor through the old film."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Motion Blur - NickBee Remix", "artist": "Noisia, NickBee", "bpm": 172.0, "seconds": 234}
SWATCHES = {"tail": "#ff4704", "lamp": "#e7faff", "negative": "#008cff",
            "neon": "#3841ff", "bulb": "#ffad34"}
KNOBS = {"exposure": Knob(1., .45, 1.55), "throttle": Knob(1., .4, 1.8)}
PADS = {"shutter": Pad("fire", "lamp"), "u-turn": Pad("toggle", "tail")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Perspective on a square racetrack. A unit is one entire beam.
    r = np.maximum(abs(x),abs(y))
    u,v = x/r,y/r
    road = np.where(v <= -abs(u), 1+u, np.where(u >= abs(v), 3+v,
                    np.where(v >= abs(u), 5-u, 7-v)))*.5
    side = np.concatenate(cube.paths[8:12])
    face = np.flatnonzero((z>0) & ~np.isin(np.arange(cube.n),side))
    back = np.flatnonzero((z<0) & ~np.isin(np.arange(cube.n),side))
    return dict(hero=Hero("bass",45,245), score=Score(), face=face, back=back,
                print_rgb=np.zeros((cube.n,3),np.float32), road=road[face], rear=road[back], side=side, depth=(1-z[side])*.5,
                bank=(x[side]*y[side]>0), top=y[side]>0,
                slant=(.24*x[face]-.15*y[face]+.48*z[face]),
                outer=z[face]>.91, film=np.zeros(face.size,np.float32),
                position=.22, direction=1, push=0., clock=0., gate=99.,
                kick=99., bass=99., offset=0., start=0, roll=0)


def teeth(x, width):
    return np.clip(.5+24*(width-abs(x-np.rint(x))),0,1)


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("bass",45,245), position=.22, push=0., gate=99.,
                  kick=99., bass=99., start=0, roll=0, direction=1)
        st["film"].fill(0)
        st["print_rgb"].fill(0)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    st["clock"] += b
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["bass"] = 0. if h.note else st["bass"]+b
    st["gate"] += b
    if s.drop:
        st.update(direction=-st["direction"], start=e.beats, push=.87)
        st["roll"] = s.drops
        if f.track and f.track.phrase:
            st["roll"] = sum(p.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                            for i,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-st["start"]
    launch = min(1.,max(0.,(10-s.since)/2))
    drive = max(launch,s.drive)
    second = st["roll"]%2==0 and st["roll"]>0
    act = (s.scene + int(second))%3
    turn = st["direction"]*(-1 if f.pad["u-turn"].active else 1)
    if act==2 and (n//8)%2:
        turn *= -1
    if e.kick and not s.drop:
        st["push"] = min(1.25, st["push"]+.45+.38*drive)
    if h.note:
        st["push"] += .16+.18*h.pitch
    jump = st["push"]*(1-np.exp(-b/.19))
    st["push"] -= jump
    pace = .13+drive*(.28+.29*(act==1))+.21*h.level
    st["position"] = pos = (st["position"]+turn*(jump+b*pace)*f.knob["throttle"])%4
    punch = np.exp(-st["bass"]/.34)
    motor = min(1.,.66*h.level+.34*e.rumble+.38*punch)
    span = (.69+.60*motor+.17*drive+.30*launch)*f.knob["exposure"]
    q,i = st["road"],st["face"]
    # The two sides of each truss see slightly different exposures.
    d = ((pos-q)*turn+.065)%4
    twin = (drive>.42 and (s.storm>.6 or n//16%2==1)) or launch
    if twin:
        p2 = (2-pos if second else 4-pos) if act!=2 else pos+2
        d2 = ((p2-q)*(turn if act==2 else -turn)+.065)%4
        d = np.minimum(d,d2)
    heat = np.clip(1-d/span,0,1)**.65
    head = d<.15+.12*punch+.07*e.thump
    # The negative persists at the exact point of exposure. The rider
    # keeps moving inside it. Bass bends the stationary slits outwards.
    if e.snap or f.pad["shutter"].pressed or s.drop:
        st["gate"] = 0.
        st["offset"] += .41*turn
        st["film"][:] = np.minimum(1.,heat*1.8+.14)
    shutter = max(launch,np.exp(-st["gate"]/.77))
    tilt = st["slant"]*(1 if n//8%2 else -1)
    u = q*(3 if act==1 else 4)+tilt+st["offset"]+.34*motor*np.sin(4.71*q)
    blades = teeth(u,.078+.114*motor)
    negative = blades*np.maximum(st["film"],launch)*shutter
    body = heat*(1-np.minimum(1.,1.65*shutter)*(1-blades))
    photo = (body*(.74+.26*drive))[:,None]*c["tail"]
    photo += (body*st["outer"]*.55)[:,None]*c["bulb"]
    photo += negative[:,None]*c["negative"]*(1.25 if second else .95)
    cross = np.minimum(1.,negative*((.62 if second else 1.12)*heat+.09*launch))
    photo += cross[:,None]*c["lamp"]
    rgb[i] = photo
    # Shop blinds along the four depth rails fold out on the kick.
    # The upper pair catch the hat in alternate slats.
    j,z = st["side"],st["depth"]
    bank = st["bank"] == bool(n//8%2)
    t = st["clock"]
    lines = z*(4 if n//16%2 else 3)+.18*np.sin(t*.62)+bank*.5
    shade = teeth(lines,.076+.055*motor+.05*launch)
    gain = .23+.34*drive+.35*launch
    rgb[j] = (shade*gain*(.24+.76*bank))[:,None]*c["neon"]
    front = abs(z-.9*min(1.,st["kick"]*1.6))
    thrust = (front<.16+.09*drive)*max(0.,1-st["kick"])*(.4+.6*drive)
    rgb[j] += thrust[:,None]*c["tail"]
    hat = min(1.,2.6*e.air)*max(0.,1-5*abs(f.audio.beat-.5))
    rgb[j] += (st["top"]*teeth(lines+.5,.1)*hat*.8)[:,None]*c["lamp"]
    if launch:
        rgb[j] += (shade*launch)[:,None]*c["negative" if second else "tail"]
    # A reflected tail through the stalls, severed into pieces by the snare.
    r = st["rear"]
    ghost = ((pos+r)*turn)%4
    reflection = np.clip(1-ghost/(span*.68),0,1)*teeth(3*r-st["offset"],.17)
    rgb[st["back"]] = (reflection*(.32+.25*drive+.3*launch))[:,None]*c["negative"]
    rgb *= s.light*(.14+.86*min(1.,max(0.,s.togo/9)))
    rgb[i[(d>=.15+.12*punch+.07*e.thump) & (d<.26+.12*punch+.07*e.thump)]] = 0
    rgb[i[head]] = c["lamp"]*s.hero_light*(.86+.34*punch)
    rgb *= min(1.,f.energy*4)
    # Short exposure on the fast-moving shutter to soften rapid changes.
    np.minimum(rgb,1.,out=rgb)
    film = st["print_rgb"]
    film += (rgb-film)*(1-np.exp(-b/.115))
    rgb[:] = film
