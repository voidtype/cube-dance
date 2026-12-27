"""Get, get, DOWN. A sentry springs up with black eye patches and a white nose.
Piano notes pass the lookout duty to the next burrow, the voice makes them duck.
A hawk cuts the sun in two and the whole mob disappears. On the drop the wrong
holes open, even upside down. Successive choruses trade sentries, waves and canons."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Get Get Down", "artist": "Paul Johnson", "bpm": 127.01, "seconds": 551}
SWATCHES = {"fur": "#ff9326", "dust": "#d94507", "sun": "#fffbc3", "sky": "#639dfb"}
KNOBS = {"reach": Knob(1.,.58,1.35), "scurry": Knob(1.,.5,2.)}
PADS = {"hawk": Pad("fire","sky"), "upside down": Pad("toggle","fur")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    i = np.flatnonzero(cube.posts | cube.corners)
    # Four pairs share a post. One comes out of the ground, one out of the sky.
    post = ((x[i]>0)*1 + (z[i]<0)*2)
    side = abs(z)<abs(x)
    rail = np.flatnonzero(cube.rails)
    d = np.where(side,z,x)[rail]
    return dict(hero=Hero("lead",460,880), call=Hero("voice",185,445), score=Score(),
                i=i, post=post, y=y[i], outer=(abs(x[i])+abs(z[i])>1.85),
                cheek=(abs(x[i])>abs(z[i])), diagonal=cube.diagonals[i],
                j=rail, d=d, top=y[rail]>0, side=side[rail], front=z[rail]>.72,
                shade=(x[rail]+.57*z[rail]), height=np.zeros(8,np.float32),
                alert=np.zeros(8,np.float32), delay=np.arange(8,dtype=np.float32),
                order=np.array([0,1,3,2,5,4,6,7]), head=0, last=.5, look=1,
                kick=9., clap=9., alarm=99., call_age=9., note=9., start=0,
                chapter=0, time=0., phase=0., low=0.)


def add(rgb, i, tone, amount):
    ix = np.flatnonzero(amount>.01)
    rgb[i[ix]] += amount[ix,None]*tone


def render(f, rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",460,880),call=Hero("voice",185,445),
                 head=0,kick=9.,clap=9.,alarm=99.,call_age=9.,note=9.,start=0,chapter=0)
        v["height"][:] = v["alert"][:] = 0.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    call = v["call"].hear(f.audio,e,f.dt,s.span)
    if s.drop:
        v.update(start=e.beats,chapter=s.drops,alarm=99.)
        if f.track and f.track.phrase:
            ps = f.track.phrases
            v["chapter"] = max(1,sum(p.kind=="chorus" and (not j or ps[j-1].kind!="chorus")
                                     for j,p in enumerate(ps) if p.time<=f.track.phrase.time))
    n = e.beats-v["start"]
    chapter = v["chapter"]
    act = (chapter+s.scene)%4
    flip = n//8%2
    invert = bool((chapter+n//16)%2) ^ f.pad["upside down"].active
    v["time"] += b
    v["phase"] += b*f.knob["scurry"]*(.42+.48*s.drive+.26*e.air)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.115))
    low = v["low"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["alarm"] = 0. if f.pad["hawk"].pressed else v["alarm"]+b
    if e.snap:
        v["look"] *= -1
    v["call_age"] = 0. if call.note else v["call_age"]+b
    v["note"] += b
    v["alert"] *= np.exp(-b/.46)
    if h.note or (h.on and abs(h.pitch-v["last"])>.115 and v["note"]>.24):
        v["last"],v["note"] = h.pitch,0.
        # The tune climbs through the front pair, the next high note answering overhead.
        v["head"] = ((v["head"]^1)&1) + (4 if (h.pitch>.47)^invert else 0)
        v["alert"][v["head"]] = 1.
        if s.storm>.6:
            v["alert"][v["head"]^7] = .86
    if s.drop:
        v["height"][:] = .035
        v["alert"][:] = .78
    k, slap = v["kick"],v["clap"]
    launch = np.clip((10.-s.since)/2,0,1)
    go = max(s.drive,launch)
    # A shadow arrives before the downbeat, catches both rows and empties the frame.
    hawk = min(v["alarm"], 4.-s.togo if 0<=s.togo<4 else 99.)
    duck = np.clip((hawk-2.6)*4,0,1)*np.clip((4.6-hawk)*3,0,1)
    bark = max(0.,1-v["call_age"]*3.)*call.level
    count = 8 if chapter or s.opened>=24 else 3 if s.opened>=8 else 1
    p = v["delay"]
    row = p>=4
    near = p%4<2
    chosen = row == invert
    group = (p%2==flip)
    # Eight different springs. The lead pair hears the beat first except on a drop.
    beat = min(1.,k)
    stutter = min(4,1+n//16)
    if act==0:
        cue = (group==chosen)*.65 + .35*np.sin(v["phase"]*2+p*1.4)**2
    elif act==1:
        cue = .5+.5*np.cos(3.14*(p%2+row)+v["phase"]*np.pi)
    elif act==2:
        cue = np.maximum(0.,np.cos(1.57*(p%4)-v["phase"]*1.65+row*np.pi))
    else:
        cue = (chosen ^ group)*.5+.5*np.sin(v["phase"]*stutter+.85*p)**2
    if launch:
        cue = cue*(1-launch)+launch*(.76+.22*np.cos((p%2)*np.pi+v["phase"]*(2+int(s.since//2))*.71))
    jump = np.maximum(0.,1.-abs(beat-.17-.085*(~near))/.46)
    target = (.13+.13*low+.15*cue+.09*go*jump+.08*chosen+.14*v["alert"])*f.knob["reach"]
    target *= (1.-.61*bark*(1.-launch))*(1.-duck)
    awake = np.zeros(8,bool)
    awake[v["order"][:count]] = True
    target *= (awake | (v["alert"]>.1))*(near | (go>.32))
    target *= np.where(chosen | (go>.6) | (v["alert"]>.18),1.,.38)
    target = np.minimum(.49,target)
    v["height"] += (target-v["height"])*(1-np.exp(-b/np.where(target>v["height"],.104,.065)))
    # The hawk's wings occlude the hot strip of sky. The clap snaps them open.
    j,d,top,front = v["j"],v["d"],v["top"],v["front"]
    bank = v["shade"]*v["look"]
    shadow = abs(bank+1.8-hawk*.99)<.53+.22*np.cos(4*hawk)
    cloud = abs(d-.48*np.sin(v["phase"]*.68))<.26+.18*e.air
    wing = abs(bank+1.34-3.9*slap)<.39
    weight = np.where(front,1.,.32+.28*go).astype(np.float32)
    add(rgb,j,c["sky"],top*~shadow*cloud*weight*(.48+.29*go))
    add(rgb,j,c["sun"],top*~shadow*wing*weight*max(0.,1-slap)*.93)
    # Striped tails vanish down the holes. A kick sends sand flying along the ground.
    tails = np.cos(19*d+v["phase"]*2.6)> .15
    tail = (abs(d)>.63-.38*low)*tails
    add(rgb,j,c["dust"],~top*tail*weight*(.68+.3*low))
    add(rgb,j,c["fur"],~top*(abs(abs(d)-.93+1.64*k)<.245)*weight*go)
    hat = min(1.,e.air*2.6)*max(0.,1-abs(f.audio.beat-.53)*5.)
    add(rgb,j,c["sun"],v["side"]*tails*(abs(d)<.57)*hat*.68)
    if launch:
        add(rgb,j,c["fur"],top*tail*launch*weight)
    rgb *= s.light
    # Each lookout has a dark collar, a bright brow and a glint on just one cheek.
    i,post = v["i"],v["post"]
    back = np.where(post<2,1.,.30+.28*go).astype(np.float32)
    # The burrow mouths remain visible on the crossed corner strips.
    mouths = v["diagonal"] & (post<2)
    add(rgb,i,c["dust"],mouths*(.31+.42*low)*(1-duck)*s.light)
    for end in (0,1):
        index = post+4*end
        up = .5+(.5 if end else -.5)*v["y"]
        head = v["height"][index]
        below = head-up
        lit = (head>.075)*back
        bright = v["alert"][index]
        coat = (below>.115)&(up>.045)&(v["outer"] | ((post<2)&(bright>.3)))
        add(rgb,i,c["dust"],coat*lit*(.62+.41*low)*s.light)
        chest = (below>.125)&(below<.23+.10*low)&~v["outer"]
        add(rgb,i,c["fur"],chest*lit*(.46+.36*go)*s.light)
        face = (below>0)&(below<.082+.025*launch)
        add(rgb,i,c["fur"],face*lit*(.69+.27*go+.31*bright)*s.hero_light)
        eye = v["cheek"] == (v["look"]>0)
        add(rgb,i,c["sun"],face*eye*lit*(.49+.54*bright+.31*e.crack)*s.hero_light)
        add(rgb,i,c["sun"],(abs(below)<.048)*lit*bright*s.hero_light)
    rgb *= (.2+.8*np.clip(s.togo/8,0,1))*min(1.,.18+3*f.energy)
