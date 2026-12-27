"""You & I. Five balls in a Newton's cradle. Copper swings into silver,
blue swings out. The three middle balls stay put as the kick goes through
them. The vocal plucks a suspension wire and a clap tugs both anchors.
In the break the arcs die down until the two ends lift together.
They collide on the drop, setting every thread vibrating. Next time
the cradle hangs upside down. Finally the two rows answer each other."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "You & I - deadmau5 Remix", "artist": "Medina/deadmau5",
        "bpm": 128.0, "seconds": 379}
SWATCHES = {"copper": "#ff640d", "blue": "#1465ff", "steel": "#6995bc",
            "glint": "#e4faff", "bronze": "#a12d05", "cobalt": "#162ca8"}
KNOBS = {"arc": Knob(1.,.48,1.25), "weight": Knob(1.,.6,1.35)}
PADS = {"collide": Pad("fire","glint"), "couple": Pad("toggle","copper")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    faces = []
    # Unroll the lower U, up each jamb, and its reflection in the ceiling.
    for side in (1,-1):
        i = np.flatnonzero(z*side>.745)
        u,h = x[i],y[i]
        tracks = []
        for sign in (1,-1):
            v = h*sign
            d = np.where(np.abs(u)<-v,np.abs(u),1.78+v)
            d = np.where(cube.corners[i] & (v<0),.89+.48*(v+np.abs(u)),d)
            tracks.append(d*np.sign(u))
        faces.append((i,tracks,u,h,z[i]))
    posts = np.flatnonzero(cube.posts)
    rims = np.flatnonzero(cube.rails & (np.abs(z)<np.abs(x)))
    return dict(score=Score(), hero=Hero("voice",320,930), faces=faces,
                x=x,y=y,z=z,posts=posts, rims=rims, outer=np.abs(x)>.89,
                kick=9., clap=9., swing=0., hand=1, tune=0.,
                release=99., verse=0, count=0, note=9., anchor=0., start=0,
                bass=0., tremor=0., clock=0.)


def light(rgb,i,colour,power):
    j = np.flatnonzero(power>.009)
    rgb[i[j]] += colour*power[j,None]


def cradle(rgb,face,c,turn,arcs,hit,ring,bass,shine,weight,shock,level):
    i,tracks,x,y,z = face
    u = tracks[turn]
    # Three stationary spheres with a dark seam, a nickel core and
    # a sharp specular glint. A compression wave crosses them in order.
    near = np.flatnonzero(np.abs(u)<.47)
    pos = u[near]
    ball = np.rint(pos/.31)
    r = (pos-ball*.31)/.126
    dome = np.maximum(0.,1-r*r)
    pulse = np.clip(1.6-np.abs(pos-hit)*6,0,1)*ring
    light(rgb,i[near],c["steel"],dome*(.51+.39*bass)*level)
    light(rgb,i[near],c["glint"],dome*(.21+.85*pulse+.67*shock+.38*(r<-.38))*level)
    # Each moving end has a highlight towards the centre and a dark back.
    # When the ball rounds a corner its colour also reaches down the side.
    for side,travel,metal,shade in ((-1,arcs[0],"copper","bronze"),(1,arcs[1],"blue","cobalt")):
        at = .626+travel
        width = (.144+.093*min(1.,travel*2)+.074*shock)*weight
        d = side*u-at
        j = np.flatnonzero(np.abs(d)<width+.31)
        delta = d[j]
        r = delta/width
        body = np.clip((1-np.abs(r))*7,0,1)
        trail = (delta< -width)*np.maximum(0.,1+(delta+width)/.31)*min(1.,travel*3)
        light(rgb,i[j],c[shade],trail*level*.84)
        light(rgb,i[j],c[metal],body*level*(.9+.48*shine))
        light(rgb,i[j],c["glint"],(np.abs(r+.53)<.19)*level*(.54+.42*ring))


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",320,930), kick=9., clap=9., release=99., swing=0.,
                 hand=1, verse=0, count=0, note=9., start=0, bass=0., tremor=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    if s.drop:
        v.update(start=e.beats,verse=s.drops,release=0.,count=0,hand=-1)
        if f.track and f.track.phrase:
            v["verse"] = max(s.drops,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                 for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.2*s.span))
    else:
        v["release"] += b
    if f.pad["collide"].pressed:
        v["release"] = 0.
    age = v["release"]
    burst = min(1.,max(0.,(10-age)/2))
    n = e.beats-v["start"]
    act = (s.scene+v["verse"])%5
    mirror = n//8%2
    pair = n//16%2
    turn = int(v["verse"]==2) if burst else int((act==3) ^ (pair and act==4))
    coupled = f.pad["couple"].active or (act==2 and pair) or burst
    play = max(burst,s.drive)
    tension = np.clip(1-s.togo/8,0,1)
    v["bass"] += (min(1.,e.rumble)-v["bass"])*(1-np.exp(-b/.21))
    v["kick"] += b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["note"] += b
    if h.note or (h.on and abs(h.pitch-v["tune"])>.19 and v["note"]>.32):
        v["count"] += 1
        v.update(tune=h.pitch,note=0.,anchor=.62*(2*h.pitch-1))
    if e.kick or s.drop or f.pad["collide"].pressed:
        v["hand"] *= -1
        v.update(kick=0.,swing=.68+.65*play+.3*v["bass"])
    bass = v["bass"]
    v["swing"] *= np.exp(-b/(6 if play>.5 else 2))
    v["tremor"] = max(burst, v["tremor"]*np.exp(-b/.6), float(e.snap)*.69)
    # Pendulum height follows the square of its speed at impact. If a
    # kick is missing the ball comes to rest instead of taking another turn.
    k = v["kick"]
    flight = np.sin(np.pi*min(1.,k))**1.36
    if age<1.:
        flight = np.sin(np.pi*np.clip((age-.32)/.68,0,1))**1.36
    height = min(1.58,flight*v["swing"]*f.knob["arc"]+.14*h.level)
    side = v["hand"]
    arcs = [height if side<0 else 0.,height if side>0 else 0.]
    if coupled:
        arcs = [height,height]
        if v["verse"]>=3 and burst:
            arcs[1] = 1.42*np.sin(np.pi*min(1.,k*1.8))**2
    if tension:
        arcs = [a*(1-tension)+1.54*tension for a in arcs]
    if age<.32:
        arcs = [1.54*(1-age/.32)**2]*2
    clang = max(0.,1-k/.53)
    wave = (1-clang)*1.36-.68
    shine = max(h.level,np.exp(-v["note"]/.34))
    clap = max(0.,1-v["clap"]/.94)
    # The two side braces act as resonators. Kick drives copper and blue
    # towards the back. Off-beat hats flick the bright retaining clips.
    i = v["rims"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    ground = (y<0) ^ bool(turn)
    hit = np.abs(z-.77+1.68*min(1.,k))
    brace = np.where(ground,hit<.12+.17*bass, np.abs(z-.72+.96*clap)<.105+.16*clap)
    strength = brace*(.19+.59*play+.27*burst)*np.where(ground, max(0.,1-k*.97),.29+.71*clap)
    light(rgb,i,c["copper"],strength*(x<0))
    light(rgb,i,c["blue"],strength*(x>0))
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else k%1
    hat = min(1.,3*e.air)*max(0.,1-5*abs(phase-.5))
    light(rgb,i,c["glint"],(np.abs(z-.34)<.093)*hat*play)
    # Fine wires occupy one chord. The bass bows the others outward.
    i = v["posts"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    if turn:
        y = -y
    depth = np.where(z>0,1.,.095*play+.47*burst)
    line = (np.abs(z)>.9)&v["outer"][i]
    wobble = np.sin(13*y+np.sign(x)*v["clock"]*4)*v["tremor"]
    light(rgb,i,c["steel"],line*depth*(.37+.25*wobble+.45*burst))
    bow = np.abs(y-.58+.94*bass+.13*wobble)
    width = .078+.092*play+.15*burst
    if not burst and not pair:
        depth *= np.where(x*side<0,1.,.08)
    light(rgb,i,c["blue"],(x>0)*(bow<width)*depth*(.44+.43*play))
    light(rgb,i,c["copper"],(x<0)*(bow<width)*depth*(.44+.43*play))
    if burst:
        light(rgb,i,c["glint"],(wobble>.65)*depth*burst*.62)
    rgb *= s.light*(1-.8*tension)
    i,tracks,x,y,z = v["faces"][0]
    rail = tracks[1-turn]
    # Clap snaps the two anchors inwards. Vocal attacks select a new
    # pin by pitch, sending the pluck along both halves of its wire.
    catch = np.abs(np.abs(rail)-.75+.39*clap)
    light(rgb,i,c["steel"],(catch<.077+.145*clap)*(.47+.52*play)*s.light)
    voice = np.abs(rail-v["anchor"])
    light(rgb,i,c["glint"],(voice<.101+.114*h.level)*shine*s.hero_light)
    pluck = np.abs(voice-1.52*v["note"])
    colour = c["blue"] if (v["count"]+mirror)%2 else c["copper"]
    light(rgb,i,colour,(pluck<.133)*max(0.,1-v["note"]/1.75)*s.hero_light)
    if (act==4 and pair) or (burst and v["verse"]>=3):
        cradle(rgb,v["faces"][0],c,1-turn,arcs[::-1],-wave*side,clang,bass,shine,
               f.knob["weight"],burst,.71*s.light)
    if play>.48 and ((act==1 and mirror) or burst):
        answer = [arcs[1]*.86,arcs[0]*.86]
        cradle(rgb,v["faces"][1],c,turn^mirror,answer,-wave*side,clang,bass,shine,
               f.knob["weight"],burst,(.34*play+.25*burst)*s.light)
    cradle(rgb,v["faces"][0],c,turn,arcs,wave*side,clang,bass,shine,
           f.knob["weight"],burst,(.73+.24*play+.28*burst)*s.hero_light)
    rgb *= min(1.,.14+3.3*f.energy)*(1-.6*tension)
