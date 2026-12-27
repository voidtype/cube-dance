"""Next to you. A copper spoon and a little rose one rock on opposite sides of the
drawer. The note shines down one handle at a time, the kick jerks the runners
and the bass rattles rows of fork tines. In the quiet they nearly touch.
One last pull tips them into each other. Two rims now ride one curve and a ring
runs out from the contact. The next pull turns the pair upside down."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Next To You - Maya Jane Coles Remix", "artist": "Marvin Zeyss, Maya Jane Coles", "bpm": 123.0, "seconds": 394}
SWATCHES = {"copper": "#ff6922", "rose": "#ff4180", "pewter": "#789abd", "glint": "#fff0d6"}
KNOBS = {"rock": Knob(1., .1, 1.6), "handle": Knob(1., .55, 1.35)}
PADS = {"clink": Pad("fire", "glint"), "nest": Pad("hold", "rose")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Distance in edges, zero at the centre of the front lintel.
    r = np.maximum(abs(x), abs(y))
    a,b = x/r, y/r
    u = np.where(b>=abs(a), .5*a, np.where(a>=abs(b), 1-.5*b,
                 np.where(-a>=abs(b), -1+.5*b, 2-.5*a))).astype(np.float32)
    deep = cube.rails & (abs(z)<abs(x))
    front = np.flatnonzero((z>0) & ~deep)
    rails = np.flatnonzero(deep)
    tray = np.flatnonzero((z<0) & ~deep & ~cube.corners)
    return dict(score=Score(), hero=Hero("lead", 280, 540), face=front, u=u[front],
                outer=r[front]>.89, edge=z[front]>.89, rails=rails, run=z[rails],
                above=y[rails]>0, side=np.sign(x[rails]), tray=tray, teeth=u[tray],
                clock=0., kick=9., snap=9., ring=9., join=0., note=9., count=0,
                flip=1, pitch=.5, start=0, turn=0, slide=0., bass=0.)


def wrap(d):
    return d-4*np.rint(d*.25)


def put(rgb,i,color,v):
    j=np.flatnonzero(v>.008)
    rgb[i[j]] += color*v[j,None]


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",280,540),kick=9.,snap=9.,ring=9.,join=0.,
                 note=9.,start=0,turn=0,clock=0.,count=0,bass=0.,slide=0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,dt=s.ear,f.dt/s.span
    v["clock"]+=dt
    v["kick"]=0. if e.kick or s.drop else v["kick"]+dt
    v["snap"]=0. if e.snap else v["snap"]+dt
    if e.snap:
        v["flip"]*=-1
    v["note"]+=dt
    if h.note or (h.on and v["note"]>.28 and abs(h.pitch-v["pitch"])>.23):
        v.update(note=0.,pitch=h.pitch,count=v["count"]+1)
    if s.drop:
        v.update(start=e.beats,turn=s.drops,clock=0.)
        if f.track and f.track.phrase:
            v["turn"]=sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                          for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.16*s.span)
    age=s.since
    n=e.beats-v["start"]
    answer=n//8%2
    invert=n//16%2
    scene=(s.scene+v["turn"])%4
    t=v["clock"]
    yank=min(1.,max(0.,(10-age)*.5))
    go=max(s.drive,yank)
    v["bass"]+=(min(1.,e.rumble)-v["bass"])*(1-np.exp(-dt/.11))
    bass=v["bass"]
    pair=f.pad["nest"].held or age<12 or (s.storm>.72 and v["turn"] and not invert)
    v["join"]+=(float(pair)-v["join"])*(1-np.exp(-dt/(.13 if pair else .85)))
    join=v["join"]
    ring=f.pad["clink"].pressed or s.drop or (e.snap and v["ring"]>2.6 and join>.7)
    v["ring"]=0. if ring else v["ring"]+dt
    k,q=v["kick"],v["snap"]
    # The drawer opens towards the audience. Its lower runners recoil,
    # the two upper ones knock in succession on the backbeat.
    i,z=v["rails"],v["run"]
    top=v["above"]
    pull=np.where(top,q+.09*v["side"]*v["flip"],k)
    if scene==2:
        pull=np.where(top,pull,abs(pull-.37))
    gap=z-(-.76+1.6*np.minimum(1.,pull*1.95))
    stripe=np.clip((.32+.13*yank-abs(gap))*18,0,1)*np.clip((.96-pull)*3,0,1)
    put(rgb,i,c["rose"] if answer else c["copper"],stripe*(.3+.66*go))
    put(rgb,i,c["glint"],stripe*(abs(gap)<.073)*(.2+.52*go))
    ticks=(abs(4*z-np.rint(4*z))<.14)*top*e.air
    put(rgb,i,c["pewter"],ticks*(.3+.65*go))
    # Forks at the back of the drawer shake in sympathy with the sub.
    i,u=v["tray"],v["teeth"]
    phase=u*(4 if scene in (0,2) else 6)+.38*bass*np.sin(12*t)
    teeth=abs(phase-np.rint(phase))<.105+.095*bass
    run=(np.cos(np.pi*(u+.25*t))>-.10) | (yank>.1)
    put(rgb,i,c["pewter"],teeth*run*(.16+.47*bass+.22*yank)*(.18+.82*go))

    # The bowls settle a little closer with every pull. The handles fan
    # round the posts, then one turns over to lie inside the other.
    i,u=v["face"],v["u"]
    rock=np.sin(t*np.pi/(4 if scene in (0,1) else 2))
    target=(.11+.1*go)*rock*f.knob["rock"]+.15*e.thump*v["flip"]
    v["slide"]+=(target-v["slide"])*(1-np.exp(-dt/.13))
    separation=(.56+.24*(scene==2)-.23*(n%8)/8-.22*e.lift-.13*(1-go))
    second=v["turn"]>0 and v["turn"]%2==0
    pivot=(2. if second ^ (bool(invert) and join<.02) else 0.)+v["slide"]
    if join>.02:
        pivot+=join*(.52*np.sin(t*np.pi/4) if second else .24*rock)
    glints=np.zeros_like(u)
    for j,name in enumerate(("copper","rose")):
        sign=1-2*j
        direction=sign*(-1 if invert else 1)
        if j and join>.45:
            direction*=-1
        bowl=pivot+sign*((1-join)*(separation+.19*e.crack*(j==answer)) +join*.044)
        d=wrap(u-bowl)*direction
        size=(.285-.058*j)+.055*bass+.048*yank
        lip=abs(d)<size
        end=size+(.61-.16*j+.14*go+.26*e.thump+.24*join)*f.knob["handle"]
        handle=(d>size+.055)&(d<end)
        rim=v["outer"] if not j else ~v["outer"]
        # Polished edge, hollow centre, a narrow neck and flared handle tip.
        outline=lip & (rim | (abs(d)>size-.08) | (abs(d)<.045))
        stem=handle & (rim | (d>end-.16) | ((d<size+.15)&v["edge"]))
        if join>.48:
            outline=lip & rim
            stem=handle & rim
        body=outline|stem
        power=.52+.15*go+.16*yank+.12*bass
        put(rgb,i,c[name],body*power)
        put(rgb,i,c["pewter"],(lip & ~outline)*(.065+.044*go)*(1-join))
        # The clap travels back from the flared tip. Each new note
        # casts a longer reflection from the bowl along the other spoon.
        cut=abs(d-end+q*1.9)
        put(rgb,i,c["glint"],(cut<.145)*body*max(0.,.56-.62*q)*go)
        selected=(v["count"]+answer)%2==j
        strength=1. if selected else .8*join
        light=-size+min(1.,v["note"]*(1.05+v["pitch"]))*(end+size-.12)
        shine=np.clip((.25+.08*h.level-abs(d-light))*15,0,1)
        glints=np.maximum(glints,shine*body*strength*max(h.level,1.-v["note"]*.94))
    # The sound of both bowls touching runs out in two expanding arcs.
    a=v["ring"]
    if a<1.9:
        dist=abs(wrap(u-pivot))
        arc=np.clip((.21-abs(dist-1.18*a))*19,0,1)
        glints=np.maximum(glints,arc*min(1.,1.9-a))
    rgb*=s.light*(.24+.76*min(1.,max(0.,s.togo/8)))*(1-.18*h.shine)
    put(rgb,i,c["glint"],glints*s.hero_light*.84)
    rgb*=min(.84,.18+3*f.energy)
    np.minimum(rgb, .94, out=rgb)
