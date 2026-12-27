"""Penelope's loom. Daylight draws a purple shroud up the posts, the shuttle
slaps the floor beam and impatient silver fingers drum on the wood. In the
lamplight each pluck pulls another bright strand loose, leaving a little more
work each night. A black bow replaces the loom on the drop. A white arrow
threads twelve bronze rings and comes back split in two on the later trials."""
import numpy as np
from cube_dance.songkit import Score, Hero
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Epopeia", "artist": "Cour T., Linkage", "bpm": 124.0, "seconds": 201}
SWATCHES = {"cloth": "#8021ec", "weft": "#b34dff", "bronze": "#ed6522",
            "sun": "#ffb216", "silver": "#a9a5c4", "arrow": "#fffaed"}
KNOBS = {"pleats": Knob(1., .5, 1.7), "flight": Knob(1., .5, 1.65)}
PADS = {"shoot": Pad("fire", "arrow"), "unpick": Pad("hold", "weft")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    near = np.flatnonzero(z>.73)
    # Fold a single bowshot around the audience. Three rings per edge.
    a,b = x[near],y[near]
    d = np.maximum(abs(a),abs(b))
    u = np.where(abs(a)>abs(b),np.where(a<0,1+b/d,5-b/d),
                 np.where(b>0,3+a/d,7-a/d))*.5
    third = u*3
    rim = abs(third-np.floor(third)-.5)
    return dict(hero=Hero("lead",325,780), score=Score(), x=x,y=y,z=z,
                post=cube.posts,foot=cube.rails & (y<0),roof=cube.rails & (y>0),
                outer=(abs(x)>.92), near=near, path=u, rim=rim,
                joint=cube.corners, cross=cube.diagonals, face=z>.73,
                t=0., kick=8., bang=8., note=9., arrow=99., pitch=.5,
                height=.18, turn=0, start=0, pick=0, pull=0., side=1, trial=0)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",325,780),t=0.,kick=8.,bang=8.,note=9.,arrow=99.,
                 height=.18,turn=0,start=0,pick=0,pull=0.,side=1,trial=0,pitch=.5)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,db=s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,trial=s.drops)
        if f.track and f.track.phrase:
            v["trial"]=max(s.drops,sum(p.kind=="chorus" and
                (not j or f.track.phrases[j-1].kind!="chorus")
                for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.2*s.span))
    if s.drop or f.pad["shoot"].pressed:
        v["arrow"]=0.
    else:
        v["arrow"]+=db
    age,trial=v["arrow"],v["trial"]
    n=e.beats-v["start"]
    act=(n//32+trial)%3
    mirror=1-2*(n//8%2)
    v["t"]+=db
    v["note"]+=db
    v["kick"]=0. if e.kick else v["kick"]+db
    v["bang"]=0. if e.snap else v["bang"]+db
    if e.kick:
        v["side"]*=-1
        v["pick"]+=1
    pluck=h.note or (h.on and v["note"]>.23 and abs(h.pitch-v["pitch"])>.145)
    if pluck:
        v.update(note=0.,pitch=h.pitch,turn=v["turn"]+1)
    t,k,bang=v["t"],v["kick"],v["bang"]
    flare=max(h.level,np.exp(-v["note"]/.37))
    shot=min(1.,max(0.,9-age))
    go=max(s.drive,shot)
    dark=(s.calm>3 or n%32>=21 or s.togo<8 or f.pad["unpick"].held) and not shot
    if dark:
        if pluck or e.beat:
            v["height"]-=.065
        v["height"]=max(.12+.045*min(5,trial),v["height"]-db*.022)
    elif e.kick or e.beat:
        v["height"]=min(.99,v["height"]+.056)
    v["pull"]+=(v["height"]-v["pull"])*(1-np.exp(-db/.19))
    x,y,z=v["x"],v["y"],v["z"]
    post,roof,foot,face=v["post"],v["roof"],v["foot"],v["face"]
    side=v["side"]
    low=e.rumble
    def add(mask,name,a):
        if a>.012:
            j=np.flatnonzero(mask)
            rgb[j]+=c[name]*a

    # Uneven selvage. Bass tugs the two ends apart and opens a gap
    # between warp threads. Alternate picks change which strands are up.
    height=(y+.79)*.635
    tilt=.13*np.sin(t*.59+x*1.8)+.115*low*x*mirror
    line=height-v["pull"]+tilt
    pleat=height*(6+act)*f.knob["pleats"]+.16*x+.18*low+.18*(v["pick"]%2)
    silk=abs(pleat-np.rint(pleat))
    warp=post & (line<0) & (face | ((x*mirror>0) & (go>.6)))
    if shot:
        warp &= ~face
    if dark:
        warp &= v["outer"] | (silk<.19)
    add(warp & (silk<.213+.094*low),"cloth",.50+.47*go)
    add(warp & (silk<.067) & (v["outer"] ^ bool(v["pick"]%2)), "weft",.55+.31*low)
    if not shot:
        add(post & (abs(line)<.049),"weft",.68+.29*flare)
        # The sun traverses the lintel in daylight. It becomes a small
        # separate oil flame, anchored at the foot of the night loom.
        orb=-.66*mirror*np.cos(np.pi*(n%32+f.audio.beat)/21)
        if not dark:
            add(roof & face & (abs(x-orb)<.275),"sun",.88)
            add(roof & face & (abs(x-orb)<.108),"sun",.18+.35*flare)
            add(roof & (x*mirror>0) & (abs(z+.5*orb)<.24),"bronze",.52)
        else:
            lamp=abs(x+.50*mirror)
            add(foot & face & (lamp<.16+.07*h.level),"bronze",.92)
            add(foot & face & (lamp<.075),"sun",1.)
        # Impatient drumming at the two ends. Hats tick on the far comb.
        knuckle=post & face & (abs(y)>.32) & (x*y*side>0)
        add(knuckle & (abs(y)>.70-.38*e.crack),"silver",.12+.61*e.crack)
        add(v["cross"] & face & (x*y*side<0),"cloth",.45+.45*go)
        if bang<.85 and not dark:
            add(roof & (abs(x*side+.76-bang*1.96)<.24),"silver",(.31+.46*go)*(1-bang))
    off=max(0.,1-5*abs(f.audio.beat-.5))*min(1.,e.air*2.9)
    add(roof & (abs(z*4-np.rint(z*4))<.14) & ~face,"weft",off*.77)
    # Kick shoots a shuttle across the beam. The low strings stretch
    # sideways into the depth of the cube, extending with the bass.
    shuttle=.72-1.44*min(1.,k*1.35)
    add(foot & ~face & (abs(x)>.72) & (x*side>0) & (z>.55-low*1.15),"cloth",.34+.62*go)
    if not shot:
        add(foot & face & (x*side>shuttle) & ((z>.94) | (not dark)),"cloth",.32+.53*go)
        add(foot & face & (abs(x*side-shuttle)<.15),"weft",.72+.28*e.thump)
        add(v["joint"] & ~v["cross"] & face & (y<0) & (x*side<0),"bronze",.32+.59*low)
    rgb*=s.light*(.22+.78*min(1.,max(0.,s.togo/8)))

    if shot:
        # Draw one side taut against black. The head knocks the rings
        # in turn, with the decaying vibration visible behind the point.
        j,u,rim=v["near"],v["path"],v["rim"]
        way=1 if trial%2 else -1
        path=(way*u)%4
        travel=age*f.knob["flight"]
        head=.32+travel*(1.68 if trial<3 else 2.22)
        behind=(head-path)%4
        if trial in (2,4):
            behind=np.minimum(behind,(head+path)%4)
        if trial>=5:
            behind=np.minimum(behind,(head-path-1.98)%4)
        rgb[j]*=.018
        ring=(rim>.145) & (rim<.36+.052*low)
        rgb[j[ring]]+=c["bronze"]*(.72+.27*e.thump)*shot
        rgb[j[ring & (behind<.57)]]+=c["sun"]*shot
        string=(path<1) & v["outer"][j] & ~ring
        rgb[j[string]]+=c["weft"]*(.49+.49*low)*shot
        shaft=(behind<.67+.23*flare) & ((behind<.19) | (z[j]>.92))
        rgb[j[shaft]]+=c["arrow"]*(.86+.27*flare)*shot
        rgb[j[(behind>.75)&(behind<.87)]]+=c["sun"]*.86*shot
        rgb[j[(behind>1.07)&(behind<1.24)]]+=c["cloth"]*shot
        add(v["cross"] & face & (x*y*side>0),"weft",e.crack*shot)
    else:
        # One luminous pick on the leading post for every note. The yarn
        # runs back through the other post when the lamp is lit.
        take=1-2*(v["turn"]%2)
        unwind=min(.76,v["note"]*(.93 if dark else 1.47))
        strand=abs(line+unwind-.14*v["pitch"])
        strand2=abs(line+.40-unwind)
        hit=post & face & (x*take>0) & (strand<.091)
        add(hit,"arrow",(.15+.95*flare)*s.hero_light)
        add(post & face & (x*take<0) & (strand2<.044),"weft",(.23+.77*flare)*s.hero_light)
    rgb*=min(1.,.13+3.8*f.energy)
