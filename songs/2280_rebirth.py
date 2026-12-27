"""Without You. One periwinkle globe balanced on the lintel cracks into
five jagged pieces. The voice lights a different cut face on every syllable.
In the quiet they drift apart and go cold. At the drop the pieces turn in
their sockets and make two complete globes, blush and blue. They fall and
rebound together, then take turns. The second rebirth turns them end over
end on opposite sides of the doorway."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Without You - The Rebirth", "artist": "Dillon Francis, TEED", "bpm": 128.0, "seconds": 266}
SWATCHES = {"iris": "#4935ff", "night": "#2812c7", "blush": "#ff2564", "rim": "#ffd2ed", "ice": "#c1dbff"}
KNOBS = {"orbit": Knob(1.,.4,1.65), "shards": Knob(1.,.65,1.4)}
PADS = {"split": Pad("hold","iris"), "rebirth": Pad("fire","blush")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Coordinate around the front frame, clockwise from the crown.
    a = np.maximum(np.maximum(abs(x),abs(y)),.001)
    u = np.where(abs(x)>abs(y),np.where(x>0,2-y/a,6+y/a),
                 np.where(y>0,x/a,4-x/a))
    face = (cube.posts | cube.corners | (abs(x)<abs(z)))
    front = np.flatnonzero((z>0)&face)
    back = np.flatnonzero((z<0)&face)
    waist = np.flatnonzero(~face)
    facet = (np.sin(9*x+7*y+4*z)+np.cos(12*y-8*z+6*x)).astype(np.float32)
    return dict(score=Score(), hero=Hero("voice",282,890), synth=Hero("lead",424,1140),
                front=(front,x[front],y[front],(z[front]-.91)**2,facet[front],u[front]),
                back=(back,u[back],cube.diagonals[back]),
                waist=(waist,z[waist],y[waist]>0,x[waist]>0),
                age=9.,kick=9.,clap=9.,bass=0.,hit=0,pitch=.5,orbit=0.,clock=0.,
                start=0,broken=0.,joined=99.,second=False,memory=np.zeros((front.size,3),np.float32),energy=np.zeros(5,np.float32))


def point(u):
    # Roll around a square without losing contact with the truss.
    return .91*np.clip(np.array([2-abs(u%8-2) if u%8<=4 else -2+abs(u%8-6),
                                 abs(u%8-4)-2]),-1,1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",282,890),synth=Hero("lead",424,1140),
                 age=9.,kick=9.,clap=9.,bass=0.,hit=0,pitch=.5,orbit=0.,clock=0.,
                 start=0,broken=0.,joined=99.,second=False)
        v["memory"].fill(0)
        v["energy"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    lead = v["synth"].hear(f.audio,e,f.dt,s.span)
    v["clock"] += b
    v["age"] += b
    v["joined"] += b
    if s.drop or f.pad["rebirth"].pressed:
        v.update(start=e.beats,joined=0.,orbit=0.,hit=0,broken=0.,second=s.drops>=2)
        if f.track and f.track.phrase:
            v["second"] = sum(q.kind=="chorus" and (not m or f.track.phrases[m-1].kind!="chorus")
                              for m,q in enumerate(f.track.phrases) if q.time<=(f.track.elapsed or 0)+.2*s.span)>1
    n, t = e.beats-v["start"], v["joined"]
    now = v["clock"]
    paired = (t<16 or (s.drops and s.storm>.57 and s.calm<4)) and not f.pad["split"].held
    open_ = max(0.,min(1.,(11-t)/3))
    go = max(open_,s.drive)
    k = v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    snap = v["clap"] = 0. if e.snap else v["clap"]+b
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.29))
    low = v["bass"]
    v["energy"] *= np.exp(-b/.66)
    if h.note or lead.note or (lead.on and abs(lead.pitch-v["pitch"])>.19 and v["age"]>.26):
        v["age"],v["pitch"] = 0.,lead.pitch
        v["hit"] = (v["hit"]+(1 if n//8%2 else 3))%5
        v["energy"][v["hit"]] = 1.
    flare = np.exp(-v["age"]/.35)
    v["orbit"] += b*(.32+.32*go+.24*flare)*f.knob["orbit"]
    light = s.light*(.14+.86*min(1.,max(0.,s.togo/8)))
    # Broken reflections. The clap travels from behind the fragments
    # to the crowd. The kick sends the lower two splinters back.
    j,z,top,right = v["waist"]
    d = np.where(top,z+.92-2.7*snap,z-.94+2.6*k)
    sliver = np.clip((.25+.10*open_-abs(d))*9,0,1)
    if n//8%2:
        z = np.where(right,z,-z)
    splinter = np.clip((.09+.085*low-abs(z-.46*np.cos(v["orbit"]*2)))*11,0,1)
    rgb[j] = (c["iris"]*splinter[:,None]*(.49+.46*low)+
              np.where(top[:,None],c["ice"]*.55,c["blush"] if paired else c["iris"])*sliver[:,None])*go*light
    j,q,diag = v["back"]
    # A pair of deep blue crescents stretch along the far edges with
    # the bass. They counter-rotate when the second globe comes alive.
    gap = abs((q+v["orbit"]*(1 if v["second"] else -1)+2)%4-2)
    shadow = (gap<.24+.29*low+.09*open_)&(gap>.16)&~diag
    rgb[j] = c["night"]*(shadow*(.35+.48*low)*go*light)[:,None]

    i,x,y,depth,facet,u = v["front"]
    face = np.zeros((i.size,3),np.float32)
    if not paired:
        # The fracture starts at the crown and advances down each post.
        # Pull five pieces apart by unequal amounts. Their rims are cut
        # by the same jagged plane, which slowly turns across the glass.
        spread = min(1.,now/14) if not s.drops else 1.
        if f.pad["split"].held:
            spread = 1.
        v["broken"] += (spread-v["broken"])*(1-np.exp(-b/.7))
        split = v["broken"]
        roll = .52*np.sin(v["orbit"]*.59) + (4 if s.scene%2 else 0)
        ridge = .062*facet+.055*np.sin(12*u-v["orbit"]*2)
        for m,offset in enumerate((0.,1.26,-1.26,2.83,-2.83)):
            heat = v["energy"][m]
            at = roll+split*(offset+.16*np.sin(now*(.42+.08*m)+m)+.08*heat*np.sign(offset))
            a,bh = point(at)
            r = np.sqrt((x-a)**2+(y-bh)**2+depth)
            radius = (.74-.48*split if not m else .235*split)*f.knob["shards"]
            radius += .067*low+.09*heat+.08*e.thump*(m>=3)
            distance = r-radius+split*ridge*(1 if m%2 else -1)
            cut = np.clip(.5-distance*21,0,1)
            rim = np.clip(1-abs(distance)*10,0,1)
            tone = c["iris"]*(.32+.27*go+.23*heat)
            body = cut[:,None]*tone
            body += rim[:,None]*c["ice"]*(.16+.31*heat+.14*e.crack)
            if m:
                body *= split
            np.maximum(face,body,out=face)
            if heat>.05 and v["hit"]==m:
                face += (cut*(r<.27+.2*h.level))[:,None]*c["ice"]*.54*heat
    else:
        # Two spheres of exactly the same radius. First a matching
        # bounce, then a seesaw, a double orbit and a collision overhead.
        phase = v["orbit"]
        mode = (n//16+2*v["second"])%4
        travel = min(1.,t*2)
        for m,sign in enumerate((1,-1)):
            if mode==0:
                at = sign*(1.05+.95*abs(np.sin(phase)))+sign*.5*(1-np.exp(-k/.24))
            elif mode==1:
                at = sign*2+1.18*np.sin(phase)
            elif mode==2:
                at = 2*sign+phase
            else:
                at = sign*(.37+2.83*abs(np.cos(.56*phase)))
            at = sign*1.08*(1-travel)+at*travel
            a,bh = point(at)
            r = np.sqrt((x-a)**2+(y-bh)**2+depth)
            hit = (v["hit"]%2==m)
            radius = .56+.08*low+.085*e.thump+.108*open_
            body = np.clip((radius-r)*23,0,1)
            ring = np.clip(1.25-abs(r-radius+.07)*10,0,1)
            # The voice sends a bright wave from the core to the rim.
            ripple = np.clip(1.4-abs(r-.11-1.65*v["age"])*8,0,1)*hit
            main,pale = (c["iris"],c["ice"]) if m==0 else (c["blush"],c["rim"])
            glass = body[:,None]*main*(.61+.32*open_+.25*hit*h.shine)
            glass += (ring*(.28+.25*e.crack)+ripple+.56*(r<.23)*flare*hit)[:,None]*pale
            face += glass
    # Light through the cut glass lingers as a fragment turns.
    # Leave the clear gaps between pieces dark.
    glass = v["memory"]
    if s.drop or f.pad["rebirth"].pressed:
        glass[:] = face
    glass += (face-glass)*(1-np.exp(-b/.165))
    rgb[i] = np.maximum(0.,glass-.063)*(light+.19*(s.hero_light-light))
    rgb *= min(1.,.15+3*f.energy)
