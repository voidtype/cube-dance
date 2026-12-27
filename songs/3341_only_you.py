"""Nobody Else. A little yellow stroke waits by a river of grey shoes.
The voice draws it again, a bit higher each time. Pairs hesitate at its foot
in the break. One turns coral, stops and walks up to meet it on the drop.
Everyone parts. The two go dancing, close enough to share a single shadow,
then separate at the next break. The second time they meet overhead."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Nobody Else - Original Mix", "artist": "Dusky", "bpm": 123.0, "seconds": 445}
SWATCHES = {"chalk":"#ffdb21", "shoe":"#aab3c5", "coral":"#ff2546", "blush":"#ff9374", "paving":"#625580"}
KNOBS = {"stride": Knob(1,.3,1.8), "embrace": Knob(1,.55,1.6)}
PADS = {"meet": Pad("fire","coral"), "cross": Pad("toggle","chalk")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    sideways=np.abs(x)>np.abs(z)
    street=np.flatnonzero((y<-.77) & ~cube.posts)
    # Continuous distances in edge lengths. Zero is the lower left corner.
    q=np.where(z>=abs(x),x+1,np.where(x>=abs(z),3-z,np.where(-z>=abs(x),5-x,7+z)))*.5
    frame=np.flatnonzero(z>.79)
    u=np.where(abs(x)>abs(y),np.where(x<0,1+y,5-y),np.where(y>0,3+x,7-x))*.5
    strip=(abs(x)+abs(z)>1.84)
    return dict(score=Score(), hero=Hero("voice",295,1260),street=street, q=q[street],
                frame=frame,u=u[frame],x=x,y=y,z=z, strip=strip, side=sideways,
                lintel=np.flatnonzero((y>.77) & ~cube.posts), d=np.where(sideways,z,x),
                post=np.flatnonzero(cube.posts), tick=0.,walk=0.,hit=9.,clap=9.,
                note=9.,tone=.35,call=0,step=0,person=0.,together=0.,date=99.,start=0,visit=0)


def paint(rgb,i,c,v):
    a=np.flatnonzero(v>.006)
    rgb[i[a]]+=c*v[a,None]


def render(f,rgb):
    st,c=f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice",295,1260),date=99.,together=0.,person=0.,note=9.,
                  clap=9.,hit=9.,step=0,visit=0,start=0,call=0)
    h=st["hero"]
    s=st["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop or f.pad["meet"].pressed:
        st.update(date=0.,visit=st["visit"]+1,start=e.beats,together=1.)
        if s.drop and f.track and f.track.phrase:
            st["visit"]=sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.08)
    else:
        st["date"]+=b
    age=st["date"]
    opening=np.clip((10-age)/2,0,1)
    n=e.beats-st["start"]
    rev=bool(st["visit"]%2==0 and st["visit"]) ^ f.pad["cross"].active
    count=n//8
    act=(s.scene+st["visit"])%4
    st["tick"]+=b
    t=st["tick"]
    st["hit"]=0 if e.kick else st["hit"]+b
    st["clap"]=0 if e.snap else st["clap"]+b
    if e.kick:
        st["step"]+=1
    st["note"]+=b
    if h.note or (h.on and abs(h.pitch-st["tone"])>.22 and st["note"]>.36):
        st.update(note=0.,tone=h.pitch,call=st["call"]+1)
    voice=max(np.exp(-st["note"]/.53),h.level)
    power=max(s.drive,opening)
    low=e.rumble
    k,a=st["hit"],st["clap"]
    close=age<12 or (s.storm>.58 and s.drops and s.calm<4)
    st["together"]+=(float(bool(close))-st["together"])*(1-np.exp(-b/1.45))
    pair=st["together"]
    # Each kick takes a step. Feet slide in two directions on parallel strips,
    # toe then heel. A bass note lengthens the stride. Leave a widening hole.
    st["walk"]+=b*f.knob["stride"]*(.048+.12*power+.22*e.thump+.12*low)
    i,q=st["street"],st["q"]
    lane=st["y"][i]<-.91
    dist=np.minimum(q,4-q) if not rev else np.minimum(abs(q-1),4-abs(q-1))
    stop=np.clip(1-dist*3,0,1)*e.lift
    foot=q*(4 if count%2 else 5)-np.where(lane,1.,-.74)*st["walk"]*(1-.87*stop)
    foot-=np.floor(foot)
    shoes=(foot<.23+.14*low)|((foot>.45)&(foot<.56))
    clear=np.clip((dist-.15-.55*opening)*9,0,1)
    light=(.52+.48*(st["z"][i]>.1))*(.38+.32*power+.20*e.thump)
    paint(rgb,i,c["shoe"],shoes*light*(1-pair+pair*clear*.63))
    # Heel strike spreads from alternate front feet into the crowd.
    ring=abs(dist-(.08+1.37*k))
    paint(rgb,i,c["coral"] if pair>.5 else c["paving"],(ring<.31)*max(0,1-k)*(.45+.55*power))
    # Long violet shadows jostle up the posts. A snare scatters the ones
    # overhead, hats catch the edges of the departing shoe pairs.
    i=st["post"]
    y=st["y"][i]
    side=st["x"][i]>0
    front=st["z"][i]>0
    lean=.14*np.sin(1.5*t+side*3.14)
    cut=-.65+.92*low+.31*e.thump+lean
    shade=(y<cut)&(st["strip"][i] | (front & (side==(st["step"]%2))))
    paint(rgb,i,c["paving"],shade*(.35+.62*power)*(.49+.51*front))
    # A stream on the far pavement passes the waiting chalk mark.
    passing=front & (side!=rev)
    across=(1.26+.35*(act==3))*y+st["walk"]*(-1 if count%2 else 1)
    phase=across-np.floor(across)
    shoe=(phase<.22)|((phase>.30)&(phase<.415))
    paint(rgb,i,c["shoe"],passing*shoe*(.29+.22*power+.16*e.thump)*(1-.42*pair))
    heel=abs(y+.78-1.65*k)
    paint(rgb,i,c["blush"],passing*(heel<.26)*max(0,1-k)*power)
    i=st["lintel"]
    d=st["d"][i]
    lane=st["side"][i]
    split=abs(d) if count//2%2 else .5*(1+d*(-1 if count%2 else 1))
    clap=(abs(split-1.35*a)<.23)*max(0,1-a)
    paint(rgb,i,c["shoe"],clap*(.32+.53*power)*(.28+.72*(st["z"][i]>0)))
    hats=max(0,1-abs(f.audio.beat-.52)*5)*min(1.,4*e.air)
    paint(rgb,i,c["blush"],(np.cos(d*18+t*2)>.48)*lane*hats*power)
    rgb*=s.light*(.19+.81*np.clip(s.togo/8,0,1))*(1-.25*voice)
    # On the third meeting the two approach from opposite sides of the square.
    i,u=st["frame"],st["u"]
    if rev:
        u=3-u
    goal=.27+.32*st["tone"]+.065*np.sin(t*.74)
    if st["visit"]==2:
        goal=1.44+.18*st["tone"]
    stroll=max(0.,age-3)
    if act==1:
        path=.51*(1-np.cos(.61*stroll))
    elif act==2:
        path=.94*np.sin(stroll*.47)
    elif act==3:
        path=stroll*.165+.13*np.sin(stroll*1.6)
    else:
        path=.93*np.sin(stroll*.38)**3
    st["person"]+=(goal+path*pair-st["person"])*(1-np.exp(-b/.26))
    mark=st["person"]
    start=3. if st["visit"]>=3 else 0.
    walker=start+(mark-start)*min(1.,age/2.35)**1.45
    walker+=min(1.,stroll)*(.10+.10*voice)*np.sin(2.15*stroll)
    def gap(center):
        r=u-center
        return abs(r-4*np.rint(.25*r))
    apart=gap(walker)
    chalk=gap(mark)
    size=f.knob["embrace"]
    # Barely visible false alarms before the right person arrives.
    pause=gap(.04+.045*np.sin(t*2.1))
    paint(rgb,i,c["shoe"],(pause<.065)*(1-pair)*(.26+.36*voice)*s.light)
    # Coral swells out from the motionless shoe, leaving a dark gutter
    # around the yellow line. On each syllable a second stroke jumps free.
    radius=(.235+.10*low+.125*opening+.085*e.thump)*size
    warmth=min(1.,age*2)
    rgb[i[apart<radius]]*=1-.74*pair
    paint(rgb,i,c["shoe"]*(1-warmth)+c["coral"]*warmth,(apart<radius)*pair*s.light*.94)
    paint(rgb,i,c["blush"],(abs(apart-radius)<.039)*pair*s.light*(.42+.5*voice))
    ripple=abs(chalk-.16-.44*min(1.,st["note"]))
    paint(rgb,i,c["coral"],(ripple<.075)*voice*(.42+.58*pair)*s.hero_light)
    width=(.063+.034*voice+.022*opening)*size
    rgb[i[chalk<width+.024]]*=.08
    paint(rgb,i,c["chalk"],(chalk<width)*(.74+.36*voice)*s.hero_light)
    paint(rgb,i,c["chalk"],(abs(chalk-.15)<.022)*voice*s.hero_light)
    rgb*=min(1.,.18+4*f.energy)
