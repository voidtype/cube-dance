// Software preview. Reuse the orbit camera and the engine's physical LED order.
// One tiny texture upload per frame keeps the draw count proportional to strips.
import {Matrix4, Vector3} from 'three';

export function createCanvasRenderer() {
  const domElement=document.createElement('canvas');
  const ctx=domElement.getContext('2d',{alpha:false});
  if (!ctx) throw new Error('Canvas 2D is unavailable in this browser.');
  const atlas=document.createElement('canvas'), ink=atlas.getContext('2d');
  const glow=document.createElement('canvas'), haze=glow.getContext('2d');
  const matrix=new Matrix4(), eye=new Vector3();
  let background, data, output, panels, unit, w, h;

  function setSize(width,height) {
    // Bound software rasterisation cost on Retina / 4K displays.
    const ratio=Math.min(devicePixelRatio,1.5,Math.sqrt(1600000/(width*height)));
    w=domElement.width=Math.max(1,Math.round(width*ratio));
    h=domElement.height=Math.max(1,Math.round(height*ratio));
    domElement.style.width=width+'px';
    domElement.style.height=height+'px';
    glow.width=Math.ceil(w/5);
    glow.height=Math.ceil(h/5);
    // Blur the small image before upscaling. A full-screen blur dominates CPU time.
    haze.filter='blur('+Math.max(.8,Math.min(w,h)*.0018)+'px)';
    background=ctx.createRadialGradient(w/2,h*.46,0,w/2,h*.46,Math.max(w,h)*.62);
    background.addColorStop(0,'#122134');
    background.addColorStop(.55,'#090f1d');
    background.addColorStop(1,'#03050b');
  }

  function attach(bridge,scale) {
    unit=scale;
    output=bridge.out;
    let rows=0, longest=0;
    const vec=v=>new Vector3(...v).multiplyScalar(scale);
    const point=world=>({world,screen:new Vector3()});
    panels=JSON.parse(bridge.canvas_json()).map(p=>{
      const c=vec(p.center), u=vec(p.u), v=vec(p.v);
      const corners=[[-1,-1],[1,-1],[1,1],[-1,1]].map(([i,j])=>
        point(c.clone().addScaledVector(u,i).addScaledVector(v,j)));
      const strips=p.strips.map(([first,count,a,b])=>{
        longest=Math.max(longest,count);
        return {first,count,row:rows++,a:point(vec(a)),b:point(vec(b))};
      });
      return {center:point(c),normal:new Vector3(...p.normal),corners,strips};
    });
    atlas.width=longest;
    atlas.height=rows*3;
    data=ink.createImageData(longest,atlas.height);
  }

  function upload(gain) {
    const view=output.getBuffer('f32');
    try {
      const rgb=view.data, pix=data.data, pitch=atlas.width*4;
      for (const panel of panels) for (const {first,count,row} of panel.strips) {
        const start=(3*row+1)*pitch;
        for (let i=first*3,j=start;j<start+count*4;j+=4) {
          for(let k=0;k<3;k++) pix[j+k]=255*Math.sqrt(Math.max(0,rgb[i++]*gain));
          pix[j+3]=255;
        }
        // Pad both sides so interpolation never samples the neighbouring strip.
        pix.copyWithin(start-pitch,start,start+pitch);
        pix.copyWithin(start+pitch,start,start+pitch);
      }
    } finally { view.release(); }
    ink.putImageData(data,0,0);
  }

  function project({world,screen}) {
    screen.copy(world).applyMatrix4(matrix);
    screen.x=(1+screen.x)*w/2;
    screen.y=(1-screen.y)*h/2;
    return screen;
  }

  function render(camera,gain,width,bloom) {
    upload(gain);
    camera.updateMatrixWorld();
    matrix.multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse);
    ctx.fillStyle=background;
    ctx.fillRect(0,0,w,h);
    for (const panel of panels) project(panel.center);
    panels.sort((a,b)=>b.center.screen.z-a.center.screen.z);
    const focal=h*camera.projectionMatrix.elements[5]/2;
    for (const {center,corners,normal,strips} of panels) {
      const front=eye.subVectors(camera.position,center.world).dot(normal)>0;
      const px=unit*focal/eye.length();
      ctx.beginPath();
      for (const corner of corners) {
        const p=project(corner);
        ctx.lineTo(p.x,p.y);
      }
      ctx.closePath();
      ctx.fillStyle=front?'#202939':'#0c111c';
      ctx.strokeStyle=front?'#374157':'#1c2534';
      ctx.fill();
      ctx.stroke();
      // The cloth stays visible with the LEDs off. Add only actual emitted light.
      ctx.save();
      ctx.clip();
      ctx.globalCompositeOperation='lighter';
      const core=Math.max(1.2,.026*px*width);
      for (const strip of strips) {
        const a=project(strip.a), b=project(strip.b), dx=b.x-a.x, dy=b.y-a.y;
        const len=Math.hypot(dx,dy);
        if (len<.5) continue;
        ctx.setTransform(dx/len,dy/len,-dy/len,dx/len,a.x,a.y);
        const draw=(size,alpha)=>{
          ctx.globalAlpha=front?alpha:alpha*.16;
          ctx.drawImage(atlas,0,strip.row*3+1,strip.count,1,-size/4,-size/2,len+size/2,size);
        };
        draw(core*4,.10);
        draw(core*2,.21);
        draw(core,.98);
      }
      ctx.restore();
    }
    if (bloom>0) {
      haze.clearRect(0,0,glow.width,glow.height);
      haze.drawImage(domElement,0,0,glow.width,glow.height);
      ctx.save();
      ctx.globalAlpha=Math.min(1,bloom*.72);
      ctx.globalCompositeOperation='lighter';
      ctx.drawImage(glow,0,0,w,h);
      ctx.restore();
    }
  }
  return {domElement,setSize,attach,render};
}
