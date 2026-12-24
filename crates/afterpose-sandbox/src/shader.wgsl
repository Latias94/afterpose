struct Camera {
    view_proj: mat4x4<f32>,
    eye: vec4<f32>,
    origin: vec4<f32>,
}
@group(0) @binding(0) var<uniform> camera: Camera;
struct Surface {
    @builtin(position) clip: vec4<f32>,
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
}
@vertex fn mesh(@location(0) p: vec3<f32>, @location(1) n: vec3<f32>, @location(2) c: vec4<f32>) -> Surface {
    return Surface(camera.view_proj * vec4(p,1.), p,n,c);
}
@vertex fn line(@location(0) p: vec3<f32>, @location(1) c: vec4<f32>) -> Surface {
    return Surface(camera.view_proj * vec4(p,1.), p,vec3(0.),c);
}
fn output_color(c:vec3<f32>, alpha:f32) -> vec4<f32> {
    if camera.eye.w > 0.5 { return vec4(pow(max(c,vec3(0.)),vec3(1./2.2)),alpha); }
    return vec4(c,alpha);
}
@fragment fn unlit(v:Surface) -> @location(0) vec4<f32> {return output_color(v.color.rgb,v.color.a);}
fn stripes(p:vec2<f32>, dx:vec2<f32>) -> f32 {
    let d=abs(fract(p-0.5)-0.5)/max(dx,vec2(0.00001));
    let intensity=1.-smoothstep(vec2(0.),vec2(1.08),d);
    return max(intensity.x,intensity.y);
}
@fragment fn studio(v:Surface) -> @location(0) vec4<f32> {
    let p = v.pos.xz;
    let dx = fwidth(p);
    // The ground is a single plane. Filter its metre and quarter-metre rules
    // independently and attenuate them before they reach the horizon.
    if dot(v.normal,v.normal)<0.01 {
        let d=length(p-camera.origin.xz);
        let fade=exp(-d*d*0.106);
        let rules=stripes(p,dx)*0.037+stripes(p*4.,dx*4.)*0.015;
        let base=vec3(0.00605,0.00802,0.01298);
        let light=vec3(0.55,0.79,1.)*(0.016+rules)*fade;
        let delta=abs(p-camera.origin.xz)-vec2(camera.origin.w,0.);
        let contact=exp(-dot(delta,delta)*5.0);
        return output_color((base+light)*(1.-0.8*contact),1.);
    }
    let n=normalize(v.normal);
    let eye=normalize(camera.eye.xyz-v.pos);
    let key=normalize(vec3(-0.52,0.84,0.42));
    let hemi=mix(vec3(0.105,0.135,0.2),vec3(0.52,0.64,0.82),n.y*0.5+0.5);
    let direct=vec3(1.1,0.94,0.79)*max(0.,dot(n,key));
    let rim=pow(1.-abs(clamp(dot(n,eye),-1.,1.)),3.)*max(0.,dot(n,vec3(0.8,0.45,-0.4)));
    let gloss=pow(max(0.,dot(n,normalize(eye+key))),36.);
    let light=v.color.rgb*(hemi+direct)+vec3(0.38,0.74,1.)*rim+vec3(0.38)*gloss;
    return output_color(light,v.color.a);
}
