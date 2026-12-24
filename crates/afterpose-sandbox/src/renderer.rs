use crate::rig::Rig;
use afterpose::{
    BoneId, DebugSink, Radians,
    math::{sin_cos, vec3_normalize, vec3_normalize_or},
};
use bytemuck::{Pod, Zeroable};
use glam::{Quat, Vec3, vec3};
use std::f32::consts::{PI, TAU};

pub type Color = [f32; 4];
pub const CYAN: Color = [0.025, 0.79, 0.98, 1.];
pub const SILVER: Color = [0.71, 0.84, 0.99, 1.];
pub const AMBER: Color = [1.65, 0.52, 0.042, 1.];
pub const MINT: Color = [0.055, 0.96, 0.47, 1.];
pub const CORAL: Color = [1., 0.18, 0.14, 0.68];
pub const VIOLET: Color = [0.48, 0.32, 1., 1.];
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MeshVertex {
    pos: [f32; 3],
    normal: [f32; 3],
    color: Color,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LineVertex {
    pos: [f32; 3],
    color: Color,
}
#[derive(Default)]
pub struct Geometry {
    mesh: Vec<MeshVertex>,
    lines: Vec<LineVertex>,
}

// One ball (10 latitude bands, 16 quads each) and at most one octahedral
// bone per joint. Include the ground quad and any other scene meshes.
fn shaded_bytes(joints: usize, other_vertices: usize) -> u64 {
    const PER_JOINT: u64 = 10 * 16 * 6 + 8 * 3;
    (joints as u64)
        .saturating_mul(PER_JOINT)
        .saturating_add(other_vertices as u64)
        .saturating_add(6)
        .saturating_mul(size_of::<MeshVertex>() as u64)
}

fn basis(n: Vec3) -> (Vec3, Vec3) {
    let u = vec3_normalize(n.cross(if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::Z }));
    (u, n.cross(u))
}
fn radial(u: Vec3, v: Vec3, t: f32) -> Vec3 {
    let (s, c) = sin_cos(t);
    u * c + v * s
}
impl Geometry {
    pub fn shading_fits(joints: usize, debug: &Self, environment: &Self, limit: u64) -> bool {
        shaded_bytes(joints, debug.mesh.len() + environment.mesh.len()) <= limit
    }
    #[cfg(test)]
    pub fn line_segments(&self, color: Color) -> impl Iterator<Item = (Vec3, Vec3)> + '_ {
        self.lines
            .as_chunks::<2>()
            .0
            .iter()
            .filter(move |pair| pair[0].color == color)
            .map(|pair| (pair[0].pos.into(), pair[1].pos.into()))
    }
    pub fn clear(&mut self) {
        self.mesh.clear();
        self.lines.clear();
    }
    pub fn append(&mut self, other: &Self) {
        self.mesh.extend_from_slice(&other.mesh);
        self.lines.extend_from_slice(&other.lines);
    }
    #[cfg(test)]
    pub fn valid(&self) -> bool {
        !self.lines.is_empty()
            && bytemuck::cast_slice::<_, f32>(&self.lines)
                .iter()
                .chain(bytemuck::cast_slice::<_, f32>(&self.mesh))
                .all(|x| x.is_finite())
    }
    fn vertex(&mut self, p: Vec3, n: Vec3, color: Color) {
        self.mesh.push(MeshVertex {
            pos: p.into(),
            normal: n.into(),
            color,
        });
    }
    fn face(&mut self, points: [Vec3; 3], n: Vec3, c: Color) {
        for p in points {
            self.vertex(p, n, c);
        }
    }
    pub fn quad(&mut self, [a, b, c, d]: [Vec3; 4], n: Vec3, color: Color) {
        self.face([a, b, c], n, color);
        self.face([a, c, d], n, color);
    }
    pub fn deck(&mut self, p: Vec3, half: Vec3, rotation: Quat, c: Color) {
        for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
            let (u, v) = basis(axis);
            let x = rotation * (u * half);
            let y = rotation * (v * half);
            for sign in [-1., 1.] {
                let a = p + rotation * (axis * half * sign);
                self.quad(
                    [a - x - y, a + x - y, a + x + y, a - x + y],
                    rotation * axis * sign,
                    c,
                );
            }
        }
    }
    fn bone(&mut self, a: Vec3, b: Vec3, c: Color) {
        let d = b - a;
        let len = d.length();
        if len < 1e-5 {
            return;
        }
        let (u, v) = basis(d / len);
        let center = a + d * 0.28;
        let ring = [u, v, -u, -v].map(|r| center + r * (len * 0.182).min(0.069));
        for i in 0..4 {
            let p = ring[i];
            let q = ring[(i + 1) % 4];
            for (start, end) in [(a, -1.), (b, 1.)] {
                self.face(
                    [start, p, q],
                    vec3_normalize((p - start).cross(q - start)) * end,
                    c,
                );
            }
        }
    }
    pub fn ball(&mut self, p: Vec3, r: f32, c: Color) {
        self.capsule(p, p, r, c);
    }
    pub fn capsule(&mut self, a: Vec3, b: Vec3, r: f32, c: Color) {
        let axis = vec3_normalize_or(b - a, Vec3::Y);
        let (u, v) = basis(axis);
        const N: usize = 16;
        let mut prev = [(a, axis); N];
        for j in 0..=11 {
            let (p, k) = if j < 6 { (a, j - 5) } else { (b, j - 6) };
            if j == 6 && a == b {
                continue;
            }
            let (s, h) = sin_cos(k as f32 * PI / 10.);
            let row: [_; N] = std::array::from_fn(|i| {
                let n = axis * s + radial(u, v, i as f32 * TAU / N as f32) * h;
                (p + n * r, n)
            });
            if j > 0 {
                for i in 0..N {
                    let k = (i + 1) % N;
                    for (p, n) in [prev[i], prev[k], row[i], row[i], prev[k], row[k]] {
                        self.vertex(p, n, c);
                    }
                }
            }
            prev = row;
        }
    }
    pub fn skeleton(&mut self, rig: &mut Rig, ghost: bool, bones: bool, axes: bool) {
        rig.pose.refresh_all(&rig.skeleton);
        for i in 0..rig.skeleton.len() {
            let id = BoneId(i as u16);
            if rig.body.is_some() && i == 0 {
                continue;
            }
            let m = rig.pose.model_if_synced(id).unwrap();
            let p = m.translation.into();
            let hair = rig.strands.iter().position(|chain| chain.contains(&id));
            let mut radius = if hair.is_some() { 0.011 } else { 0.024 };
            if let Some(parent) = rig.skeleton.parent(id) {
                let a = rig.pose.model_if_synced(parent).unwrap().translation.into();
                let accent = rig.body.is_some_and(|body| {
                    body.arms
                        .iter()
                        .any(|arm| [arm.elbow, arm.wrist, arm.roll].contains(&id))
                        || body
                            .legs
                            .is_some_and(|legs| legs.iter().any(|leg| leg[2] == id))
                        || id == body.chest
                });
                let c = if ghost {
                    CORAL
                } else if let Some(k) = hair {
                    [MINT, CYAN, VIOLET, CYAN, MINT][k]
                } else if accent || (rig.body.is_none() && i % 2 == 0) {
                    CYAN
                } else {
                    SILVER
                };
                if bones {
                    self.bone(a, p, c);
                } else {
                    self.draw_line(a, p, c);
                }
                if rig.body.is_none() {
                    radius = (p.distance(a) * 0.135).clamp(0.004, 0.034);
                }
            }
            if bones {
                self.ball(
                    p,
                    radius,
                    if ghost {
                        CORAL
                    } else if hair.is_some() {
                        SILVER
                    } else {
                        CYAN
                    },
                );
            }
            if axes {
                for (axis, c) in [
                    (Vec3::X, [0.939, 0.162, 0.162, 1.]),
                    (Vec3::Y, [0.034, 0.651, 0.319, 1.]),
                    (Vec3::Z, [0.117, 0.366, 0.956, 1.]),
                ] {
                    self.draw_line(p, p + vec3_normalize(m.transform_vector3(axis)) * 0.085, c);
                }
            }
        }
    }
    pub fn arc(&mut self, p: Vec3, u: Vec3, v: Vec3, start: f32, end: f32, c: Color) {
        let mut last = p + radial(u, v, start);
        for i in 1..=64 {
            let next = p + radial(u, v, start + (end - start) * i as f32 / 64.);
            self.draw_line(last, next, c);
            last = next;
        }
    }
    pub fn ring(&mut self, p: Vec3, n: Vec3, r: f32, c: Color) {
        let (u, v) = basis(n);
        self.arc(p, u * r, v * r, 0., TAU, c);
    }
    pub fn orb(&mut self, p: Vec3, r: f32, c: Color) {
        self.ball(p, r, c);
        self.draw_sphere(p, r * 1.46, c);
    }
    pub fn arrow(&mut self, p: Vec3, d: Vec3, c: Color) {
        let length = d.length();
        if length < 0.005 {
            return;
        }
        let axis = d / length;
        let (u, v) = basis(axis);
        let tip = p + d;
        let h = length.min(0.3) * 0.24;
        let base = tip - axis * h;
        let mut prev = u;
        for i in 1..=10 {
            let n = radial(u, v, TAU * i as f32 / 10.);
            let normal = vec3_normalize(n + prev);
            let a = prev * h * 0.083;
            let b = n * h * 0.083;
            self.quad([p + a, p + b, base + b, base + a], normal, c);
            self.face(
                [base + prev * h * 0.33, base + n * h * 0.33, tip],
                vec3_normalize(normal + 0.33 * axis),
                c,
            );
            prev = n;
        }
    }
}
impl DebugSink for Geometry {
    fn draw_line(&mut self, a: Vec3, b: Vec3, color: Color) {
        for p in [a, b] {
            self.lines.push(LineVertex {
                pos: p.into(),
                color,
            });
        }
    }
    fn draw_sphere(&mut self, p: Vec3, r: f32, c: Color) {
        for n in [Vec3::X, Vec3::Y, Vec3::Z] {
            self.ring(p, n, r, c);
        }
        for s in [-0.6, 0.6] {
            self.ring(p + Vec3::Y * r * s, Vec3::Y, r * 0.8, c);
        }
    }
    fn draw_capsule(&mut self, a: Vec3, b: Vec3, r: f32, c: Color) {
        let n = vec3_normalize_or(b - a, Vec3::Y);
        let (u, v) = basis(n);
        for (p, s) in [(a, -1.), (b, 1.)] {
            self.ring(p, n, r, c);
            self.ring(p + n * (s * r * 0.6), n, r * 0.8, c);
            for i in 0..4 {
                let d = radial(u, v, PI * i as f32 / 4.) * r;
                self.arc(p, d, n * (r * s), 0., PI, c);
                self.draw_line(a + d * s, b + d * s, c);
            }
        }
    }
    fn draw_cone(&mut self, p: Vec3, axis: Vec3, angle: Radians, length: f32, c: Color) {
        let n = vec3_normalize_or(axis, Vec3::Y);
        let (u, v) = basis(n);
        let (s, h) = sin_cos(angle.get());
        let q = p + n * (length * h);
        let r = s * length;
        self.ring(q, n, r, c);
        for i in 0..8 {
            self.draw_line(p, q + radial(u, v, TAU * i as f32 / 8.) * r, c);
        }
    }
}

use crate::ui::Studio;
use wgpu::{self as gpu, TextureFormat};
const DEPTH: TextureFormat = TextureFormat::Depth32Float;

struct Stream {
    buffer: gpu::Buffer,
}
impl Stream {
    fn new(device: &gpu::Device, size: u64) -> Self {
        Self {
            buffer: device.create_buffer(&gpu::BufferDescriptor {
                label: Some("Geometry"),
                size,
                usage: gpu::BufferUsages::VERTEX | gpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        }
    }
    fn upload(&mut self, d: &gpu::Device, q: &gpu::Queue, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        if self.buffer.size() < data.len() as u64 {
            let capacity = (data.len() as u64)
                .next_power_of_two()
                .min(d.limits().max_buffer_size);
            *self = Self::new(d, capacity);
        }
        q.write_buffer(&self.buffer, 0, data);
    }
}
struct Targets {
    size: [u32; 2],
    depth: gpu::TextureView,
    msaa: Option<gpu::TextureView>,
}
pub struct SandboxRenderer {
    pub device: gpu::Device,
    pub queue: gpu::Queue,
    format: TextureFormat,
    samples: u32,
    targets: Option<Targets>,
    mesh: gpu::RenderPipeline,
    lines: gpu::RenderPipeline,
    vertices: [Stream; 2],
    camera: gpu::Buffer,
    group: gpu::BindGroup,
    scene: Geometry,
    overlay: egui_wgpu::Renderer,
    pub context: egui::Context,
}
impl SandboxRenderer {
    pub async fn new(
        adapter: &gpu::Adapter,
        format: TextureFormat,
    ) -> Result<Self, gpu::RequestDeviceError> {
        let (device, queue) = adapter
            .request_device(&gpu::DeviceDescriptor {
                required_limits: gpu::Limits::downlevel_webgl2_defaults()
                    .using_resolution(adapter.limits()),
                ..Default::default()
            })
            .await?;
        let samples = if [DEPTH, format].iter().all(|&f| {
            adapter
                .get_texture_format_features(f)
                .flags
                .sample_count_supported(4)
        }) {
            4
        } else {
            1
        };
        let shader = device.create_shader_module(gpu::include_wgsl!("shader.wgsl"));
        let layout = device.create_bind_group_layout(&gpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[gpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: gpu::ShaderStages::VERTEX_FRAGMENT,
                ty: gpu::BindingType::Buffer {
                    ty: gpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let camera = device.create_buffer(&gpu::BufferDescriptor {
            label: Some("Camera"),
            size: 96,
            usage: gpu::BufferUsages::UNIFORM | gpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let group = device.create_bind_group(&gpu::BindGroupDescriptor {
            layout: &layout,
            label: None,
            entries: &[gpu::BindGroupEntry {
                binding: 0,
                resource: camera.as_entire_binding(),
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&gpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |lines: bool, stride, attributes: &[gpu::VertexAttribute]| {
            device.create_render_pipeline(&gpu::RenderPipelineDescriptor {
                label: Some(if lines { "Gizmos" } else { "Studio" }),
                layout: Some(&pipeline_layout),
                vertex: gpu::VertexState {
                    module: &shader,
                    entry_point: Some(if lines { "line" } else { "mesh" }),
                    buffers: &[Some(gpu::VertexBufferLayout {
                        array_stride: stride,
                        step_mode: gpu::VertexStepMode::Vertex,
                        attributes,
                    })],
                    compilation_options: Default::default(),
                },
                primitive: gpu::PrimitiveState {
                    topology: if lines {
                        gpu::PrimitiveTopology::LineList
                    } else {
                        gpu::PrimitiveTopology::TriangleList
                    },
                    ..Default::default()
                },
                depth_stencil: Some(gpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(!lines),
                    depth_compare: Some(gpu::CompareFunction::LessEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: gpu::MultisampleState {
                    count: samples,
                    ..Default::default()
                },
                fragment: Some(gpu::FragmentState {
                    module: &shader,
                    entry_point: Some(if lines { "unlit" } else { "studio" }),
                    targets: &[Some(gpu::ColorTargetState {
                        format,
                        blend: Some(gpu::BlendState::ALPHA_BLENDING),
                        write_mask: gpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let mesh = pipeline(
            false,
            size_of::<MeshVertex>() as u64,
            &gpu::vertex_attr_array![0=>Float32x3,1=>Float32x3,2=>Float32x4],
        );
        let lines = pipeline(
            true,
            size_of::<LineVertex>() as u64,
            &gpu::vertex_attr_array![0=>Float32x3,1=>Float32x4],
        );
        let vertices = std::array::from_fn(|_| Stream::new(&device, 65536));
        let overlay = egui_wgpu::Renderer::new(&device, format, Default::default());
        let context = crate::ui::context();
        Ok(Self {
            device,
            queue,
            format,
            samples,
            targets: None,
            mesh,
            lines,
            vertices,
            camera,
            group,
            scene: Geometry::default(),
            overlay,
            context,
        })
    }
    fn resize(&mut self, size: [u32; 2]) {
        if self.targets.as_ref().is_some_and(|t| t.size == size) {
            return;
        }
        let view = |format| {
            self.device
                .create_texture(&gpu::TextureDescriptor {
                    label: None,
                    size: gpu::Extent3d {
                        width: size[0],
                        height: size[1],
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: self.samples,
                    dimension: gpu::TextureDimension::D2,
                    format,
                    usage: gpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        self.targets = Some(Targets {
            size,
            depth: view(DEPTH),
            msaa: (self.samples > 1).then(|| view(self.format)),
        });
    }
    pub fn render(
        &mut self,
        studio: &mut Studio,
        input: egui::RawInput,
        texture: &gpu::Texture,
    ) -> egui::PlatformOutput {
        let size = [texture.width(), texture.height()];
        self.resize(size);
        let mut output = self.context.run_ui(input, |ui| studio.show(ui));
        let pixels_per_point = output.pixels_per_point;
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: size,
            pixels_per_point,
        };
        let jobs = self.context.tessellate(output.shapes, pixels_per_point);
        let (d, q) = (&self.device, &self.queue);
        for (id, deltas) in output.textures_delta.set.drain() {
            for delta in deltas {
                self.overlay.update_texture(d, q, id, &delta);
            }
        }
        let h = size[1] as f32;
        let w = size[0] as f32;
        let left = (studio.panel_width * pixels_per_point)
            .round()
            .clamp(0., w - 1.);
        let focus = studio.scene.focus;
        let (vp, eye) = studio.camera.view(focus, (w - left) / h);
        let mut data = [0f32; 24];
        data[..16].copy_from_slice(&vp.to_cols_array());
        data[16..20].copy_from_slice(&eye.extend((!self.format.is_srgb()) as u8 as f32).to_array());
        data[20..].copy_from_slice(
            &focus
                .extend(if studio.scene.kind == crate::scenes::Kind::Cut {
                    crate::scenes::Cut::OFFSET
                } else {
                    0.
                })
                .to_array(),
        );
        q.write_buffer(&self.camera, 0, bytemuck::cast_slice(&data));
        self.scene.clear();
        let p = vec3(focus.x, 0., focus.z);
        let x = Vec3::X * 55.;
        let z = Vec3::Z * 55.;
        self.scene.quad(
            [p - x - z, p + x - z, p + x + z, p - x + z],
            Vec3::ZERO,
            SILVER,
        );
        studio
            .scene
            .draw(&mut self.scene, &studio.layers, d.limits().max_buffer_size);
        self.vertices[0].upload(d, q, bytemuck::cast_slice(&self.scene.mesh));
        self.vertices[1].upload(d, q, bytemuck::cast_slice(&self.scene.lines));
        let mut encoder = d.create_command_encoder(&Default::default());
        let commands = self
            .overlay
            .update_buffers(d, q, &mut encoder, &jobs, &screen);
        let target = texture.create_view(&Default::default());
        let views = self.targets.as_ref().unwrap();
        let clear = if self.format.is_srgb() {
            [0.00605, 0.00802, 0.01298]
        } else {
            [0.071, 0.086, 0.118]
        };
        {
            let mut pass = encoder.begin_render_pass(&gpu::RenderPassDescriptor {
                color_attachments: &[Some(gpu::RenderPassColorAttachment {
                    view: views.msaa.as_ref().unwrap_or(&target),
                    resolve_target: views.msaa.as_ref().map(|_| &target),
                    depth_slice: None,
                    ops: gpu::Operations {
                        load: gpu::LoadOp::Clear(gpu::Color {
                            r: clear[0],
                            g: clear[1],
                            b: clear[2],
                            a: 1.,
                        }),
                        store: gpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(gpu::RenderPassDepthStencilAttachment {
                    view: &views.depth,
                    depth_ops: Some(gpu::Operations {
                        load: gpu::LoadOp::Clear(1.),
                        store: gpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_viewport(left, 0., w - left, h, 0., 1.);
            pass.set_bind_group(0, &self.group, &[]);
            for (i, (pipeline, count)) in [
                (&self.mesh, self.scene.mesh.len()),
                (&self.lines, self.scene.lines.len()),
            ]
            .into_iter()
            .enumerate()
            {
                if count > 0 {
                    pass.set_pipeline(pipeline);
                    pass.set_vertex_buffer(0, self.vertices[i].buffer.slice(..));
                    pass.draw(0..count as u32, 0..1);
                }
            }
        }
        {
            let pass = encoder.begin_render_pass(&gpu::RenderPassDescriptor {
                color_attachments: &[Some(gpu::RenderPassColorAttachment {
                    view: &target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: gpu::Operations {
                        load: gpu::LoadOp::Load,
                        store: gpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            self.overlay
                .render(&mut pass.forget_lifetime(), &jobs, &screen);
        }
        q.submit(commands.into_iter().chain([encoder.finish()]));
        for id in output.textures_delta.free.drain() {
            self.overlay.free_texture(&id);
        }
        output.platform_output
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn oversized_import_draws_only_lines_and_explains_why() {
        use crate::scenes::{Kind, Scene};
        let mut builder = afterpose::SkeletonBuilder::new(crate::rig::COORD);
        let root = builder.add_bone(None, afterpose::Transform::IDENTITY);
        for _ in 1..7000 {
            builder.add_bone(Some(root), afterpose::Transform::from_translation(Vec3::Y));
        }
        let limit = 256 << 20;
        let mut studio = Studio::new(Kind::Arm, limit);
        studio.select(Scene::imported(Rig::new(builder.build().unwrap().0)));
        let mut geometry = Geometry::default();
        studio.scene.draw(&mut geometry, &studio.layers, limit);
        assert!(geometry.mesh.is_empty());
        assert_eq!(geometry.lines.len(), 6999 * 2);
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1440., 900.),
            )),
            ..Default::default()
        };
        let output = crate::ui::context().run_ui(input, |ui| studio.show(ui));
        assert!(output.shapes.iter().any(|shape| matches!(&shape.shape,
            egui::Shape::Text(text) if text.galley.text().contains("Wireframe only"))));
        output.drop_without_applying_deltas();
    }

    #[test]
    fn shading_budget_covers_tessellation_and_falls_back_before_allocation() {
        let mut geometry = Geometry::default();
        geometry.ball(Vec3::X, 0.1, CYAN);
        geometry.bone(Vec3::ZERO, Vec3::X, SILVER);
        let bytes = (geometry.mesh.len() + 6) as u64 * size_of::<MeshVertex>() as u64;
        assert_eq!(shaded_bytes(1, 0), bytes);
        let empty = Geometry::default();
        assert!(Geometry::shading_fits(1, &empty, &empty, bytes));
        assert!(!Geometry::shading_fits(1, &geometry, &empty, bytes));
        assert!(!Geometry::shading_fits(7000, &empty, &empty, 256 << 20));
        assert!(Geometry::shading_fits(7000, &empty, &empty, 512 << 20));
    }
}
