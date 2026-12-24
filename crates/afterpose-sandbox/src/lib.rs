//! Interactive and headless pose visualizer.
#![forbid(unsafe_code)]
mod camera;
#[cfg(not(target_arch = "wasm32"))]
mod gltf_loader;
mod renderer;
mod rig;
mod scenes;
mod ui;

use renderer::SandboxRenderer;
use scenes::Kind;
use ui::Studio;

#[cfg(not(target_arch = "wasm32"))]
fn seconds() -> f64 {
    use std::{sync::OnceLock, time::Instant};
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64()
}
#[cfg(target_arch = "wasm32")]
fn seconds() -> f64 {
    web_sys::window().unwrap().performance().unwrap().now() * 0.001
}

use std::{cell::RefCell, rc::Rc, sync::Arc};
use winit::{
    application::ApplicationHandler,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, EventLoop},
    window::{Window, WindowId},
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const MAX_SURFACE_RETRIES: u8 = 3;

fn recover_surface<T>(
    surface: &mut Option<T>,
    retries: &mut u8,
    lost: bool,
    create: impl FnOnce() -> Result<T>,
) -> Result<()> {
    if lost {
        if *retries >= MAX_SURFACE_RETRIES {
            return Err("Graphics surface repeatedly lost. Restart the sandbox to retry.".into());
        }
        *retries += 1;
        // A native window may own only one live presentation surface.
        *surface = None;
        *surface = Some(create()?);
    }
    Ok(())
}

fn surface_size(size: winit::dpi::PhysicalSize<u32>, limit: u32) -> ((u32, u32), f32) {
    let longest = size.width.max(size.height).max(1);
    let scale = f64::from(limit.min(longest)) / f64::from(longest);
    let scaled = |n| ((f64::from(n) * scale).round() as u32).max(1);
    ((scaled(size.width), scaled(size.height)), scale as f32)
}

#[cfg(any(target_arch = "wasm32", test))]
fn scene_from_search(search: &str) -> Kind {
    fn decode(value: &str) -> Option<String> {
        let mut bytes = value.bytes();
        let mut decoded = Vec::with_capacity(value.len());
        while let Some(byte) = bytes.next() {
            decoded.push(if byte == b'%' {
                let high = char::from(bytes.next()?).to_digit(16)?;
                let low = char::from(bytes.next()?).to_digit(16)?;
                (high * 16 + low) as u8
            } else {
                byte
            });
        }
        String::from_utf8(decoded).ok()
    }

    let slug = search
        .split_once('#')
        .map_or(search, |(query, _)| query)
        .trim_start_matches('?')
        .rsplit('&')
        .filter_map(|pair| pair.strip_prefix("scene="))
        .find(|value| !value.is_empty())
        .and_then(decode);
    match slug.as_deref() {
        None | Some("inertialization") => Kind::Cut,
        Some(name) => Kind::ALL
            .into_iter()
            .find(|kind| kind.slug() == name)
            .unwrap_or(Kind::Cut),
    }
}

struct WindowState {
    window: Arc<Window>,
    instance: wgpu::Instance,
    surface: Option<wgpu::Surface<'static>>,
    config: wgpu::SurfaceConfiguration,
    needs_configure: bool,
    surface_retries: u8,
    #[cfg(target_arch = "wasm32")]
    presented: bool,
    surface_limit: u32,
    renderer: SandboxRenderer,
    input: egui_winit::State,
    studio: Studio,
    last: f64,
}
impl WindowState {
    async fn init(window: Arc<Window>, initial_scene: Kind) -> Result<Self> {
        let instance = wgpu::util::new_instance_with_webgpu_detection(
            wgpu::InstanceDescriptor::new_without_display_handle(),
        )
        .await;
        let surface = instance.create_surface(window.clone())?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                compatible_surface: Some(&surface),
                ..Default::default()
            })
            .await?;
        let size = window.inner_size();
        let mut config = surface
            .get_default_config(&adapter, 1, 1)
            .ok_or("No supported surface format")?;
        let renderer = SandboxRenderer::new(&adapter, config.format).await?;
        let surface_limit = renderer.device.limits().max_texture_dimension_2d;
        (config.width, config.height) = surface_size(size, surface_limit).0;
        surface.configure(&renderer.device, &config);
        let input = egui_winit::State::new(
            renderer.context.clone(),
            egui::ViewportId::ROOT,
            window.as_ref(),
            Some(window.scale_factor() as f32),
            None,
            Some(surface_limit as usize),
        );
        let studio = Studio::new(initial_scene, renderer.device.limits().max_buffer_size);
        window.request_redraw();
        Ok(Self {
            window,
            instance,
            surface: Some(surface),
            needs_configure: false,
            surface_retries: 0,
            #[cfg(target_arch = "wasm32")]
            presented: false,
            surface_limit,
            config,
            renderer,
            input,
            studio,
            last: seconds(),
        })
    }
    fn redraw(&mut self) -> Result<()> {
        use wgpu::CurrentSurfaceTexture as Frame;
        let size = self.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return Ok(());
        }
        let surface = self.surface.as_ref().expect("configured surface");
        let (dimensions, scale) = surface_size(size, self.surface_limit);
        if self.needs_configure || dimensions != (self.config.width, self.config.height) {
            self.needs_configure = false;
            (self.config.width, self.config.height) = dimensions;
            surface.configure(&self.renderer.device, &self.config);
        }
        let frame = match surface.get_current_texture() {
            Frame::Success(f) | Frame::Suboptimal(f) => f,
            error @ (Frame::Lost | Frame::Outdated) => {
                recover_surface(
                    &mut self.surface,
                    &mut self.surface_retries,
                    matches!(error, Frame::Lost),
                    || Ok(self.instance.create_surface(self.window.clone())?),
                )?;
                self.needs_configure = true;
                self.window.request_redraw();
                return Ok(());
            }
            Frame::Timeout => {
                self.window.request_redraw();
                return Ok(());
            }
            Frame::Occluded => return Ok(()),
            Frame::Validation => return Err("Graphics surface validation failed.".into()),
        };
        let now = seconds();
        self.studio.tick((now - self.last) as f32);
        self.last = now;
        // Winit already expressed screen_rect and pointer events in logical points.
        // Only the number of render pixels per point changes on a capped surface.
        let mut input = self.input.take_egui_input(&self.window);
        input
            .viewports
            .entry(egui::ViewportId::ROOT)
            .or_default()
            .native_pixels_per_point = Some(self.window.scale_factor() as f32 * scale);
        let output = self
            .renderer
            .render(&mut self.studio, input, &frame.texture);
        self.input.handle_platform_output(&self.window, output);
        self.window.pre_present_notify();
        self.renderer.queue.present(frame);
        self.surface_retries = 0;
        #[cfg(target_arch = "wasm32")]
        if !self.presented {
            use winit::platform::web::WindowExtWebSys;
            if let Some(canvas) = self.window.canvas() {
                self.presented = canvas.set_attribute("data-ready", "true").is_ok();
            }
        }
        if (self.studio.playing && self.studio.scene.kind != Kind::Imported)
            || self.renderer.context.has_requested_repaint()
        {
            self.window.request_redraw();
        }
        Ok(())
    }
}
#[derive(Default)]
struct App {
    state: Rc<RefCell<Option<WindowState>>>,
    started: bool,
}
impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.started {
            return;
        }
        self.started = true;
        let attrs = Window::default_attributes().with_title("afterpose  /  Pose sandbox");
        #[cfg(not(target_arch = "wasm32"))]
        let attrs = attrs
            .with_inner_size(winit::dpi::LogicalSize::new(1440, 900))
            .with_min_inner_size(winit::dpi::LogicalSize::new(680, 480));
        #[cfg(target_arch = "wasm32")]
        let (attrs, canvas) = {
            use wasm_bindgen::JsCast;
            use winit::platform::web::WindowAttributesExtWebSys;
            let element = web_sys::window()
                .unwrap()
                .document()
                .unwrap()
                .get_element_by_id("afterpose-canvas")
                .expect("missing #afterpose-canvas");
            // Keep CSS in control of logical size. Winit's ResizeObserver sends
            // physical Resized events (including device pixel ratio changes).
            element
                .set_attribute("style", "width: 100%; height: 100%;")
                .unwrap();
            (
                attrs.with_canvas(Some(element.clone().dyn_into().unwrap())),
                element,
            )
        };
        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .expect("create sandbox window"),
        );
        let state = self.state.clone();
        let init = async move {
            #[cfg(not(target_arch = "wasm32"))]
            let initial_scene = Kind::Cut;
            #[cfg(target_arch = "wasm32")]
            let initial_scene = web_sys::window()
                .and_then(|w| w.location().search().ok())
                .as_deref()
                .map_or(Kind::Cut, scene_from_search);
            match WindowState::init(window, initial_scene).await {
                Ok(view) => *state.borrow_mut() = Some(view),
                #[cfg(not(target_arch = "wasm32"))]
                Err(error) => panic!("initialize sandbox GPU: {error}"),
                #[cfg(target_arch = "wasm32")]
                Err(error) => {
                    let message = format!("Could not start graphics: {error}");
                    web_sys::console::error_1(&message.as_str().into());
                    let _ = canvas.set_attribute("data-error", &message);
                }
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        pollster::block_on(init);
        #[cfg(target_arch = "wasm32")]
        wasm_bindgen_futures::spawn_local(init);
    }
    fn window_event(&mut self, event_loop: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        if matches!(event, WindowEvent::CloseRequested) {
            event_loop.exit();
            return;
        }
        let mut slot = self.state.borrow_mut();
        let Some(view) = slot.as_mut() else {
            return;
        };
        let response = view.input.on_window_event(&view.window, &event);
        match event {
            WindowEvent::RedrawRequested => {
                if let Err(error) = view.redraw() {
                    #[cfg(target_arch = "wasm32")]
                    {
                        use winit::platform::web::WindowExtWebSys;
                        if let Some(canvas) = view.window.canvas() {
                            let _ = canvas.set_attribute("data-error", &error.to_string());
                        }
                    }
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        eprintln!("Sandbox rendering failed: {error}");
                        event_loop.exit();
                    }
                    *slot = None;
                }
            }
            WindowEvent::Resized(_) | WindowEvent::Occluded(false) => view.window.request_redraw(),
            #[cfg(not(target_arch = "wasm32"))]
            WindowEvent::DroppedFile(path) => {
                match std::fs::read(&path)
                    .map_err(|e| e.to_string())
                    .and_then(|bytes| gltf_loader::load(&bytes))
                {
                    Ok(rig) => view.studio.select(scenes::Scene::imported(rig)),
                    Err(e) => view.studio.error = Some(e),
                }
                view.window.request_redraw();
            }
            _ if response.repaint => view.window.request_redraw(),
            _ => {}
        }
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen(start)]
pub fn start() {
    use winit::platform::web::EventLoopExtWebSys;
    console_error_panic_hook::set_once();
    EventLoop::new().unwrap().spawn_app(App::default());
}

#[cfg(not(target_arch = "wasm32"))]
pub fn run() -> Result<()> {
    env_logger::init();
    let mut args = std::env::args_os().skip(1).peekable();
    if args.peek().is_none() {
        EventLoop::new()?.run_app(&mut App::default())?;
        return Ok(());
    }
    let mut dir = None;
    let mut scenes = Kind::ALL.to_vec();
    let mut width = 1440;
    let mut height = 900;
    let mut frames = 90;
    while let Some(arg) = args.next() {
        let key = arg.to_str().ok_or("Invalid argument")?;
        if key == "--help" || key == "-h" {
            println!(
                "afterpose-sandbox [--screenshot DIR [--scene all|SLUG] [--width 1440] [--height 900] [--frames 90]]"
            );
            for kind in Kind::ALL {
                println!("  {}", kind.slug());
            }
            return Ok(());
        }
        let value = args
            .next()
            .ok_or_else(|| format!("Missing value for {key}"))?;
        let text = value.to_string_lossy();
        match key {
            "--screenshot" => dir = Some(std::path::PathBuf::from(value)),
            "--scene" => {
                if text != "all" {
                    scenes = vec![
                        Kind::ALL
                            .into_iter()
                            .find(|s| s.slug() == text)
                            .ok_or_else(|| format!("Unknown scene {text}"))?,
                    ];
                }
            }
            "--width" => width = text.parse()?,
            "--height" => height = text.parse()?,
            "--frames" => frames = text.parse()?,
            _ => return Err(format!("Unknown option {key}").into()),
        }
    }
    let dir = dir.ok_or("Specify --screenshot DIR")?;
    pollster::block_on(capture(&dir, &scenes, width, height, frames))
}

#[cfg(not(target_arch = "wasm32"))]
fn pixel_bytes(row: u32, height: u32) -> Result<usize> {
    Ok(usize::try_from(u64::from(row) * u64::from(height))?)
}

#[cfg(not(target_arch = "wasm32"))]
fn readback_layout(row: u32, height: u32, limit: u64) -> Result<(u32, u64)> {
    let stride = row
        .checked_next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
        .ok_or("Screenshot row is too wide")?;
    let bytes = u64::from(stride) * u64::from(height);
    if bytes > limit {
        return Err(format!(
            "Screenshot needs {bytes} readback bytes, GPU buffer limit is {limit}. Reduce --width or --height."
        ).into());
    }
    Ok((stride, bytes))
}

#[cfg(not(target_arch = "wasm32"))]
async fn capture(
    dir: &std::path::Path,
    kinds: &[Kind],
    width: u32,
    height: u32,
    frames: u32,
) -> Result<()> {
    use wgpu::{BufferUsages, TextureUsages};
    let instance = wgpu::Instance::default();
    let adapter = instance.request_adapter(&Default::default()).await?;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    log::info!("Offscreen adapter {:?}", adapter.get_info());
    let mut renderer = SandboxRenderer::new(&adapter, format).await?;
    let limit = renderer.device.limits().max_texture_dimension_2d / 2;
    if width == 0 || height == 0 || width > limit || height > limit {
        return Err(format!("Logical dimensions must be in 1..={limit}").into());
    }
    let size = wgpu::Extent3d {
        width: width * 2,
        height: height * 2,
        depth_or_array_layers: 1,
    };
    let row = size.width * 4;
    let (stride, bytes) =
        readback_layout(row, size.height, renderer.device.limits().max_buffer_size)?;
    let texture = renderer.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Retina capture"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let buffer = renderer.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Image readback"),
        size: bytes,
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    std::fs::create_dir_all(dir)?;
    for &kind in kinds {
        let mut studio = Studio::new(kind, renderer.device.limits().max_buffer_size);
        if frames == 0 {
            studio.advance(0.);
        }
        for _ in 0..frames {
            studio.advance(1. / 60.);
        }
        let mut input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(width as f32, height as f32),
            )),
            ..Default::default()
        };
        input
            .viewports
            .get_mut(&egui::ViewportId::ROOT)
            .unwrap()
            .native_pixels_per_point = Some(2.);
        renderer.render(&mut studio, input, &texture);
        let mut encoder = renderer.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(stride),
                    rows_per_image: Some(size.height),
                },
            },
            size,
        );
        renderer.queue.submit([encoder.finish()]);
        let (sender, receiver) = std::sync::mpsc::channel();
        buffer.map_async(wgpu::MapMode::Read, .., move |result| {
            let _ = sender.send(result);
        });
        renderer.device.poll(wgpu::PollType::wait_indefinitely())?;
        receiver.recv()??;
        let mut pixels = Vec::with_capacity(pixel_bytes(row, size.height)?);
        for line in buffer.get_mapped_range(..)?.chunks_exact(stride as usize) {
            pixels.extend_from_slice(&line[..row as usize]);
        }
        buffer.unmap();
        let path = dir.join(format!("{}.png", kind.slug()));
        let mut encoder = png::Encoder::new(
            std::io::BufWriter::new(std::fs::File::create(&path)?),
            size.width,
            size.height,
        );
        encoder.set_compression(png::Compression::Fast);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
        let mut writer = encoder.write_header()?;
        writer.write_image_data(&pixels)?;
        writer.finish()?;
        println!("{}", path.display());
    }
    Ok(())
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    #[test]
    fn web_scene_names_match_cli() {
        for kind in Kind::ALL {
            assert_eq!(
                scene_from_search(&format!("?a=1&scene={}&b=2", kind.slug())),
                kind
            );
        }
        assert_eq!(scene_from_search("?scene=inertialization"), Kind::Cut);
        assert_eq!(scene_from_search("?scene=unknown"), Kind::Cut);
    }
    #[test]
    fn web_scene_decodes_the_last_nonempty_value_before_the_fragment() {
        for search in [
            "?scene=foot%2Dik",
            "?scene=&scene=foot-ik",
            "?scene=two-bone&scene=foot-ik",
            "?scene=foot-ik#frag",
            "?scene=%66oot%2dik&scene=#&scene=two-bone",
        ] {
            assert_eq!(scene_from_search(search), Kind::Feet, "{search}");
        }
        for search in [
            "?scene=%",
            "?scene=foot%xxik",
            "?scene=%FF",
            "?scene=foot-ik&scene=unknown",
        ] {
            assert_eq!(scene_from_search(search), Kind::Cut, "{search}");
        }
    }
    #[test]
    fn surface_dimensions_stay_within_device_limits() {
        use winit::dpi::PhysicalSize;
        assert_eq!(surface_size(PhysicalSize::new(0, 0), 2048), ((1, 1), 1.));
        for (width, height, limit, expected) in [
            (5120, 2880, 4096, (4096, 2304)),
            (5120, 2880, 2048, (2048, 1152)),
            (2880, 5120, 2048, (1152, 2048)),
            (800, 600, 2048, (800, 600)),
            (5001, 3000, 2048, (2048, 1229)),
        ] {
            let ((w, h), scale) = surface_size(PhysicalSize::new(width, height), limit);
            assert_eq!((w, h), expected);
            assert!(w.max(h) <= limit);
            for (pixels, rendered) in [(width, w), (height, h)] {
                assert!((pixels as f32 * scale - rendered as f32).abs() <= 0.5);
            }
        }
    }
    #[test]
    fn surface_recovery_preserves_outdated_and_bounds_lost_retries() {
        let mut slot = Some(Rc::new(1));
        let mut retries = 0;
        recover_surface(&mut slot, &mut retries, false, || {
            panic!("unexpected recreation")
        })
        .unwrap();
        assert_eq!(retries, 0);
        for _ in 0..MAX_SURFACE_RETRIES {
            let weak = Rc::downgrade(slot.as_ref().unwrap());
            recover_surface(&mut slot, &mut retries, true, || {
                assert!(weak.upgrade().is_none());
                Ok(Rc::new(2))
            })
            .unwrap();
        }
        assert!(
            recover_surface(&mut slot, &mut retries, true, || panic!("unbounded retry")).is_err()
        );
        retries = 0;
        assert!(recover_surface(&mut slot, &mut retries, true, || Err("failed".into())).is_err());
        assert!(slot.is_none());
    }
    #[test]
    fn readback_accounts_for_padding_and_device_limit() {
        assert_eq!(readback_layout(260, 2, 1024).unwrap(), (512, 1024));
        assert!(readback_layout(260, 2, 1023).is_err());
        assert!(readback_layout(131072, 32768, u32::MAX.into()).is_err());
        assert!(readback_layout(u32::MAX, 1, u64::MAX).is_err());
    }
    #[test]
    fn image_byte_count_does_not_wrap_at_four_gib() {
        let n = pixel_bytes(131072, 32768);
        if usize::BITS >= 64 {
            assert_eq!(n.unwrap() as u64, 1u64 << 32);
        } else {
            assert!(n.is_err());
        }
    }
}
