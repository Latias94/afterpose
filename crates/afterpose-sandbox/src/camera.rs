use crate::scenes::Kind;
use afterpose::math::{exp, sin_cos, tan};
use glam::{Mat4, Vec3, vec3};

const FOV: f32 = 0.68;
pub struct Camera {
    yaw: f32,
    pitch: f32,
    distance: f32,
    target: Vec3,
    min_aspect: f32,
}
impl Camera {
    pub fn new(kind: Kind) -> Self {
        let (yaw, pitch, distance, min_aspect) = match kind {
            Kind::Cut => (0.095, 0.21, 4.01, 1.25),
            Kind::Arm => (-0.51, 0.29, 2.31, 1.14),
            Kind::Chain => (0.55, 0.34, 2.77, 1.08),
            Kind::Feet => (-1.04, 0.29, 3.87, 0.88),
            Kind::Look => (-0.79, 0.28, 2.37, 0.96),
            Kind::Hair => (-2.28, 0.21, 2.24, 1.15),
            Kind::Motion => (0.16, 0.32, 3.7, 1.04),
            Kind::Retarget => (-0.28, 0.20, 4.65, 1.22),
            Kind::Imported => (0.33, 0.16, 3.92, 1.0),
        };
        Self {
            yaw,
            pitch,
            distance,
            target: Vec3::ZERO,
            min_aspect,
        }
    }
    fn direction(&self) -> Vec3 {
        let (x, z) = sin_cos(self.yaw);
        let (y, h) = sin_cos(self.pitch);
        vec3(x * h, y, z * h)
    }
    fn zoom(&mut self, scroll: f32, zoom: f32) {
        let zoom = zoom.max(1e-4);
        let next = self.distance * exp(-scroll * 0.0025) / zoom;
        if next.is_finite() {
            self.distance = next.clamp(0.25, 25.);
        }
    }
    pub fn input(&mut self, ui: &egui::Ui, rect: egui::Rect) {
        use egui::PointerButton::*;
        ui.input(|i| {
            if i.pointer.hover_pos().is_some_and(|p| rect.contains(p)) {
                self.zoom(i.smooth_scroll_delta().y, i.zoom_delta());
            }
            if !i.pointer.press_origin().is_some_and(|p| rect.contains(p)) {
                return;
            }
            let d = i.pointer.delta();
            if i.pointer.button_down(Primary) {
                self.yaw -= d.x * 0.008;
                self.pitch = (self.pitch + d.y * 0.008).clamp(-1.47, 1.47);
            } else if i.pointer.button_down(Secondary) || i.pointer.button_down(Middle) {
                let dir = self.direction();
                let right = afterpose::math::vec3_normalize(Vec3::Y.cross(dir));
                self.target += (dir.cross(right) * d.y - right * d.x)
                    * (self.distance * 2. * tan(FOV * 0.5) / rect.height().max(1.));
            }
        });
    }
    pub fn view(&self, focus: Vec3, aspect: f32) -> (Mat4, Vec3) {
        let center = self.target + focus;
        let eye = center + self.direction() * self.distance * (self.min_aspect / aspect).max(1.);
        (
            glam::camera::rh::proj::directx::perspective(FOV, aspect, 0.015, 150.)
                * glam::camera::rh::view::look_at_mat4(eye, center, Vec3::Y),
            eye,
        )
    }
}

#[test]
fn invalid_zoom_cannot_poison_view() {
    let mut camera = Camera::new(Kind::Arm);
    let initial = camera.distance;
    camera.zoom(f32::NAN, 1.0);
    assert_eq!(camera.distance, initial);
    for zoom in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        camera.zoom(0.0, zoom);
        assert!(camera.view(Vec3::ZERO, 1.0).0.is_finite());
    }
}
