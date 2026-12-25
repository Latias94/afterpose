use crate::{
    camera::Camera,
    scenes::{Demo, Kind, Layers, Scene},
};
use afterpose::inertialize::TransitionMode;
use egui::{
    Align2, Button, Color32 as C, FontId, Key, Rect, RichText, Sense, Slider, Stroke, Ui, vec2,
};

const SPACES: [&str; 3] = ["World", "CharacterRoot", "CenterBone"];
const PANEL: C = C::from_rgb(24, 30, 40);
const RULE: C = C::from_rgb(49, 60, 75);
const TEXT: C = C::from_rgb(224, 232, 244);
const MUTED: C = C::from_rgb(153, 172, 195);
const CYAN: C = C::from_rgb(82, 220, 243);
const AMBER: C = C::from_rgb(255, 186, 83);
const MINT: C = C::from_rgb(77, 235, 170);
const VIOLET: C = C::from_rgb(182, 152, 255);

pub fn context() -> egui::Context {
    let ctx = egui::Context::default();
    ctx.set_theme(egui::Theme::Dark);
    ctx.global_style_mut(|s| {
        s.spacing.item_spacing = vec2(6., 6.);
        s.spacing.interact_size.y = 24.;
        s.spacing.slider_width = 102.;
        s.spacing.button_padding = vec2(8., 4.);
        s.text_styles
            .insert(egui::TextStyle::Body, FontId::proportional(14.));
        s.text_styles
            .insert(egui::TextStyle::Button, FontId::proportional(14.));
        let v = &mut s.visuals;
        v.panel_fill = PANEL;
        v.extreme_bg_color = C::from_rgb(12, 17, 24);
        v.selection.bg_fill = C::from_rgb(20, 73, 91);
        v.selection.stroke = Stroke::new(1., CYAN);
        v.widgets.noninteractive.bg_stroke = Stroke::new(1., RULE);
        v.widgets.noninteractive.fg_stroke.color = TEXT;
        v.widgets.inactive.weak_bg_fill = C::from_rgb(39, 49, 65);
        v.widgets.inactive.bg_fill = C::from_rgb(53, 69, 87);
        v.widgets.inactive.fg_stroke.color = TEXT;
        v.widgets.hovered.weak_bg_fill = C::from_rgb(43, 69, 88);
        v.widgets.hovered.fg_stroke.color = CYAN;
        v.widgets.active.fg_stroke.color = CYAN;
    });
    ctx
}

pub struct Studio {
    pub scene: Scene,
    pub camera: Camera,
    pub panel_width: f32,
    pub layers: Layers,
    pub playing: bool,
    pub error: Option<String>,
    scale: f32,
    update_us: f64,
    drawer_open: bool,
    max_buffer_size: u64,
}
impl Studio {
    pub fn new(kind: Kind, max_buffer_size: u64) -> Self {
        Self {
            max_buffer_size,
            scene: Scene::new(kind),
            camera: Camera::new(kind),
            panel_width: 310.,
            playing: true,
            scale: 1.,
            update_us: 0.,
            drawer_open: false,
            layers: Layers {
                bones: true,
                axes: false,
                debug: true,
                terrain: true,
            },
            error: None,
        }
    }
    pub fn advance(&mut self, dt: f32) {
        let start = crate::seconds();
        self.scene.step(dt);
        self.update_us = (crate::seconds() - start) * 1e6;
    }
    pub fn select(&mut self, scene: Scene) {
        self.error = None;
        self.camera = Camera::new(scene.kind);
        self.scene = scene;
        self.advance(0.);
    }
    pub fn show(&mut self, ui: &mut Ui) {
        if !ui.ctx().egui_wants_keyboard_input() {
            for (kind, key) in Kind::ALL.into_iter().zip([
                Key::Num1,
                Key::Num2,
                Key::Num3,
                Key::Num4,
                Key::Num5,
                Key::Num6,
                Key::Num7,
                Key::Num8,
            ]) {
                if ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, key)) {
                    self.select(Scene::new(kind));
                }
            }
            if ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, Key::Space)) {
                self.playing = !self.playing;
            }
            if ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, Key::R)) {
                self.camera = Camera::new(self.scene.kind);
            }
        }
        let width = ui.available_width();
        if width > 500. {
            egui::Panel::left("studio")
                .exact_size(310.)
                .resizable(false)
                .frame(egui::Frame::NONE.fill(PANEL).inner_margin(16))
                .show(ui, |ui| self.scroll_inspector(ui));
            let rect = ui.available_rect_before_wrap();
            self.panel_width = rect.left();
            self.camera.input(ui, rect);
            self.hud(ui, rect);
        } else {
            // Overlay the drawer so the camera keeps its full-width projection.
            self.panel_width = 0.0;
            let rect = ui.available_rect_before_wrap();
            let toggle = Rect::from_min_size(rect.min + vec2(10., 10.), vec2(88., 32.));
            let label = if self.drawer_open {
                "Close"
            } else {
                "Controls"
            };
            if ui
                .put(
                    toggle,
                    Button::new(RichText::new(label).color(CYAN)).fill(RULE),
                )
                .clicked()
            {
                self.drawer_open = !self.drawer_open;
            }
            if self.drawer_open {
                let drawer = Rect::from_min_max(
                    rect.min + vec2(0., 50.),
                    egui::pos2(rect.left() + width.min(310.), rect.bottom()),
                );
                ui.painter().rect_filled(drawer, 4, PANEL);
                let mut child = ui.new_child(egui::UiBuilder::new().max_rect(drawer.shrink(12.)));
                child.set_clip_rect(drawer);
                self.scroll_inspector(&mut child);
            } else {
                if !ui.input(|i| i.pointer.press_origin().is_some_and(|p| toggle.contains(p))) {
                    self.camera.input(ui, rect);
                }
                self.hud(ui, rect);
            }
        }
    }
    fn scroll_inspector(&mut self, ui: &mut Ui) {
        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| self.inspector(ui));
    }
    fn inspector(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            let (icon, _) = ui.allocate_exact_size(vec2(26., 32.), Sense::hover());
            for (i, y) in [6., -4., 3.].into_iter().enumerate() {
                let p = icon.left_center() + vec2(4. + i as f32 * 8., y);
                ui.painter()
                    .line_segment([p - vec2(0., 6.), p + vec2(0., 6.)], Stroke::new(3., CYAN));
                ui.painter().circle_filled(p - vec2(0., 9.), 2.4, CYAN);
            }
            ui.label(RichText::new("afterpose").size(26.).strong());
        });
        ui.label(
            RichText::new(self.scene.kind.summary())
                .size(13.)
                .color(MUTED),
        );
        section(ui, "SCENES");
        for (i, kind) in Kind::ALL.into_iter().enumerate() {
            let (rect, response) =
                ui.allocate_exact_size(vec2(ui.available_width(), 31.), Sense::click());
            let selected = self.scene.kind == kind;
            let p = ui.painter();
            if selected || response.hovered() {
                p.rect_filled(
                    rect,
                    5,
                    if selected {
                        C::from_rgb(23, 62, 78)
                    } else {
                        RULE
                    },
                );
            }
            let tint = if selected { CYAN } else { TEXT };
            p.text(
                rect.left_center() + vec2(16., 0.),
                Align2::CENTER_CENTER,
                (i + 1).to_string(),
                FontId::monospace(12.),
                if selected { CYAN } else { MUTED },
            );
            p.text(
                rect.left_center() + vec2(35., 0.),
                Align2::LEFT_CENTER,
                kind.title(),
                FontId::proportional(14.5),
                tint,
            );
            if selected {
                p.circle_filled(rect.right_center() - vec2(15., 0.), 3., CYAN);
            }
            if response.clicked() {
                self.select(Scene::new(kind));
            }
        }
        divider(ui);
        ui.horizontal(|ui| {
            section(ui, "PLAYBACK");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    RichText::new(format!("{:.0} µs", self.update_us))
                        .monospace()
                        .color(CYAN),
                )
                .on_hover_text("Scene update time per tick");
            });
        });
        ui.horizontal(|ui| {
            let size = vec2((ui.available_width() - 12.) / 3., 28.);
            if ui
                .add_sized(
                    size,
                    Button::new(
                        RichText::new(if self.playing { "Pause" } else { "Play" }).color(CYAN),
                    ),
                )
                .clicked()
            {
                self.playing = !self.playing;
            }
            if ui.add_sized(size, Button::new("Step")).clicked() {
                self.playing = false;
                self.advance(1. / 60.);
            }
            if ui.add_sized(size, Button::new("Reset")).clicked() {
                if self.scene.kind == Kind::Imported {
                    self.camera = Camera::new(Kind::Imported);
                } else {
                    self.select(Scene::new(self.scene.kind));
                }
            }
        });
        ui.add(
            Slider::new(&mut self.scale, 0.1..=2.)
                .text("Time scale")
                .suffix("×")
                .fixed_decimals(2),
        );
        divider(ui);
        section(ui, "SOLVER");
        let dirty = ui
            .push_id(self.scene.kind as u8, |ui| {
                controls(ui, &mut self.scene.demo)
            })
            .inner;
        if !self.playing && dirty {
            self.advance(0.0);
        }
        divider(ui);
        section(ui, "DISPLAY");
        let can_shade = self.scene.can_shade(self.max_buffer_size);
        egui::Grid::new("layers")
            .num_columns(2)
            .spacing([12., 4.])
            .show(ui, |ui| {
                if can_shade {
                    ui.checkbox(&mut self.layers.bones, "Shaded Bones");
                } else {
                    ui.add_enabled(false, egui::Checkbox::new(&mut false, "Shaded Bones"));
                }
                ui.checkbox(&mut self.layers.axes, "Joint Axes");
                ui.end_row();
                ui.checkbox(&mut self.layers.debug, "Debug Gizmos");
                ui.checkbox(&mut self.layers.terrain, "Terrain/Colliders");
                ui.end_row();
            });
        if !can_shade {
            ui.colored_label(
                AMBER,
                "Wireframe only. Shaded joints exceed the GPU buffer limit.",
            );
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            ui.add_space(12.);
            ui.label(
                RichText::new("Drop a .glb or .gltf to inspect its skeleton")
                    .color(MUTED)
                    .size(12.),
            );
        }
        if let Some(err) = &self.error {
            ui.colored_label(AMBER, err);
        }
    }
    pub fn tick(&mut self, elapsed: f32) {
        if self.playing && self.scene.kind != Kind::Imported {
            self.advance(elapsed.clamp(0., 0.05) * self.scale);
        }
    }
    fn badge(&mut self, rect: Rect) -> Option<Rect> {
        if rect.width() < 325. || rect.height() < 380. {
            return None;
        }
        let size = vec2(299., 63.);
        let right = rect.right() - size.x - 12.;
        let top = Rect::from_min_size(egui::pos2(right, rect.top() + 12.), size);
        let bottom = Rect::from_min_size(egui::pos2(right, rect.bottom() - size.y - 46.), size);
        let (vp, _) = self.camera.view(self.scene.focus, rect.aspect_ratio());
        let mut occupied = Rect::NOTHING;
        self.scene.project_joints(vp, |v| {
            occupied.extend_with(rect.center() + rect.size() * vec2(v.x, -v.y) * 0.5);
        });
        let top = if rect.width() <= 500. {
            top.translate(vec2(0., 42.))
        } else {
            top
        };
        [top, bottom]
            .into_iter()
            .find(|r| !r.intersects(occupied.expand(16.)))
    }
    fn hud(&mut self, ui: &Ui, rect: Rect) {
        let p = ui.painter().with_clip_rect(rect);
        let kind = self.scene.kind;
        if let Some(badge) = self.badge(rect) {
            p.rect_filled(badge, 7, C::from_rgb(26, 34, 46));
            p.rect_stroke(badge, 7, Stroke::new(1., RULE), egui::StrokeKind::Inside);
            let a = badge.min + vec2(16., 20.);
            p.circle_filled(a, 3.5, if self.playing { MINT } else { AMBER });
            p.text(
                a + vec2(13., 0.),
                Align2::LEFT_CENTER,
                kind.title(),
                FontId::proportional(16.),
                TEXT,
            );
            p.text(
                a + vec2(0., 23.),
                Align2::LEFT_CENTER,
                &self.scene.metric,
                FontId::monospace(12.),
                MUTED,
            );
        }
        let legend = match kind {
            Kind::Cut => [
                (C::from_rgb(251, 133, 117), "Raw cut"),
                (CYAN, "Filtered"),
                (AMBER, "Velocity"),
            ],
            Kind::Arm => [(AMBER, "Target"), (VIOLET, "Pole"), (MINT, "Roll")],
            Kind::Chain => [(AMBER, "Target"), (CYAN, "Cone"), (VIOLET, "Hinge")],
            Kind::Feet => [(AMBER, "Anchor"), (CYAN, "Probe"), (MINT, "Normal")],
            Kind::Look => [(AMBER, "Target"), (MINT, "Gaze"), (CYAN, "Limits")],
            Kind::Hair => [(AMBER, "Wind"), (CYAN, "Capsule"), (MINT, "Side locks")],
            Kind::Motion => [(CYAN, "Prediction"), (AMBER, "Facing"), (MINT, "Horizon")],
            Kind::Retarget => [
                (C::from_rgb(251, 133, 117), "Source"),
                (AMBER, "IK goals"),
                (MINT, "Contact"),
            ],
            Kind::Imported => [(CYAN, "Joints"), (TEXT, "Bones"), (MUTED, "Rest pose")],
        };
        if self.layers.debug && rect.width() > 320. {
            let mut pos = rect.left_bottom() + vec2(27., -26.);
            for (color, label) in legend {
                p.circle_filled(pos, 3.5, color);
                let l = p.text(
                    pos + vec2(10., 0.),
                    Align2::LEFT_CENTER,
                    label,
                    FontId::proportional(13.),
                    TEXT,
                );
                pos.x = l.right() + 24.;
            }
        }
        if rect.width() > 760. {
            p.text(
                rect.right_bottom() - vec2(22., 26.),
                Align2::RIGHT_CENTER,
                "LMB  Orbit      RMB  Pan      Scroll  Zoom      R  Reframe",
                FontId::proportional(12.5),
                MUTED,
            );
        }
    }
}
fn divider(ui: &mut Ui) {
    ui.add_space(7.);
    ui.separator();
}
fn section(ui: &mut Ui, name: &str) {
    ui.add_space(5.);
    ui.label(
        RichText::new(name)
            .size(11.)
            .strong()
            .color(MUTED)
            .extra_letter_spacing(1.5),
    );
}
fn controls(ui: &mut Ui, demo: &mut Demo) -> bool {
    let mut dirty = false;
    match demo {
        Demo::Cut(c) => {
            ui.horizontal(|ui| {
                dirty |= ui
                    .selectable_value(&mut c.mode, TransitionMode::Spring, "Spring")
                    .changed();
                dirty |= ui
                    .selectable_value(&mut c.mode, TransitionMode::DeadBlend, "DeadBlend")
                    .changed();
            });
            dirty |= ui
                .add(
                    Slider::new(&mut c.halflife, 0.03..=0.45)
                        .text("Half-life")
                        .suffix(" s"),
                )
                .changed();
            if ui.button("Trigger Cut").clicked() {
                dirty = true;
                c.trigger = true;
            }
        }
        Demo::Arm(a) => {
            dirty |= ui.checkbox(&mut a.soften, "Soft reach (0.97)").changed();
            dirty |= ui
                .checkbox(&mut a.exponential, "Exponential softening")
                .changed();
            dirty |= ui.checkbox(&mut a.coupling, "Clavicle Coupling").changed();
            dirty |= ui.checkbox(&mut a.roll, "Forearm Roll").changed();
        }
        Demo::Chain(c) => {
            ui.horizontal(|ui| {
                for (i, name) in ["FABRIK", "CCD", "Tree FABRIK"].iter().enumerate() {
                    dirty |= ui.selectable_value(&mut c.mode, i, *name).changed();
                }
            });
            dirty |= ui
                .add(Slider::new(&mut c.iterations, 1..=32).text("Iterations"))
                .changed();
        }
        Demo::Feet(f) => {
            egui::ComboBox::from_label("Terrain")
                .selected_text(["Slope 25°", "Stairs", "Moving Elevator"][f.terrain])
                .show_ui(ui, |ui| {
                    for (i, name) in ["Slope 25°", "Stairs", "Moving Elevator"]
                        .iter()
                        .enumerate()
                    {
                        dirty |= ui.selectable_value(&mut f.terrain, i, *name).changed();
                    }
                });
            dirty |= ui
                .add(
                    Slider::new(&mut f.unlock, 0.04..=0.7)
                        .text("Unlock Radius")
                        .suffix(" m"),
                )
                .changed();
            ui.horizontal(|ui| {
                dirty |= ui.checkbox(&mut f.walk, "Walk").changed();
                dirty |= ui.checkbox(&mut f.spheres, "Sphere probes").changed();
            });
        }
        Demo::Look(l) => {
            dirty |= ui
                .add(
                    Slider::new(&mut l.yaw, 15.0..=87.)
                        .text("Yaw limit")
                        .suffix("°"),
                )
                .changed();
            dirty |= ui
                .add(
                    Slider::new(&mut l.pitch, 10.0..=62.)
                        .text("Pitch limit")
                        .suffix("°"),
                )
                .changed();
            dirty |= ui
                .add(
                    Slider::new(&mut l.duration, 0.0..=1.)
                        .text("Via rest")
                        .suffix(" s"),
                )
                .changed();
        }
        Demo::Hair(h) => {
            egui::ComboBox::from_label("Sim space")
                .selected_text(SPACES[h.space])
                .show_ui(ui, |ui| {
                    for (i, s) in SPACES.iter().enumerate() {
                        dirty |= ui.selectable_value(&mut h.space, i, *s).changed();
                    }
                });
            dirty |= ui
                .add(Slider::new(&mut h.wind, 0.0..=18.).text("Wind Strength"))
                .changed();
            ui.horizontal(|ui| {
                if ui.button("Flick Head").clicked() {
                    dirty = true;
                    h.flick = 1.;
                }
                if ui.button("Teleport +5m").clicked() {
                    dirty = true;
                    h.teleport = true;
                }
            });
            dirty |= ui.checkbox(&mut h.mirror, "Mirror (-1, 1, 1)").changed();
        }
        Demo::Retarget(r) => {
            dirty |= ui.checkbox(&mut r.ik, "Limb IK correction").changed();
            dirty |= ui
                .add(Slider::new(&mut r.reach, 0.0..=1.).text("Reach"))
                .changed();
            ui.colored_label(CYAN, "Target    1.33× hips    1.50× arms");
        }
        Demo::Motion(m) => {
            dirty |= ui
                .add(
                    Slider::new(&mut m.speed, 0.2..=1.8)
                        .text("Speed")
                        .suffix(" m/s"),
                )
                .changed();
            ui.label(
                RichText::new(format!("Match cost    {:.4}", m.total))
                    .monospace()
                    .color(CYAN),
            );
            let max = m.costs.into_iter().fold(0.001, f32::max);
            for ((label, value), tint) in ["Position", "Facing", "Hip speed", "Foot pose"]
                .into_iter()
                .zip(m.costs)
                .zip([CYAN, AMBER, VIOLET, MINT])
            {
                let (r, _) =
                    ui.allocate_exact_size(vec2(ui.available_width(), 15.), Sense::hover());
                let p = ui.painter();
                p.text(
                    r.left_center(),
                    Align2::LEFT_CENTER,
                    label,
                    FontId::proportional(12.),
                    TEXT,
                );
                let bar = Rect::from_min_size(
                    r.left_center() + vec2(75., -3.),
                    vec2(r.width() - 137., 6.),
                );
                p.rect_filled(bar, 3, RULE);
                p.rect_filled(
                    Rect::from_min_size(bar.min, vec2(bar.width() * value / max, 6.)),
                    3,
                    tint,
                );
                p.text(
                    r.right_center(),
                    Align2::RIGHT_CENTER,
                    format!("{value:.4}"),
                    FontId::monospace(12.),
                    MUTED,
                );
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        Demo::Imported => {
            ui.label("Choose a scene to return to simulation.");
        }
    }
    dirty
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Event, Modifiers, PointerButton, Pos2, RawInput, pos2};

    fn frame(ctx: &egui::Context, studio: &mut Studio, events: Vec<Event>) -> Pos2 {
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1440., 900.))),
            events,
            ..Default::default()
        };
        let output = ctx.run_ui(input, |ui| studio.show(ui));
        let step = output.shapes.iter().find_map(|shape| match &shape.shape {
            egui::Shape::Text(t) if t.galley.text() == "Step" => Some(t.pos + vec2(5., 5.)),
            _ => None,
        });
        output.drop_without_applying_deltas();
        step.expect("visible Step button")
    }
    fn key(k: Key) -> Event {
        Event::Key {
            key: k,
            physical_key: Some(k),
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        }
    }
    fn pointer(pos: Pos2, pressed: bool) -> Event {
        Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        }
    }
    #[test]
    fn narrow_drawer_toggles_and_paused_roll_updates_before_playback() {
        assert_eq!(SPACES, ["World", "CharacterRoot", "CenterBone"]);
        let ctx = context();
        let mut studio = Studio::new(Kind::Arm, u64::MAX);
        studio.advance(0.5);
        studio.playing = false;
        let render = |studio: &mut Studio, events| {
            let output = ctx.run_ui(
                RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(390., 900.))),
                    events,
                    ..Default::default()
                },
                |ui| studio.show(ui),
            );
            let roll = output.shapes.iter().find_map(|shape| match &shape.shape {
                egui::Shape::Text(t) if t.galley.text() == "Forearm Roll" => {
                    Some(t.pos + vec2(5., 5.))
                }
                _ => None,
            });
            output.drop_without_applying_deltas();
            roll
        };
        let click = |studio: &mut Studio, p| {
            render(studio, vec![]);
            render(studio, vec![Event::PointerMoved(p), pointer(p, true)]);
            render(studio, vec![pointer(p, false)])
        };
        let toggle = pos2(42., 24.);
        let roll = click(&mut studio, toggle).unwrap();
        assert!(studio.drawer_open);
        let before = studio.scene.metric.clone();
        click(&mut studio, roll);
        assert_ne!(before, studio.scene.metric);
        assert_eq!(studio.scene.time, 0.5);
        assert!(click(&mut studio, toggle).is_none());
        assert!(!studio.drawer_open);
        assert_eq!(studio.panel_width, 0.0);
    }

    #[test]
    fn shortcuts_step_and_canvas_input() {
        let ctx = context();
        let mut studio = Studio::new(Kind::Cut, u64::MAX);
        studio.advance(1. / 60.);
        frame(&ctx, &mut studio, vec![]);
        assert!((studio.panel_width - 310.).abs() < 1.);
        frame(&ctx, &mut studio, vec![key(Key::Num8)]);
        assert_eq!(studio.scene.kind, Kind::Retarget);
        let step = frame(&ctx, &mut studio, vec![key(Key::Num4), key(Key::Space)]);
        assert_eq!(studio.scene.kind, Kind::Feet);
        assert!(!studio.playing);
        studio.tick(0.04);
        assert_eq!(studio.scene.time, 0.);
        frame(
            &ctx,
            &mut studio,
            vec![Event::PointerMoved(step), pointer(step, true)],
        );
        frame(&ctx, &mut studio, vec![pointer(step, false)]);
        assert_eq!(studio.scene.time, 1. / 60.);
        let view = |s: &Studio| s.camera.view(s.scene.focus, 1.).0;
        let initial = view(&studio);
        let start = pos2(700., 300.);
        let end = pos2(780., 330.);
        frame(
            &ctx,
            &mut studio,
            vec![Event::PointerMoved(start), pointer(start, true)],
        );
        frame(&ctx, &mut studio, vec![Event::PointerMoved(end)]);
        assert_ne!(view(&studio), initial);
        frame(&ctx, &mut studio, vec![pointer(end, false), key(Key::R)]);
        assert_eq!(view(&studio), initial);
    }
}
