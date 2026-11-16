#![windows_subsystem = "windows"]

mod camera;
mod measure;
mod model;
mod pick;
mod render;
mod viewcube;

use camera::{Camera, rot_from_dir};
use eframe::egui::{self, Align2, Color32, FontId, Key, Modifiers, PointerButton, Pos2, Rect, Sense, Stroke, Vec2};
use glam::Vec3;
use measure::{Entity, Measurement};
use model::Model;
use pick::{Pick, Snap};
use render::{Renderer, Uniforms};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex};

const BG: [f32; 3] = [0.165, 0.175, 0.195];

#[derive(Clone, Copy)]
enum BodyAction {
    Hide(u32),
    Isolate(u32),
    ShowAll,
}

#[derive(Clone, Copy, PartialEq)]
enum Tool {
    Measure,
    Orient,
}

struct Loading {
    path: PathBuf,
    rx: Receiver<model::LoadEvent>,
    _handle: model::LoadHandle,
    got_first: bool,
    cam_touched: bool,
}

struct App {
    renderer: Arc<Mutex<Renderer>>,
    model: Option<Arc<Model>>,
    path: Option<PathBuf>,
    loading: Option<Loading>,
    error: Option<String>,
    cam: Camera,
    tool: Tool,
    show_edges: bool,
    hover: Option<Pick>,
    /// Selected entities (max 2) and the pick that selected them.
    sel: Vec<(Entity, Pick)>,
    measurement: Option<Measurement>,
    /// hidden[body] = true when that body is hidden.
    hidden: Vec<bool>,
    /// Body under the cursor when the context menu was opened.
    ctx_body: Option<u32>,
    pivot: Vec3,
    fit_pending: Option<bool>,
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>, path: Option<PathBuf>) -> Self {
        cc.egui_ctx.set_visuals(egui::Visuals::dark());
        let mut app = Self {
            renderer: Arc::new(Mutex::new(Renderer::new())),
            model: None,
            path: None,
            loading: None,
            error: None,
            cam: Camera::default(),
            tool: Tool::Measure,
            show_edges: true,
            hover: None,
            sel: vec![],
            measurement: None,
            hidden: vec![],
            ctx_body: None,
            pivot: Vec3::ZERO,
            fit_pending: None,
        };
        if let Some(p) = path {
            app.open(&cc.egui_ctx, p);
        }
        app
    }

    fn open(&mut self, ctx: &egui::Context, path: PathBuf) {
        let (tx, rx) = channel();
        let ctx2 = ctx.clone();
        let handle = model::load_async(&path, tx, move || ctx2.request_repaint());
        // Dropping the previous Loading (if any) cancels its worker.
        self.loading = Some(Loading { path, rx, _handle: handle, got_first: false, cam_touched: false });
        self.error = None;
    }

    fn open_dialog(&mut self, ctx: &egui::Context) {
        let mut dlg = rfd::FileDialog::new().add_filter("STEP files", &["step", "stp", "STEP", "STP"]);
        if let Some(dir) = self.path.as_ref().and_then(|p| p.parent()) {
            dlg = dlg.set_directory(dir);
        }
        if let Some(p) = dlg.pick_file() {
            self.open(ctx, p);
        }
    }

    fn poll_loading(&mut self, ctx: &egui::Context) {
        let Some(l) = &mut self.loading else { return };
        let mut latest = None;
        let mut error = None;
        while let Ok(ev) = l.rx.try_recv() {
            match ev {
                model::LoadEvent::Update(m) => latest = Some(m),
                model::LoadEvent::Error(e) => error = Some(e),
            }
        }
        if let Some(e) = error {
            self.error = Some(format!("{}: {e}", l.path.display()));
            self.loading = None;
            return;
        }
        let Some(m) = latest else { return };
        let first = !l.got_first;
        l.got_first = true;
        let refit = first || !l.cam_touched;
        let path = l.path.clone();
        if first {
            self.hidden.clear();
        }
        self.hidden.resize(m.num_bodies, false);
        self.renderer.lock().unwrap().set_model(Some(m.clone()), self.hidden.clone());
        self.cam.scene_radius = m.radius();
        if first {
            self.cam.rot = rot_from_dir(Vec3::new(1.0, -1.0, 0.8), Vec3::Z);
            self.hover = None;
            self.clear_selection();
            let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
            ctx.send_viewport_cmd(egui::ViewportCommand::Title(format!("{name} — StepDaddy")));
            self.path = Some(path);
        }
        if refit {
            self.fit_pending = Some(false);
        }
        if m.complete {
            self.loading = None;
        }
        self.model = Some(m);
    }

    fn orient_to(&mut self, pick: &Pick) {
        let (Some(m), Some(fid)) = (&self.model, pick.face) else { return };
        let face = &m.faces[fid as usize];
        let (mut n, target) = if face.planar { (face.normal, face.centroid) } else { (pick.normal, pick.p) };
        if n.dot(self.cam.back()) < 0.0 {
            n = -n;
        }
        // Prefer world Z (or Y for horizontal faces) as "up", like a CAD "normal to" command.
        let up = if n.z.abs() > 0.95 { Vec3::Y * n.z.signum() } else { Vec3::Z };
        self.cam.animate_to(rot_from_dir(n, up), target, self.cam.dist);
    }

    fn snap_to_dir(&mut self, dir: Vec3) {
        let up = if dir.z.abs() > 0.99 { Vec3::Y * dir.z.signum() } else { Vec3::Z };
        let target = self.model.as_ref().map_or(self.cam.target, |m| m.center());
        let rot = rot_from_dir(dir, up);
        let dist = self.cam.dist;
        self.cam.animate_to(rot, target, dist);
    }

    fn handle_input(&mut self, ctx: &egui::Context) {
        // Drag-and-drop a file onto the window.
        let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).collect());
        if let Some(p) = dropped.into_iter().next() {
            self.open(ctx, p);
        }
        let (open, fit, esc, measure, orient, select, edges) = ctx.input_mut(|i| {
            (
                i.consume_key(Modifiers::COMMAND, Key::O),
                i.consume_key(Modifiers::NONE, Key::F),
                i.consume_key(Modifiers::NONE, Key::Escape),
                i.consume_key(Modifiers::NONE, Key::M),
                i.consume_key(Modifiers::NONE, Key::N),
                i.consume_key(Modifiers::NONE, Key::S),
                i.consume_key(Modifiers::NONE, Key::E),
            )
        });
        if open {
            self.open_dialog(ctx);
        }
        if fit {
            self.fit_pending = Some(true);
        }
        if esc {
            self.clear_selection();
            self.tool = Tool::Measure;
        }
        if measure {
            self.tool = Tool::Measure;
        }
        if orient {
            self.tool = Tool::Orient;
        }
        if select {
            self.tool = Tool::Measure;
        }
        if edges {
            self.show_edges = !self.show_edges;
        }
    }

    fn toolbar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if ui.button("Open…").on_hover_text("Open a STEP file (Ctrl+O)").clicked() {
                self.open_dialog(ui.ctx());
            }
            ui.separator();
            ui.selectable_value(&mut self.tool, Tool::Measure, "Measure").on_hover_text(
                "Click a vertex, edge or face to see its size; click a second one to measure between them (M).\nCtrl+click a face to pick a free point on it. Right-click or Esc clears.",
            );
            ui.selectable_value(&mut self.tool, Tool::Orient, "Normal to face")
                .on_hover_text("Click a face to look straight at it (N). Double-click works in any mode.");
            ui.separator();
            if ui.button("Fit").on_hover_text("Zoom to fit (F)").clicked() {
                self.fit_pending = Some(true);
            }
            ui.checkbox(&mut self.show_edges, "Edges").on_hover_text("Toggle edge lines (E)");
            ui.checkbox(&mut self.cam.ortho, "Orthographic");
            ui.separator();
            let n_hidden = self.hidden.iter().filter(|h| **h).count();
            let label = if n_hidden > 0 { format!("Show all ({n_hidden} hidden)") } else { "Show all".to_string() };
            if ui
                .add_enabled(n_hidden > 0, egui::Button::new(label))
                .on_hover_text("Show all hidden bodies. Right-click a body to hide it.")
                .clicked()
            {
                self.apply_body_action(BodyAction::ShowAll);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.weak("Left-drag rotate · right/middle-drag pan · wheel zoom · double-click face = look at it");
            });
        });
    }

    fn status(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if let Some(l) = &self.loading {
                ui.spinner();
                match &self.model {
                    Some(m) if l.got_first && m.total_faces > 0 => {
                        ui.label(format!("Meshing… {} / {} faces", m.faces.len() + m.failed_faces, m.total_faces));
                    }
                    _ => {
                        ui.label(format!("Reading {} …", l.path.display()));
                    }
                }
            } else if let Some(e) = &self.error {
                ui.colored_label(Color32::from_rgb(255, 110, 100), e);
            } else if let Some(m) = &self.model {
                let size = m.bmax - m.bmin;
                if let Some(p) = &self.path {
                    ui.label(p.display().to_string());
                    ui.separator();
                }
                ui.label(format!("Size {:.2} × {:.2} × {:.2} mm", size.x, size.y, size.z));
                ui.separator();
                let bodies = if m.num_bodies == 1 { "1 body".to_string() } else { format!("{} bodies", m.num_bodies) };
                ui.label(format!("{bodies} · {} faces · {} triangles", m.faces.len(), m.tris.len()));
                if m.failed_faces > 0 {
                    ui.separator();
                    ui.colored_label(
                        Color32::from_rgb(255, 190, 80),
                        format!("{} faces could not be shown", m.failed_faces),
                    );
                }
            } else {
                ui.label("No file loaded");
            }

        });
    }

    fn viewport(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let rect = ui.available_rect_before_wrap();
        let resp = ui.allocate_rect(rect, Sense::click_and_drag());
        // Reserve the 3D paint slot now so the view cube and overlays draw on top of it.
        let painter = ui.painter_at(rect);
        let gl_slot = painter.add(egui::Shape::Noop);

        if let Some(animate) = self.fit_pending.take() {
            if let Some(m) = &self.model {
                self.cam.fit(m.bmin, m.bmax, rect.aspect_ratio(), animate);
            }
        }
        if self.cam.update(ctx.input(|i| i.stable_dt).min(0.05)) {
            ctx.request_repaint();
        }

        // View cube (added after the viewport so it wins hit-testing).
        let cube_rect = Rect::from_min_size(Pos2::new(rect.right() - 140.0, rect.top() + 12.0), Vec2::splat(120.0));
        let (cube_resp, cube_click) = viewcube::show(ui, cube_rect, self.cam.rot);
        if let Some(dir) = cube_click {
            self.snap_to_dir(dir);
        }
        let home_rect = Rect::from_min_size(cube_rect.left_bottom() + Vec2::new(0.0, 4.0), Vec2::new(120.0, 22.0));
        if ui.put(home_rect, egui::Button::new("Isometric")).clicked() {
            self.snap_to_dir(Vec3::new(1.0, -1.0, 1.0));
        }

        let model = self.model.clone();
        let vp = self.cam.view_proj(rect);

        // Camera navigation.
        let shift = ctx.input(|i| i.modifiers.shift);
        if resp.drag_started() {
            let origin = ctx.input(|i| i.pointer.press_origin()).unwrap_or(rect.center());
            self.pivot = model
                .as_ref()
                .and_then(|m| pick::raycast(m, self.cam.ray(rect, origin).0, self.cam.ray(rect, origin).1, &self.hidden).map(|(t, _)| {
                    let (o, d) = self.cam.ray(rect, origin);
                    o + d * t
                }))
                .unwrap_or(self.cam.target);
        }
        let delta = resp.drag_delta();
        if delta == Vec2::ZERO {
            // no movement: don't interrupt view animations
        } else if resp.dragged_by(PointerButton::Primary) && !shift {
            self.cam.orbit(delta.x, delta.y, self.pivot);
        } else if resp.dragged_by(PointerButton::Secondary)
            || resp.dragged_by(PointerButton::Middle)
            || (resp.dragged_by(PointerButton::Primary) && shift)
        {
            self.cam.pan(rect, delta.x, delta.y);
        }
        if resp.hovered() {
            let (scroll, zoom) = ctx.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
            if scroll != 0.0 || zoom != 1.0 {
                let cursor = resp.hover_pos().unwrap_or(rect.center());
                self.cam.zoom(rect, cursor, (-scroll * 0.0015).exp() / zoom);
            }
        }

        let interacted = resp.dragged() || cube_click.is_some() || (resp.hovered() && ctx.input(|i| i.smooth_scroll_delta.y != 0.0 || i.zoom_delta() != 1.0));
        if interacted {
            if let Some(l) = &mut self.loading {
                l.cam_touched = true;
            }
        }

        // Hover picking.
        self.hover = None;
        let dragging = resp.dragged();
        if let (Some(m), Some(pos), false, false) = (&model, resp.hover_pos(), dragging, cube_resp.hovered()) {
            let snap = self.tool == Tool::Measure;
            self.hover = pick::pick(&self.hidden, m, &self.cam, rect, &vp, pos, snap, snap);
            if self.hover.is_some_and(|h| h.snap == Snap::Face && h.face.is_none()) {
                self.hover = None;
            }
        }
        let ctrl = ctx.input(|i| i.modifiers.command);
        let hover_entity = self.hover.and_then(|h| match h.snap {
            Snap::Vertex => Some(Entity::Point(h.p)),
            Snap::Center(e) => Some(Entity::Center(e)),
            Snap::Edge(e) => Some(Entity::Edge(e)),
            Snap::Face if ctrl => Some(Entity::Point(h.p)),
            Snap::Face => h.face.map(Entity::Face),
        });
        if self.tool == Tool::Measure && resp.hovered() && hover_entity.is_some() {
            ctx.set_cursor_icon(egui::CursorIcon::PointingHand);
        }

        // Clicks.
        if resp.double_clicked() && self.tool == Tool::Orient {
            // single click already oriented
        } else if resp.double_clicked() && matches!(hover_entity, Some(Entity::Face(_))) {
            if let Some(h) = self.hover {
                self.orient_to(&h);
            }
        } else if resp.clicked() {
            match (self.tool, self.hover, hover_entity) {
                (Tool::Measure, Some(h), Some(e)) => {
                    if let Some(i) = self.sel.iter().position(|(x, _)| *x == e) {
                        self.sel.remove(i); // click again to deselect
                    } else {
                        if self.sel.len() >= 2 {
                            self.sel.clear();
                        }
                        self.sel.push((e, h));
                    }
                    self.update_measurement();
                }
                (Tool::Measure, _, None) => self.clear_selection(),
                (Tool::Orient, Some(h), _) => self.orient_to(&h),
                _ => {}
            }
        }

        // Right-click context menu on bodies.
        if resp.secondary_clicked() {
            self.ctx_body = model.as_ref().and_then(|m| {
                let h = self.hover?;
                match (h.face, h.snap) {
                    (Some(f), _) => Some(m.face_body[f as usize]),
                    (None, Snap::Edge(e)) => Some(m.edge_body[e]),
                    _ => None,
                }
            });
        }
        let any_hidden = self.hidden.iter().any(|h| *h);
        let mut action = None;
        let ctx_body = self.ctx_body;
        let n_bodies = model.as_ref().map_or(0, |m| m.num_bodies);
        resp.context_menu(|ui| {
            if let Some(b) = ctx_body {
                ui.weak(format!("Body {} of {n_bodies}", b + 1));
                ui.separator();
                if ui.button("Hide body").clicked() {
                    action = Some(BodyAction::Hide(b));
                    ui.close();
                }
                if ui.add_enabled(n_bodies > 1, egui::Button::new("Hide all other bodies")).clicked() {
                    action = Some(BodyAction::Isolate(b));
                    ui.close();
                }
                ui.separator();
            }
            if ui.add_enabled(any_hidden, egui::Button::new("Show all bodies")).clicked() {
                action = Some(BodyAction::ShowAll);
                ui.close();
            }
        });
        if let Some(a) = action {
            self.apply_body_action(a);
        }

        // 3D paint callback.
        let sel_faces: Vec<f32> = self
            .sel
            .iter()
            .filter_map(|(e, _)| if let Entity::Face(f) = e { Some(*f as f32) } else { None })
            .collect();
        let hover_face = match hover_entity {
            Some(Entity::Face(f)) => f as f32,
            _ if self.tool == Tool::Orient => self.hover.and_then(|h| h.face).map_or(-1.0, |f| f as f32),
            _ => -1.0,
        };
        let u = Uniforms {
            mvp: self.cam.view_proj(rect),
            view: self.cam.view(),
            hover_face,
            sel_face: sel_faces.first().copied().unwrap_or(-1.0),
            sel_face2: sel_faces.get(1).copied().unwrap_or(-1.0),
            show_edges: self.show_edges,
            bg: BG,
        };
        let renderer = self.renderer.clone();
        let cb = egui::PaintCallback {
            rect,
            callback: Arc::new(eframe::egui_glow::CallbackFn::new(move |_info, painter| {
                renderer.lock().unwrap().paint(painter.gl(), &u);
            })),
        };
        painter.set(gl_slot, cb);

        // Overlays.
        let vp = self.cam.view_proj(rect);
        let proj = |p: Vec3| self.cam.project(rect, &vp, p).map(|x| x.0);
        let sel_color = Color32::from_rgb(255, 145, 45);
        let hover_color = Color32::from_rgb(90, 170, 255);
        let accent = Color32::from_rgb(255, 210, 60);
        let point_marker = |p: Vec3, color: Color32| {
            if let Some(s) = proj(p) {
                painter.circle_filled(s, 5.0, color);
                painter.circle_stroke(s, 5.5, Stroke::new(1.5, Color32::from_black_alpha(200)));
            }
        };
        if let Some(m) = &model {
            let draw_entity = |e: &Entity, color: Color32| match *e {
                Entity::Edge(ei) => {
                    let pts: Vec<Pos2> = m.edges[ei].points.iter().filter_map(|p| proj(*p)).collect();
                    painter.add(egui::Shape::line(pts, Stroke::new(3.5, color)));
                }
                Entity::Point(p) => point_marker(p, color),
                Entity::Center(ei) => {
                    if let Some((c, _, _)) = m.edges[ei].circle {
                        // faint circle + crosshair at the center
                        let pts: Vec<Pos2> = m.edges[ei].points.iter().filter_map(|p| proj(*p)).collect();
                        painter.add(egui::Shape::dashed_line(&pts, Stroke::new(1.5, color), 5.0, 4.0));
                        if let Some(s) = proj(c) {
                            let k = 8.0;
                            let st = Stroke::new(2.0, color);
                            painter.line_segment([s - Vec2::new(k, 0.0), s + Vec2::new(k, 0.0)], st);
                            painter.line_segment([s - Vec2::new(0.0, k), s + Vec2::new(0.0, k)], st);
                            painter.circle_stroke(s, 4.0, st);
                        }
                    }
                }
                Entity::Face(_) => {} // shaded by the renderer
            };
            for (e, _) in &self.sel {
                draw_entity(e, sel_color);
            }
            if self.tool == Tool::Measure {
                if let Some(e) = &hover_entity {
                    if !self.sel.iter().any(|(x, _)| x == e) {
                        draw_entity(e, hover_color);
                    }
                    // Hint: hovering a circular edge shows where its center snap is.
                    if let Entity::Edge(ei) = *e {
                        if let Some((c, _, _)) = m.edges[ei].circle {
                            if let Some(s) = proj(c) {
                                let st = Stroke::new(1.5, hover_color.gamma_multiply(0.8));
                                let k = 6.0;
                                painter.line_segment([s - Vec2::new(k, 0.0), s + Vec2::new(k, 0.0)], st);
                                painter.line_segment([s - Vec2::new(0.0, k), s + Vec2::new(0.0, k)], st);
                            }
                        }
                    }
                }
            }
        }
        if let Some((a, b)) = self.measurement.as_ref().and_then(|m| m.span) {
            if let (Some(sa), Some(sb)) = (proj(a), proj(b)) {
                painter.line_segment([sa, sb], Stroke::new(2.0, accent));
                for s in [sa, sb] {
                    painter.circle_filled(s, 3.0, accent);
                }
                let text = format!("{:.3} mm", a.distance(b));
                let galley = painter.layout_no_wrap(text, FontId::proportional(15.0), Color32::BLACK);
                let mid = sa + (sb - sa) * 0.5 - Vec2::new(0.0, 16.0);
                let r = Rect::from_center_size(mid, galley.size() + Vec2::new(12.0, 6.0));
                painter.rect_filled(r, 4.0, accent);
                painter.galley(r.center() - galley.size() * 0.5, galley, Color32::BLACK);
            }
        }

        viewcube::triad(&painter, rect.left_bottom() + Vec2::new(46.0, -46.0), self.cam.rot);

        if model.is_none() {
            let msg = if self.loading.is_some() {
                "Loading and tessellating…"
            } else {
                "Open a STEP file (Ctrl+O) or drop one here"
            };
            painter.text(rect.center(), Align2::CENTER_CENTER, msg, FontId::proportional(20.0), Color32::from_gray(170));
        }
        if let Some(e) = &self.renderer.lock().unwrap().error {
            painter.text(rect.center(), Align2::CENTER_CENTER, format!("OpenGL error: {e}"), FontId::proportional(14.0), Color32::RED);
        }

        self.info_panel(&ctx, rect);
    }

    fn apply_body_action(&mut self, a: BodyAction) {
        let Some(m) = self.model.clone() else { return };
        match a {
            BodyAction::Hide(b) => {
                if let Some(h) = self.hidden.get_mut(b as usize) {
                    *h = true;
                }
            }
            BodyAction::Isolate(b) => {
                for (i, h) in self.hidden.iter_mut().enumerate() {
                    *h = i != b as usize;
                }
            }
            BodyAction::ShowAll => self.hidden.iter_mut().for_each(|h| *h = false),
        }
        // Drop selections that are now invisible.
        let hidden = self.hidden.clone();
        self.sel.retain(|(e, _)| match *e {
            Entity::Face(f) => !pick::is_hidden(&hidden, m.face_body[f as usize]),
            Entity::Edge(i) => !pick::is_hidden(&hidden, m.edge_body[i]),
            Entity::Point(_) => true,
            Entity::Center(i) => !pick::is_hidden(&hidden, m.edge_body[i]),
        });
        self.update_measurement();
        if self.sel.is_empty() {
            self.measurement = None;
        }
        self.renderer.lock().unwrap().set_model(Some(m), self.hidden.clone());
    }

    fn clear_selection(&mut self) {
        self.sel.clear();
        self.measurement = None;
    }

    fn update_measurement(&mut self) {
        let Some(m) = &self.model else { return };
        self.measurement = match self.sel.as_slice() {
            [(a, _)] => Some(measure::describe(m, a)),
            [(a, _), (b, _)] => Some(measure::compare(m, a, b)),
            _ => None,
        };
    }

    fn info_panel(&self, ctx: &egui::Context, rect: Rect) {
        if self.model.is_none() {
            return;
        }
        let (title, lines, hint): (String, Vec<(String, String)>, &str) = match (&self.measurement, self.tool) {
            (Some(m), _) => (
                m.title.clone(),
                m.lines.clone(),
                if self.sel.len() == 1 { "Click another vertex, edge or face to measure between them" } else { "" },
            ),
            (None, Tool::Measure) => ("Measure".into(), vec![], "Click a corner, circle center, edge or face (Ctrl+click: point on face)"),
            (None, Tool::Orient) => ("Normal to face".into(), vec![], "Click a face to look at it head-on"),
        };
        egui::Area::new(egui::Id::unique("stepdaddy-info"))
            .fixed_pos(rect.left_top() + Vec2::new(12.0, 12.0))
            .interactable(false)
            .show(ctx, |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    ui.strong(title);
                    if !lines.is_empty() {
                        egui::Grid::new("info_grid").num_columns(2).spacing([12.0, 2.0]).show(ui, |ui| {
                            for (k, v) in lines {
                                ui.weak(k);
                                ui.label(egui::RichText::new(v).monospace());
                                ui.end_row();
                            }
                        });
                    }
                    if !hint.is_empty() {
                        ui.weak(hint);
                    }
                });
            });
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll_loading(&ctx);
        self.handle_input(&ctx);
        egui::Panel::top("toolbar").show(ui, |ui| self.toolbar(ui));
        egui::Panel::bottom("status").show(ui, |ui| self.status(ui));
        egui::CentralPanel::no_frame().show(ui, |ui| self.viewport(ui));
    }
}

fn main() -> eframe::Result {
    // Headless diagnostics: stepdaddy --check file.step [...]
    let args: Vec<_> = std::env::args_os().collect();
    if args.get(1).is_some_and(|a| a == "--mesh") {
        if let Some(p) = args.get(2) {
            let per_face = args.get(3).filter(|a| *a == "--per-face").and(args.get(4));
            model::worker_main(Path::new(p), per_face.and_then(|s| s.to_str()));
        }
        return Ok(());
    }
    if args.get(1).is_some_and(|a| a == "--check") {
        for p in &args[2..] {
            let t = std::time::Instant::now();
            let (tx, rx) = channel();
            let _h = model::load_async(Path::new(p), tx, || {});
            let mut last = None;
            let mut first_at = None;
            while let Ok(ev) = rx.recv() {
                match ev {
                    model::LoadEvent::Update(m) => {
                        first_at.get_or_insert(t.elapsed().as_secs_f32());
                        let done = m.complete;
                        last = Some(m);
                        if done {
                            break;
                        }
                    }
                    model::LoadEvent::Error(e) => {
                        println!("FAIL {p:?}: {e}");
                        break;
                    }
                }
            }
            if let Some(m) = last {
                let circles = m.edges.iter().filter(|e| e.circle.is_some()).count();
                let s = m.bmax - m.bmin;
                println!(
                    "OK   {:?}: {} bodies, {}/{} faces, {} tris, {} edges ({} circular), size {:.2}x{:.2}x{:.2}, failed {}, first view {:.2}s, done {:.2}s",
                    p, m.num_bodies, m.faces.len(), m.total_faces, m.tris.len(), m.edges.len(), circles, s.x, s.y, s.z,
                    m.failed_faces, first_at.unwrap_or(0.0), t.elapsed().as_secs_f32()
                );
            }
        }
        return Ok(());
    }
    let path = std::env::args_os().nth(1).map(PathBuf::from).filter(|p| Path::new(p).exists());
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("StepDaddy")
            .with_inner_size([1280.0, 820.0])
            .with_drag_and_drop(true)
            .with_icon(eframe::icon_data::from_png_bytes(include_bytes!("../assets/icon.png")).unwrap_or_default()),
        depth_buffer: 24,
        multisampling: 4,
        ..Default::default()
    };
    eframe::run_native("StepDaddy", options, Box::new(move |cc| Ok(Box::new(App::new(cc, path)))))
}
