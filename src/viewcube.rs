//! Interactive navigation cube drawn with the egui painter.
//! Clicking a face, edge or corner region returns the view direction to snap to.

use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Sense, Shape, Stroke, Ui, Vec2};
use glam::{Quat, Vec3};

struct CubeFace {
    n: Vec3,
    u: Vec3,
    v: Vec3,
    label: &'static str,
}

const FACES: [CubeFace; 6] = [
    CubeFace { n: Vec3::Z, u: Vec3::X, v: Vec3::Y, label: "TOP" },
    CubeFace { n: Vec3::NEG_Z, u: Vec3::X, v: Vec3::NEG_Y, label: "BOTTOM" },
    CubeFace { n: Vec3::NEG_Y, u: Vec3::X, v: Vec3::Z, label: "FRONT" },
    CubeFace { n: Vec3::Y, u: Vec3::NEG_X, v: Vec3::Z, label: "BACK" },
    CubeFace { n: Vec3::X, u: Vec3::Y, v: Vec3::Z, label: "RIGHT" },
    CubeFace { n: Vec3::NEG_X, u: Vec3::NEG_Y, v: Vec3::Z, label: "LEFT" },
];

fn inside(poly: &[Pos2], p: Pos2) -> bool {
    let mut sign = 0.0f32;
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        let c = (b - a).x * (p - a).y - (b - a).y * (p - a).x;
        if c.abs() < 1e-6 {
            continue;
        }
        if sign == 0.0 {
            sign = c.signum();
        } else if c.signum() != sign {
            return false;
        }
    }
    true
}

/// Draws the cube in `rect`. Returns a view direction (from target to eye) if clicked.
pub fn show(ui: &mut Ui, rect: Rect, cam_rot: Quat) -> (egui::Response, Option<Vec3>) {
    let resp = ui.interact(rect, ui.scope_id().with("viewcube"), Sense::click_and_drag());
    let painter = ui.painter_at(rect.expand(4.0));
    let center = rect.center();
    let s = rect.width() * 0.27;
    let inv = cam_rot.inverse();
    let to_screen = |p: Vec3| {
        let v = inv * p;
        (center + Vec2::new(v.x, -v.y) * s, v.z)
    };
    let hover = resp.hover_pos();

    // Collect visible cells, back to front.
    let mut faces: Vec<(&CubeFace, f32)> = FACES.iter().map(|f| (f, (inv * f.n).z)).filter(|(_, z)| *z > 1e-3).collect();
    faces.sort_by(|a, b| a.1.total_cmp(&b.1));

    let bands = [(-1.0f32, -0.62f32, -1.0f32), (-0.62, 0.62, 0.0), (0.62, 1.0, 1.0)];
    let mut hovered: Option<(Vec<Pos2>, Vec3)> = None;
    let mut cells: Vec<(Vec<Pos2>, f32)> = vec![];
    for (f, facing) in &faces {
        for &(u0, u1, su) in &bands {
            for &(v0, v1, sv) in &bands {
                let quad: Vec<Pos2> = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
                    .iter()
                    .map(|&(a, b)| to_screen(f.n + f.u * a + f.v * b).0)
                    .collect();
                if let Some(h) = hover {
                    if inside(&quad, h) {
                        hovered = Some((quad.clone(), f.n + f.u * su + f.v * sv));
                    }
                }
                cells.push((quad, *facing));
            }
        }
    }

    let shade = |facing: f32| {
        let l = (150.0 + 80.0 * facing) as u8;
        Color32::from_rgb(l, l, (l as f32 * 1.04).min(255.0) as u8)
    };
    for (quad, facing) in &cells {
        painter.add(Shape::convex_polygon(quad.clone(), shade(*facing), Stroke::NONE));
    }
    if let Some((quad, _)) = &hovered {
        painter.add(Shape::convex_polygon(quad.clone(), Color32::from_rgb(80, 150, 255), Stroke::NONE));
    }
    // Outline each visible face and add its label.
    for (f, facing) in &faces {
        let outline: Vec<Pos2> = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
            .iter()
            .map(|&(a, b)| to_screen(f.n + f.u * a + f.v * b).0)
            .collect();
        painter.add(Shape::closed_line(outline, Stroke::new(1.2, Color32::from_gray(60))));
        if *facing > 0.3 {
            let alpha = ((facing - 0.3) / 0.4).clamp(0.0, 1.0);
            painter.text(
                to_screen(f.n).0,
                Align2::CENTER_CENTER,
                f.label,
                FontId::proportional(11.0),
                Color32::from_black_alpha((230.0 * alpha) as u8),
            );
        }
    }

    if hovered.is_some() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    let clicked = if resp.clicked() { hovered.map(|(_, d)| d.normalize()) } else { None };
    (resp, clicked)
}

/// Small XYZ axis triad.
pub fn triad(painter: &egui::Painter, origin: Pos2, cam_rot: Quat) {
    let inv = cam_rot.inverse();
    let mut axes = [
        (Vec3::X, Color32::from_rgb(230, 70, 70), "X"),
        (Vec3::Y, Color32::from_rgb(80, 200, 80), "Y"),
        (Vec3::Z, Color32::from_rgb(80, 130, 255), "Z"),
    ];
    axes.sort_by(|a, b| (inv * a.0).z.total_cmp(&(inv * b.0).z));
    for (axis, color, name) in axes {
        let v = inv * axis;
        let end = origin + Vec2::new(v.x, -v.y) * 26.0;
        painter.line_segment([origin, end], Stroke::new(2.0, color));
        painter.text(end + Vec2::new(v.x, -v.y) * 8.0, Align2::CENTER_CENTER, name, FontId::proportional(11.0), color);
    }
}
