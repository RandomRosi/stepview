use eframe::egui::{Pos2, Rect};
use glam::{Mat3, Mat4, Quat, Vec3, Vec4Swizzles};

const FOV_Y: f32 = 30.0 * std::f32::consts::PI / 180.0;

#[derive(Clone, Copy)]
struct Pose {
    rot: Quat,
    target: Vec3,
    dist: f32,
}

struct Anim {
    from: Pose,
    to: Pose,
    t: f32,
}

pub struct Camera {
    /// Camera-to-world rotation. Camera looks along local -Z, up is local +Y.
    pub rot: Quat,
    pub target: Vec3,
    pub dist: f32,
    pub ortho: bool,
    /// Radius of the scene, used for clip planes.
    pub scene_radius: f32,
    anim: Option<Anim>,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            rot: rot_from_dir(Vec3::new(1.0, -1.0, 1.0), Vec3::Z),
            target: Vec3::ZERO,
            dist: 100.0,
            ortho: true,
            scene_radius: 50.0,
            anim: None,
        }
    }
}

/// Rotation for a camera that sits along `back` from the target (looking along -back).
pub fn rot_from_dir(back: Vec3, up_hint: Vec3) -> Quat {
    let back = back.normalize();
    let mut up_hint = up_hint;
    if back.cross(up_hint).length_squared() < 1e-6 {
        up_hint = if back.z.abs() > 0.9 { Vec3::Y } else { Vec3::Z };
    }
    let right = up_hint.cross(back).normalize();
    let up = back.cross(right);
    Quat::from_mat3(&Mat3::from_cols(right, up, back)).normalize()
}

impl Camera {
    pub fn right(&self) -> Vec3 {
        self.rot * Vec3::X
    }
    pub fn up(&self) -> Vec3 {
        self.rot * Vec3::Y
    }
    /// Unit vector from target towards the eye.
    pub fn back(&self) -> Vec3 {
        self.rot * Vec3::Z
    }
    pub fn eye(&self) -> Vec3 {
        self.target + self.back() * self.dist
    }
    pub fn half_height(&self) -> f32 {
        self.dist * (FOV_Y * 0.5).tan()
    }

    pub fn view(&self) -> Mat4 {
        Mat4::from_rotation_translation(self.rot, self.eye()).inverse()
    }

    pub fn proj(&self, aspect: f32) -> Mat4 {
        let r = self.scene_radius.max(1e-3);
        if self.ortho {
            let hh = self.half_height();
            let hw = hh * aspect;
            let span = r * 4.0 + self.dist;
            Mat4::orthographic_rh_gl(-hw, hw, -hh, hh, self.dist - span, self.dist + span)
        } else {
            let near = (self.dist - r * 2.0).max(self.dist * 0.01).max(r * 1e-4);
            let far = self.dist + r * 3.0;
            Mat4::perspective_rh_gl(FOV_Y, aspect, near, far)
        }
    }

    pub fn view_proj(&self, rect: Rect) -> Mat4 {
        self.proj(rect.aspect_ratio().max(1e-3)) * self.view()
    }

    /// World -> screen. Returns (screen pos, ndc depth).
    pub fn project(&self, rect: Rect, vp: &Mat4, p: Vec3) -> Option<(Pos2, f32)> {
        let c = *vp * p.extend(1.0);
        if c.w <= 1e-9 {
            return None;
        }
        let n = c.xyz() / c.w;
        Some((
            Pos2::new(
                rect.left() + (n.x + 1.0) * 0.5 * rect.width(),
                rect.top() + (1.0 - n.y) * 0.5 * rect.height(),
            ),
            n.z,
        ))
    }

    /// Screen -> world ray (origin, unit direction).
    pub fn ray(&self, rect: Rect, pos: Pos2) -> (Vec3, Vec3) {
        let inv = self.view_proj(rect).inverse();
        let x = (pos.x - rect.left()) / rect.width() * 2.0 - 1.0;
        let y = 1.0 - (pos.y - rect.top()) / rect.height() * 2.0;
        let a = inv.project_point3(Vec3::new(x, y, -1.0));
        let b = inv.project_point3(Vec3::new(x, y, 1.0));
        (a, (b - a).normalize())
    }

    /// World units per screen pixel at the target plane.
    pub fn units_per_px(&self, rect: Rect) -> f32 {
        2.0 * self.half_height() / rect.height().max(1.0)
    }

    pub fn orbit(&mut self, dx: f32, dy: f32, pivot: Vec3) {
        self.anim = None;
        let q = Quat::from_axis_angle(Vec3::Z, -dx * 0.008);
        let q = Quat::from_axis_angle(q * self.right(), -dy * 0.008) * q;
        self.rot = (q * self.rot).normalize();
        self.target = pivot + q * (self.target - pivot);
    }

    pub fn pan(&mut self, rect: Rect, dx: f32, dy: f32) {
        self.anim = None;
        let upp = self.units_per_px(rect);
        self.target += (-self.right() * dx + self.up() * dy) * upp;
    }

    /// Zoom by `factor` (<1 zooms in), keeping the point under the cursor fixed.
    pub fn zoom(&mut self, rect: Rect, cursor: Pos2, factor: f32) {
        self.anim = None;
        let upp = self.units_per_px(rect);
        let c = rect.center();
        let under = self.target + self.right() * (cursor.x - c.x) * upp - self.up() * (cursor.y - c.y) * upp;
        let min = self.scene_radius * 1e-4;
        let max = self.scene_radius * 100.0;
        let new_dist = (self.dist * factor).clamp(min, max);
        let f = new_dist / self.dist;
        self.target = under + (self.target - under) * f;
        self.dist = new_dist;
    }

    pub fn animate_to(&mut self, rot: Quat, target: Vec3, dist: f32) {
        let from = Pose { rot: self.rot, target: self.target, dist: self.dist };
        // Take the short way round.
        let rot = if from.rot.dot(rot) < 0.0 { -rot } else { rot };
        self.anim = Some(Anim { from, to: Pose { rot, target, dist }, t: 0.0 });
    }

    pub fn fit(&mut self, bmin: Vec3, bmax: Vec3, aspect: f32, animate: bool) {
        let center = (bmin + bmax) * 0.5;
        let r = ((bmax - bmin).length() * 0.5).max(1e-3);
        self.scene_radius = r;
        let dist = r * 1.15 / (FOV_Y * 0.5).tan() / aspect.min(1.0);
        if animate {
            self.animate_to(self.rot, center, dist);
        } else {
            self.anim = None;
            self.target = center;
            self.dist = dist;
        }
    }

    /// Advance animation; returns true while animating.
    pub fn update(&mut self, dt: f32) -> bool {
        let Some(a) = &mut self.anim else { return false };
        a.t = (a.t + dt / 0.35).min(1.0);
        let s = a.t * a.t * (3.0 - 2.0 * a.t);
        self.rot = a.from.rot.slerp(a.to.rot, s).normalize();
        self.target = a.from.target.lerp(a.to.target, s);
        self.dist = a.from.dist + (a.to.dist - a.from.dist) * s;
        if a.t >= 1.0 {
            self.anim = None;
        }
        true
    }
}
