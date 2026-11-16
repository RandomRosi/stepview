use crate::camera::Camera;
use crate::model::Model;
use eframe::egui::{Pos2, Rect};
use glam::{Mat4, Vec3};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Snap {
    Vertex,
    /// Center of circular edge `.0`.
    Center(usize),
    Edge(usize),
    Face,
}

#[derive(Clone, Copy, Debug)]
pub struct Pick {
    pub p: Vec3,
    /// Face under the cursor (also set for edge/vertex snaps when a face is hit).
    pub face: Option<u32>,
    /// Geometric normal of the hit triangle.
    pub normal: Vec3,
    pub snap: Snap,
}

fn ray_aabb(o: Vec3, inv: Vec3, lo: Vec3, hi: Vec3, tmax: f32) -> bool {
    let t1 = (lo - o) * inv;
    let t2 = (hi - o) * inv;
    let tmin_v = t1.min(t2).max_element();
    let tmax_v = t1.max(t2).min_element();
    tmax_v >= tmin_v.max(0.0) && tmin_v <= tmax
}

fn ray_tri(o: Vec3, d: Vec3, t: &[Vec3; 3]) -> Option<f32> {
    let e1 = t[1] - t[0];
    let e2 = t[2] - t[0];
    let p = d.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1e-12 {
        return None;
    }
    let inv = 1.0 / det;
    let s = o - t[0];
    let u = s.dot(p) * inv;
    if !(-1e-6..=1.0 + 1e-6).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = d.dot(q) * inv;
    if v < -1e-6 || u + v > 1.0 + 1e-6 {
        return None;
    }
    let t = e2.dot(q) * inv;
    (t > 0.0).then_some(t)
}

/// Returns (distance along ray, triangle index) of the closest hit.
/// `hidden[body]` = true skips that body.
pub fn raycast(m: &Model, o: Vec3, d: Vec3, hidden: &[bool]) -> Option<(f32, usize)> {
    let inv = Vec3::ONE / d;
    let pad = Vec3::splat(m.radius() * 1e-4);
    let mut best: Option<(f32, usize)> = None;
    for (fi, f) in m.faces.iter().enumerate() {
        if is_hidden(hidden, m.face_body[fi]) {
            continue;
        }
        let tmax = best.map_or(f32::MAX, |b| b.0);
        if !ray_aabb(o, inv, f.bmin - pad, f.bmax + pad, tmax) {
            continue;
        }
        for i in f.tris.clone() {
            if let Some(t) = ray_tri(o, d, &m.tris[i]) {
                if best.is_none_or(|b| t < b.0) {
                    best = Some((t, i));
                }
            }
        }
    }
    best
}

pub fn is_hidden(hidden: &[bool], body: u32) -> bool {
    hidden.get(body as usize).copied().unwrap_or(false)
}

#[allow(clippy::too_many_arguments)]
pub fn pick(
    hidden: &[bool],
    m: &Model,
    cam: &Camera,
    rect: Rect,
    vp: &Mat4,
    pos: Pos2,
    snap_vertices: bool,
    snap_edges: bool,
) -> Option<Pick> {
    let (o, d) = cam.ray(rect, pos);
    let hit = raycast(m, o, d, hidden);
    let tol = m.radius() * 0.01;
    let visible = |p: Vec3| hit.is_none_or(|(t, _)| (p - o).dot(d) <= t + tol);
    let face_pick = hit.map(|(t, i)| {
        let tri = &m.tris[i];
        Pick {
            p: o + d * t,
            face: Some(m.tri_face[i]),
            normal: (tri[1] - tri[0]).cross(tri[2] - tri[0]).normalize_or(Vec3::Z),
            snap: Snap::Face,
        }
    });
    let base = face_pick.unwrap_or(Pick { p: Vec3::ZERO, face: None, normal: Vec3::Z, snap: Snap::Face });

    if snap_vertices {
        // Corners (B-rep vertices) and circle centers; nearest on screen wins.
        let mut best: Option<(f32, Vec3, Snap)> = None;
        let consider = |p: Vec3, snap: Snap, best: &mut Option<(f32, Vec3, Snap)>| {
            if let Some((s, _)) = cam.project(rect, vp, p) {
                let dd = s.distance(pos);
                if dd < 10.0 && best.is_none_or(|b| dd < b.0) && visible(p) {
                    *best = Some((dd, p, snap));
                }
            }
        };
        for (vi, &v) in m.vertices.iter().enumerate() {
            if !is_hidden(hidden, m.vertex_body[vi]) {
                consider(v, Snap::Vertex, &mut best);
            }
        }
        for (ei, e) in m.edges.iter().enumerate() {
            if let Some((c, _, _)) = e.circle {
                if !is_hidden(hidden, m.edge_body[ei]) {
                    consider(c, Snap::Center(ei), &mut best);
                }
            }
        }
        if let Some((_, p, snap)) = best {
            return Some(Pick { p, snap, ..base });
        }
    }

    if snap_edges {
        let mut best: Option<(f32, Vec3, usize)> = None;
        for (ei, e) in m.edges.iter().enumerate() {
            if is_hidden(hidden, m.edge_body[ei]) {
                continue;
            }
            for w in e.points.windows(2) {
                let (Some((a, _)), Some((b, _))) = (cam.project(rect, vp, w[0]), cam.project(rect, vp, w[1])) else {
                    continue;
                };
                let ab = b - a;
                let len2 = ab.length_sq();
                let t = if len2 > 1e-9 { ((pos - a).dot(ab) / len2).clamp(0.0, 1.0) } else { 0.0 };
                let dd = (a + ab * t).distance(pos);
                if dd < 6.0 && best.is_none_or(|bb| dd < bb.0) {
                    let p = w[0].lerp(w[1], t);
                    if visible(p) {
                        best = Some((dd, p, ei));
                    }
                }
            }
        }
        if let Some((_, p, ei)) = best {
            return Some(Pick { p, snap: Snap::Edge(ei), ..base });
        }
    }

    face_pick
}
