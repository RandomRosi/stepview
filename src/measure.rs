//! Entity-based measuring: points (vertices), edges and faces.

use crate::model::Model;
use glam::Vec3;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Entity {
    Point(Vec3),
    /// Center of circular edge `.0`.
    Center(usize),
    Edge(usize),
    Face(u32),
}

pub struct Measurement {
    pub title: String,
    pub lines: Vec<(String, String)>,
    /// Closest points between the two entities (for drawing the dimension line).
    pub span: Option<(Vec3, Vec3)>,
}

fn v(p: Vec3) -> String {
    format!("{:.3}, {:.3}, {:.3}", p.x, p.y, p.z)
}
fn mm(d: f32) -> String {
    format!("{d:.3} mm")
}

pub fn name(m: &Model, e: &Entity) -> &'static str {
    match e {
        Entity::Point(_) => "Point",
        Entity::Center(_) => "Circle center",
        Entity::Edge(i) if m.edges[*i].circle.is_some() => "Circular edge",
        Entity::Edge(_) => "Edge",
        Entity::Face(f) if m.faces[*f as usize].planar => "Planar face",
        Entity::Face(_) => "Curved face",
    }
}

/// Properties of a single entity.
pub fn describe(m: &Model, e: &Entity) -> Measurement {
    let mut lines = vec![];
    match *e {
        Entity::Point(p) => lines.push(("Position".into(), v(p))),
        Entity::Center(i) => {
            if let Some((c, r, axis)) = m.edges[i].circle {
                lines.push(("Position".into(), v(c)));
                lines.push(("Circle".into(), format!("Ø {:.3} mm", r * 2.0)));
                lines.push(("Axis".into(), v(axis)));
            }
        }
        Entity::Edge(i) => {
            let e = &m.edges[i];
            if let Some((c, r, axis)) = e.circle {
                lines.push(("Diameter".into(), format!("Ø {:.3} mm", r * 2.0)));
                lines.push(("Radius".into(), mm(r)));
                lines.push(("Center".into(), v(c)));
                lines.push(("Axis".into(), v(axis)));
            }
            lines.push(("Length".into(), mm(e.length)));
            if e.circle.is_none() && e.points.len() == 2 {
                let d = e.points[1] - e.points[0];
                lines.push(("ΔX ΔY ΔZ".into(), format!("{:.3}, {:.3}, {:.3}", d.x.abs(), d.y.abs(), d.z.abs())));
            }
        }
        Entity::Face(f) => {
            let f = &m.faces[f as usize];
            lines.push(("Area".into(), format!("{:.3} mm²", f.area)));
            if f.planar {
                lines.push(("Normal".into(), v(f.normal)));
            }
            let s = f.bmax - f.bmin;
            lines.push(("Extent".into(), format!("{:.3} × {:.3} × {:.3}", s.x, s.y, s.z)));
        }
    }
    Measurement { title: name(m, e).into(), lines, span: None }
}

fn center_of(m: &Model, edge: usize) -> Vec3 {
    m.edges[edge].circle.map_or(m.edges[edge].points[0], |c| c.0)
}

// --- closest-point primitives (Ericson, Real-Time Collision Detection) ----------------------

fn closest_on_seg(p: Vec3, a: Vec3, b: Vec3) -> Vec3 {
    let ab = b - a;
    let l = ab.length_squared();
    if l < 1e-20 {
        return a;
    }
    a + ab * ((p - a).dot(ab) / l).clamp(0.0, 1.0)
}

fn closest_on_tri(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let denom = 1.0 / (va + vb + vc);
    a + ab * (vb * denom) + ac * (vc * denom)
}

fn closest_seg_seg(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> (Vec3, Vec3) {
    let (d1, d2, r) = (q1 - p1, q2 - p2, p1 - p2);
    let (a, e, f) = (d1.length_squared(), d2.length_squared(), d2.dot(r));
    let (s, t);
    if a <= 1e-20 && e <= 1e-20 {
        return (p1, p2);
    }
    if a <= 1e-20 {
        s = 0.0;
        t = (f / e).clamp(0.0, 1.0);
    } else {
        let c = d1.dot(r);
        if e <= 1e-20 {
            t = 0.0;
            s = (-c / a).clamp(0.0, 1.0);
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            let mut s0 = if denom > 1e-20 { ((b * f - c * e) / denom).clamp(0.0, 1.0) } else { 0.0 };
            let mut t0 = (b * s0 + f) / e;
            if t0 < 0.0 {
                t0 = 0.0;
                s0 = (-c / a).clamp(0.0, 1.0);
            } else if t0 > 1.0 {
                t0 = 1.0;
                s0 = ((b - c) / a).clamp(0.0, 1.0);
            }
            s = s0;
            t = t0;
        }
    }
    (p1 + d1 * s, p2 + d2 * t)
}

// --- entity geometry --------------------------------------------------------------------

struct Geo {
    points: Vec<Vec3>,
    segs: Vec<[Vec3; 2]>,
    tris: Vec<[Vec3; 3]>,
}

fn geo(m: &Model, e: &Entity) -> Geo {
    match *e {
        Entity::Point(p) => Geo { points: vec![p], segs: vec![], tris: vec![] },
        Entity::Center(i) => Geo { points: vec![center_of(m, i)], segs: vec![], tris: vec![] },
        Entity::Edge(i) => {
            let pts = &m.edges[i].points;
            Geo { points: pts.clone(), segs: pts.windows(2).map(|w| [w[0], w[1]]).collect(), tris: vec![] }
        }
        Entity::Face(f) => {
            let tris: Vec<[Vec3; 3]> = m.tris[m.faces[f as usize].tris.clone()].to_vec();
            let points = tris.iter().flatten().copied().collect();
            let segs = tris.iter().flat_map(|t| [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]]).collect();
            Geo { points, segs, tris }
        }
    }
}

/// Closest points between two entities (approximate on tessellated geometry).
fn min_dist(a: &Geo, b: &Geo) -> (Vec3, Vec3) {
    let mut best = (f32::MAX, Vec3::ZERO, Vec3::ZERO);
    let mut consider = |p: Vec3, q: Vec3| {
        let d = p.distance_squared(q);
        if d < best.0 {
            best = (d, p, q);
        }
    };
    // points of one against every primitive of the other
    let mut point_vs = |p: Vec3, g: &Geo, flip: bool| {
        let mut f = |q: Vec3| if flip { consider(q, p) } else { consider(p, q) };
        g.points.iter().for_each(|&q| f(q));
        g.segs.iter().for_each(|s| f(closest_on_seg(p, s[0], s[1])));
        g.tris.iter().for_each(|t| f(closest_on_tri(p, t[0], t[1], t[2])));
    };
    for &p in &a.points {
        point_vs(p, b, false);
    }
    for &q in &b.points {
        point_vs(q, a, true);
    }
    // segment pairs, unless that would be very expensive
    if a.segs.len().saturating_mul(b.segs.len()) <= 3_000_000 {
        for s in &a.segs {
            for t in &b.segs {
                let (p, q) = closest_seg_seg(s[0], s[1], t[0], t[1]);
                consider(p, q);
            }
        }
    }
    (best.1, best.2)
}

/// Relationship between two entities.
pub fn compare(m: &Model, ea: &Entity, eb: &Entity) -> Measurement {
    let mut lines: Vec<(String, String)> = vec![];
    let (pa, pb) = min_dist(&geo(m, ea), &geo(m, eb));
    let mut span = Some((pa, pb));

    let plane = |e: &Entity| match *e {
        Entity::Face(f) if m.faces[f as usize].planar => Some((m.faces[f as usize].centroid, m.faces[f as usize].normal)),
        _ => None,
    };
    let circle = |e: &Entity| match *e {
        Entity::Edge(i) => m.edges[i].circle,
        _ => None,
    };
    let point = |e: &Entity| match *e {
        Entity::Point(p) => Some(p),
        Entity::Center(i) => Some(center_of(m, i)),
        _ => None,
    };
    let line_dir = |e: &Entity| match *e {
        Entity::Edge(i) if m.edges[i].circle.is_none() => {
            let p = &m.edges[i].points;
            let d = (p[p.len() - 1] - p[0]).normalize_or_zero();
            // straight only
            let straight = p.iter().all(|q| (closest_on_seg(*q, p[0], p[p.len() - 1]) - *q).length() < 1e-3);
            (straight && d != Vec3::ZERO).then_some((p[0], d))
        }
        _ => None,
    };

    // Specific, exact relationships first.
    if let (Some((ca, na)), Some((cb, nb))) = (plane(ea), plane(eb)) {
        let cos = na.dot(nb).abs().min(1.0);
        if cos > 0.9999 {
            let gap = (cb - ca).dot(na).abs();
            lines.push(("Face gap".into(), format!("{} (parallel)", mm(gap))));
            let foot = cb - na * (cb - ca).dot(na);
            span = Some((foot, cb));
        } else {
            lines.push(("Angle".into(), format!("{:.2}°", cos.acos().to_degrees())));
        }
    }
    for (x, y) in [(ea, eb), (eb, ea)] {
        if let (Some(p), Some((c, n))) = (point(x), plane(y)) {
            let d = (p - c).dot(n);
            lines.push(("To plane".into(), mm(d.abs())));
            span = Some((p, p - n * d));
        }
        if let (Some((cc, r, axis)), Some((c, n))) = (circle(x), plane(y)) {
            if axis.dot(n).abs() > 0.9999 {
                let d = (cc - c).dot(n);
                lines.push(("Center to plane".into(), mm(d.abs())));
                span = Some((cc, cc - n * d));
            }
            let _ = r;
        }
        if let (Some(p), Some((cc, _, _))) = (point(x), circle(y)) {
            lines.push(("To center".into(), mm(p.distance(cc))));
            span = Some((p, cc));
        }
    }
    if let (Some((c1, r1, _)), Some((c2, r2, _))) = (circle(ea), circle(eb)) {
        lines.push(("Center to center".into(), mm(c1.distance(c2))));
        let d = c2 - c1;
        lines.push(("ΔX ΔY ΔZ".into(), format!("{:.3}, {:.3}, {:.3}", d.x.abs(), d.y.abs(), d.z.abs())));
        lines.push(("Diameters".into(), format!("Ø {:.3} / Ø {:.3}", r1 * 2.0, r2 * 2.0)));
        span = Some((c1, c2));
    }
    if let (Some((p1, d1)), Some((p2, d2))) = (line_dir(ea), line_dir(eb)) {
        let cos = d1.dot(d2).abs().min(1.0);
        if cos > 0.9999 {
            let w = p2 - p1;
            let dist = (w - d1 * w.dot(d1)).length();
            lines.push(("Line distance".into(), format!("{} (parallel)", mm(dist))));
        } else {
            lines.push(("Angle".into(), format!("{:.2}°", cos.acos().to_degrees())));
        }
    }
    if let (Some(a), Some(b)) = (point(ea), point(eb)) {
        let d = b - a;
        lines.push(("Distance".into(), mm(d.length())));
        lines.push(("ΔX".into(), mm(d.x.abs())));
        lines.push(("ΔY".into(), mm(d.y.abs())));
        lines.push(("ΔZ".into(), mm(d.z.abs())));
        span = Some((a, b));
    } else {
        lines.push(("Min distance".into(), mm(pa.distance(pb))));
    }

    Measurement { title: format!("{} ↔ {}", name(m, ea), name(m, eb)), lines, span }
}
