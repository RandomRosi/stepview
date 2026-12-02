//! Trimmed-surface tessellation.
//!
//! truck's own mesher mishandles faces that wrap all the way around a periodic surface (full
//! cylinders, cones, revolved faces without a seam edge). It joins the boundary loops at the
//! wrong points in parameter space, so the mesh twists into an hourglass that cuts through the
//! part. This module does the job itself:
//!
//! 1. Map the boundary polylines (shared with the displayed edges, so faces stay watertight
//!    with each other) into (u, v) space, unwrapping periodic parameters by continuity.
//! 2. Loops that wrap around a period are cut at a seam line chosen so it misses all holes,
//!    and closed with seam segments (two wrapping loops) or a pole line (one wrapping loop
//!    ending at a cone apex or sphere pole).
//! 3. Run a constrained Delaunay triangulation on the boundary plus an interior grid sized by
//!    the surface's own tolerance-based parameter division, then keep the triangles inside the
//!    domain (even-odd rule) and evaluate them on the surface.
//!
//! Returns `None` when the face does not fit these cases; the caller then falls back to truck.

use spade::{ConstrainedDelaunayTriangulation, Point2 as SP2, Triangulation};
use truck_meshalgo::prelude::*;

type Cdt = ConstrainedDelaunayTriangulation<SP2<f64>>;

/// Hard cap on interior grid points per face, so a pathological surface cannot blow up memory.
const MAX_GRID: usize = 60_000;

#[derive(Clone, Copy)]
struct BPt {
    uv: [f64; 2],
    /// Exact 3D position for boundary points (keeps faces watertight along edges).
    p: Option<Point3>,
}

/// Tessellates one face. `loops` are closed 3D boundary loops (first point not repeated).
/// Output: triangles as 3 × (pos xyz, normal xyz).
pub fn tessellate<S: RobustMeshableSurface>(surface: &S, loops: &[Vec<Point3>], tol: f64) -> Option<Vec<f32>> {
    let periods = [surface.u_period(), surface.v_period()];
    dbg_msg(|| format!("face: periods {periods:?} range {:?} loops {:?}", surface.try_range_tuple(), loops.iter().map(|l| l.len()).collect::<Vec<_>>()));
    let mut closed: Vec<Vec<BPt>> = vec![];
    let mut wrapping: Vec<(usize, Vec<BPt>)> = vec![]; // (periodic axis, open polyline)
    for lp in loops {
        if lp.len() < 2 {
            continue;
        }
        let Some((pts, wrap)) = map_loop(surface, lp, periods, tol) else {
            dbg_msg(|| format!("map_loop failed ({} pts, periods {periods:?})", lp.len()));
            return None;
        };
        match wrap {
            None => closed.push(pts),
            Some(axis) => wrapping.push((axis, pts)),
        }
    }
    if closed.is_empty() && wrapping.is_empty() {
        return None;
    }

    let polys: Vec<Vec<BPt>> = if wrapping.is_empty() {
        align_closed(closed, periods)
    } else {
        let axis = wrapping[0].0;
        if wrapping.iter().any(|w| w.0 != axis) || wrapping.len() > 2 {
            return None;
        }
        let period = periods[axis]?;
        let c = choose_cut(&closed, axis, period);
        let mut cut: Vec<Vec<BPt>> = vec![];
        for (_, w) in wrapping {
            cut.push(cut_at(surface, w, axis, c, period)?);
        }
        // Shift the holes into [c, c + period).
        let mut polys = vec![];
        for mut h in closed {
            let mid = h.iter().map(|p| p.uv[axis]).sum::<f64>() / h.len() as f64;
            let k = ((mid - c) / period).floor();
            h.iter_mut().for_each(|p| p.uv[axis] -= k * period);
            polys.push(h);
        }
        let Some(cl) = close_wrapping(surface, cut, axis, c, period) else {
            dbg_msg(|| format!("close_wrapping failed (axis {axis}, period {period})"));
            return None;
        };
        polys.push(cl);
        polys
    };
    dbg_msg(|| format!("polys {:?}", polys.iter().map(|p| p.len()).collect::<Vec<_>>()));
    triangulate(surface, &polys, tol)
}

/// Maps a 3D loop into parameter space. Returns the open/closed polyline and, if it wraps
/// around a period, the axis it wraps along (the last point is then *not* the first one).
fn map_loop<S: RobustMeshableSurface>(surface: &S, lp: &[Point3], periods: [Option<f64>; 2], tol: f64) -> Option<(Vec<BPt>, Option<usize>)> {
    let max_off = (tol * 10.0).max(1e-2);
    let mut uvs: Vec<Option<[f64; 2]>> = Vec::with_capacity(lp.len() + 1);
    let mut prev: Option<(f64, f64)> = None;
    let mut first_ok = None;
    for &p in lp.iter().chain(std::iter::once(&lp[0])) {
        let found = surface
            .search_parameter(p, prev, 100)
            .or_else(|| surface.search_parameter(p, None, 100))
            .or_else(|| surface.search_nearest_parameter(p, prev, 100))
            .or_else(|| surface.search_nearest_parameter(p, None, 100));
        let Some((mut u, mut v)) = found else {
            uvs.push(None);
            continue;
        };
        if let Some((u0, v0)) = prev {
            if let Some(pu) = periods[0] {
                u = nearest_copy(u, u0, pu);
            }
            if let Some(pv) = periods[1] {
                v = nearest_copy(v, v0, pv);
            }
        }
        // A boundary point far off the surface means the inversion went wrong (or the file is
        // inconsistent); let the fallback handle this face.
        let off = surface.subs(u, v).distance(p);
        if off > max_off {
            dbg_msg(|| format!("boundary point {off:.4} off the surface"));
            return None;
        }
        if std::env::var_os("STEPDADDY_DEBUG").is_some() {
            let d = off;
            if d > 1e-2 {
                eprintln!("  tess: residual {d:.4} at {p:?} uv ({u:.3},{v:.3}) hint {prev:?} periods {periods:?}");
            }
        }
        prev = Some((u, v));
        first_ok.get_or_insert(uvs.len());
        uvs.push(Some([u, v]));
    }
    // Too many unmappable points means this is not our surface (or a bad file): give up.
    let bad = uvs.iter().filter(|x| x.is_none()).count();
    if bad * 10 > uvs.len() || first_ok != Some(0) || uvs.last()?.is_none() {
        return None;
    }
    // Fill isolated failures by interpolating neighbours.
    for i in 0..uvs.len() {
        if uvs[i].is_none() {
            let a = (0..i).rev().find_map(|j| uvs[j])?;
            let b = (i + 1..uvs.len()).find_map(|j| uvs[j])?;
            uvs[i] = Some([(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5]);
        }
    }
    let mut uvs: Vec<[f64; 2]> = uvs.into_iter().map(Option::unwrap).collect();
    let end = uvs.pop()?; // the repeated first point, unwrapped by continuity
    let start = uvs[0];

    // Pole points (cone apex, sphere pole): the parameter along the degenerate direction is
    // arbitrary there. Replace each with two copies sharing the neighbours' parameters.
    let scale = lp.iter().fold(0.0f64, |m, p| m.max(p.x.abs()).max(p.y.abs()).max(p.z.abs())).max(1.0);
    let n = uvs.len();
    let mut out: Vec<BPt> = Vec::with_capacity(n + 4);
    for i in 0..n {
        let [u, v] = uvs[i];
        let du = surface.uder(u, v).magnitude();
        let dv = surface.vder(u, v).magnitude();
        let eps = 1e-7 * scale;
        let pole_axis = if du < eps { Some(0) } else if dv < eps { Some(1) } else { None };
        match pole_axis {
            Some(ax) if n > 2 => {
                let prev = if i > 0 { uvs[i - 1] } else { uvs[n - 1] };
                let next = if i + 1 < n { uvs[i + 1] } else { end };
                let mut a = [u, v];
                a[ax] = prev[ax];
                let mut b = [u, v];
                b[ax] = next[ax];
                out.push(BPt { uv: a, p: Some(lp[i]) });
                if (b[ax] - a[ax]).abs() > 1e-12 {
                    out.push(BPt { uv: b, p: Some(lp[i]) });
                }
            }
            _ => out.push(BPt { uv: [u, v], p: Some(lp[i]) }),
        }
    }
    // Detect wrapping: the loop ends one (or more) periods away from where it started.
    for ax in 0..2 {
        if let Some(per) = periods[ax] {
            let k = ((end[ax] - start[ax]) / per).round();
            if k != 0.0 && ((end[ax] - start[ax]) - k * per).abs() < per * 1e-3 {
                if k.abs() > 1.0 {
                    return None;
                }
                return Some((out, Some(ax)));
            }
        }
    }
    if (end[0] - start[0]).abs() + (end[1] - start[1]).abs() > 1e-4 * (1.0 + start[0].abs() + start[1].abs()) {
        dbg_msg(|| format!("loop does not close: start {start:?} end {end:?}"));
        // Did not close and did not wrap: the mapping went wrong somewhere.
        return None;
    }
    Some((out, None))
}

fn dbg_msg(f: impl FnOnce() -> String) {
    if std::env::var_os("STEPDADDY_DEBUG").is_some() {
        eprintln!("  tess: {}", f());
    }
}

fn nearest_copy(x: f64, near: f64, period: f64) -> f64 {
    x - ((x - near) / period).round() * period
}

/// With no wrapping loops, holes might still come out one period away from the outer loop.
fn align_closed(mut closed: Vec<Vec<BPt>>, periods: [Option<f64>; 2]) -> Vec<Vec<BPt>> {
    if closed.len() < 2 {
        return closed;
    }
    // Outer loop = largest bounding box.
    let bbox = |l: &[BPt]| {
        let mut b = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
        for p in l {
            b[0] = b[0].min(p.uv[0]);
            b[1] = b[1].min(p.uv[1]);
            b[2] = b[2].max(p.uv[0]);
            b[3] = b[3].max(p.uv[1]);
        }
        b
    };
    let outer = (0..closed.len())
        .max_by(|&a, &b| {
            let (x, y) = (bbox(&closed[a]), bbox(&closed[b]));
            ((x[2] - x[0]) * (x[3] - x[1])).total_cmp(&((y[2] - y[0]) * (y[3] - y[1])))
        })
        .unwrap();
    let ob = bbox(&closed[outer]);
    for (i, l) in closed.iter_mut().enumerate() {
        if i == outer {
            continue;
        }
        let lb = bbox(l);
        for ax in 0..2 {
            if let Some(per) = periods[ax] {
                let (oc, lc) = ((ob[ax] + ob[ax + 2]) * 0.5, (lb[ax] + lb[ax + 2]) * 0.5);
                let k = ((lc - oc) / per).round();
                l.iter_mut().for_each(|p| p.uv[ax] -= k * per);
            }
        }
    }
    closed
}

/// Picks the seam position: the middle of the widest gap left by the holes along `axis`.
fn choose_cut(closed: &[Vec<BPt>], axis: usize, period: f64) -> f64 {
    let mut iv: Vec<(f64, f64)> = closed
        .iter()
        .map(|l| {
            let (mut lo, mut hi) = (f64::MAX, f64::MIN);
            for p in l {
                lo = lo.min(p.uv[axis]);
                hi = hi.max(p.uv[axis]);
            }
            let s = lo.rem_euclid(period);
            (s, s + (hi - lo))
        })
        .collect();
    if iv.is_empty() {
        return 0.0;
    }
    iv.sort_by(|a, b| a.0.total_cmp(&b.0));
    // Merge on the circle and find the largest gap.
    let mut best = (f64::MIN, 0.0);
    let mut reach = iv[0].1;
    for w in 1..iv.len() {
        let gap = iv[w].0 - reach;
        if gap > best.0 {
            best = (gap, reach + gap * 0.5);
        }
        reach = reach.max(iv[w].1);
    }
    let wrap_gap = iv[0].0 + period - reach;
    if wrap_gap > best.0 {
        best = (wrap_gap, reach + wrap_gap * 0.5);
    }
    best.1.rem_euclid(period)
}

/// Rotates a wrapping polyline so it starts and ends exactly on the seam `axis == c (mod P)`.
fn cut_at<S: RobustMeshableSurface>(surface: &S, pts: Vec<BPt>, axis: usize, c: f64, period: f64) -> Option<Vec<BPt>> {
    let n = pts.len();
    let cell = |x: f64| ((x - c) / period).floor();
    // The last→first segment crosses from the end copy back to the start; handle it by working
    // on a cyclic sequence where point i+n is point i shifted by the winding.
    let shift = {
        // Winding of the full loop: sum of steps + closing step.
        let total: f64 = pts.windows(2).map(|w| w[1].uv[axis] - w[0].uv[axis]).sum();
        if total > 0.0 { period } else { -period }
    };
    let at = |i: usize| -> BPt {
        let mut p = pts[i % n];
        p.uv[axis] += shift * (i / n) as f64;
        p
    };
    let i0 = (0..n).find(|&i| cell(at(i).uv[axis]) != cell(at(i + 1).uv[axis]) || on_seam(at(i).uv[axis], c, period))?;
    let a = at(i0);
    let b = at(i0 + 1);
    let mut out = Vec::with_capacity(n + 2);
    let start = if on_seam(a.uv[axis], c, period) {
        out.push(a);
        a
    } else {
        // Seam crossing between a and b.
        let target = c + cell(b.uv[axis]).max(cell(a.uv[axis])) * period;
        let t = (target - a.uv[axis]) / (b.uv[axis] - a.uv[axis]);
        let mut uv = [a.uv[0] + (b.uv[0] - a.uv[0]) * t, a.uv[1] + (b.uv[1] - a.uv[1]) * t];
        uv[axis] = target;
        let q = BPt { uv, p: None };
        out.push(q);
        q
    };
    for i in i0 + 1..=i0 + n {
        let p = at(i);
        if (p.uv[axis] - start.uv[axis] - shift).abs() < 1e-12 {
            break;
        }
        out.push(p);
    }
    let mut end = start;
    end.uv[axis] += shift;
    out.push(end);
    // Normalise so the polyline spans exactly [c, c + P] (start or end on c).
    let lo_end = out[0].uv[axis].min(out.last().unwrap().uv[axis]);
    let k = ((lo_end - c) / period).round();
    out.iter_mut().for_each(|p| p.uv[axis] -= k * period);
    let _ = surface;
    Some(out)
}

fn on_seam(x: f64, c: f64, period: f64) -> bool {
    let d = (x - c).rem_euclid(period);
    d < 1e-12 || period - d < 1e-12
}

/// Joins wrapping polylines (already cut to run across [c, c + P]) into one closed polygon.
fn close_wrapping<S: RobustMeshableSurface>(surface: &S, mut cut: Vec<Vec<BPt>>, axis: usize, c: f64, period: f64) -> Option<Vec<BPt>> {
    let other = 1 - axis;
    let runs_up = |l: &[BPt]| l.last().unwrap().uv[axis] > l[0].uv[axis];
    match cut.len() {
        2 => {
            let mut b = cut.pop()?;
            let mut a = cut.pop()?;
            if !runs_up(&a) {
                std::mem::swap(&mut a, &mut b);
            }
            if runs_up(&b) {
                // Both run the same way (inconsistent orientation in the file): flip one.
                b.reverse();
            }
            // a: c → c+P, b: c+P → c.
            let mut poly = a.clone();
            let a_end = *a.last()?;
            let b_start = b[0];
            poly.pop();
            poly.push(a_end);
            poly.extend(b.iter().copied());
            let _ = (a_end, b_start);
            Some(dedup_closed(poly))
        }
        1 => {
            let a = cut.pop()?;
            // Domain lies to the left of the loop's travel direction (truck's convention);
            // find the pole/edge on that side.
            let up = runs_up(&a);
            let towards_high = if axis == 0 { up } else { !up };
            let lo = a.iter().map(|p| p.uv[other]).fold(f64::MAX, f64::min);
            let hi = a.iter().map(|p| p.uv[other]).fold(f64::MIN, f64::max);
            // Cones only collapse on one side; spheres on both (then the side rule decides).
            let pole = find_pole(surface, axis, c, lo, hi, towards_high)
                .or_else(|| find_pole(surface, axis, c, lo, hi, !towards_high))?;
            let mut poly = a.clone();
            let last = *poly.last()?;
            let first = poly[0];
            let mut p1 = last.uv;
            p1[other] = pole;
            let mut p0 = first.uv;
            p0[other] = pole;
            poly.push(BPt { uv: p1, p: None });
            poly.push(BPt { uv: p0, p: None });
            Some(dedup_closed(poly))
        }
        _ => {
            let _ = (c, period);
            None
        }
    }
}

/// Finds the value of the non-periodic parameter where the surface collapses (cone apex,
/// sphere pole), searching on the requested side of [lo, hi]. Falls back to a finite
/// parameter-range end on that side.
fn find_pole<S: RobustMeshableSurface>(surface: &S, axis: usize, c: f64, lo: f64, hi: f64, towards_high: bool) -> Option<f64> {
    let other = 1 - axis;
    let eval = |e: f64| {
        let mut uv = [0.0; 2];
        uv[axis] = c;
        uv[other] = e;
        let d = if axis == 0 { surface.uder(uv[0], uv[1]) } else { surface.vder(uv[0], uv[1]) };
        d.magnitude()
    };
    let range = surface.try_range_tuple();
    let r = if other == 0 { range.0 } else { range.1 };
    let (edge, inner) = if towards_high { (hi, lo) } else { (lo, hi) };
    let (re, ri) = (eval(edge), eval(inner));
    let scale = re.max(ri).max(1e-9);
    dbg_msg(|| format!("find_pole axis {axis} lo {lo} hi {hi} high {towards_high} re {re} ri {ri} range {r:?}"));
    if re < 1e-6 * scale {
        return Some(edge);
    }
    // Linear extrapolation of the "radius" (exact for cones), probing on the requested side.
    let span = r.map_or(1.0, |(a, b)| (b - a).abs()).max(hi - lo).max(1e-6);
    let probe = if towards_high { edge + span * 0.5 } else { edge - span * 0.5 };
    let rp = eval(probe);
    if (rp - re).abs() > 1e-12 * scale.max(1.0) {
        let e = edge - re * (probe - edge) / (rp - re);
        let beyond = if towards_high { e > edge } else { e < edge };
        if beyond && eval(e) < 1e-6 * scale.max(1.0) {
            return Some(e);
        }
    }
    let _ = ri;
    // Sphere-like: the range end on that side.
    if let Some((a, b)) = r {
        let end = if towards_high { b } else { a };
        if eval(end) < 1e-6 * scale.max(1.0) {
            return Some(end);
        }
    }
    None
}

fn dedup_closed(mut v: Vec<BPt>) -> Vec<BPt> {
    v.dedup_by(|a, b| (a.uv[0] - b.uv[0]).abs() < 1e-12 && (a.uv[1] - b.uv[1]).abs() < 1e-12);
    while v.len() > 1 {
        let (a, b) = (v[0], *v.last().unwrap());
        if (a.uv[0] - b.uv[0]).abs() < 1e-12 && (a.uv[1] - b.uv[1]).abs() < 1e-12 {
            v.pop();
        } else {
            break;
        }
    }
    v
}

/// Uniform parameter division fine enough that iso-lines deviate less than `tol` from their
/// chords. Own implementation: truck's can loop forever on ranges outside a B-spline's domain.
/// The grid is only a starting point; chordal refinement fixes whatever it misses.
fn division<S: RobustMeshableSurface>(surface: &S, lo: [f64; 2], hi: [f64; 2], tol: f64) -> (Vec<f64>, Vec<f64>) {
    // Stay inside the surface's own domain on bounded, non-periodic axes.
    let (ru, rv) = surface.try_range_tuple();
    let periods = [surface.u_period(), surface.v_period()];
    let mut lo = lo;
    let mut hi = hi;
    for (ax, r) in [ru, rv].into_iter().enumerate() {
        if let (Some((a, b)), None) = (r, periods[ax]) {
            if a < b {
                lo[ax] = lo[ax].clamp(a, b);
                hi[ax] = hi[ax].clamp(a, b);
            }
        }
    }
    let at = |ax: usize, t: f64, s: f64| if ax == 0 { surface.subs(t, s) } else { surface.subs(s, t) };
    let mut out: [Vec<f64>; 2] = [vec![], vec![]];
    for ax in 0..2 {
        let o = 1 - ax;
        let (a, b) = (lo[ax], hi[ax]);
        if !(b > a) {
            out[ax] = vec![a, b];
            continue;
        }
        let mut n = 1usize;
        while n < 512 {
            let mut worst = 0.0f64;
            for k in 0..5 {
                let s = lo[o] + (hi[o] - lo[o]) * k as f64 / 4.0;
                let mut prev = at(ax, a, s);
                for i in 0..n {
                    let t1 = a + (b - a) * (i + 1) as f64 / n as f64;
                    let tm = a + (b - a) * (i as f64 + 0.5) / n as f64;
                    let (p1, pm) = (at(ax, t1, s), at(ax, tm, s));
                    worst = worst.max(pm.distance(prev.midpoint(p1)));
                    prev = p1;
                }
            }
            if !(worst > tol) {
                break;
            }
            n *= 2;
        }
        out[ax] = (0..=n).map(|i| a + (b - a) * i as f64 / n as f64).collect();
    }
    let [u, v] = out;
    (u, v)
}

/// Even-odd point-in-domain test over all loops.
fn inside(polys: &[Vec<[f64; 2]>], q: [f64; 2]) -> bool {
    let mut c = false;
    for l in polys {
        let n = l.len();
        let mut j = n - 1;
        for i in 0..n {
            let (a, b) = (l[i], l[j]);
            if (a[1] > q[1]) != (b[1] > q[1]) && q[0] < (b[0] - a[0]) * (q[1] - a[1]) / (b[1] - a[1]) + a[0] {
                c = !c;
            }
            j = i;
        }
    }
    c
}

fn seg_dist2(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let l2 = dx * dx + dy * dy;
    let t = if l2 > 0.0 { (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2).clamp(0.0, 1.0) } else { 0.0 };
    let (x, y) = (a[0] + dx * t - p[0], a[1] + dy * t - p[1]);
    x * x + y * y
}

fn triangulate<S: RobustMeshableSurface>(surface: &S, polys: &[Vec<BPt>], tol: f64) -> Option<Vec<f32>> {
    let polys: Vec<Vec<BPt>> = polys.iter().filter(|p| p.len() >= 3).cloned().collect();
    if polys.is_empty() {
        return None;
    }
    let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
    for p in polys.iter().flatten() {
        for a in 0..2 {
            lo[a] = lo[a].min(p.uv[a]);
            hi[a] = hi[a].max(p.uv[a]);
        }
    }
    if !(hi[0] > lo[0] && hi[1] > lo[1]) {
        return None;
    }
    dbg_msg(|| format!("division over {lo:?}..{hi:?}"));
    let (mut udiv, mut vdiv) = division(surface, lo, hi, tol);
    dbg_msg(|| format!("division {}x{}", udiv.len(), vdiv.len()));
    // Cap the grid; thin it uniformly if needed.
    while udiv.len() * vdiv.len() > MAX_GRID {
        if udiv.len() >= vdiv.len() {
            udiv = udiv.iter().step_by(2).copied().collect();
        } else {
            vdiv = vdiv.iter().step_by(2).copied().collect();
        }
    }
    // Work in coordinates scaled by the grid step so Delaunay sees roughly square cells.
    let step = |d: &[f64], span: f64| if d.len() > 1 { span / (d.len() - 1) as f64 } else { span };
    let su = step(&udiv, hi[0] - lo[0]).max(1e-12);
    let sv = step(&vdiv, hi[1] - lo[1]).max(1e-12);
    let to_s = |uv: [f64; 2]| [(uv[0] - lo[0]) / su, (uv[1] - lo[1]) / sv];

    // Densify long boundary segments (seams, pole lines, coarse straight edges on curved
    // surfaces) so no boundary triangle spans more than ~one grid cell.
    let mut loops_s: Vec<Vec<([f64; 2], BPt)>> = vec![];
    for l in &polys {
        let mut out = vec![];
        for i in 0..l.len() {
            let (a, b) = (l[i], l[(i + 1) % l.len()]);
            out.push((to_s(a.uv), a));
            let (sa, sb) = (to_s(a.uv), to_s(b.uv));
            let len = ((sb[0] - sa[0]).powi(2) + (sb[1] - sa[1]).powi(2)).sqrt();
            let k = (len.ceil() as usize).min(1000);
            // Only add interior points along segments whose 3D shape is not already known
            // (an edge polyline segment's interior is the straight chord, fine for planes,
            // but on curved surfaces it lies off the surface: subdivide in uv).
            if k > 1 {
                for j in 1..k {
                    let t = j as f64 / k as f64;
                    let uv = [a.uv[0] + (b.uv[0] - a.uv[0]) * t, a.uv[1] + (b.uv[1] - a.uv[1]) * t];
                    // Points on real edges must stay on the edge chord to keep watertightness
                    // with neighbouring faces; seam/pole points go on the surface.
                    let p = match (a.p, b.p) {
                        (Some(pa), Some(pb)) => Some(pa + (pb - pa) * t),
                        _ => None,
                    };
                    out.push((to_s(uv), BPt { uv, p }));
                }
            }
        }
        loops_s.push(out);
    }
    let polys_s: Vec<Vec<[f64; 2]>> = loops_s.iter().map(|l| l.iter().map(|x| x.0).collect()).collect();

    let mut cdt = Cdt::new();
    let mut pos3: Vec<Option<Point3>> = vec![];
    let mut uvof: Vec<[f64; 2]> = vec![];
    fn insert(
        cdt: &mut Cdt,
        pos3: &mut Vec<Option<Point3>>,
        uvof: &mut Vec<[f64; 2]>,
        s: [f64; 2],
        uv: [f64; 2],
        p: Option<Point3>,
    ) -> Option<spade::handles::FixedVertexHandle> {
        let h = cdt.insert(SP2::new(s[0], s[1])).ok()?;
        let i = h.index();
        if i >= pos3.len() {
            pos3.resize(i + 1, None);
            uvof.resize(i + 1, [f64::NAN; 2]);
        }
        if uvof[i][0].is_nan() {
            uvof[i] = uv;
            pos3[i] = p;
        }
        Some(h)
    }
    for l in &loops_s {
        let hs: Vec<_> = l.iter().map(|(s, b)| insert(&mut cdt, &mut pos3, &mut uvof, *s, b.uv, b.p)).collect();
        for i in 0..hs.len() {
            if let (Some(a), Some(b)) = (hs[i], hs[(i + 1) % hs.len()]) {
                if a != b && cdt.can_add_constraint(a, b) {
                    cdt.add_constraint(a, b);
                }
            }
        }
    }
    // Interior grid, keeping clear of the boundary to avoid slivers.
    let segs: Vec<([f64; 2], [f64; 2])> = polys_s
        .iter()
        .flat_map(|l| (0..l.len()).map(move |i| (l[i], l[(i + 1) % l.len()])))
        .collect();
    for &u in &udiv {
        for &v in &vdiv {
            let s = to_s([u, v]);
            if !inside(&polys_s, s) {
                continue;
            }
            if segs.iter().any(|&(a, b)| seg_dist2(s, a, b) < 0.25 * 0.25) {
                continue;
            }
            insert(&mut cdt, &mut pos3, &mut uvof, s, [u, v], None);
        }
    }

    // Chordal refinement: split any triangle edge whose midpoint is further than `tol` from
    // the surface. Catches whatever the parameter-space grid misses (sheared or strongly
    // non-uniform parametrisations, long boundary chords across curved regions).
    let from_s = |s: [f64; 2]| [lo[0] + s[0] * su, lo[1] + s[1] * sv];
    let mut p3: Vec<Option<Point3>> = vec![];
    let mut pos_of = |i: usize, uvof: &[[f64; 2]]| -> Point3 {
        if i >= p3.len() {
            p3.resize(i + 1, None);
        }
        *p3[i].get_or_insert_with(|| surface.subs(uvof[i][0], uvof[i][1]))
    };
    let budget = MAX_GRID * 2;
    for _round in 0..16 {
        dbg_msg(|| format!("refine round {_round}, {} vertices", cdt.num_vertices()));
        let mut add: Vec<[f64; 2]> = vec![];
        for e in cdt.undirected_edges() {
            if e.is_constraint_edge() {
                continue;
            }
            let [a, b] = e.vertices();
            let (sa, sb) = ([a.position().x, a.position().y], [b.position().x, b.position().y]);
            let m = [(sa[0] + sb[0]) * 0.5, (sa[1] + sb[1]) * 0.5];
            if !inside(&polys_s, m) {
                continue;
            }
            // Endpoints evaluated on the surface itself: boundary points can sit slightly off
            // the surface (file tolerance), which no amount of splitting would fix.
            let (ia, ib) = (a.fix().index(), b.fix().index());
            let (pa, pb) = (pos_of(ia, &uvof), pos_of(ib, &uvof));
            if pa.distance(pb) < tol {
                continue;
            }
            let muv = from_s(m);
            let on = surface.subs(muv[0], muv[1]);
            let chord = pa.midpoint(pb);
            if on.distance(chord) > tol {
                add.push(m);
            }
        }
        if add.is_empty() || cdt.num_vertices() + add.len() > budget {
            break;
        }
        for m in add {
            // Keep clear of the boundary: points almost on a constraint would create slivers
            // or fail to insert.
            if segs.iter().any(|&(a, b)| seg_dist2(m, a, b) < 1e-6) {
                continue;
            }
            insert(&mut cdt, &mut pos3, &mut uvof, m, from_s(m), None);
        }
    }

    let dump = std::env::var_os("STEPDADDY_DUMP").is_some();
    let mut tri_uv: Vec<[f64; 2]> = vec![];
    let mut data = Vec::with_capacity(cdt.num_inner_faces() * 18);
    for f in cdt.inner_faces() {
        let vs = f.vertices();
        let s: Vec<[f64; 2]> = vs.iter().map(|v| [v.position().x, v.position().y]).collect();
        let area = (s[1][0] - s[0][0]) * (s[2][1] - s[0][1]) - (s[1][1] - s[0][1]) * (s[2][0] - s[0][0]);
        if area.abs() < 1e-14 {
            continue;
        }
        let cen = [(s[0][0] + s[1][0] + s[2][0]) / 3.0, (s[0][1] + s[1][1] + s[2][1]) / 3.0];
        if !inside(&polys_s, cen) {
            continue;
        }
        for v in vs {
            let i = v.fix().index();
            let [u, w] = uvof[i];
            let p = pos3[i].unwrap_or_else(|| surface.subs(u, w));
            let n = surface.normal(u, w);
            data.extend_from_slice(&[p.x as f32, p.y as f32, p.z as f32, n.x as f32, n.y as f32, n.z as f32]);
            if dump {
                tri_uv.push([u, w]);
            }
        }
    }
    if let Some(dir) = std::env::var_os("STEPDADDY_DUMP") {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let k = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut j = String::from("{\"polys\":[");
        for (i, l) in loops_s.iter().enumerate() {
            if i > 0 {
                j.push(',');
            }
            j.push('[');
            let pts: Vec<String> = l
                .iter()
                .map(|(_, b)| {
                    let q = b.p.unwrap_or_else(|| surface.subs(b.uv[0], b.uv[1]));
                    format!("[{},{},{},{},{},{}]", b.uv[0], b.uv[1], q.x, q.y, q.z, b.p.is_some() as u8)
                })
                .collect();
            j.push_str(&pts.join(","));
            j.push(']');
        }
        j.push_str("],\"tris\":[");
        let t: Vec<String> = data.chunks(6).zip(&tri_uv).map(|(c, uv)| format!("[{},{},{},{},{}]", c[0], c[1], c[2], uv[0], uv[1])).collect();
        j.push_str(&t.join(","));
        j.push_str("]}");
        let _ = std::fs::write(std::path::Path::new(&dir).join(format!("face{k}.json")), j);
    }
    (!data.is_empty()).then_some(data)
}
