//! STEP loading.
//!
//! Tessellation runs in a child process (`stepdaddy --mesh <file>`), one face at a time, and
//! streams finished faces back over stdout. The STEP mesher occasionally hangs or explodes in
//! memory on a single bad surface; with the child process we can simply kill it when it stalls
//! and keep everything that finished.

use glam::Vec3;
use std::collections::HashMap;
use std::io::{BufReader, Read, Write};
use std::ops::Range;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use truck_meshalgo::prelude::*;
use truck_stepio::r#in::Table;
use truck_topology::compress::{CompressedEdge, CompressedEdgeIndex, CompressedFace, CompressedShell};

/// Give up on remaining faces if no face has finished for this long.
const STALL_TIMEOUT: Duration = Duration::from_millis(2500);

#[derive(Clone)]
pub struct FaceInfo {
    /// Area-weighted average normal (meaningful for planar faces).
    pub normal: Vec3,
    pub centroid: Vec3,
    pub area: f32,
    pub planar: bool,
    pub bmin: Vec3,
    pub bmax: Vec3,
    pub tris: Range<usize>,
}

#[derive(Clone)]
pub struct EdgeInfo {
    pub points: Vec<Vec3>,
    pub length: f32,
    /// (center, radius, axis) when the edge is a circle or circular arc.
    pub circle: Option<(Vec3, f32, Vec3)>,
}

#[derive(Clone)]
pub struct Model {
    pub tris: Vec<[Vec3; 3]>,
    pub tri_normals: Vec<[Vec3; 3]>,
    pub tri_face: Vec<u32>,
    pub faces: Vec<FaceInfo>,
    pub edges: Vec<EdgeInfo>,
    pub vertices: Vec<Vec3>,
    /// Body (STEP shell) index of each face / edge / vertex.
    pub face_body: Vec<u32>,
    pub edge_body: Vec<u32>,
    pub vertex_body: Vec<u32>,
    pub num_bodies: usize,
    pub bmin: Vec3,
    pub bmax: Vec3,
    pub total_faces: usize,
    pub failed_faces: usize,
    pub complete: bool,
}

impl Model {
    fn new() -> Self {
        Self {
            tris: vec![],
            tri_normals: vec![],
            tri_face: vec![],
            faces: vec![],
            edges: vec![],
            vertices: vec![],
            face_body: vec![],
            edge_body: vec![],
            vertex_body: vec![],
            num_bodies: 0,
            bmin: Vec3::splat(f32::MAX),
            bmax: Vec3::splat(f32::MIN),
            total_faces: 0,
            failed_faces: 0,
            complete: false,
        }
    }
    pub fn center(&self) -> Vec3 {
        (self.bmin + self.bmax) * 0.5
    }
    pub fn radius(&self) -> f32 {
        if self.bmin.x > self.bmax.x {
            return 1.0;
        }
        ((self.bmax - self.bmin).length() * 0.5).max(1e-3)
    }

    /// `data` is triangles as 3 × (pos xyz, normal xyz).
    fn add_face(&mut self, body: u32, data: &[f32]) {
        let face_id = self.faces.len() as u32;
        let start = self.tris.len();
        let (mut fmin, mut fmax) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        let (mut nsum, mut csum, mut area) = (Vec3::ZERO, Vec3::ZERO, 0.0f32);
        for t in data.chunks_exact(18) {
            let v = |i: usize| Vec3::new(t[i], t[i + 1], t[i + 2]);
            let p = [v(0), v(6), v(12)];
            let cross = (p[1] - p[0]).cross(p[2] - p[0]);
            let a = cross.length() * 0.5;
            if !(a > 0.0) {
                continue;
            }
            let gn = cross / (2.0 * a);
            let n = [v(3), v(9), v(15)].map(|n| if n.length_squared() > 1e-12 { n.normalize() } else { gn });
            for q in p {
                fmin = fmin.min(q);
                fmax = fmax.max(q);
            }
            nsum += cross * 0.5;
            csum += (p[0] + p[1] + p[2]) / 3.0 * a;
            area += a;
            self.tris.push(p);
            self.tri_normals.push(n);
            self.tri_face.push(face_id);
        }
        let end = self.tris.len();
        if end == start {
            self.failed_faces += 1;
            return;
        }
        let normal = nsum.normalize_or(Vec3::Z);
        let planar = self.tris[start..end].iter().all(|p| {
            (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero().dot(normal).abs() > 0.9995
        });
        self.bmin = self.bmin.min(fmin);
        self.bmax = self.bmax.max(fmax);
        self.face_body.push(body);
        self.num_bodies = self.num_bodies.max(body as usize + 1);
        self.faces.push(FaceInfo { normal, centroid: csum / area, area, planar, bmin: fmin, bmax: fmax, tris: start..end });
    }

    fn add_edge(&mut self, body: u32, pts: Vec<Vec3>) {
        if pts.len() < 2 {
            return;
        }
        self.edge_body.push(body);
        let length = pts.windows(2).map(|w| w[0].distance(w[1])).sum();
        let circle = fit_circle(&pts);
        self.edges.push(EdgeInfo { points: pts, length, circle });
    }
}

pub enum LoadEvent {
    /// Partial (or final, if `complete`) model.
    Update(Arc<Model>),
    Error(String),
}

/// Cancels and kills the worker when dropped.
pub struct LoadHandle {
    cancel: Arc<AtomicBool>,
}
impl Drop for LoadHandle {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

/// Starts loading `path` in the background. `notify` is called after each event is sent.
pub fn load_async(path: &Path, tx: Sender<LoadEvent>, notify: impl Fn() + Send + 'static) -> LoadHandle {
    let cancel = Arc::new(AtomicBool::new(false));
    let c2 = cancel.clone();
    let path = path.to_path_buf();
    std::thread::spawn(move || {
        let send = |ev| {
            let _ = tx.send(ev);
            notify();
        };
        if let Err(e) = run_loader(&path, &c2, |m| send(LoadEvent::Update(m))) {
            send(LoadEvent::Error(e));
        }
    });
    LoadHandle { cancel }
}

enum Rec {
    Total(u32, u32),
    Vertices(u32, Vec<f32>),
    /// (body, face index in body, triangles)
    Face(u32, u32, Vec<f32>),
    FaceFailed(u32, u32),
    /// The worker started on this face (used to skip faces that hang).
    FaceStarted(u32, u32),
    Edge(u32, Vec<f32>),
    Error(String),
    Done,
}

fn read_rec(r: &mut impl Read) -> Option<Rec> {
    let mut tag = [0u8; 1];
    r.read_exact(&mut tag).ok()?;
    let mut n = [0u8; 4];
    r.read_exact(&mut n).ok()?;
    let n = u32::from_le_bytes(n) as usize;
    let mut buf = vec![0u8; n];
    r.read_exact(&mut buf).ok()?;
    let u32_at = |i: usize| <[u8]>::get(&buf, i..i + 4).map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    // body-tagged float payloads: [u32 body][f32...]
    let body_floats = || {
        let fl = <[u8]>::get(&buf, 4..).unwrap_or(&[]).chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect::<Vec<_>>();
        (u32_at(0), fl)
    };
    Some(match tag[0] {
        b'T' => Rec::Total(u32_at(0), u32_at(4)),
        b'V' => {
            let (b, f) = body_floats();
            Rec::Vertices(b, f)
        }
        b'F' => {
            let fl = <[u8]>::get(&buf, 8..).unwrap_or(&[]).chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            Rec::Face(u32_at(0), u32_at(4), fl)
        }
        b'f' => Rec::FaceFailed(u32_at(0), u32_at(4)),
        b'B' => Rec::FaceStarted(u32_at(0), u32_at(4)),
        b'E' => {
            let (b, f) = body_floats();
            Rec::Edge(b, f)
        }
        b'R' => Rec::Error(String::from_utf8_lossy(&buf).into_owned()),
        b'D' => Rec::Done,
        _ => return None,
    })
}

enum Outcome {
    Done,
    Stalled,
    Cancelled,
}

/// Faces already handled (meshed, failed or abandoned), and faces in progress.
#[derive(Default)]
struct Progress {
    finished: std::collections::HashSet<(u32, u32)>,
    started: std::collections::HashSet<(u32, u32)>,
}

/// Runs one worker process, feeding records into `m`. With `resume`, the worker skips the
/// faces in `prog.finished` and does not resend vertices/edges.
fn run_worker(
    path: &Path,
    resume: bool,
    m: &mut Model,
    prog: &mut Progress,
    cancel: &AtomicBool,
    update: &mut impl FnMut(Arc<Model>),
    first_sent: &mut bool,
) -> Result<Outcome, String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut cmd = Command::new(exe);
    cmd.arg("--mesh").arg(path);
    if resume {
        cmd.arg("--resume");
    }
    cmd.stdin(if resume { Stdio::piped() } else { Stdio::null() }).stdout(Stdio::piped()).stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let mut child = cmd.spawn().map_err(|e| format!("Could not start mesh worker: {e}"))?;
    if let Some(mut stdin) = child.stdin.take() {
        let list: String = prog.finished.iter().map(|(b, f)| format!("{b} {f}\n")).collect();
        let _ = stdin.write_all(list.as_bytes()); // dropped → closed
    }
    let stdout = child.stdout.take().unwrap();
    let (rtx, rrx) = channel();
    std::thread::spawn(move || {
        let mut r = BufReader::with_capacity(1 << 20, stdout);
        while let Some(rec) = read_rec(&mut r) {
            if rtx.send(rec).is_err() {
                break;
            }
        }
    });

    let mut last_progress = Instant::now();
    let mut meshing = false;
    let mut last_send = Instant::now();
    let mut dirty = false;
    let result = loop {
        if cancel.load(Ordering::Relaxed) {
            break Ok(Outcome::Cancelled);
        }
        match rrx.recv_timeout(Duration::from_millis(50)) {
            Ok(rec) => {
                last_progress = Instant::now();
                match rec {
                    Rec::Total(n, bodies) => {
                        m.total_faces = n as usize;
                        m.num_bodies = m.num_bodies.max(bodies as usize);
                        meshing = true;
                    }
                    Rec::Vertices(b, v) => {
                        for c in v.chunks_exact(3) {
                            m.vertices.push(Vec3::new(c[0], c[1], c[2]));
                            m.vertex_body.push(b);
                        }
                    }
                    Rec::Face(b, f, d) => {
                        prog.started.remove(&(b, f));
                        if prog.finished.insert((b, f)) {
                            m.add_face(b, &d);
                            dirty = true;
                        }
                    }
                    Rec::FaceFailed(b, f) => {
                        prog.started.remove(&(b, f));
                        prog.finished.insert((b, f));
                    }
                    Rec::FaceStarted(b, f) => {
                        prog.started.insert((b, f));
                    }
                    Rec::Edge(b, d) => {
                        m.add_edge(b, d.chunks_exact(3).map(|c| Vec3::new(c[0], c[1], c[2])).collect());
                        dirty = true;
                    }
                    Rec::Error(e) => break Err(e),
                    Rec::Done => break Ok(Outcome::Done),
                }
            }
            Err(RecvTimeoutError::Timeout) => {
                if meshing && last_progress.elapsed() > STALL_TIMEOUT {
                    break Ok(Outcome::Stalled);
                }
            }
            // Worker crashed or exited early.
            Err(RecvTimeoutError::Disconnected) => break Ok(Outcome::Stalled),
        }
        // Stream partial results: quickly at first, then at a relaxed pace.
        let interval = if *first_sent { 400 } else { 100 };
        if dirty && !m.faces.is_empty() && last_send.elapsed() > Duration::from_millis(interval) {
            update(Arc::new(m.clone()));
            *first_sent = true;
            dirty = false;
            last_send = Instant::now();
        }
    };
    let _ = child.kill();
    let _ = child.wait();
    result
}

fn run_loader(path: &Path, cancel: &AtomicBool, mut update: impl FnMut(Arc<Model>)) -> Result<(), String> {
    let mut m = Model::new();
    let mut prog = Progress::default();
    let mut first_sent = false;
    // If the worker stalls (a face that hangs the mesher) or crashes, restart it on the
    // remaining faces, abandoning the faces that were in progress at the time.
    let mut resume = false;
    for _attempt in 0..8 {
        let before = prog.finished.len();
        match run_worker(path, resume, &mut m, &mut prog, cancel, &mut update, &mut first_sent)? {
            Outcome::Cancelled => return Ok(()),
            Outcome::Done => break,
            Outcome::Stalled => {
                let hung: Vec<_> = prog.started.drain().collect();
                prog.finished.extend(hung.iter().copied());
                if prog.finished.len() == before || prog.finished.len() >= m.total_faces || m.total_faces == 0 {
                    break;
                }
                resume = true;
            }
        }
    }
    if cancel.load(Ordering::Relaxed) {
        return Ok(());
    }
    if m.faces.is_empty() {
        return Err("No displayable geometry found in this file.".into());
    }
    m.failed_faces = m.total_faces.saturating_sub(m.faces.len());
    m.complete = true;
    update(Arc::new(m));
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Worker process side.


/// Builds a shell that contains only face `fi` (with its edges and vertices remapped).
fn face_shell<C: Clone, S: Clone>(sh: &CompressedShell<Point3, C, S>, fi: usize) -> Option<CompressedShell<Point3, C, S>> {
    let f = &sh.faces[fi];
    let mut emap: HashMap<usize, usize> = HashMap::new();
    let mut vmap: HashMap<usize, usize> = HashMap::new();
    let (mut edges, mut verts) = (vec![], vec![]);
    let mut boundaries = vec![];
    for wire in &f.boundaries {
        let mut w = vec![];
        for ei in wire {
            let ni = match emap.get(&ei.index) {
                Some(&i) => i,
                None => {
                    let e = sh.edges.get(ei.index)?;
                    let mut vm = |v: usize| -> Option<usize> {
                        Some(match vmap.get(&v) {
                            Some(&i) => i,
                            None => {
                                verts.push(sh.vertices.get(v)?);
                                vmap.insert(v, verts.len() - 1);
                                verts.len() - 1
                            }
                        })
                    };
                    let vs = (vm(e.vertices.0)?, vm(e.vertices.1)?);
                    edges.push(CompressedEdge { vertices: vs, curve: e.curve.clone() });
                    emap.insert(ei.index, edges.len() - 1);
                    edges.len() - 1
                }
            };
            w.push(CompressedEdgeIndex { index: ni, orientation: ei.orientation });
        }
        boundaries.push(w);
    }
    Some(CompressedShell {
        vertices: verts,
        edges,
        faces: vec![CompressedFace { boundaries, orientation: f.orientation, surface: f.surface.clone() }],
    })
}

fn f(p: Point3) -> [f32; 3] {
    [p.x as f32, p.y as f32, p.z as f32]
}

/// Entry point for `stepdaddy --mesh <file>`. Streams records to stdout.
pub fn worker_main(path: &Path, resume: bool) {
    // With `resume`, stdin lists the faces ("body face" per line) the parent already has, and
    // vertices/edges are not resent.
    let mut skip: std::collections::HashSet<(usize, usize)> = Default::default();
    if resume {
        let mut text = String::new();
        let _ = std::io::stdin().read_to_string(&mut text);
        for line in text.lines() {
            let mut it = line.split_whitespace().filter_map(|x| x.parse().ok());
            if let (Some(b), Some(f)) = (it.next(), it.next()) {
                skip.insert((b, f));
            }
        }
    }
    let skip_edges = resume;
    use rayon::prelude::*;
    let out = Mutex::new(std::io::BufWriter::with_capacity(1 << 20, std::io::stdout()));
    let emit = |tag: u8, payload: &[u8]| {
        let mut o = out.lock().unwrap();
        let ok = o.write_all(&[tag]).is_ok()
            && o.write_all(&(payload.len() as u32).to_le_bytes()).is_ok()
            && o.write_all(payload).is_ok()
            && o.flush().is_ok();
        if !ok {
            std::process::exit(0); // parent went away
        }
    };
    let emit_f32 = |tag: u8, ids: &[usize], v: &[f32]| {
        let mut bytes: Vec<u8> = Vec::with_capacity(8 + v.len() * 4);
        for id in ids {
            bytes.extend_from_slice(&(*id as u32).to_le_bytes());
        }
        bytes.extend(v.iter().flat_map(|x| x.to_le_bytes()));
        emit(tag, &bytes);
    };

    let text = match std::fs::read(path) {
        Ok(b) => String::from_utf8_lossy(&b).into_owned(),
        Err(e) => return emit(b'R', format!("Could not read file: {e}").as_bytes()),
    };
    let Some(table) = Table::from_step(&text) else {
        return emit(b'R', b"Not a valid STEP (ISO 10303-21) file.");
    };
    drop(text);
    let mut keys: Vec<_> = table.shell.keys().copied().collect();
    keys.sort();
    let shells: Vec<_> = keys.iter().filter_map(|k| table.to_compressed_shell(&table.shell[k]).ok()).collect();
    drop(table);
    if shells.is_empty() {
        return emit(b'R', b"No solid/shell geometry found in this STEP file.");
    }

    let total: usize = shells.iter().map(|s| s.faces.len()).sum();
    let mut t = (total as u32).to_le_bytes().to_vec();
    t.extend_from_slice(&(shells.len() as u32).to_le_bytes());
    emit(b'T', &t);

    let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
    for (si, s) in shells.iter().enumerate() {
        let mut verts = vec![];
        for p in &s.vertices {
            verts.extend_from_slice(&f(*p));
            for (i, c) in [p.x, p.y, p.z].into_iter().enumerate() {
                lo[i] = lo[i].min(c);
                hi[i] = hi[i].max(c);
            }
        }
        // Pass 2 (skip_edges) already has vertices from pass 1.
        if !skip_edges {
            emit_f32(b'V', &[si], &verts);
        }
    }
    let diag = if lo[0] <= hi[0] {
        ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2) + (hi[2] - lo[2]).powi(2)).sqrt()
    } else {
        100.0
    };
    // Chordal tolerance relative to the model size. Accuracy over speed: curved faces should
    // look round, and every face must be closed.
    let factor = std::env::var("STEPDADDY_TOL").ok().and_then(|v| v.parse().ok()).unwrap_or(0.001);
    let tol = (diag * factor).max(1e-4);
    let debug = std::env::var("STEPDADDY_DEBUG").is_ok();

    // Edge polylines, shared by the edge display and the face boundaries (watertight seams).
    let edge_polys: Vec<Vec<Option<Vec<Point3>>>> = shells
        .iter()
        .map(|s| {
            s.edges
                .par_iter()
                .map(|e| {
                    let mut pl = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        PolylineCurve::from_curve(&e.curve, curve_range(&e.curve), tol * 0.5).0
                    }))
                    .ok()
                    .filter(|p| p.len() >= 2)?;
                    // Snap the ends onto the topological vertices (closes tiny gaps between
                    // faces), unless they are far apart, which would mean a broken curve.
                    let n = pl.len();
                    for (i, vi) in [(0, e.vertices.0), (n - 1, e.vertices.1)] {
                        let v = *s.vertices.get(vi).as_ref()?;
                        if pl[i].distance(v) < tol * 4.0 {
                            pl[i] = v;
                        }
                    }
                    Some(pl)
                })
                .collect()
        })
        .collect();
    if debug {
        for (si, polys) in edge_polys.iter().enumerate() {
            for (ei, pl) in polys.iter().enumerate() {
                let Some(pl) = pl else { continue };
                let e = &shells[si].edges[ei];
                let (a, b) = (shells[si].vertices[e.vertices.0], shells[si].vertices[e.vertices.1]);
                let (p0, p1) = (pl[0], pl[pl.len() - 1]);
                if p0.distance(a) > tol || p1.distance(b) > tol {
                    let k = format!("{:?}", e.curve);
                    eprintln!("edge {si}/{ei}: polyline ends {p0:?}..{p1:?} vs vertices {a:?}..{b:?}: {}", &k[..k.len().min(300)]);
                }
            }
        }
    }
    if !skip_edges {
        for (si, polys) in edge_polys.iter().enumerate() {
            for pl in polys.iter().flatten() {
                let v: Vec<f32> = pl.iter().flat_map(|p| f(*p)).collect();
                emit_f32(b'E', &[si], &v);
            }
        }
    }

    let own_tess = |si: usize, fi: usize| -> Option<Vec<f32>> {
        let face = &shells[si].faces[fi];
        let mut loops = vec![];
        for wire in &face.boundaries {
            let mut lp: Vec<Point3> = vec![];
            for ei in wire {
                let pl = edge_polys[si].get(ei.index)?.as_ref()?;
                let n = pl.len();
                if ei.orientation {
                    lp.extend_from_slice(&pl[..n - 1]);
                } else {
                    lp.extend(pl[1..].iter().rev());
                }
            }
            loops.push(lp);
        }
        crate::tess::tessellate(&face.surface, &loops, tol)
    };
    let truck_tess = |sh: &CompressedShell<Point3, _, _>, fi: usize| -> Option<Vec<f32>> {
        let sub = face_shell(sh, fi)?;
        let meshed = sub.robust_triangulation(tol);
        Some(mesh_data(&meshed.faces.into_iter().next()?.surface?))
    };
    let try_face = |si: usize, fi: usize| {
        let caught = |f: &dyn Fn() -> Option<Vec<f32>>| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).ok().flatten().filter(|d| !d.is_empty())
        };
        let mut res = caught(&|| own_tess(si, fi));
        if res.is_none() {
            if debug {
                eprintln!("shell {si} face {fi}: own tessellator failed, using truck");
            }
            res = caught(&|| truck_tess(&shells[si], fi));
        }
        match res {
            Some(d) => emit_f32(b'F', &[si, fi], &d),
            None => emit_f32(b'f', &[si, fi], &[]),
        }
    };
    let jobs: Vec<(usize, usize)> = shells
        .iter()
        .enumerate()
        .flat_map(|(si, s)| (0..s.faces.len()).map(move |fi| (si, fi)))
        .filter(|j| !skip.contains(j))
        .collect();
    jobs.par_iter().for_each(|&(si, fi)| {
        emit_f32(b'B', &[si, fi], &[]);
        try_face(si, fi);
    });
    emit(b'D', &[]);
}

/// Parameter range of an edge curve. Unclamped (periodic-style) B-splines are only defined
/// between knot[degree] and knot[n - degree]; truck reports the full knot range, which
/// evaluates to garbage (points at the origin) at both ends.
fn curve_range(c: &truck_stepio::r#in::alias::Curve3D) -> (f64, f64) {
    use truck_stepio::r#in::alias::Curve3D;
    let (t0, t1) = c.range_tuple();
    let valid = |k: &[f64], deg: usize| -> (f64, f64) {
        if k.len() > 2 * deg + 1 { (t0.max(k[deg]), t1.min(k[k.len() - 1 - deg])) } else { (t0, t1) }
    };
    match c {
        Curve3D::BSplineCurve(b) => valid(b.knot_vec(), b.degree()),
        Curve3D::NurbsCurve(b) => valid(b.knot_vec(), b.degree()),
        _ => (t0, t1),
    }
}

fn mesh_data(mesh: &PolygonMesh) -> Vec<f32> {
    let (pos, nor) = (mesh.positions(), mesh.normals());
    let mut data = Vec::with_capacity(mesh.faces().len() * 18);
    for tri in mesh.faces().triangle_iter() {
        for v in tri {
            data.extend_from_slice(&f(pos[v.pos]));
            let n = v.nor.map_or([0.0; 3], |i| [nor[i].x as f32, nor[i].y as f32, nor[i].z as f32]);
            data.extend_from_slice(&n);
        }
    }
    data
}

/// Detects whether a polyline is a circle/arc; returns (center, radius, axis).
fn fit_circle(pts: &[Vec3]) -> Option<(Vec3, f32, Vec3)> {
    let n = pts.len();
    if n < 5 {
        return None;
    }
    let closed = pts[0].distance(pts[n - 1]) < 1e-6 * (1.0 + pts[0].length());
    let (a, b, c) = if closed { (pts[0], pts[n / 3], pts[2 * n / 3]) } else { (pts[0], pts[n / 2], pts[n - 1]) };
    let (ab, ac) = (b - a, c - a);
    let axb = ab.cross(ac);
    let l2 = axb.length_squared();
    if l2 < 1e-12 {
        return None;
    }
    let center = a + (ac.length_squared() * axb.cross(ab) + ab.length_squared() * ac.cross(axb)) / (2.0 * l2);
    let r = center.distance(a);
    let axis = axb.normalize();
    let tol = r * 2e-3 + 1e-4;
    let ok = pts.iter().all(|p| (p.distance(center) - r).abs() < tol && (*p - center).dot(axis).abs() < tol);
    ok.then_some((center, r, axis))
}
