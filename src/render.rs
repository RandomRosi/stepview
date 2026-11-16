use crate::model::Model;
use eframe::glow::{self, HasContext};
use glam::Mat4;
use std::sync::Arc;

pub struct Uniforms {
    pub mvp: Mat4,
    pub view: Mat4,
    pub hover_face: f32,
    pub sel_face: f32,
    pub sel_face2: f32,
    pub show_edges: bool,
    pub bg: [f32; 3],
}

struct Gpu {
    vao: glow::VertexArray,
    vbo: glow::Buffer,
    count: i32,
    edge_vao: glow::VertexArray,
    edge_vbo: glow::Buffer,
    edge_count: i32,
}

pub struct Renderer {
    program: Option<glow::Program>,
    gpu: Option<Gpu>,
    pending: Option<(Option<Arc<Model>>, Vec<bool>)>,
    pub error: Option<String>,
}

const VS: &str = r#"#version 330 core
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_nrm;
layout(location = 2) in float a_face;
uniform mat4 u_mvp;
uniform mat4 u_view;
out vec3 v_n;
flat out float v_face;
void main() {
    gl_Position = u_mvp * vec4(a_pos, 1.0);
    v_n = mat3(u_view) * a_nrm;
    v_face = a_face;
}
"#;

const FS: &str = r#"#version 330 core
in vec3 v_n;
flat in float v_face;
uniform int u_mode;
uniform float u_hover;
uniform float u_sel;
uniform float u_sel2;
out vec4 o_color;
void main() {
    if (u_mode == 1) { o_color = vec4(0.10, 0.11, 0.13, 1.0); return; }
    vec3 n = normalize(v_n);
    if (n.z < 0.0) n = -n;
    vec3 base = vec3(0.66, 0.70, 0.76);
    if (abs(v_face - u_sel) < 0.5 || abs(v_face - u_sel2) < 0.5) base = vec3(1.0, 0.56, 0.18);
    else if (abs(v_face - u_hover) < 0.5) base = mix(base, vec3(0.30, 0.62, 1.0), 0.55);
    vec3 l1 = normalize(vec3(0.35, 0.55, 1.0));
    vec3 l2 = normalize(vec3(-0.6, -0.4, 0.4));
    float d = 0.28 + 0.62 * max(dot(n, l1), 0.0) + 0.18 * max(dot(n, l2), 0.0);
    float s = pow(max(dot(n, normalize(l1 + vec3(0.0, 0.0, 1.0))), 0.0), 48.0) * 0.22;
    o_color = vec4(base * d + vec3(s), 1.0);
}
"#;

impl Renderer {
    pub fn new() -> Self {
        Self { program: None, gpu: None, pending: None, error: None }
    }

    /// Queue a model for upload on the next paint (GL work must happen in the paint callback).
    pub fn set_model(&mut self, m: Option<Arc<Model>>, hidden: Vec<bool>) {
        self.pending = Some((m, hidden));
    }

    unsafe fn init(&mut self, gl: &glow::Context) {
        if self.program.is_some() || self.error.is_some() {
            return;
        }
        unsafe {
            let program = gl.create_program().expect("program");
            let mut shaders = vec![];
            for (ty, src) in [(glow::VERTEX_SHADER, VS), (glow::FRAGMENT_SHADER, FS)] {
                let s = gl.create_shader(ty).expect("shader");
                gl.shader_source(s, src);
                gl.compile_shader(s);
                if !gl.get_shader_compile_status(s) {
                    self.error = Some(gl.get_shader_info_log(s));
                    return;
                }
                gl.attach_shader(program, s);
                shaders.push(s);
            }
            gl.link_program(program);
            if !gl.get_program_link_status(program) {
                self.error = Some(gl.get_program_info_log(program));
                return;
            }
            for s in shaders {
                gl.detach_shader(program, s);
                gl.delete_shader(s);
            }
            self.program = Some(program);
        }
    }

    unsafe fn upload(&mut self, gl: &glow::Context, model: Option<&Model>, hidden: &[bool]) {
        let hide = |b: u32| hidden.get(b as usize).copied().unwrap_or(false);
        unsafe {
            if let Some(g) = self.gpu.take() {
                gl.delete_vertex_array(g.vao);
                gl.delete_buffer(g.vbo);
                gl.delete_vertex_array(g.edge_vao);
                gl.delete_buffer(g.edge_vbo);
            }
            let Some(m) = model else { return };

            let mut data: Vec<f32> = Vec::with_capacity(m.tris.len() * 21);
            for (i, t) in m.tris.iter().enumerate() {
                if hide(m.face_body[m.tri_face[i] as usize]) {
                    continue;
                }
                let f = m.tri_face[i] as f32;
                for k in 0..3 {
                    let n = m.tri_normals[i][k];
                    data.extend_from_slice(&[t[k].x, t[k].y, t[k].z, n.x, n.y, n.z, f]);
                }
            }
            let vao = gl.create_vertex_array().unwrap();
            let vbo = gl.create_buffer().unwrap();
            gl.bind_vertex_array(Some(vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
            gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, cast(&data), glow::STATIC_DRAW);
            let stride = 7 * 4;
            gl.enable_vertex_attrib_array(0);
            gl.vertex_attrib_pointer_f32(0, 3, glow::FLOAT, false, stride, 0);
            gl.enable_vertex_attrib_array(1);
            gl.vertex_attrib_pointer_f32(1, 3, glow::FLOAT, false, stride, 12);
            gl.enable_vertex_attrib_array(2);
            gl.vertex_attrib_pointer_f32(2, 1, glow::FLOAT, false, stride, 24);

            let mut lines: Vec<f32> = vec![];
            for (ei, e) in m.edges.iter().enumerate() {
                if hide(m.edge_body[ei]) {
                    continue;
                }
                for w in e.points.windows(2) {
                    lines.extend_from_slice(&[w[0].x, w[0].y, w[0].z, w[1].x, w[1].y, w[1].z]);
                }
            }
            let edge_vao = gl.create_vertex_array().unwrap();
            let edge_vbo = gl.create_buffer().unwrap();
            gl.bind_vertex_array(Some(edge_vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(edge_vbo));
            gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, cast(&lines), glow::STATIC_DRAW);
            gl.enable_vertex_attrib_array(0);
            gl.vertex_attrib_pointer_f32(0, 3, glow::FLOAT, false, 12, 0);

            gl.bind_vertex_array(None);
            gl.bind_buffer(glow::ARRAY_BUFFER, None);
            self.gpu = Some(Gpu {
                vao,
                vbo,
                count: (data.len() / 7) as i32,
                edge_vao,
                edge_vbo,
                edge_count: (lines.len() / 3) as i32,
            });
        }
    }

    pub fn paint(&mut self, gl: &glow::Context, u: &Uniforms) {
        unsafe {
            self.init(gl);
            if let Some((m, hidden)) = self.pending.take() {
                self.upload(gl, m.as_deref(), &hidden);
            }
            gl.clear_color(u.bg[0], u.bg[1], u.bg[2], 1.0);
            gl.clear_depth_f32(1.0);
            gl.depth_mask(true);
            gl.clear(glow::COLOR_BUFFER_BIT | glow::DEPTH_BUFFER_BIT);
            let (Some(p), Some(g)) = (self.program, &self.gpu) else { return };

            gl.enable(glow::DEPTH_TEST);
            gl.depth_func(glow::LEQUAL);
            gl.disable(glow::CULL_FACE);
            gl.disable(glow::BLEND);
            gl.use_program(Some(p));
            let loc = |n: &str| gl.get_uniform_location(p, n);
            gl.uniform_matrix_4_f32_slice(loc("u_mvp").as_ref(), false, &u.mvp.to_cols_array());
            gl.uniform_matrix_4_f32_slice(loc("u_view").as_ref(), false, &u.view.to_cols_array());
            gl.uniform_1_f32(loc("u_hover").as_ref(), u.hover_face);
            gl.uniform_1_f32(loc("u_sel").as_ref(), u.sel_face);
            gl.uniform_1_f32(loc("u_sel2").as_ref(), u.sel_face2);

            gl.uniform_1_i32(loc("u_mode").as_ref(), 0);
            gl.enable(glow::POLYGON_OFFSET_FILL);
            gl.polygon_offset(1.0, 1.0);
            gl.bind_vertex_array(Some(g.vao));
            gl.draw_arrays(glow::TRIANGLES, 0, g.count);
            gl.disable(glow::POLYGON_OFFSET_FILL);

            if u.show_edges && g.edge_count > 0 {
                gl.uniform_1_i32(loc("u_mode").as_ref(), 1);
                gl.bind_vertex_array(Some(g.edge_vao));
                gl.draw_arrays(glow::LINES, 0, g.edge_count);
            }

            gl.bind_vertex_array(None);
            gl.use_program(None);
            gl.disable(glow::DEPTH_TEST);
        }
    }
}

fn cast(v: &[f32]) -> &[u8] {
    // SAFETY: f32 has no padding/invalid bit patterns; u8 has alignment 1.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}
