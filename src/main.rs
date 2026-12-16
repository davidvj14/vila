// The web build leaves out the command line (snapshots, exports), so some of
// what only it uses goes unused there.
#![cfg_attr(target_arch = "wasm32", allow(dead_code))]

mod cad;
// Only the web demo sends parts to a worker (the tests check it natively too).
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
mod cad_wire;
mod editor;
mod lang;
mod platform;
mod render;
mod scene;
mod viewer;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

#[cfg(not(target_arch = "wasm32"))]
use platform::EXAMPLES_DIR;
use platform::{Instant, SystemTime};

use eframe::egui;
use eframe::wgpu;

const EXAMPLE: &str = include_str!("example.vl");
#[cfg(not(target_arch = "wasm32"))]
const USAGE: &str = "usage:
  tesis-v2 [program.vl]                       open the editor (on the built-in example if no file is given)
  tesis-v2 --snapshot out.png [--file prog.vl] [--time 1.5]
                                               render one frame headlessly (the part, for a
                                               program that only defines `part`)
  tesis-v2 --export out.stl --file prog.vl    build a program's `part` and save it as STL,
                                               or as 3MF (with colours) for a .3mf name";

#[cfg(not(target_arch = "wasm32"))]
fn main() -> eframe::Result {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{USAGE}");
        return Ok(());
    }
    if let Some(out) = flag(&args, "--export").or(flag(&args, "--stl")) {
        if let Err(e) = export_stl(out, flag(&args, "--file")) {
            eprintln!("{e}");
            std::process::exit(1);
        }
        return Ok(());
    }
    if let Some(i) = args.iter().position(|a| a == "--snapshot") {
        let out = args.get(i + 1).map_or("snapshot.png", String::as_str);
        let time = flag(&args, "--time").and_then(|t| t.parse().ok()).unwrap_or(1.0);
        if let Err(e) = snapshot(out, time, flag(&args, "--file")) {
            eprintln!("{e}");
            std::process::exit(1);
        }
        return Ok(());
    }
    let file = args.iter().find(|a| !a.starts_with("--")).map(PathBuf::from);

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1400.0, 860.0]).with_title("tesis v2"),
        ..Default::default()
    };
    eframe::run_native("tesis-v2", options, Box::new(move |cc| Ok(Box::new(App::new(cc, file)))))
}

/// The web demo: the editor in a canvas of the page (see `web/index.html`).
#[cfg(target_arch = "wasm32")]
fn main() {
    use wasm_bindgen::JsCast;
    console_error_panic_hook::set_once();
    // The CAD worker (web/cad-worker.js) loads this same module: it only
    // needs `cad_wire::cad_worker`, not the app.
    if web_sys::window().is_none() {
        return;
    }
    eframe::WebLogger::init(log::LevelFilter::Warn).ok();
    wasm_bindgen_futures::spawn_local(async {
        let document = web_sys::window().and_then(|w| w.document()).expect("no document");
        let canvas = document
            .get_element_by_id("app")
            .and_then(|e| e.dyn_into::<web_sys::HtmlCanvasElement>().ok())
            .expect("the page has no <canvas id=\"app\">");
        let file = platform::requested_example();
        let started = eframe::WebRunner::new()
            .start(canvas, eframe::WebOptions::default(), Box::new(move |cc| Ok(Box::new(App::new(cc, file)))))
            .await;
        // Replace the "loading" text with the app, or with what went wrong.
        if let Some(loading) = document.get_element_by_id("loading") {
            match started {
                Ok(()) => loading.remove(),
                Err(e) => loading.set_inner_html(&format!(
                    "<p>The demo couldn't start: {e:?}</p><p>It needs WebGPU or WebGL 2; a recent Chrome, Edge, Safari or Firefox has them.</p>"
                )),
            }
        }
    });
}

#[cfg(not(target_arch = "wasm32"))]
fn flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    let i = args.iter().position(|a| a == name)?;
    args.get(i + 1).map(String::as_str)
}

use platform::modified;

struct App {
    source: String,
    /// The file being edited; `None` for the built-in example.
    path: Option<PathBuf>,
    /// What's on disk, to know whether there are unsaved edits.
    saved_source: String,
    disk_modified: Option<SystemTime>,
    last_disk_check: Instant,
    /// A message about files (save errors, changes on disk).
    notice: Option<String>,
    /// The last program that compiled. It keeps running while you type.
    program: Option<lang::Program>,
    /// Errors and warnings of the latest edit.
    diagnostics: Vec<lang::RenderedDiagnostic>,
    /// Types and names for hover and completion, from the latest edit.
    info: lang::EditorInfo,
    editor: editor::Editor,
    compiled: bool,
    runtime_error: Option<lang::RenderedDiagnostic>,
    /// What `trace` printed in the last frame.
    traces: Vec<String>,
    render_errors: Vec<String>,
    renderer: Option<render::Renderer>,
    texture: Option<egui::TextureId>,
    start: Instant,
    title: String,
    /// Run every edit as it's typed. Off, edits are only checked, and run
    /// with ⌘↵ (for programs that take a while to evaluate).
    live: bool,
    /// The source has edits the running program doesn't have (on-demand mode).
    stale: bool,
    /// How long the last compile took, `part` included.
    last_compile: Duration,
    /// Builds parts off the UI thread.
    cad: cad::Worker,
    part: Option<viewer::PartView>,
    /// The kernel couldn't build the latest part (the last good one stays).
    part_error: Option<String>,
    /// Evaluating `part` failed.
    part_runtime_error: Option<lang::RenderedDiagnostic>,
    part_traces: Vec<String>,
    camera: viewer::OrbitCamera,
    /// Keep the part framed (as it changes, and as the view resizes) until
    /// the camera is moved by hand. Set when a file opens and by Fit.
    auto_frame: bool,
    /// With both `scene` and `part`, which one the viewport shows.
    show_scene: bool,
    edges: bool,
    /// The tree of the part shown (or being built), for the final-quality
    /// build after a preview and for exporting.
    solid: Option<Arc<cad::Solid>>,
    /// When to build the final quality of a part previewed while typing.
    final_at: Option<Instant>,
    /// Points picked on the part for measuring (at most two).
    picks: Vec<glam::Vec3>,
    /// A program from the browser's file picker, when it arrives.
    #[cfg(target_arch = "wasm32")]
    picked: platform::Picked,
    /// What the browser keeps of the editor, to store it again only on changes.
    #[cfg(target_arch = "wasm32")]
    stored: String,
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>, file: Option<PathBuf>) -> Self {
        let renderer = cc.wgpu_render_state.as_ref().map(|rs| render::Renderer::new(&rs.device, &rs.adapter));
        let ctx = cc.egui_ctx.clone();
        let mut app = App {
            source: EXAMPLE.to_string(),
            path: None,
            saved_source: EXAMPLE.to_string(),
            disk_modified: None,
            last_disk_check: Instant::now(),
            notice: None,
            program: None,
            diagnostics: Vec::new(),
            info: lang::EditorInfo::default(),
            editor: editor::Editor::default(),
            compiled: false,
            runtime_error: None,
            traces: Vec::new(),
            render_errors: Vec::new(),
            renderer,
            texture: None,
            start: Instant::now(),
            title: String::new(),
            live: true,
            stale: false,
            last_compile: Duration::ZERO,
            cad: cad::Worker::new(move || ctx.request_repaint()),
            part: None,
            part_error: None,
            part_runtime_error: None,
            part_traces: Vec::new(),
            camera: viewer::OrbitCamera::default(),
            auto_frame: true,
            show_scene: false,
            edges: true,
            solid: None,
            final_at: None,
            picks: Vec::new(),
            #[cfg(target_arch = "wasm32")]
            picked: Default::default(),
            #[cfg(target_arch = "wasm32")]
            stored: String::new(),
        };
        // On the web, the program from the last visit comes back, unless the
        // address asks for another example (`?example=knob`).
        #[cfg(target_arch = "wasm32")]
        let file = match (file, platform::stored_program()) {
            (requested, Some((name, source)))
                if requested.is_none() || requested.as_ref().and_then(|p| p.to_str()) == name.as_deref() =>
            {
                app.path = name.map(PathBuf::from);
                // Edits to an example count as unsaved.
                app.saved_source = match &app.path {
                    Some(p) => platform::read_to_string(p).unwrap_or_else(|_| source.clone()),
                    None => EXAMPLE.to_string(),
                };
                app.source = source;
                app.update_base_dir();
                None
            }
            (requested, _) => requested,
        };
        match file {
            Some(f) => app.open(f),
            None => app.recompile(),
        }
        app
    }

    fn dirty(&self) -> bool {
        self.path.is_some() && self.source != self.saved_source
    }

    /// Compile and run the source, and build the part at final quality.
    fn recompile(&mut self) {
        self.run(cad::Quality::Final);
    }

    /// What an edit does in live mode: the part is built as a preview first,
    /// then at final quality once typing stops for a moment.
    fn run(&mut self, quality: cad::Quality) {
        let start = Instant::now();
        let (result, info) = lang::compile_with_info(&self.source, self.program.as_ref());
        self.info = info;
        self.stale = false;
        match result {
            Ok(program) => {
                self.diagnostics = program.warnings.clone();
                self.program = Some(program);
                self.compiled = true;
                self.update_part(quality);
            }
            Err(diags) => {
                self.diagnostics = diags;
                self.compiled = false;
            }
        }
        self.last_compile = start.elapsed();
    }

    /// On-demand mode: check an edit (errors, hovers) without running it.
    fn check_edit(&mut self) {
        let (diagnostics, info) = lang::check_only(&self.source);
        self.compiled = !diagnostics.iter().any(|d| !d.warning);
        self.diagnostics = diagnostics;
        self.info = info;
        self.stale = true;
    }

    /// Evaluate `part` and hand it to the CAD worker. Only the construction
    /// tree is built here; an unchanged tree isn't rebuilt at all.
    fn update_part(&mut self, quality: cad::Quality) {
        self.part_runtime_error = None;
        self.part_traces.clear();
        self.final_at = None;
        let Some(program) = &self.program else { return };
        if !program.has_part() {
            self.cad.forget();
            self.part = None;
            self.part_error = None;
            self.solid = None;
            return;
        }
        match program.part() {
            Ok((solid, traces)) => {
                self.part_traces = traces;
                self.cad.submit(solid.clone(), quality);
                if quality == cad::Quality::Preview {
                    self.final_at = Some(Instant::now() + Duration::from_millis(600));
                }
                self.solid = Some(solid);
            }
            Err(e) => self.part_runtime_error = Some(e),
        }
    }

    /// Results from the CAD worker, and the final build when typing stopped.
    fn receive_part(&mut self) {
        if let (Some(at), Some(solid)) = (self.final_at, &self.solid) {
            if Instant::now() >= at {
                self.cad.submit(solid.clone(), cad::Quality::Final);
                self.final_at = None;
            }
        }
        let Some(done) = self.cad.poll() else { return };
        match done.result {
            Ok(mesh) => {
                self.part = Some(viewer::PartView::new(mesh));
                self.part_error = None;
            }
            Err(cad::Failure::Error(e)) => self.part_error = Some(e),
            Err(cad::Failure::Cancelled) => {}
        }
    }

    fn open(&mut self, path: PathBuf) {
        match platform::read_to_string(&path) {
            Ok(src) => {
                self.source = src.clone();
                self.saved_source = src;
                self.disk_modified = modified(&path);
                self.path = Some(path);
                self.notice = None;
                self.start = Instant::now();
                self.auto_frame = true;
                self.recompile();
            }
            Err(e) => self.notice = Some(format!("couldn't open {}: {e}", path.display())),
        }
        self.update_base_dir();
    }

    fn open_example(&mut self) {
        self.path = None;
        self.source = EXAMPLE.to_string();
        self.saved_source = self.source.clone();
        self.notice = None;
        self.start = Instant::now();
        self.auto_frame = true;
        self.recompile();
        self.update_base_dir();
    }

    fn update_base_dir(&mut self) {
        let dir = self.path.as_ref().and_then(|p| p.parent()).map(Path::to_path_buf);
        if let Some(r) = &mut self.renderer {
            r.set_base_dir(dir);
        }
    }

    /// Ask before throwing away unsaved edits.
    fn may_discard(&self) -> bool {
        !self.dirty() || platform::confirm("Unsaved changes", "Discard the changes to this program?")
    }

    /// On the web: download the program (the browser keeps the editor's
    /// text anyway, see `stored`).
    #[cfg(target_arch = "wasm32")]
    fn save(&mut self, _choose: bool) {
        let name = self.path.as_ref().and_then(|p| p.file_name()).map_or("program.vl".into(), |n| n.to_string_lossy().to_string());
        match platform::save(&name, ("program", &["vl"]), None, self.source.as_bytes()) {
            Some(Ok(_)) => {
                self.saved_source = self.source.clone();
                self.path = Some(PathBuf::from(name));
                self.notice = None;
            }
            Some(Err(e)) => self.notice = Some(e),
            None => {}
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn save(&mut self, choose: bool) {
        let path = match (&self.path, choose) {
            (Some(p), false) => p.clone(),
            _ => {
                let mut dialog = rfd::FileDialog::new().add_filter("program", &["vl"]).set_file_name("program.vl");
                if let Some(dir) = self.path.as_ref().and_then(|p| p.parent()) {
                    dialog = dialog.set_directory(dir);
                }
                let Some(p) = dialog.save_file() else { return };
                p
            }
        };
        match std::fs::write(&path, &self.source) {
            Ok(()) => {
                self.saved_source = self.source.clone();
                self.disk_modified = modified(&path);
                self.path = Some(path);
                self.notice = None;
                self.update_base_dir();
            }
            Err(e) => self.notice = Some(format!("couldn't save {}: {e}", path.display())),
        }
    }

    /// Pick up edits made in another editor.
    fn check_disk(&mut self) {
        if self.last_disk_check.elapsed() < Duration::from_millis(500) {
            return;
        }
        self.last_disk_check = Instant::now();
        let Some(path) = self.path.clone() else { return };
        let now = modified(&path);
        if now == self.disk_modified {
            return;
        }
        self.disk_modified = now;
        if self.dirty() {
            self.notice = Some("the file changed on disk; not reloaded, because you have unsaved edits".into());
            return;
        }
        if let Ok(src) = platform::read_to_string(&path) {
            if src != self.source {
                self.source = src.clone();
                self.saved_source = src;
                self.recompile();
            }
        }
    }

    fn file_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if ui.button("Open…").clicked() && self.may_discard() {
                self.open_dialog();
            }
            #[cfg(not(target_arch = "wasm32"))]
            {
                if ui.button("Save").clicked() {
                    self.save(false);
                }
                if ui.button("Save as…").clicked() {
                    self.save(true);
                }
            }
            #[cfg(target_arch = "wasm32")]
            if ui.button("Download").on_hover_text("Save the program as a .vl file (⌘S)").clicked() {
                self.save(false);
            }
            ui.menu_button("Examples", |ui| {
                if ui.button("v1 cube (built in)").clicked() && self.may_discard() {
                    self.open_example();
                    ui.close();
                }
                for f in platform::examples() {
                    let name = f.file_name().unwrap().to_string_lossy().to_string();
                    if ui.button(name).clicked() && self.may_discard() {
                        self.open(f);
                        ui.close();
                    }
                }
            });
            ui.separator();
            let was_live = self.live;
            ui.checkbox(&mut self.live, "Live").on_hover_text(
                "Run every edit as you type. Untick it to only check edits as you type, \
                 and run them with ⌘↵: for programs that take a while to evaluate.",
            );
            if self.live && !was_live && self.stale {
                self.recompile();
            }
            if ui.button("▶ Run").on_hover_text("Run the program now (⌘↵)").clicked() {
                self.recompile();
            }
            ui.separator();
            let name = self.path.as_ref().map_or("example (unsaved)".to_string(), |p| {
                p.file_name().map_or_else(|| p.display().to_string(), |n| n.to_string_lossy().to_string())
            });
            let label = if self.dirty() { format!("{name} •") } else { name };
            ui.label(egui::RichText::new(label).monospace());
        });
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn open_dialog(&mut self) {
        let mut dialog = rfd::FileDialog::new().add_filter("program", &["vl"]);
        if Path::new(EXAMPLES_DIR).exists() {
            dialog = dialog.set_directory(EXAMPLES_DIR);
        }
        if let Some(p) = dialog.pick_file() {
            self.open(p);
        }
    }

    /// The browser's picker answers later: see `receive_picked`.
    #[cfg(target_arch = "wasm32")]
    fn open_dialog(&mut self) {
        platform::pick_program(&self.picked);
    }

    /// On the web: a program the file picker delivered, and keeping the
    /// editor's text in the browser.
    #[cfg(target_arch = "wasm32")]
    fn web_files(&mut self) {
        let picked = self.picked.borrow_mut().take();
        if let Some((name, source)) = picked {
            self.path = Some(PathBuf::from(name));
            self.saved_source = source.clone();
            self.source = source;
            self.notice = None;
            self.start = Instant::now();
            self.auto_frame = true;
            self.update_base_dir();
            self.recompile();
        }
        if self.stored != self.source {
            let name = self.path.as_ref().and_then(|p| p.to_str());
            platform::store_program(name, &self.source);
            self.stored = self.source.clone();
        }
    }

    fn editor(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
            let shown = self.editor.show(ui, &mut self.source);
            if shown.changed {
                if self.live {
                    self.run(cad::Quality::Preview);
                } else {
                    self.check_edit();
                }
            }
            // Marks for the latest compile, and for the last runtime errors
            // as long as the program they came from is still the one running
            // (and the text hasn't moved under them).
            let current = self.compiled && !self.stale;
            let runtime = self.runtime_error.iter().chain(&self.part_runtime_error).filter(|_| current);
            let marks: Vec<lang::RenderedDiagnostic> = self.diagnostics.iter().chain(runtime).cloned().collect();
            self.editor.decorate(ui, &shown, &self.source, &marks, &self.info);
        });
    }

    fn console(&mut self, ui: &mut egui::Ui) {
        let (red, yellow) = (editor::ERROR, editor::WARNING);
        let green = egui::Color32::from_rgb(120, 200, 120);
        let mono = |s: &str| egui::RichText::new(s).monospace();
        // A message with a place in the program can be clicked to go there.
        let mut jump = None;
        let mut located = |ui: &mut egui::Ui, text: egui::RichText, at: Option<usize>| {
            match at {
                Some(at) => {
                    let r = ui
                        .add(egui::Label::new(text).sense(egui::Sense::click()))
                        .on_hover_cursor(egui::CursorIcon::PointingHand);
                    if r.clicked() {
                        jump = Some(at);
                    }
                }
                None => {
                    ui.label(text);
                }
            }
        };
        egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
            if let Some(n) = &self.notice {
                ui.label(mono(n).color(yellow));
            }
            for d in &self.diagnostics {
                let at = d.user_span().map(|(s, _)| s);
                located(ui, mono(&d.to_string()).color(if d.warning { yellow } else { red }), at);
            }
            for e in self.runtime_error.iter().chain(&self.part_runtime_error) {
                located(ui, mono(&e.to_string()).color(red), e.user_span().map(|(s, _)| s));
            }
            if let Some(e) = &self.part_error {
                ui.label(mono(&format!("part: {e} (still showing the last part that built)")).color(red));
            }
            for e in &self.render_errors {
                ui.label(mono(e).color(red));
            }
            for t in self.part_traces.iter().chain(&self.traces) {
                ui.label(mono(&format!("trace: {t}")).color(egui::Color32::from_rgb(130, 180, 230)));
            }
            if self.stale {
                let what = if self.compiled { "checked" } else { "not run" };
                ui.label(mono(&format!("edited and {what}: ⌘↵ runs this version (the last run keeps showing)")).color(yellow));
            } else if self.compiled {
                let kept = self.program.as_ref().map_or(0, |p| p.reused());
                let mut status = "✔ compiled".to_string();
                if kept > 0 {
                    status.push_str(&format!(" · kept {kept} value(s) from the previous version"));
                }
                ui.label(mono(&status).color(green));
                if self.live && self.last_compile > Duration::from_millis(250) {
                    let ms = self.last_compile.as_millis();
                    ui.label(
                        mono(&format!("this program took {ms} ms to run; untick Live to type freely and run it with ⌘↵"))
                            .weak(),
                    );
                }
                if let Some(p) = &self.program {
                    for (name, ty) in &p.user_types {
                        // Its definition: where the name starts a line.
                        let at = self.info.hovers.iter().find_map(|(s, e, _)| {
                            let starts_line = *s == 0 || self.source.as_bytes().get(s - 1) == Some(&b'\n');
                            (starts_line && self.source.get(*s..*e) == Some(name.as_str())).then_some(*s)
                        });
                        located(ui, mono(&format!("{name} :: {ty}")).weak(), at);
                    }
                }
            } else if self.program.is_some() {
                ui.label(mono("(still showing the last version that compiled)").weak());
            }
        });
        if let Some(at) = jump {
            self.editor.jump_to(at);
        }
    }

    fn viewport(&mut self, ui: &mut egui::Ui, frame: &eframe::Frame) {
        let (has_scene, has_part) = self.program.as_ref().map_or((false, false), |p| (p.has_scene(), p.has_part()));
        let showing_part = has_part && !(has_scene && self.show_scene);
        if has_part {
            self.part_bar(ui, has_scene, showing_part);
        }

        let rect = ui.available_rect_before_wrap();
        let response = ui.allocate_rect(rect, egui::Sense::click_and_drag());
        let ppp = ui.ctx().pixels_per_point();
        let size = [(rect.width() * ppp).round().max(1.0) as u32, (rect.height() * ppp).round().max(1.0) as u32];
        let aspect = size[0] as f32 / size[1] as f32;
        self.camera.aspect = aspect;
        self.receive_part();
        if self.auto_frame {
            if let Some(p) = &self.part {
                self.camera.fit(p.mesh.bounds);
            }
        }

        let draws = if showing_part {
            self.camera_input(ui, &response, rect);
            self.traces.clear();
            self.runtime_error = None;
            match &self.part {
                Some(part) => part.draws(&self.camera, aspect, self.edges),
                None => Vec::new(),
            }
        } else {
            match &self.program {
                Some(p) if has_scene => {
                    let result = p.scene(self.start.elapsed().as_secs_f32(), aspect);
                    self.traces = p.traces();
                    match result {
                        Ok(draws) => {
                            self.runtime_error = None;
                            draws
                        }
                        Err(e) => {
                            self.runtime_error = Some(e);
                            Vec::new()
                        }
                    }
                }
                _ => Vec::new(),
            }
        };

        let (Some(rs), Some(renderer)) = (frame.wgpu_render_state(), self.renderer.as_mut()) else {
            ui.label("This app needs the wgpu renderer.");
            return;
        };
        let outcome = renderer.render(&rs.device, &rs.queue, size, &draws);
        self.render_errors = outcome.errors;

        let view = renderer.display_view().expect("rendered at least once");
        let mut egui_renderer = rs.renderer.write();
        let id = match self.texture {
            None => *self.texture.insert(egui_renderer.register_native_texture(&rs.device, view, wgpu::FilterMode::Linear)),
            Some(id) => {
                if outcome.target_recreated {
                    egui_renderer.update_egui_texture_from_wgpu_texture(&rs.device, view, wgpu::FilterMode::Linear, id);
                }
                id
            }
        };
        drop(egui_renderer);
        egui::Image::new(egui::load::SizedTexture::new(id, rect.size())).paint_at(ui, rect);
        if showing_part {
            self.draw_picks(ui, rect);
        }
        if showing_part && self.part.is_none() && self.cad.busy() {
            ui.painter().text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "building the part…",
                egui::FontId::proportional(16.0),
                egui::Color32::from_gray(160),
            );
        }
    }

    /// Above the part: what's shown, camera options, export, and the part's
    /// measurements.
    fn part_bar(&mut self, ui: &mut egui::Ui, has_scene: bool, showing_part: bool) {
        ui.horizontal_wrapped(|ui| {
            ui.add_space(6.0);
            if has_scene {
                ui.selectable_value(&mut self.show_scene, false, "Part");
                ui.selectable_value(&mut self.show_scene, true, "Scene");
                ui.separator();
            }
            if !showing_part {
                return;
            }
            if ui.button("Fit").on_hover_text("Frame the part (or double-click it)").clicked() {
                self.auto_frame = true;
            }
            ui.checkbox(&mut self.camera.ortho, "Ortho").on_hover_text("Orthographic projection");
            ui.checkbox(&mut self.edges, "Edges");
            ui.add_enabled_ui(self.solid.is_some(), |ui| {
                ui.menu_button("Export", |ui| {
                    if ui.button("STL…").clicked() {
                        self.export_dialog(Format::Stl);
                        ui.close();
                    }
                    if ui.button("3MF (with colours)…").clicked() {
                        self.export_dialog(Format::ThreeMf);
                        ui.close();
                    }
                });
            });
            ui.separator();
            if self.cad.busy() {
                ui.spinner();
                ui.label("building…");
            }
            if let Some(p) = &self.part {
                let m = &p.mesh;
                let preview = if m.quality == cad::Quality::Preview { "preview · " } else { "" };
                ui.label(
                    egui::RichText::new(format!(
                        "{preview}{} · volume {} · {} triangles · {} ms",
                        viewer::size_label(m.bounds),
                        viewer::number(m.volume),
                        m.triangles.indices.len() / 3,
                        m.elapsed.as_millis()
                    ))
                    .monospace()
                    .weak(),
                );
            }
        });
        // Measuring: click the part for a point, again for a second one.
        if showing_part && !self.picks.is_empty() {
            ui.horizontal_wrapped(|ui| {
                ui.add_space(6.0);
                let text = match self.picks[..] {
                    [a] => format!("A {}  (click a second point to measure; Esc clears)", viewer::point_label(a)),
                    [a, b] => format!(
                        "A {} → B {}: distance {}, Δ {}",
                        viewer::point_label(a),
                        viewer::point_label(b),
                        viewer::number(a.distance(b) as f64),
                        viewer::point_label(b - a)
                    ),
                    _ => String::new(),
                };
                ui.label(egui::RichText::new(text).monospace().color(egui::Color32::from_rgb(240, 200, 90)));
            });
        }
    }

    /// Drag to orbit, right- or shift-drag to pan, scroll to zoom,
    /// double-click to frame the part.
    fn camera_input(&mut self, ui: &egui::Ui, response: &egui::Response, rect: egui::Rect) {
        let d = response.drag_delta();
        let shift = ui.input(|i| i.modifiers.shift);
        let moved = response.dragged() || (response.hovered() && ui.input(|i| i.smooth_scroll_delta.y != 0.0 || i.zoom_delta() != 1.0));
        if moved {
            self.auto_frame = false;
        }
        if response.dragged_by(egui::PointerButton::Primary) && !shift {
            self.camera.orbit(d.x, d.y);
        } else if response.dragged_by(egui::PointerButton::Secondary)
            || response.dragged_by(egui::PointerButton::Middle)
            || (response.dragged_by(egui::PointerButton::Primary) && shift)
        {
            self.camera.pan(d.x, d.y, rect.height());
        }
        if response.hovered() {
            let (scroll, zoom) = ui.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
            if scroll != 0.0 {
                self.camera.zoom(scroll);
            }
            if zoom != 1.0 {
                self.camera.zoom(zoom.ln() * 500.0);
            }
        }
        if response.double_clicked() {
            self.auto_frame = true;
            self.picks.clear();
        } else if response.clicked() {
            self.pick(response, rect);
        }
        if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.picks.clear();
        }
    }

    /// A click on the part picks a point (snapped to a nearby corner); a
    /// click beside it clears the points.
    fn pick(&mut self, response: &egui::Response, rect: egui::Rect) {
        let (Some(part), Some(pos)) = (&self.part, response.interact_pointer_pos()) else { return };
        let rel = (pos - rect.min) / rect.size();
        let ndc = glam::Vec2::new(rel.x * 2.0 - 1.0, 1.0 - rel.y * 2.0);
        let pixels = glam::Vec2::new(rect.width(), rect.height());
        match part.pick(&self.camera, self.camera.aspect, ndc, pixels, 8.0) {
            Some((p, _)) => {
                if self.picks.len() == 2 {
                    self.picks.clear();
                }
                self.picks.push(p);
            }
            None => self.picks.clear(),
        }
    }

    /// The picked points and the line between them, over the viewport.
    fn draw_picks(&self, ui: &egui::Ui, rect: egui::Rect) {
        let view_proj = self.camera.projection(self.camera.aspect) * self.camera.view();
        let on_screen = |p: glam::Vec3| {
            let c = view_proj.project_point3(p);
            rect.min + egui::vec2((c.x + 1.0) / 2.0 * rect.width(), (1.0 - c.y) / 2.0 * rect.height())
        };
        let painter = ui.painter_at(rect);
        let gold = egui::Color32::from_rgb(240, 200, 90);
        let points: Vec<egui::Pos2> = self.picks.iter().map(|p| on_screen(*p)).collect();
        if let [a, b] = points[..] {
            painter.line_segment([a, b], egui::Stroke::new(1.5, gold));
            let d = self.picks[0].distance(self.picks[1]) as f64;
            painter.text(
                a + (b - a) / 2.0 + egui::vec2(8.0, -8.0),
                egui::Align2::LEFT_BOTTOM,
                viewer::number(d),
                egui::FontId::monospace(14.0),
                gold,
            );
        }
        for (p, name) in points.iter().zip(["A", "B"]) {
            painter.circle(*p, 4.0, gold, egui::Stroke::new(1.0, egui::Color32::BLACK));
            painter.text(*p + egui::vec2(7.0, 7.0), egui::Align2::LEFT_TOP, name, egui::FontId::monospace(13.0), gold);
        }
    }

    /// Save the part. A preview is built at final quality first.
    fn export_dialog(&mut self, format: Format) {
        let Some(solid) = self.solid.clone() else { return };
        let (ext, what) = match format {
            Format::Stl => ("stl", "STL"),
            Format::ThreeMf => ("3mf", "3MF"),
        };
        let stem = self.path.as_ref().and_then(|p| p.file_stem()).map_or("part".into(), |s| s.to_string_lossy().to_string());
        let bytes = match &self.part {
            Some(p) if p.mesh.quality == cad::Quality::Final && self.final_at.is_none() && !self.cad.busy() => {
                Ok(format.bytes(&p.mesh.triangles))
            }
            _ => cad::build_part(&solid, None, cad::Quality::Final).map(|m| format.bytes(&m.triangles)),
        };
        let bytes = match bytes {
            Ok(b) => b,
            Err(e) => {
                self.notice = Some(format!("couldn't build the part: {e}"));
                return;
            }
        };
        let dir = self.path.as_ref().and_then(|p| p.parent());
        self.notice = match platform::save(&format!("{stem}.{ext}"), (what, &[ext]), dir, &bytes) {
            Some(Ok(to)) => Some(format!("saved {to}")),
            Some(Err(e)) => Some(format!("couldn't save {e}")),
            None => None,
        };
    }
}

#[derive(Clone, Copy)]
enum Format {
    Stl,
    ThreeMf,
}

impl Format {
    #[cfg(not(target_arch = "wasm32"))]
    fn from_path(path: &str) -> Format {
        if path.to_ascii_lowercase().ends_with(".3mf") { Format::ThreeMf } else { Format::Stl }
    }

    fn bytes(self, t: &cad::Triangles) -> Vec<u8> {
        match self {
            Format::Stl => cad::stl_bytes(t),
            Format::ThreeMf => cad::three_mf_bytes(t, cad::PART_COLOR),
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        if ui.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::S)) {
            self.save(false);
        }
        // Taken before the editor sees it, so it doesn't add a line.
        if ui.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::Enter)) {
            self.recompile();
        }
        self.check_disk();
        #[cfg(target_arch = "wasm32")]
        self.web_files();

        let title = match &self.path {
            Some(p) => format!("tesis v2 — {}{}", p.display(), if self.dirty() { " •" } else { "" }),
            None => "tesis v2".to_string(),
        };
        if title != self.title {
            #[cfg(not(target_arch = "wasm32"))]
            ui.ctx().send_viewport_cmd(egui::ViewportCommand::Title(title.clone()));
            #[cfg(target_arch = "wasm32")]
            if let Some(d) = web_sys::window().and_then(|w| w.document()) {
                d.set_title(&title);
            }
            self.title = title;
        }

        egui::Panel::right("side")
            .resizable(true)
            // At least a usable editor, also when the first frame is tiny
            // (a page that's still laying out).
            .default_size((ui.available_width() * 0.42).max(420.0).min(ui.available_width() * 0.7))
            .min_size(260.0)
            .frame(egui::Frame::side_top_panel(ui.style()).inner_margin(0))
            .show(ui, |ui| {
                egui::Panel::top("file").show(ui, |ui| self.file_bar(ui));
                egui::Panel::bottom("console")
                    .resizable(true)
                    .default_size(200.0)
                    .show(ui, |ui| self.console(ui));
                egui::CentralPanel::no_frame().show(ui, |ui| self.editor(ui));
            });
        egui::CentralPanel::no_frame().show(ui, |ui| self.viewport(ui, frame));

        // The scene is animated, so keep drawing.
        ui.ctx().request_repaint();
    }
}

#[cfg(not(target_arch = "wasm32"))]
/// Render one frame headlessly to a PNG: `tesis-v2 --snapshot out.png [--time 1.5] [--file prog.vl]`.
/// Exits with an error if the program has errors or something couldn't be drawn.
fn snapshot(out: &str, time: f32, file: Option<&str>) -> Result<(), String> {
    let program = compile_file(file)?;
    let (w, h) = (960, 640);
    let aspect = w as f32 / h as f32;
    // A program with only a `part` shows the part, as the editor would.
    let part = if program.has_part() && !program.has_scene() { Some(build_part(&program)?) } else { None };
    let draws = match &part {
        Some(view) => {
            let mut camera = viewer::OrbitCamera { aspect, ..Default::default() };
            camera.fit(view.mesh.bounds);
            view.draws(&camera, aspect, true)
        }
        None => {
            let draws = program.scene(time, aspect).map_err(|e| e.to_string())?;
            for t in program.traces() {
                println!("trace: {t}");
            }
            draws
        }
    };

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        .map_err(|e| format!("no GPU adapter: {e}"))?;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
        .map_err(|e| format!("no GPU device: {e}"))?;

    let mut renderer = render::Renderer::new(&device, &adapter);
    renderer.set_base_dir(file.and_then(|f| Path::new(f).parent()).map(Path::to_path_buf));
    let outcome = renderer.render(&device, &queue, [w, h], &draws);
    renderer.read_pixels(&device, &queue).save(out).map_err(|e| format!("{out}: {e}"))?;
    match &part {
        Some(view) => println!("wrote {out} (part: {})", describe_part(&view.mesh)),
        None => println!("wrote {out} ({} draw calls, t = {time}, {}x MSAA)", draws.len(), renderer.sample_count()),
    }
    if !outcome.errors.is_empty() {
        return Err(outcome.errors.join("\n"));
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
/// Build a program's `part` and write it as binary STL or 3MF (by the file
/// name): `tesis-v2 --export out.3mf --file prog.vl`.
fn export_stl(out: &str, file: Option<&str>) -> Result<(), String> {
    let program = compile_file(file)?;
    if !program.has_part() {
        return Err("the program doesn't define `part`".into());
    }
    let view = build_part(&program)?;
    std::fs::write(out, Format::from_path(out).bytes(&view.mesh.triangles)).map_err(|e| format!("{out}: {e}"))?;
    println!("wrote {out} ({})", describe_part(&view.mesh));
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn compile_file(file: Option<&str>) -> Result<lang::Program, String> {
    let source = match file {
        Some(f) => std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?,
        None => EXAMPLE.to_string(),
    };
    let program = lang::compile(&source, None)
        .map_err(|ds| ds.iter().map(ToString::to_string).collect::<Vec<_>>().join("\n"))?;
    for w in &program.warnings {
        eprintln!("{w}");
    }
    Ok(program)
}

#[cfg(not(target_arch = "wasm32"))]
/// Evaluate and build `part` on this thread.
fn build_part(program: &lang::Program) -> Result<viewer::PartView, String> {
    let (solid, traces): (Arc<cad::Solid>, _) = program.part().map_err(|e| e.to_string())?;
    for t in traces {
        println!("trace: {t}");
    }
    cad::build_part(&solid, None, cad::Quality::Final).map(viewer::PartView::new).map_err(|e| e.to_string())
}

#[cfg(not(target_arch = "wasm32"))]
fn describe_part(m: &cad::PartMesh) -> String {
    format!(
        "{} triangles, {}, volume {}, built in {} ms",
        m.triangles.indices.len() / 3,
        viewer::size_label(m.bounds),
        viewer::number(m.volume),
        m.elapsed.as_millis()
    )
}
