//! The desktop interface (egui): task list | preview with the watermark box and manual selection |
//! settings | log. Heavy work (decoding, detection, LaMa) happens on a thread pool / worker thread; results
//! come back through a channel and are picked up on the next frame.

use crate::detect::{Detector, Sign, WmBox};
use crate::imgio;
use crate::lama::Lama;
use crate::pipeline;
use crate::settings::Settings;
use eframe::egui::{self, Color32, ColorImage, Pos2, Sense, Stroke, StrokeKind, TextureHandle, TextureOptions, Vec2};
use egui::{pos2, Align, Frame, Layout, Rect, UiBuilder};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

const BOX_COLOR: (Color32, Color32, Color32) = (
    Color32::from_rgb(0x00, 0xe6, 0x76),   // auto-detected
    Color32::from_rgb(0xff, 0xb3, 0x00),   // fallback corner
    Color32::from_rgb(0x40, 0xc4, 0xff),   // manual
);
const PREVIEW_MAX: u32 = 1600;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Status {
    Pending,
    Running,
    Done,
    Fallback,
    Manual,
    Error,
    Skipped,
}

impl Status {
    fn text(self) -> &'static str {
        match self {
            Status::Pending => "待处理",
            Status::Running => "处理中…",
            Status::Done => "已去除",
            Status::Fallback => "未检测到→右下角",
            Status::Manual => "已去除（手动）",
            Status::Error => "出错",
            Status::Skipped => "已跳过",
        }
    }

    fn color(self) -> Color32 {
        match self {
            Status::Pending => Color32::GRAY,
            Status::Running => Color32::from_rgb(0xff, 0xb3, 0x00),
            Status::Done | Status::Manual => Color32::from_rgb(0x00, 0xc8, 0x53),
            Status::Fallback => Color32::from_rgb(0xff, 0x8a, 0x00),
            Status::Error => Color32::from_rgb(0xff, 0x53, 0x53),
            Status::Skipped => Color32::LIGHT_GRAY,
        }
    }
}

struct Item {
    path: PathBuf,
    name: String,
    size: (u32, u32),
    status: Status,
    out: Option<PathBuf>,
    error: Option<String>,
    info: Option<WmBox>,
    manual: Option<(i32, i32, i32, i32)>,
    seconds: f64,
    thumb: Option<TextureHandle>,
    full: Option<(TextureHandle, f32)>,     // original scaled for the preview, with its scale
    out_tex: Option<(TextureHandle, f32)>,  // the result, loaded on demand
}

enum Msg {
    Thumb { idx: usize, image: ColorImage, info: Result<WmBox, String>, size: (u32, u32) },
    Full { idx: usize, image: ColorImage, scale: f32 },
    OutTex { idx: usize, image: ColorImage, scale: f32 },
    Started(usize),
    Cancelled(usize),
    Done { idx: usize, result: Result<(WmBox, PathBuf), String>, seconds: f64 },
    Skipped(usize),
    Log(String),
}

#[derive(Clone)]
struct RunCfg {
    threshold: f32,
    fallback: bool,
    settings: Settings,
}

enum Cmd {
    Run(Vec<(usize, PathBuf, Option<(i32, i32, i32, i32)>)>, RunCfg, Arc<AtomicBool>),
}

pub struct App {
    items: Vec<Item>,
    selected: Option<usize>,
    settings: Settings,
    det: Arc<Detector>,
    tx: mpsc::Sender<Msg>,
    rx: mpsc::Receiver<Msg>,
    run_tx: mpsc::Sender<Cmd>,
    ctx: egui::Context,
    pool: rayon::ThreadPool,
    show_original: bool,
    hold_original: bool,
    manual_mode: bool,
    drag_start: Option<Pos2>,
    zoom: f32,
    running: bool,
    cancel: Arc<AtomicBool>,
    run_total: usize,
    run_done: usize,
    summary: String,
    log: Vec<String>,
    show_log: bool,
    pending_jobs: usize,
    selftest: bool,
}

pub fn run(cli: crate::Cli) -> anyhow::Result<()> {
    let selftest = cli.selftest_gui;
    panic_hook();
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("豆包图片去水印")
            .with_inner_size([1280.0, 820.0])
            .with_min_inner_size([900.0, 600.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };
    let cli = Arc::new(Mutex::new(cli));
    if selftest {
        let _ = std::fs::write(crate::app_dir().join("selftest-gui.log"), format!("{} entry: start\n", crate::selftest::now()));
    }
    eframe::run_native("豆包图片去水印", options, Box::new(move |cc| {
        install_fonts(&cc.egui_ctx);
        let mut app = App::new(cc, cli.clone());
        app.selftest = selftest;
        if selftest {
            app.add_paths(&crate::selftest::sample_paths());
            app.start();
        }
        Ok(Box::new(app))
    }))
    .map_err(|e| anyhow::anyhow!("界面启动失败: {e:?}"))?;
    if selftest {
        std::process::exit(SELFTEST_EXIT.load(Ordering::SeqCst));
    }
    Ok(())
}

/// The GUI self test needs a specific exit code; the event loop's own exit code is always 0.
fn selftest_exit(code: i32) {
    SELFTEST_EXIT.store(code, Ordering::SeqCst);
}

static SELFTEST_EXIT: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
static SELFTEST_DONE: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();

/// Write panics to error.log next to the executable (a windowed exe has no console).
fn panic_hook() {
    std::panic::set_hook(Box::new(|info| {
        let _ = std::fs::write(crate::app_dir().join("error.log"), format!("{info}\n"));
    }));
}

/// Chinese glyphs from a system font (egui ships Latin only): the first candidate that exists wins.
fn install_fonts(ctx: &egui::Context) {
    #[cfg(target_os = "macos")]
    let candidates: &[&str] = &["/System/Library/Fonts/Hiragino Sans GB.ttc", "/System/Library/Fonts/STHeiti Light.ttc",
                                "/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/Supplemental/Songti.ttc"];
    #[cfg(target_os = "windows")]
    let candidates: &[&str] = &["C:\\Windows\\Fonts\\msyh.ttc", "C:\\Windows\\Fonts\\msyhbd.ttc", "C:\\Windows\\Fonts\\simsun.ttc",
                                "C:\\Windows\\Fonts\\simhei.ttf", "C:\\Windows\\Fonts\\Deng.ttf", "C:\\Windows\\Fonts\\msjh.ttc"];
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    let candidates: &[&str] = &["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"];
    for path in candidates {
        if let Ok(bytes) = std::fs::read(path) {
            let mut fonts = egui::FontDefinitions::default();
            fonts.font_data.insert("cjk".to_owned(), Arc::new(egui::FontData::from_owned(bytes)));
            for family in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
                fonts.families.entry(family).or_default().insert(0, "cjk".to_owned());
            }
            ctx.set_fonts(fonts);
            return;
        }
    }
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>, cli: Arc<Mutex<crate::Cli>>) -> Self {
        let (tx, rx) = mpsc::channel();
        let (run_tx, run_rx) = mpsc::channel::<Cmd>();
        let worker_tx = tx.clone();
        std::thread::spawn(move || worker(run_rx, worker_tx));
        let settings = Settings::load();
        if let Some([x, y, w, h]) = settings.window {
            cc.egui_ctx.send_viewport_cmd(egui::ViewportCommand::OuterPosition(egui::pos2(x, y)));
            cc.egui_ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(egui::vec2(w, h)));
        }
        let mut app = App {
            items: Vec::new(),
            selected: None,
            settings,
            det: Arc::new(Detector::new().expect("template")),
            tx: tx.clone(),
            rx,
            run_tx,
            ctx: cc.egui_ctx.clone(),
            pool: rayon::ThreadPoolBuilder::new().num_threads((std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)).min(8)).build().unwrap(),
            show_original: false,
            hold_original: false,
            manual_mode: false,
            drag_start: None,
            zoom: 1.0,
            running: false,
            cancel: Arc::new(AtomicBool::new(false)),
            run_total: 0,
            run_done: 0,
            summary: String::new(),
            log: Vec::new(),
            show_log: false,
            pending_jobs: 0,
            selftest: false,
        };
        let cli = cli.lock().unwrap().clone();
        if !cli.paths.is_empty() {
            app.add_paths(&cli.paths);
        }
        app
    }

    fn log(&mut self, line: impl Into<String>) {
        self.log.push(line.into());
    }

    fn add_paths(&mut self, paths: &[PathBuf]) {
        let files = crate::collect_inputs(paths, self.settings.recursive);
        let n = files.len();
        for path in files {
            if self.items.iter().any(|it| it.path == path) {
                continue;
            }
            let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("?").to_string();
            let idx = self.items.len();
            self.items.push(Item { path: path.clone(), name, size: (0, 0), status: Status::Pending, out: None, error: None, info: None,
                                   manual: None, seconds: 0.0, thumb: None, full: None, out_tex: None });
            self.schedule_thumb(idx, &path);
        }
        if n > 0 {
            self.log(format!("添加了 {n} 张图片"));
            if self.selected.is_none() {
                self.selected = Some(0);
            }
        }
    }

    // ---- background work ----------------------------------------------------------------------------------------
    fn schedule_thumb(&mut self, idx: usize, path: &Path) {
        let (tx, det, ctx) = (self.tx.clone(), self.det.clone(), self.ctx.clone());
        let (path, threshold, fallback) = (path.to_path_buf(), self.settings.threshold, self.settings.fallback);
        self.pending_jobs += 1;
        self.pool.spawn(move || {
            let msg = match imgio::load(&path) {
                Ok(loaded) => {
                    let size = loaded.rgb.dimensions();
                    let t = image::imageops::thumbnail(&loaded.rgb, 150, 150);
                    let info = det.find(&loaded.rgb, threshold, fallback).map_err(|e| format!("{e:#}"));
                    Msg::Thumb { idx, image: color_image(&t), info, size }
                }
                Err(e) => Msg::Thumb { idx, image: ColorImage::from_rgb([1, 1], &[0, 0, 0]), info: Err(format!("{e:#}")), size: (0, 0) },
            };
            let _ = tx.send(msg);
            ctx.request_repaint();
        });
    }

    fn schedule_full(&mut self, idx: usize) {
        let Some(item) = self.items.get(idx) else { return };
        if item.full.is_some() || item.size.0 == 0 {
            return;
        }
        let (tx, ctx, path) = (self.tx.clone(), self.ctx.clone(), item.path.clone());
        let w = item.size.0;
        self.pending_jobs += 1;
        self.pool.spawn(move || {
            if let Ok(loaded) = imgio::load(&path) {
                let small = image::DynamicImage::ImageRgb8(loaded.rgb).resize(PREVIEW_MAX, PREVIEW_MAX, image::imageops::FilterType::Triangle).to_rgb8();
                let scale = small.width() as f32 / w as f32;
                let _ = tx.send(Msg::Full { idx, image: color_image(&small), scale });
            }
            ctx.request_repaint();
        });
    }

    fn schedule_out(&mut self, idx: usize) {
        let Some(item) = self.items.get(idx) else { return };
        let Some(out) = item.out.clone() else { return };
        if item.out_tex.is_some() {
            return;
        }
        let (tx, ctx, w) = (self.tx.clone(), self.ctx.clone(), item.size.0);
        self.pending_jobs += 1;
        self.pool.spawn(move || {
            if let Ok(loaded) = imgio::load(&out) {
                let small = image::DynamicImage::ImageRgb8(loaded.rgb).resize(PREVIEW_MAX, PREVIEW_MAX, image::imageops::FilterType::Triangle).to_rgb8();
                let scale = small.width() as f32 / w as f32;
                let _ = tx.send(Msg::OutTex { idx, image: color_image(&small), scale });
            }
            ctx.request_repaint();
        });
    }

    fn start(&mut self) {
        let pending: Vec<(usize, PathBuf, Option<(i32, i32, i32, i32)>)> = self.items.iter().enumerate()
            .filter(|(_, it)| it.status == Status::Pending)
            .map(|(i, it)| (i, it.path.clone(), it.manual)).collect();
        if pending.is_empty() {
            self.summary = "没有待处理的图片".into();
            return;
        }
        for (idx, _, _) in &pending {
            self.items[*idx].status = Status::Running;
            self.items[*idx].error = None;
        }
        self.running = true;
        self.run_total = pending.len();
        self.run_done = 0;
        self.summary.clear();
        self.cancel = Arc::new(AtomicBool::new(false));
        let cfg = RunCfg { threshold: self.settings.threshold, fallback: self.settings.fallback, settings: self.settings.clone() };
        let _ = self.run_tx.send(Cmd::Run(pending, cfg, self.cancel.clone()));
    }

    fn select(&mut self, idx: usize) {
        self.selected = Some(idx);
        self.zoom = 1.0;
        self.schedule_full(idx);
        if self.items[idx].status == Status::Done || self.items[idx].status == Status::Manual {
            self.schedule_out(idx);
        }
    }

    fn retry_selected(&mut self) {
        if let Some(i) = self.selected {
            let (path, redetect) = {
                let it = &mut self.items[i];
                it.status = Status::Pending;
                it.error = None;
                it.out = None;
                it.out_tex = None;
                it.seconds = 0.0;
                (it.path.clone(), it.manual.is_none())
            };
            if redetect {
                self.schedule_thumb(i, &path);
            }
        }
    }

    fn remove_selected(&mut self) {
        if let Some(i) = self.selected.take() {
            self.items.remove(i);
            self.selected = Some(i.min(self.items.len().saturating_sub(1))).filter(|_| !self.items.is_empty());
        }
    }

    // ---- messages from the background ----------------------------------------------------------------------------
    fn drain(&mut self) {
        while let Ok(msg) = self.rx.try_recv() {
            self.pending_jobs = self.pending_jobs.saturating_sub(1);
            match msg {
                Msg::Thumb { idx, image, info, size } => {
                    if let Some(it) = self.items.get_mut(idx) {
                        let tex = self.ctx.load_texture(format!("thumb-{idx}"), image, TextureOptions::LINEAR);
                        it.thumb = Some(tex);
                        it.size = size;
                        match info {
                            Ok(b) => it.info = Some(b),
                            Err(e) => {
                                it.status = Status::Error;
                                it.error = Some(e);
                            }
                        }
                    }
                    if self.selected == Some(idx) {
                        self.schedule_full(idx);
                    }
                }
                Msg::Full { idx, image, scale } => {
                    if let Some(it) = self.items.get_mut(idx) {
                        it.full = Some((self.ctx.load_texture(format!("full-{idx}"), image, TextureOptions::LINEAR), scale));
                    }
                }
                Msg::OutTex { idx, image, scale } => {
                    if let Some(it) = self.items.get_mut(idx) {
                        it.out_tex = Some((self.ctx.load_texture(format!("out-{idx}"), image, TextureOptions::LINEAR), scale));
                    }
                }
                Msg::Started(idx) => {
                    if let Some(it) = self.items.get_mut(idx) {
                        it.status = Status::Running;
                    }
                }
                Msg::Skipped(idx) => {
                    if let Some(it) = self.items.get_mut(idx) {
                        it.status = Status::Skipped;
                    }
                    self.run_done += 1;
                }
                Msg::Cancelled(idx) => {
                    if let Some(it) = self.items.get_mut(idx) {
                        it.status = Status::Pending;
                    }
                    self.run_done += 1;
                }
                Msg::Done { idx, result, seconds } => {
                    if let Some(it) = self.items.get_mut(idx) {
                        it.seconds = seconds;
                        match result {
                            Ok((info, out)) => {
                                it.status = if info.manual { Status::Manual } else if info.found { Status::Done } else { Status::Fallback };
                                it.info = Some(info);
                                it.out = Some(out);
                                if self.selected == Some(idx) {
                                    self.schedule_out(idx);
                                }
                            }
                            Err(e) => {
                                it.status = Status::Error;
                                it.error = Some(e);
                            }
                        }
                    }
                    self.run_done += 1;
                }
                Msg::Log(line) => self.log.push(line),
            }
        }
        if self.running && self.run_done >= self.run_total {
            self.running = false;
            let (done, errors, skipped) = self.items.iter().fold((0, 0, 0), |a, it| match it.status {
                Status::Done | Status::Fallback | Status::Manual => (a.0 + 1, a.1, a.2),
                Status::Error => (a.0, a.1 + 1, a.2),
                Status::Skipped => (a.0, a.1, a.2 + 1),
                _ => a,
            });
            let cancelled = self.cancel.load(Ordering::SeqCst);
            self.summary = format!("{}：去除 {done} 张，出错 {errors} 张，跳过 {skipped} 张", if cancelled { "已取消" } else { "完成" });
            self.log(self.summary.clone());
        }
    }

    // ---- widgets -------------------------------------------------------------------------------------------------
    fn status_bar(&mut self, ui: &mut egui::Ui) {
        let text = match self.selected.and_then(|i| self.items.get(i)) {
            Some(it) => {
                let mut s = match it.status {
                    Status::Error => format!("出错：{}", it.error.clone().unwrap_or_default()),
                    Status::Skipped => "已存在，跳过".into(),
                    Status::Pending => "待处理".into(),
                    _ => describe(&it.info, it.seconds),
                };
                if let Some(e) = &it.error {
                    if it.status != Status::Error {
                        s = format!("{s}  ({e})");
                    }
                }
                s
            }
            None => self.summary.clone(),
        };
        if !self.summary.is_empty() && self.selected.is_none() {
            ui.colored_label(Color32::LIGHT_BLUE, &self.summary);
        }
        ui.label(text);
    }

    fn list_panel(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if ui.button("添加图片…").clicked() {
                let files = rfd::FileDialog::new().add_filter("图片", imgio::IMAGE_EXTS).pick_files();
                if let Some(files) = files {
                    self.add_paths(&files);
                }
            }
            if ui.button("添加文件夹…").clicked() {
                if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                    self.add_paths(&[dir]);
                }
            }
        });
        ui.horizontal(|ui| {
            if ui.button("重试选中").clicked() {
                self.retry_selected();
            }
            if ui.button("移除").clicked() {
                self.remove_selected();
            }
            if ui.button("清空").clicked() {
                self.items.clear();
                self.selected = None;
            }
        });
        ui.separator();
        let mut actions: Vec<(usize, ListAction)> = Vec::new();
        let mut sel = self.selected;
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            for (idx, it) in self.items.iter().enumerate() {
                let is_sel = sel == Some(idx);
                let frame = if is_sel { Frame::NONE.fill(Color32::from_rgb(0x2d, 0x4f, 0x8a)).corner_radius(4.0).inner_margin(4.0) }
                             else { Frame::NONE.inner_margin(4.0) };
                let resp = frame.show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.add_space(4.0);
                        match &it.thumb {
                            Some(t) => {
                                ui.add(egui::Image::new(t).fit_to_exact_size(egui::vec2(40.0, 40.0)));
                            }
                            None => {
                                ui.allocate_exact_size(egui::vec2(40.0, 40.0), Sense::hover());
                            }
                        }
                        ui.vertical(|ui| {
                            ui.add(egui::Label::new(egui::RichText::new(&it.name).strong()).truncate());
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 12.0;
                                if it.size.0 > 0 {
                                    ui.label(egui::RichText::new(format!("{}×{}", it.size.0, it.size.1)).small());
                                }
                                ui.colored_label(it.status.color(), it.status.text());
                                if it.seconds > 0.0 {
                                    ui.label(egui::RichText::new(format!("{:.1}s", it.seconds)).small());
                                }
                            });
                        });
                    })
                }).response;
                let resp = ui.interact(resp.rect, resp.id.with("row-click"), Sense::click());
                if resp.clicked() {
                    sel = Some(idx);
                    self.zoom = 1.0;
                }
                resp.context_menu(|ui| {
                    if ui.button("重新处理这张").clicked() {
                        actions.push((idx, ListAction::Retry));
                        ui.close();
                    }
                    if ui.button("打开原图位置").clicked() {
                        actions.push((idx, ListAction::Reveal));
                        ui.close();
                    }
                    if ui.button("移除").clicked() {
                        actions.push((idx, ListAction::Remove));
                        ui.close();
                    }
                });
                if it.status == Status::Error {
                    resp.on_hover_text(it.error.clone().unwrap_or_default());
                }
                ui.add_space(2.0);
            }
        });
        for (idx, action) in actions {
            match action {
                ListAction::Retry => {
                    self.selected = Some(idx);
                    self.retry_selected();
                }
                ListAction::Reveal => reveal(&self.items[idx].path),
                ListAction::Remove => {
                    self.items.remove(idx);
                    self.selected = None;
                }
            }
        }
        if sel != self.selected {
            if let Some(i) = sel {
                self.select(i);
            }
        }
    }

    fn toolbar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let has = self.selected.is_some_and(|i| self.items[i].out_tex.is_some());
            if ui.add_enabled(has, egui::Button::selectable(self.show_original, "显示原图")).clicked() {
                self.show_original = !self.show_original;
            }
            let hold = ui.add_enabled(has, egui::Button::new("按住看原图"));
            let holding = hold.is_pointer_button_down_on();
            self.hold_original = holding;
            ui.separator();
            ui.checkbox(&mut self.settings.show_box, "显示处理区域");
            ui.separator();
            if ui.add(egui::Button::selectable(self.manual_mode, "手动框选")).clicked() {
                self.manual_mode = !self.manual_mode;
            }
            if ui.button("恢复自动检测").clicked() {
                if let Some(i) = self.selected {
                    self.items[i].manual = None;
                    self.items[i].status = Status::Pending;
                    let path = self.items[i].path.clone();
                    self.schedule_thumb(i, &path);
                }
                self.manual_mode = false;
            }
            ui.separator();
            if ui.small_button("−").clicked() {
                self.zoom = (self.zoom / 1.5).max(1.0);
            }
            ui.label(format!("{:.1}×", self.zoom));
            if ui.small_button("+").clicked() {
                self.zoom = (self.zoom * 1.5).min(12.0);
            }
            if ui.small_button("适合窗口").clicked() {
                self.zoom = 1.0;
            }
            if ui.button("打开所在文件夹").clicked() {
                if let Some(it) = self.selected.and_then(|i| self.items.get(i)) {
                    reveal(&it.path);
                }
            }
        });
    }

    fn preview(&mut self, ui: &mut egui::Ui) {
        let Some(idx) = self.selected else {
            ui.centered_and_justified(|ui| {
                ui.label(egui::RichText::new("把图片或文件夹拖到这里\n或点左侧「添加图片…」").weak().text_style(egui::TextStyle::Heading));
            });
            return;
        };
        // Ctrl/Cmd + wheel zooms
        let zoom_delta = ui.input(|i| if i.modifiers.ctrl || i.modifiers.command { i.smooth_scroll_delta.y } else { 0.0 });
        if zoom_delta != 0.0 {
            self.zoom = ((self.zoom * (1.0 + zoom_delta / 400.0)).clamp(1.0, 12.0) * 10.0).round() / 10.0;
        }
        let (full, out_tex, info, manual, status) = {
            let it = &self.items[idx];
            (it.full.clone(), it.out_tex.clone(), it.info.clone(), it.manual, it.status)
        };
        let shown = if self.show_original || self.hold_original { full.clone() } else { out_tex.clone().or_else(|| full.clone()) };
        let Some((tex, scale)) = shown else {
            ui.centered_and_justified(|ui| ui.spinner());
            return;
        };
        let (tw, th) = (tex.resolution_vec2().x, tex.resolution_vec2().y);
        let avail = ui.available_size() - Vec2::new(16.0, 16.0);
        let fit = (avail.x / tw).min(avail.y / th).min(1.0);
        let display = Vec2::new(tw, th) * fit * self.zoom;
        let mut box_to_set: Option<Option<(i32, i32, i32, i32)>> = None;
        egui::ScrollArea::both().auto_shrink([false, false]).show(ui, |ui| {
            ui.vertical_centered(|ui| {
                ui.add_space(8.0);
                let resp = ui.add(egui::Image::new(&tex).fit_to_exact_size(display).sense(Sense::click_and_drag()));
                let rect = resp.rect;
                // manual box: drag on the image (image pixels, relative to the original size)
                if self.manual_mode {
                    if resp.drag_started() {
                        self.drag_start = resp.interact_pointer_pos();
                    }
                    if resp.drag_stopped() {
                        if let (Some(start), Some(end)) = (self.drag_start, resp.interact_pointer_pos()) {
                            let a = (start - rect.min) / (fit * self.zoom) / scale;
                            let b = (end - rect.min) / (fit * self.zoom) / scale;
                            let (x0, x1) = (a.x.min(b.x), a.x.max(b.x));
                            let (y0, y1) = (a.y.min(b.y), a.y.max(b.y));
                            if (x1 - x0) >= 6.0 && (y1 - y0) >= 4.0 {
                                box_to_set = Some(Some((x0 as i32, y0 as i32, ((x1 - x0).ceil()) as i32, ((y1 - y0).ceil()) as i32)));
                            }
                        }
                        self.drag_start = None;
                    }
                    if let (Some(start), Some(cur)) = (self.drag_start, resp.hover_pos()) {
                        let r = egui::Rect::from_two_pos(start, cur);
                        ui.painter().rect_stroke(r, 0.0, Stroke::new(1.5, BOX_COLOR.2), StrokeKind::Inside);
                    }
                }
                // the watermark box
                if self.settings.show_box {
                    let kind = if manual.is_some() || status == Status::Manual { 2 } else if matches!(info.as_ref().map(|b| (b.found, b.manual)), Some((false, false))) { 1 } else { 0 };
                    if let Some(b) = &info {
                        if b.w > 0 {
                            let min = rect.min + Vec2::new(b.x as f32, b.y as f32) * scale * fit * self.zoom;
                            let size = Vec2::new(b.w as f32, b.h as f32) * scale * fit * self.zoom;
                            let r = egui::Rect::from_min_size(min, size);
                            ui.painter().with_clip_rect(rect).rect_stroke(r, 0.0, Stroke::new(2.0 / self.zoom.max(1.0), BOX_COLOR.kind_color(kind)), StrokeKind::Inside);
                            let label = match kind {
                                2 => "手动框选".to_string(),
                                1 => format!("未检测到 → 默认右下角  score={:.2}", b.score),
                                _ => format!("水印  score={:.2}  {}×{}", b.score, b.w, b.h),
                            };
                            // the label sits above the box; near the top / right edge of the image it moves inside instead of being clipped
                            let color = BOX_COLOR.kind_color(kind);
                            let galley = ui.painter().layout_no_wrap(label, egui::FontId::proportional(12.0), color);
                            let mut pos = egui::pos2(r.min.x, r.min.y - 4.0 - galley.size().y);
                            if pos.x + galley.size().x > rect.right() {
                                pos.x = rect.right() - galley.size().x;
                            }
                            if pos.y < rect.top() {
                                pos.y = r.max.y + 4.0;
                            }
                            ui.painter().with_clip_rect(rect).galley(pos, galley, color);
                        }
                    }
                }
                resp.on_hover_text(if self.manual_mode { "在图上拖一个框住水印" } else { "Ctrl/⌘ + 滚轮缩放" });
                ui.add_space(8.0);
            });
        });
        if let Some(b) = box_to_set {
            self.items[idx].manual = b;
            self.items[idx].info = b.map(|(x, y, w, h)| WmBox { score: 0.0, sign: Sign::None, scale: 1.0, x, y, w, h, found: true, manual: true });
            self.items[idx].status = Status::Pending;
            self.items[idx].out_tex = None;
            self.log(format!("手动框选：{:?}", b.unwrap()));
        }
    }

    fn settings_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading("设置");
        ui.add_space(6.0);
        ui.label(egui::RichText::new("找水印").strong());
        ui.add(egui::Slider::new(&mut self.settings.threshold, 0.2..=0.8).text("检测阈值"));
        ui.checkbox(&mut self.settings.fallback, "没检测到时按默认右下角位置处理");
        ui.add_space(6.0);
        ui.label(egui::RichText::new("输出").strong());
        ui.horizontal(|ui| {
            ui.label("位置");
            egui::ComboBox::from_id_salt("output_mode").selected_text(if self.settings.output_mode == "custom" { "指定文件夹" } else { "原图旁「去水印」" }).show_ui(ui, |ui| {
                ui.selectable_value(&mut self.settings.output_mode, "beside".into(), "原图旁「去水印」");
                ui.selectable_value(&mut self.settings.output_mode, "custom".into(), "指定文件夹");
            });
        });
        if self.settings.output_mode == "custom" {
            ui.horizontal(|ui| {
                let mut dir = self.settings.output_dir.clone();
                if ui.add(egui::TextEdit::singleline(&mut dir).desired_width(160.0)).changed() {
                    self.settings.output_dir = dir;
                }
                if ui.small_button("浏览…").clicked() {
                    if let Some(d) = rfd::FileDialog::new().pick_folder() {
                        self.settings.output_dir = d.to_string_lossy().to_string();
                    }
                }
            });
        }
        ui.horizontal(|ui| {
            ui.label("文件名");
            egui::ComboBox::from_id_salt("naming").selected_text(if self.settings.naming == "suffix" { "加后缀" } else { "保持原名" }).show_ui(ui, |ui| {
                ui.selectable_value(&mut self.settings.naming, "keep".into(), "保持原名");
                ui.selectable_value(&mut self.settings.naming, "suffix".into(), "加后缀");
            });
            if self.settings.naming == "suffix" {
                let mut s = self.settings.suffix.clone();
                if ui.add(egui::TextEdit::singleline(&mut s).desired_width(80.0)).changed() {
                    self.settings.suffix = s;
                }
            }
        });
        ui.horizontal(|ui| {
            ui.label("格式");
            egui::ComboBox::from_id_salt("format").selected_text(match self.settings.format.as_str() { "png" => "PNG", "jpg" => "JPG", _ => "保持原格式" }).show_ui(ui, |ui| {
                ui.selectable_value(&mut self.settings.format, "keep".into(), "保持原格式");
                ui.selectable_value(&mut self.settings.format, "png".into(), "PNG");
                ui.selectable_value(&mut self.settings.format, "jpg".into(), "JPG");
            });
        });
        let mut q = self.settings.jpeg_quality as i32;
        if ui.add(egui::Slider::new(&mut q, 60..=100).text("JPG 质量")).changed() {
            self.settings.jpeg_quality = q as u8;
        }
        ui.horizontal(|ui| {
            ui.label("同名文件");
            egui::ComboBox::from_id_salt("on_exist").selected_text(match self.settings.on_exist.as_str() { "overwrite" => "覆盖", "number" => "编号 (_2, _3…)", _ => "跳过" }).show_ui(ui, |ui| {
                ui.selectable_value(&mut self.settings.on_exist, "skip".into(), "跳过");
                ui.selectable_value(&mut self.settings.on_exist, "overwrite".into(), "覆盖");
                ui.selectable_value(&mut self.settings.on_exist, "number".into(), "编号 (_2, _3…)");
            });
        });
        ui.checkbox(&mut self.settings.recursive, "添加文件夹时包含子文件夹");
        ui.add_space(6.0);
        if ui.button("恢复默认设置").clicked() {
            let window = self.settings.window;
            self.settings = Settings::default();
            self.settings.window = window;
        }
    }

    fn bottom_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let can_start = !self.running && self.items.iter().any(|it| it.status == Status::Pending);
            if ui.add_enabled(can_start, egui::Button::new("开始处理")).clicked() {
                self.start();
            }
            if self.running {
                if ui.button("取消").clicked() {
                    self.cancel.store(true, Ordering::SeqCst);
                    self.summary = "正在取消…".into();
                }
                let p = self.run_done as f32 / self.run_total.max(1) as f32;
                ui.add(egui::ProgressBar::new(p).desired_width(160.0).show_percentage());
                ui.label(format!("{}/{}", self.run_done, self.run_total));
            } else {
                let pending = self.items.iter().filter(|it| it.status == Status::Pending).count();
                ui.label(egui::RichText::new(format!("{pending} 张待处理")).weak());
            }
            ui.separator();
            if ui.add_enabled(self.selected.and_then(|i| self.items.get(i)).and_then(|it| it.out.as_ref()).is_some(), egui::Button::new("打开输出文件夹")).clicked() {
                if let Some(out) = self.selected.and_then(|i| self.items.get(i)).and_then(|it| it.out.as_ref()) {
                    if let Some(dir) = out.parent() {
                        reveal(dir);
                    }
                }
            }
            if ui.add(egui::Button::selectable(self.show_log, "日志")).clicked() {
                self.show_log = !self.show_log;
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                self.status_bar(ui);
            });
        });
        if self.show_log {
            ui.separator();
            egui::ScrollArea::vertical().max_height(140.0).stick_to_bottom(true).show(ui, |ui| {
                for line in &self.log {
                    ui.label(egui::RichText::new(line).small());
                }
            });
        }
    }
}

enum ListAction {
    Retry,
    Reveal,
    Remove,
}

trait BoxColor {
    fn kind_color(&self, kind: usize) -> Color32;
}
impl BoxColor for (Color32, Color32, Color32) {
    fn kind_color(&self, kind: usize) -> Color32 {
        match kind {
            0 => self.0,
            1 => self.1,
            _ => self.2,
        }
    }
}

fn describe_item(it: &Item) -> String {
    describe(&it.info, it.seconds)
}

fn describe(info: &Option<WmBox>, seconds: f64) -> String {
    match info {
        Some(b) if b.manual => format!("手动框选  位置=({},{})  大小={}×{}  {seconds:.1}s", b.x, b.y, b.w, b.h),
        Some(b) if b.found => format!("已去除  score={:.2}  位置=({},{})  大小={}×{}  {seconds:.1}s", b.score, b.x, b.y, b.w, b.h),
        Some(b) => format!("未检测到水印，按右下角默认位置处理（score={:.2}）  {seconds:.1}s", b.score),
        None => String::new(),
    }
}

fn color_image(img: &image::RgbImage) -> ColorImage {
    let (w, h) = img.dimensions();
    ColorImage::from_rgb([w as usize, h as usize], img.as_raw())
}

/// Show the file in the platform's file manager.
fn reveal(path: &Path) {
    #[cfg(target_os = "windows")]
    {
        let _ = std::process::Command::new("explorer").args(["/select,", &path.to_string_lossy()]).spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = std::process::Command::new("open").args(["-R", &path.to_string_lossy()]).spawn();
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        let dir = if path.is_dir() { path } else { path.parent().unwrap_or(path) };
        let _ = open::that_detached(dir);
    }
}

/// The processing thread: owns LaMa (created on first use) and runs the queued items one by one.
fn worker(rx: mpsc::Receiver<Cmd>, tx: mpsc::Sender<Msg>) {
    let mut lama: Option<Lama> = None;
    let det = Detector::new().expect("template");
    while let Ok(Cmd::Run(items, cfg, cancel)) = rx.recv() {
        for (idx, path, manual) in items {
            if cancel.load(Ordering::SeqCst) {
                let _ = tx.send(Msg::Cancelled(idx));
                continue;
            }
            let _ = tx.send(Msg::Started(idx));
            let t0 = Instant::now();
            let result = (|| -> Result<(WmBox, PathBuf), String> {
                let loaded = imgio::load(&path).map_err(|e| format!("{e:#}"))?;
                let Some(dst) = cfg.settings.output_path(&path) else {
                    return Err("__skip__".into());
                };
                if lama.is_none() {
                    let _ = tx.send(Msg::Log("正在加载 LaMa 模型…".into()));
                    let l = Lama::new().map_err(|e| format!("{e:#}"))?;
                    let _ = tx.send(Msg::Log(format!("模型就绪（ONNX Runtime，{} 线程）", l.threads)));
                    lama = Some(l);
                }
                let r = pipeline::remove_watermark(&loaded.rgb, &det, lama.as_mut().unwrap(), cfg.threshold, cfg.fallback, manual)
                    .map_err(|e| format!("{e:#}"))?;
                imgio::save(&r.image, loaded.icc.as_deref(), &dst, cfg.settings.jpeg_quality).map_err(|e| format!("{e:#}"))?;
                Ok((r.info, dst))
            })();
            match result {
                Ok(v) => {
                    let _ = tx.send(Msg::Done { idx, result: Ok(v), seconds: t0.elapsed().as_secs_f64() });
                }
                Err(e) if e == "__skip__" => {
                    let _ = tx.send(Msg::Skipped(idx));
                }
                Err(e) => {
                    let _ = tx.send(Msg::Done { idx, result: Err(e), seconds: t0.elapsed().as_secs_f64() });
                }
            }
        }
    }
}

impl App {
    fn save_window(&mut self) {
        if let Some(r) = self.ctx.input(|i| i.viewport().outer_rect) {
            self.settings.window = Some([r.min.x, r.min.y, r.width(), r.height()]);
        }
        let _ = self.settings.save();
    }
}

impl eframe::App for App {
    /// Runs before `ui` every frame: background results, dropped files, repaint scheduling.
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.drain();
        let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).collect());
        if !dropped.is_empty() {
            self.add_paths(&dropped);
        }
        if self.running || self.pending_jobs > 0 {
            ctx.request_repaint_after(Duration::from_millis(120));
        }
        if self.selftest && !self.running && self.run_total > 0 && self.run_done >= self.run_total && self.pending_jobs == 0 {
            if SELFTEST_DONE.get().is_none() {
                let statuses: Vec<String> = self.items.iter().map(|it| format!("{}:{:?}", it.name, it.status)).collect();
                let text = format!("{} gui-selftest: {} {} | {}", crate::selftest::now(), self.summary, statuses.join(", "),
                                   self.selected.and_then(|i| self.items.get(i)).map(describe_item).unwrap_or_default());
                use std::io::Write;
                if let Ok(mut f) = std::fs::OpenOptions::new().append(true).create(true).open(crate::app_dir().join("selftest-gui.log")) {
                    let _ = f.write_all((text + "\n").as_bytes());
                }
                let code = if self.items.iter().all(|it| it.status == Status::Done) { 0 } else { 1 };
                selftest_exit(code);
                let _ = SELFTEST_DONE.set(Instant::now());
            }
            // DWM_SELFTEST_HOLD=<seconds> keeps the finished window open (for screenshots)
            let hold: f32 = std::env::var("DWM_SELFTEST_HOLD").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
            if hold > 0.0 && SELFTEST_DONE.get_or_init(Instant::now).elapsed().as_secs_f32() < hold {
                ctx.request_repaint_after(Duration::from_millis(200));
                return;
            }
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let full = ui.max_rect();
        let panel_fill = ui.visuals().panel_fill;
        ui.painter().rect_filled(full, 0.0, panel_fill);          // behind everything
        let mut bar = ui.new_child(UiBuilder::new().id_salt("toolbar").max_rect(full).layout(Layout::top_down(Align::Min)));
        self.toolbar(&mut bar);
        let top = bar.min_rect().bottom();
        let bottom_rect = Rect::from_min_max(pos2(full.left(), top), pos2(full.right(), full.bottom()));
        let mut bottom = ui.new_child(UiBuilder::new().id_salt("bottom").max_rect(bottom_rect.shrink2(egui::vec2(4.0, 0.0)))
            .layout(Layout::bottom_up(Align::Min)));
        self.bottom_bar(&mut bottom);
        let middle = Rect::from_min_max(pos2(full.left(), top), pos2(full.right(), bottom.min_rect().top()));
        let list_rect = Rect::from_min_size(middle.min, egui::vec2(340.0, middle.height()));
        ui.painter().rect_filled(list_rect, 0.0, panel_fill);
        let mut list = ui.new_child(UiBuilder::new().id_salt("list").max_rect(list_rect.shrink(6.0)).layout(Layout::top_down(Align::Min)));
        self.list_panel(&mut list);
        let settings_rect = Rect::from_min_max(pos2(middle.right() - 290.0, middle.top()), middle.max);
        ui.painter().rect_filled(settings_rect, 0.0, panel_fill);
        let mut settings = ui.new_child(UiBuilder::new().id_salt("settings").max_rect(settings_rect.shrink(6.0)).layout(Layout::top_down(Align::Min)));
        self.settings_panel(&mut settings);
        let centre = Rect::from_min_max(pos2(list_rect.right(), middle.top()), pos2(settings_rect.left(), middle.bottom()));
        ui.painter().rect_filled(centre, 0.0, Color32::from_rgb(0x1b, 0x1b, 0x1b));
        let mut centre_ui = ui.new_child(UiBuilder::new().id_salt("preview").max_rect(centre).layout(Layout::top_down(Align::Min)));
        self.preview(&mut centre_ui);
    }

    /// Settings (including the window position) are saved when the window closes.
    fn on_exit(&mut self) {
        self.save_window();
    }
}
