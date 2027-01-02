//! 豆包图片去水印 - native edition: detection + LaMa (ONNX Runtime) in one executable.
//! Without paths the GUI starts; with paths the command line runs; `--selftest` is the headless end-to-end check.
#![cfg_attr(windows, windows_subsystem = "windows")]

mod detect;
mod imgio;
mod lama;
mod pipeline;
mod selftest;

#[cfg(feature = "gui")]
mod gui;
#[cfg(feature = "gui")]
mod settings;

use anyhow::Result;
use clap::Parser;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser, Clone)]
#[command(name = "DoubaoWatermarkRemover", about = "豆包图片去水印 - 原生单文件版\n\n默认打开界面（路径作为初始图片载入）；--cli：命令行处理；--selftest：无界面自检")]
struct Cli {
    /// 图片或文件夹（可以多个）
    paths: Vec<PathBuf>,
    /// 输出文件夹（默认：原图旁边的「去水印」）
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// 检测阈值
    #[arg(long, default_value_t = 0.4)]
    threshold: f32,
    /// 没检测到时不按默认右下角位置处理
    #[arg(long)]
    no_fallback: bool,
    /// 文件夹包含子文件夹
    #[arg(long)]
    recursive: bool,
    /// 命令行模式处理（不带这个参数时，路径作为初始图片载入界面）
    #[arg(long)]
    cli: bool,
    /// 命令行模式：已有结果则覆盖（默认跳过）
    #[arg(long)]
    overwrite: bool,
    /// JPG 质量 1-100
    #[arg(long, default_value_t = 95)]
    quality: u8,
    /// 手动指定水印框 X,Y,W,H（跳过检测）
    #[arg(long, value_name = "X,Y,W,H", value_delimiter = ',')]
    manual: Option<Vec<i32>>,
    /// 只检测并打印位置和分数，不处理
    #[arg(long)]
    detect_only: bool,
    /// 无界面自检（打包时用），结果写到 selftest.log
    #[arg(long)]
    selftest: bool,
    /// 界面自检（需要显示器）：载入合成图并自动处理，结果写到 selftest-gui.log
    #[arg(long)]
    selftest_gui: bool,
}

fn main() {
    let cli = Cli::parse();
    if cli.selftest {
        selftest::run();          // always exits (0 on success)
    }
    let gui_mode = cfg!(feature = "gui") && !cli.cli && !cli.detect_only;
    let selftest_gui = cli.selftest_gui;
    let result = if gui_mode {
        #[cfg(feature = "gui")]
        {
            gui::run(cli)
        }
        #[cfg(not(feature = "gui"))]
        {
            Ok(())
        }
    } else {
        run_cli(&cli)
    };
    if let Err(e) = result {
        let text = format!("{e:#}");
        let _ = std::fs::write(app_dir().join("error.log"), format!("{}\n{text}\n", selftest::now()));
        if selftest_gui {
            if let Ok(mut f) = std::fs::OpenOptions::new().append(true).create(true).open(app_dir().join("selftest-gui.log")) {
                let _ = writeln!(f, "{} gui-selftest: FAILED {text}", selftest::now());
            }
        } else if gui_mode {
            // a windowed exe has no console: show the error, it is in error.log too
            #[cfg(windows)]
            message_box(&text);
            #[cfg(not(windows))]
            eprintln!("{text}");
        } else {
            let mut out = console();
            let _ = writeln!(out, "出错: {text}");
        }
        std::process::exit(1);
    }
}

/// Where command line output goes. A GUI-subsystem exe has no console of its own: when it is started from one
/// (cmd, PowerShell) it attaches to that console; when it was double-clicked there is nowhere to print.
fn console() -> Box<dyn Write> {
    #[cfg(windows)]
    {
        win::attach_console()
    }
    #[cfg(not(windows))]
    {
        Box::new(std::io::stderr())
    }
}

#[cfg(windows)]
mod win {
    use std::io::{self, Write};

    #[link(name = "kernel32")]
    extern "system" {
        fn AttachConsole(pid: u32) -> i32;
        fn CreateFileW(name: *const u16, access: u32, share: u32, sa: *mut core::ffi::c_void, disposition: u32, flags: u32,
                       template: *mut core::ffi::c_void) -> *mut core::ffi::c_void;
        fn WriteConsoleW(handle: *mut core::ffi::c_void, text: *const u16, len: u32, written: *mut u32,
                         overlapped: *mut core::ffi::c_void) -> i32;
    }
    #[link(name = "user32")]
    extern "system" {
        fn MessageBoxW(owner: *mut core::ffi::c_void, text: *const u16, caption: *const u16, kind: u32) -> i32;
    }

    /// UTF-16 text for the Win32 calls (NUL terminated)
    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    struct Console(Option<*mut core::ffi::c_void>);

    pub fn attach_console() -> Box<dyn Write> {
        let mut handle = None;
        unsafe {
            // ATTACH_PARENT_PROCESS: the console of the shell this exe was started from, if any
            if AttachConsole(u32::MAX) != 0 {
                let name = wide("CONOUT$");
                let h = CreateFileW(name.as_ptr(), 0x4000_0000, 3, core::ptr::null_mut(), 3, 0, core::ptr::null_mut());
                if h as isize != -1 {
                    handle = Some(h);
                }
            }
        }
        let mut con: Box<dyn Write> = Box::new(Console(handle));
        // the shell's prompt is already on the current line: start on a fresh one
        let _ = writeln!(con);
        con
    }

    impl Write for Console {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if let Some(h) = self.0 {
                let text: Vec<u16> = String::from_utf8_lossy(buf).encode_utf16().collect();
                let mut n = 0u32;
                unsafe {
                    WriteConsoleW(h, text.as_ptr(), text.len() as u32, &mut n, core::ptr::null_mut());
                }
            }
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    pub fn message_box(text: &str) {
        let (text, caption) = (wide(text), wide("豆包图片去水印 - 出错"));
        unsafe {
            MessageBoxW(core::ptr::null_mut(), text.as_ptr(), caption.as_ptr(), 0x0000_0010);   // MB_ICONERROR
        }
    }
}

#[cfg(windows)]
use win::message_box;

/// Files as given; folders -> the images directly inside (or below with recursive). Outputs of previous
/// runs (`去水印` sub-folders) are skipped.
fn collect_inputs(paths: &[PathBuf], recursive: bool) -> Vec<PathBuf> {
    let (mut files, mut seen) = (Vec::new(), std::collections::HashSet::new());
    for p in paths {
        if p.is_dir() {
            for entry in walkdir::WalkDir::new(p).max_depth(if recursive { usize::MAX } else { 1 }).sort_by_file_name() {
                let Ok(entry) = entry else { continue };
                if !entry.file_type().is_file() {
                    continue;
                }
                let in_output = entry.path().ancestors().any(|a| a.file_name().and_then(|n| n.to_str()) == Some(pipeline::OUT_DIRNAME));
                if in_output {
                    continue;
                }
                let f = entry.path().to_path_buf();
                if imgio::is_image(&f) && seen.insert(f.clone()) {
                    files.push(f);
                }
            }
        } else if seen.insert(p.clone()) {
            files.push(p.clone());
        }
    }
    files
}

fn run_cli(cli: &Cli) -> Result<()> {
    let mut out = console();
    let files = collect_inputs(&cli.paths, cli.recursive);
    if files.is_empty() {
        writeln!(out, "没有找到图片").ok();
        return Ok(());
    }
    let manual = cli.manual.as_ref().and_then(|v| if v.len() == 4 { Some((v[0], v[1], v[2], v[3])) } else { None });
    if cli.manual.is_some() && manual.is_none() {
        anyhow::bail!("--manual 需要 X,Y,W,H 四个数");
    }
    let det = detect::Detector::new()?;
    let mut lama = None;
    for (i, src) in files.iter().enumerate() {
        let t0 = Instant::now();
        macro_rules! show {
            ($msg:expr) => {{
                let _ = writeln!(out, "[{}/{}] {} {}", i + 1, files.len(), src.display(), $msg);
            }};
        }
        let loaded = match imgio::load(src) {
            Ok(l) => l,
            Err(e) => {
                show!(format!("出错: {e:#}"));
                continue;
            }
        };
        if cli.detect_only {
            match det.find(&loaded.rgb, cli.threshold, !cli.no_fallback) {
                Ok(b) => show!(format!("检测: score={:.2} sign={:?} scale={:.3} box=({},{}) {}x{} found={}", b.score, b.sign, b.scale, b.x, b.y, b.w, b.h, b.found)),
                Err(e) => show!(format!("出错: {e:#}")),
            }
            continue;
        }
        let out_dir = cli.output.as_ref().map(|p| p.to_string_lossy().to_string()).unwrap_or_default();
        let dst = pipeline::output_path(src, if cli.output.is_some() { "custom" } else { "beside" }, &out_dir,
                                        "keep", "", "keep", if cli.overwrite { "overwrite" } else { "skip" });
        let Some(dst) = dst else {
            show!("已存在，跳过".to_string());
            continue;
        };
        let lama = match &mut lama {
            Some(l) => l,
            None => lama.insert(lama::Lama::new()?),
        };
        let res = pipeline::remove_watermark(&loaded.rgb, &det, lama, cli.threshold, !cli.no_fallback, manual);
        match res {
            Ok(r) => {
                let b = r.info;
                let secs = t0.elapsed().as_secs_f32();
                match imgio::save(&r.image, loaded.icc.as_deref(), &dst, cli.quality) {
                    Ok(out_path) => show!(format!("完成 {secs:.2}s score={:.2} box=({},{}) {}x{} -> {}", b.score, b.x, b.y, b.w, b.h, out_path.display())),
                    Err(e) => show!(format!("出错: {e:#}")),
                }
            }
            Err(e) => show!(format!("出错: {e:#}")),
        }
    }
    Ok(())
}

/// Next to the executable: settings.json, error.log, selftest.log.
pub fn app_dir() -> PathBuf {
    std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf())).unwrap_or_else(|| PathBuf::from("."))
}
