//! Headless end-to-end check of the packaged executable: a synthetic image with the watermark glyphs pasted
//! at the standard corner -> detect -> LaMa -> output file. Writes selftest.log next to the executable and
//! returns exit code 0 on success (a windowed exe has no console, so the log is the only output).

use image::{Rgb, RgbImage};
use std::time::Instant;

/// A synthetic image with the watermark glyphs pasted at the standard corner, written to a temp folder
/// (shared by the headless and the GUI self tests).
pub fn sample_paths() -> Vec<std::path::PathBuf> {
    let (w, h) = (1330u32, 1773u32);
    let mut img = RgbImage::from_pixel(w, h, Rgb([232, 232, 232]));
    let mut rng = 12345u64;
    for p in img.pixels_mut() {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let n = ((rng >> 33) as i32 % 13) - 6;
        let v = (232 + n).clamp(0, 255) as u8;
        *p = Rgb([v, v, v]);
    }
    if let Ok(tpl) = image::load_from_memory(crate::detect::TEMPLATE_PNG).map(|t| t.to_luma8()) {
        let (tx, ty) = (1094u32, 1701u32);
        for y in 0..tpl.height() {
            for x in 0..tpl.width() {
                let a = 0.22 * tpl.get_pixel(x, y).0[0] as f32 / 255.0;
                let p = img.get_pixel(tx + x, ty + y);
                let mix = |c: u8| (c as f32 * (1.0 - a) + 60.0 * a) as u8;
                img.put_pixel(tx + x, ty + y, Rgb([mix(p[0]), mix(p[1]), mix(p[2])]));
            }
        }
    }
    let dir = std::env::temp_dir().join(format!("dwm-selftest-sample-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join("selftest.png");
    let _ = img.save(&path);
    vec![path]
}

/// Always exits the process: 0 when everything passed.
pub fn run() -> ! {
    let mut lines: Vec<String> = Vec::new();
    let mut code = 1;
    let dir = crate::app_dir();
    lines.push(format!("{} entry: start", now()));
    let t0 = Instant::now();
    let result = (|| -> anyhow::Result<String> {
        let det = crate::detect::Detector::new()?;
        let mut lama = crate::lama::Lama::new()?;
        lines.push(format!("{} model loaded ({}, {} threads)", now(), "onnxruntime", lama.threads));
        // a paper-like background with the watermark glyphs pasted at the standard corner
        let (w, h) = (1330u32, 1773u32);
        let mut img = RgbImage::from_pixel(w, h, Rgb([232, 232, 232]));
        let mut rng = 12345u64;
        for p in img.pixels_mut() {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let n = ((rng >> 33) as i32 % 13) - 6;
            let v = (232 + n).clamp(0, 255) as u8;
            *p = Rgb([v, v, v]);
        }
        let tpl = image::load_from_memory(crate::detect::TEMPLATE_PNG)?.to_luma8();
        let (tx, ty) = (1094u32, 1701u32);
        for y in 0..tpl.height() {
            for x in 0..tpl.width() {
                let a = 0.22 * tpl.get_pixel(x, y).0[0] as f32 / 255.0;
                let p = img.get_pixel(tx + x, ty + y);
                img.put_pixel(tx + x, ty + y, Rgb([(p[0] as f32 * (1.0 - a) + 60.0 * a) as u8, (p[1] as f32 * (1.0 - a) + 60.0 * a) as u8, (p[2] as f32 * (1.0 - a) + 60.0 * a) as u8]));
            }
        }
        let tmp = std::env::temp_dir().join(format!("dwm-selftest-{}", std::process::id()));
        std::fs::create_dir_all(&tmp)?;
        let src = tmp.join("selftest.png");
        img.save(&src)?;
        let loaded = crate::imgio::load(&src)?;
        let r = crate::pipeline::remove_watermark(&loaded.rgb, &det, &mut lama, 0.4, true, None)?;
        let dst = tmp.join(crate::pipeline::OUT_DIRNAME).join("selftest.png");
        crate::imgio::save(&r.image, None, &dst, 95)?;
        lines.push(format!("{} status=done out={} score={:.3} box=({},{}) {}x{}", now(), dst.display(), r.info.score, r.info.x, r.info.y, r.info.w, r.info.h));
        if !(r.info.found && r.info.x == 1094 && r.info.y == 1701 && dst.exists()) {
            anyhow::bail!("unexpected detection result");
        }
        Ok(format!("selftest: OK ({:.1} s total)", t0.elapsed().as_secs_f32()))
    })();
    match result {
        Ok(msg) => {
            lines.push(msg);
            code = 0;
        }
        Err(e) => lines.push(format!("selftest: FAILED\n{e:#}")),
    }
    let _ = std::fs::write(dir.join("selftest.log"), lines.join("\n") + "\n");
    std::process::exit(code);
}

pub fn now() -> String {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| {
        let s = d.as_secs() % 86400;
        format!("{:02}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
    }).unwrap_or_default()
}
