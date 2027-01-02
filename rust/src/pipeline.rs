//! The removal pipeline: detect -> crop with context -> LaMa -> feathered composite, the same geometry as the
//! Python / ComfyUI versions (mask padding 12, 9x9 blur sigma 1.7, 128 px of context), plus output naming.

use anyhow::Result;
use image::RgbImage;
use ndarray::{Array2, Array3};
use std::path::{Path, PathBuf};

use crate::detect::{blur, gauss_kernel_sized, Border, Detector, Sign, WmBox};
use crate::lama::Lama;

pub const PAD: i32 = 12;            // the mask grows this many px around the detected box
pub const CROP_PAD: i32 = 128;      // context kept around the mask for LaMa
pub const OUT_DIRNAME: &str = "去水印";

pub struct Removal {
    pub image: RgbImage,
    pub info: WmBox,
}

/// Remove the watermark from one image. `manual` = (x, y, w, h) skips detection.
pub fn remove_watermark(rgb: &RgbImage, det: &Detector, lama: &mut Lama, threshold: f32, fallback: bool,
                        manual: Option<(i32, i32, i32, i32)>) -> Result<Removal> {
    let (w, h) = (rgb.width() as i32, rgb.height() as i32);
    let found = match manual {
        Some((x, y, bw, bh)) => WmBox { score: 0.0, sign: Sign::None, scale: 1.0, x: x.max(0), y: y.max(0), w: bw, h: bh, found: true, manual: true },
        None => det.find(rgb, threshold, fallback)?,
    };
    let x0 = (found.x - PAD).max(0);
    let y0 = (found.y - PAD).max(0);
    let x1 = (found.x + found.w + PAD).min(w);
    let y1 = (found.y + found.h + PAD).min(h);
    let (uw, uh) = (w as usize, h as usize);
    let mut mask = vec![0f32; uw * uh];
    for y in y0..y1.max(y0) {
        for x in x0..x1.max(x0) {
            mask[y as usize * uw + x as usize] = 1.0;
        }
    }
    let soft = blur(&crate::detect::Img { w: uw, h: uh, d: mask }, &gauss_kernel_sized(9, 1.7), Border::Reflect101);
    // bounding box of the feathered mask
    let (mut minx, mut miny, mut maxx, mut maxy) = (w, h, -1i32, -1i32);
    for y in 0..h {
        let row = &soft.d[y as usize * uw..(y as usize + 1) * uw];
        if let Some(i) = row.iter().position(|&v| v > 0.0) {
            let j = row.iter().rposition(|&v| v > 0.0).unwrap();
            minx = minx.min(i as i32);
            maxx = maxx.max(j as i32);
            miny = miny.min(y);
            maxy = maxy.max(y);
        }
    }
    if maxx < minx {
        anyhow::bail!("mask is empty");
    }
    let (cx1, cy1) = ((minx - CROP_PAD).max(0), (miny - CROP_PAD).max(0));
    let (cx2, cy2) = ((maxx + 1 + CROP_PAD).min(w), (maxy + 1 + CROP_PAD).min(h));
    let (cw, ch) = ((cx2 - cx1) as usize, (cy2 - cy1) as usize);
    let mut crop = Array3::<f32>::zeros((ch, cw, 3));
    let mut alpha = Array2::<f32>::zeros((ch, cw));
    for y in 0..ch {
        for x in 0..cw {
            let p = rgb.get_pixel((cx1 as usize + x) as u32, (cy1 as usize + y) as u32);
            for c in 0..3 {
                crop[[y, x, c]] = p[c] as f32 / 255.0;
            }
            alpha[[y, x]] = soft.d[(cy1 as usize + y) * uw + cx1 as usize + x];
        }
    }
    let res = lama.inpaint(&crop, &alpha)?;
    let mut out = rgb.clone();
    for y in 0..ch {
        for x in 0..cw {
            let a = alpha[[y, x]];
            let mut px = *out.get_pixel((cx1 as usize + x) as u32, (cy1 as usize + y) as u32);
            for c in 0..3 {
                // truncate like numpy's float -> uint8 cast, so results compare with the Python version
                px[c] = ((crop[[y, x, c]] * (1.0 - a) + res[[y, x, c]] * a) * 255.0) as u8;
            }
            out.put_pixel((cx1 as usize + x) as u32, (cy1 as usize + y) as u32, px);
        }
    }
    Ok(Removal { image: out, info: found })
}

/// Where a result goes (see settings.rs). None when the file exists and on_exist is "skip".
pub fn output_path(src: &Path, output_mode: &str, output_dir: &str, naming: &str, suffix: &str, format: &str,
                   on_exist: &str) -> Option<PathBuf> {
    let src = src.to_path_buf();
    let dir = if output_mode == "custom" && !output_dir.is_empty() {
        PathBuf::from(output_dir)
    } else {
        src.parent().map(|p| p.join(OUT_DIRNAME)).unwrap_or_else(|| PathBuf::from(OUT_DIRNAME))
    };
    let mut stem = src.file_stem().and_then(|s| s.to_str()).unwrap_or("image").to_string();
    let mut ext = src.extension().and_then(|e| e.to_str()).unwrap_or("png").to_ascii_lowercase();
    if naming == "suffix" {
        stem.push_str(if suffix.is_empty() { "_去水印" } else { suffix });
    }
    match format {
        "png" => ext = "png".into(),
        "jpg" => ext = "jpg".into(),
        _ => {
            if !matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "webp") {
                ext = "png".into();
            }
        }
    }
    let mut dst = dir.join(format!("{stem}.{ext}"));
    if dst.exists() {
        match on_exist {
            "skip" => return None,
            "number" => {
                let mut n = 2;
                while dir.join(format!("{stem}_{n}.{ext}")).exists() {
                    n += 1;
                }
                dst = dir.join(format!("{stem}_{n}.{ext}"));
            }
            _ => {}
        }
    }
    Some(dst)
}
