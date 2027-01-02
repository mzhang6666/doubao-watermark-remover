//! Detector for the "豆包 AI生成" watermark: normalised cross-correlation of a local-contrast (high-pass)
//! map against the fixed glyph template over a geometric range of scales (any position, any scale).
//! Ported from the Python `doubao_wm.detect` (OpenCV) so boxes and scores match; the correlation that
//! cv2.matchTemplate computes internally is done here with FFTs (rustfft), in parallel over rows/columns.

use anyhow::{Context, Result};
use image::RgbImage;
use num_complex::Complex32;
use rayon::prelude::*;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rustfft::{Fft, FftPlanner};
use std::sync::Arc;

pub const TEMPLATE_PNG: &[u8] = include_bytes!("../../assets/doubao_wm_template.png");
pub const HP_SIGMA: f32 = 4.0;                      // Gaussian sigma of the local-contrast map
pub const REF_WIDTH: f32 = 1330.0;                  // reference image width the template was cut from
pub const WM_W: i32 = 206;                          // watermark size at reference scale
pub const WM_H: i32 = 45;
pub const MARGIN_RIGHT: i32 = 30;                   // standard Doubao corner margins at reference scale
pub const MARGIN_BOTTOM: i32 = 27;
const SCALE_STEP: f64 = 1.045;                      // ~4.5% between scales
const MIN_CONTRAST: f64 = 3.0;                      // local high-pass RMS (gray levels) a match needs

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sign {
    Dark,
    Light,
    None,
}

/// Where the watermark is; `score` is the NCC magnitude in [0, 1].
#[derive(Clone, Debug)]
pub struct WmBox {
    pub score: f32,
    pub sign: Sign,
    pub scale: f32,
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
    pub found: bool,
    #[allow(dead_code)]
    pub manual: bool,
}

impl WmBox {
    fn none() -> Self {
        WmBox { score: 0.0, sign: Sign::None, scale: 1.0, x: 0, y: 0, w: 0, h: 0, found: false, manual: false }
    }
}

pub struct Detector {
    tpl: Img,
    kernel: Vec<f32>,
}

impl Detector {
    pub fn new() -> Result<Self> {
        let png = image::load_from_memory(TEMPLATE_PNG).context("template.png")?.to_luma8();
        let (w, h) = png.dimensions();
        let tpl = Img { w: w as usize, h: h as usize, d: png.pixels().map(|p| p.0[0] as f32 / 255.0).collect() };
        Ok(Detector { tpl, kernel: gauss_kernel(HP_SIGMA) })
    }

    /// Standard Doubao position (bottom-right), scaled with the image width. Fallback when nothing is detected.
    pub fn corner_box(&self, width: i32, height: i32) -> WmBox {
        let s = (width as f32 / REF_WIDTH).clamp(0.2, 4.0);
        let (w, h) = ((WM_W as f32 * s).round() as i32, (WM_H as f32 * s).round() as i32);
        let x = width - (MARGIN_RIGHT as f32 * s).round() as i32 - w;
        let y = height - (MARGIN_BOTTOM as f32 * s).round() as i32 - h;
        WmBox { score: 0.0, sign: Sign::None, scale: s, x: x.max(0), y: y.max(0), w: w.min(width), h: h.min(height), found: false, manual: false }
    }

    /// Locate the watermark in an RGB image. Falls back to the standard corner when nothing scores above
    /// the threshold (`found` tells which happened). Very large images are searched on a 2x (4x, ...) downscaled
    /// copy with the scale range divided accordingly; the box is mapped back.
    pub fn find(&self, rgb: &RgbImage, threshold: f32, fallback: bool) -> Result<WmBox> {
        let (w, h) = (rgb.width() as i32, rgb.height() as i32);
        let (lo, hi) = auto_scale_range(w as f32);
        let mut k = 1;
        while w / k > 2000 {
            k *= 2;
        }
        let r = if k == 1 {
            self.locate(&to_gray(rgb), threshold, lo, hi)?
        } else {
            let small = downscale(&to_gray(rgb), k as usize);
            let mut r = self.locate(&small, threshold, lo / k as f32, hi / k as f32)?;
            r.x *= k;
            r.y *= k;
            r.w *= k;
            r.h *= k;
            r.scale *= k as f32;
            r
        };
        if r.found || !fallback {
            return Ok(r);
        }
        let mut c = self.corner_box(w, h);
        c.score = r.score;
        Ok(c)
    }

    /// Best template match over all scales.
    fn locate(&self, gray: &Img, threshold: f32, lo: f32, hi: f32) -> Result<WmBox> {
        let hp = highpass(gray, &self.kernel);
        let integ = Integral::of(&hp);
        let plan = Plan::for_size(gray.h, gray.w)?;
        let f_hp = plan.forward(&hp);
        let mut best = WmBox::none();
        best.score = -1.0;
        for s in scales(lo, hi) {
            let (tw, th) = ((self.tpl.w as f64 * s).round() as i32, (self.tpl.h as f64 * s).round() as i32);
            if tw < 12 || th < 6 || tw as usize > gray.w || th as usize > gray.h {
                continue;
            }
            let tpl_s = if s < 1.0 { resample(&self.tpl, tw as usize, th as usize, Taps::Area) }
                        else { resample(&self.tpl, tw as usize, th as usize, Taps::Cubic) };
            let mut tpl_hp = highpass(&tpl_s, &self.kernel);
            let mean = tpl_hp.d.iter().map(|v| *v as f64).sum::<f64>() / tpl_hp.d.len() as f64;
            let std = tpl_hp.d.iter().map(|v| (*v as f64 - mean) * (*v as f64 - mean)).sum::<f64>().sqrt() / (tpl_hp.d.len() as f64).sqrt();
            if std < 1e-6 {
                continue;
            }
            for v in tpl_hp.d.iter_mut() {
                *v -= mean as f32;
            }
            let (mn, mx, mn_at, mx_at) = self.ncc(&plan, &f_hp, &integ, &tpl_hp);
            if mn == 0.0 && mx == 0.0 {
                continue;
            }
            // a watermark darker than its background anti-correlates with the (dark-glyph) template
            let (score, sign, (x, y)) = if -mn >= mx { (-mn, Sign::Dark, mn_at) } else { (mx, Sign::Light, mx_at) };
            if score > best.score {
                best = WmBox { score, sign, scale: s as f32, x: x as i32, y: y as i32, w: tw, h: th, found: false, manual: false };
            }
        }
        if best.score < 0.0 {
            best = WmBox::none();
        }
        best.found = best.score >= threshold;
        Ok(best)
    }

    /// NCC of the high-pass image with the mean-subtracted template at every window position. Returns
    /// (min, max, position of min, position of max) with flat windows (low local energy) set to 0.
    fn ncc(&self, plan: &Plan, f_hp: &[Complex32], integ: &Integral, tpl: &Img) -> (f32, f32, (usize, usize), (usize, usize)) {
        let (tw, th) = (tpl.w, tpl.h);
        let f_t = plan.forward(tpl);
        let product: Vec<Complex32> = f_hp.iter().zip(f_t.iter()).map(|(a, b)| a * b.conj()).collect();
        let corr = plan.inverse_rows(&product, integ.h - th + 1);
        let (ow, oh) = (integ.w - tw + 1, integ.h - th + 1);
        let n = (tw * th) as f64;
        let t_norm = tpl.d.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>().sqrt();
        let mut mn = 0.0f32;
        let mut mx = 0.0f32;
        let mut mn_at = (0usize, 0usize);
        let mut mx_at = (0usize, 0usize);
        // each row independently, then reduce
        let per_row: Vec<(f32, usize, f32, usize, usize)> = (0..oh).into_par_iter().map(|y| {
            let (mut rmn, mut rmx, mut rmn_x, mut rmx_x) = (0.0f32, 0.0f32, 0usize, 0usize);
            for x in 0..ow {
                let (s1, s2) = integ.window(x, y, tw, th);
                let den = t_norm * (s2 - s1 * s1 / n).max(0.0).sqrt();
                let v = if s2 / n >= MIN_CONTRAST * MIN_CONTRAST && den > 1e-6 {
                    ((corr[y * plan.nw + x] as f64 / den) as f32).clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                if v < rmn {
                    rmn = v;
                    rmn_x = x;
                }
                if v > rmx {
                    rmx = v;
                    rmx_x = x;
                }
            }
            (rmn, rmn_x, rmx, rmx_x, y)
        }).collect();
        for (rmn, rmn_x, rmx, rmx_x, y) in per_row {
            if rmn < mn {
                mn = rmn;
                mn_at = (rmn_x, y);
            }
            if rmx > mx {
                mx = rmx;
                mx_at = (rmx_x, y);
            }
        }
        (mn, mx, mn_at, mx_at)
    }
}

/// Doubao scales the watermark with the image, so centre the search range on width/1330 and keep a margin.
/// Returns the workflow's default 0.5-2.0 for 1330 px wide images.
pub fn auto_scale_range(width: f32) -> (f32, f32) {
    let s = width / REF_WIDTH;
    ((s * 0.85).clamp(0.2, 0.5), (s * 1.15).clamp(2.0, 4.0))
}

fn scales(lo: f32, hi: f32) -> Vec<f64> {
    let (lo, hi) = (lo as f64, hi as f64);
    if hi > lo {
        let n = ((hi / lo).ln() / SCALE_STEP.ln()).ceil() as usize + 1;
        (0..n).map(|i| lo * (hi / lo).powf(i as f64 / (n - 1) as f64)).collect()
    } else {
        vec![lo]
    }
}

// ---- image helpers -------------------------------------------------------------------------------------------------
#[derive(Clone)]
pub struct Img {
    pub w: usize,
    pub h: usize,
    pub d: Vec<f32>,
}

pub fn to_gray(rgb: &RgbImage) -> Img {
    let (w, h) = rgb.dimensions();
    Img { w: w as usize, h: h as usize, d: rgb.pixels().map(|p| {
        let [r, g, b] = p.0;
        0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32
    }).collect() }
}

/// Gaussian kernel of the size OpenCV picks for a sigma (cvRound(8 sigma + 1) | 1), normalised to sum 1.
pub fn gauss_kernel(sigma: f32) -> Vec<f32> {
    let k = ((sigma * 8.0 + 1.0).round() as usize) | 1;
    let c = (k / 2) as i32;
    let mut v: Vec<f32> = (-c..=c).map(|i| (-(i * i) as f32 / (2.0 * sigma * sigma)).exp()).collect();
    let s: f32 = v.iter().sum();
    v.iter_mut().for_each(|x| *x /= s);
    v
}

/// Gaussian kernel of an explicit size (cv2.GaussianBlur with ksize) for the pipeline's feathered mask.
pub fn gauss_kernel_sized(k: usize, sigma: f32) -> Vec<f32> {
    let c = (k / 2) as i32;
    let mut v: Vec<f32> = (-c..=c).map(|i| (-(i * i) as f32 / (2.0 * sigma * sigma)).exp()).collect();
    let s: f32 = v.iter().sum();
    v.iter_mut().for_each(|x| *x /= s);
    v
}

#[derive(Clone, Copy)]
pub enum Border {
    /// fedcba | abcdefgh | hgfedcb  (cv2 BORDER_REFLECT): the edge pixel is repeated
    Symmetric,
    /// gfedcb | abcdefgh | gfedcba  (cv2 BORDER_REFLECT_101, torch "reflect"): reflection about the edge
    Reflect101,
}

#[inline]
fn at(d: &[f32], i: i32, n: usize, b: Border) -> f32 {
    let i = match b {
        Border::Symmetric => {
            if i < 0 {
                -i - 1
            } else if i >= n as i32 {
                2 * n as i32 - 1 - i
            } else {
                i
            }
        }
        Border::Reflect101 => {
            if i < 0 {
                -i
            } else if i >= n as i32 {
                2 * n as i32 - 2 - i
            } else {
                i
            }
        }
    };
    d[i as usize]
}

/// Separable Gaussian blur of a single-channel image.
pub fn blur(img: &Img, kernel: &[f32], border: Border) -> Img {
    let (w, h, r) = (img.w, img.h, kernel.len() / 2);
    let mut tmp = vec![0.0f32; w * h];
    tmp.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let src = &img.d[y * w..(y + 1) * w];
        for x in 0..w {
            let mut acc = 0.0;
            for (j, k) in kernel.iter().enumerate() {
                acc += k * at(src, x as i32 + j as i32 - r as i32, w, border);
            }
            row[x] = acc;
        }
    });
    let mut out = vec![0.0f32; w * h];
    out.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let mut acc = 0.0;
            for (j, k) in kernel.iter().enumerate() {
                let yy = (y as i32 + j as i32 - r as i32).clamp(0, h as i32 - 1);
                acc += k * tmp[yy as usize * w + x];
            }
            row[x] = acc;
        }
    });
    Img { w, h, d: out }
}

pub fn highpass(img: &Img, kernel: &[f32]) -> Img {
    let b = blur(img, kernel, Border::Symmetric);
    Img { w: img.w, h: img.h, d: img.d.iter().zip(b.d.iter()).map(|(a, c)| a - c).collect() }
}

/// Box average by an integer factor (cv2.resize INTER_AREA), for the coarse search of very large images.
fn downscale(img: &Img, k: usize) -> Img {
    resample(img, img.w / k, img.h / k, Taps::Area)
}

#[derive(Clone, Copy)]
pub enum Taps {
    /// Catmull-Rom bicubic (OpenCV's INTER_CUBIC is close), for enlarging
    Cubic,
    /// exact area averaging, for shrinking
    Area,
}

struct Tap {
    start: i32,
    w: Vec<f32>,
}

fn tap_list(out: usize, inp: usize, kind: Taps) -> Vec<Tap> {
    let scale = inp as f64 / out as f64;
    (0..out).map(|o| match kind {
        Taps::Cubic => {
            let center = (o as f64 + 0.5) * scale - 0.5;
            let base = center.floor() as i32;
            let t = (center - base as f64) as f32;
            let w: Vec<f32> = (-1..=2).map(|m| {
                let d = (m as f32 - t).abs();
                if d <= 1.0 {
                    1.5 * d * d * d - 2.5 * d * d + 1.0
                } else {
                    -0.5 * d * d * d + 2.5 * d * d - 4.0 * d + 2.0
                }
            }).collect();
            let s: f32 = w.iter().sum();
            Tap { start: base - 1, w: w.iter().map(|v| v / s).collect() }
        }
        Taps::Area => {
            let (a, b) = (o as f64 * scale, (o as f64 + 1.0) * scale);
            let (i0, i1) = (a.floor() as i32, (b.ceil() as i32).min(inp as i32));
            let mut start = i0;
            let mut w = Vec::new();
            for i in i0..i1 {
                let cov = ((i as f64 + 1.0).min(b) - (i as f64).max(a)).max(0.0);
                if cov > 1e-9 {
                    w.push(cov as f32);
                } else {
                    start += 1;
                }
            }
            let s: f32 = w.iter().sum();
            Tap { start, w: w.iter().map(|v| v / s).collect() }
        }
    }).collect()
}

/// Separable resampling of a single-channel image (border: replicate).
pub fn resample(img: &Img, out_w: usize, out_h: usize, kind: Taps) -> Img {
    let (w, h) = (img.w, img.h);
    let tx = tap_list(out_w, w, kind);
    let ty = tap_list(out_h, h, kind);
    let mut tmp = vec![0.0f32; out_w * h];
    tmp.par_chunks_exact_mut(out_w).enumerate().for_each(|(y, row)| {
        let src = &img.d[y * w..(y + 1) * w];
        for (x, t) in tx.iter().enumerate() {
            row[x] = t.w.iter().enumerate().map(|(j, wgt)| {
                wgt * src[(t.start + j as i32).clamp(0, w as i32 - 1) as usize]
            }).sum();
        }
    });
    let mut out = vec![0.0f32; out_w * out_h];
    out.par_chunks_exact_mut(out_w).enumerate().for_each(|(y, row)| {
        let t = &ty[y];
        for x in 0..out_w {
            row[x] = t.w.iter().enumerate().map(|(j, wgt)| {
                wgt * tmp[(t.start + j as i32).clamp(0, h as i32 - 1) as usize * out_w + x]
            }).sum();
        }
    });
    Img { w: out_w, h: out_h, d: out }
}

/// Cumulative sums of a map and of its square (f64) for window statistics.
struct Integral {
    w: usize,
    h: usize,
    s: Vec<f64>,
    q: Vec<f64>,
}

impl Integral {
    fn of(img: &Img) -> Integral {
        let (w, h) = (img.w, img.h);
        let mut s = vec![0.0f64; (w + 1) * (h + 1)];
        let mut q = vec![0.0f64; (w + 1) * (h + 1)];
        for y in 0..h {
            let (mut rs, mut rq) = (0.0f64, 0.0f64);
            for x in 0..w {
                let v = img.d[y * w + x] as f64;
                rs += v;
                rq += v * v;
                s[(y + 1) * (w + 1) + x + 1] = s[y * (w + 1) + x + 1] + rs;
                q[(y + 1) * (w + 1) + x + 1] = q[y * (w + 1) + x + 1] + rq;
            }
        }
        Integral { w, h, s, q }
    }

    #[inline]
    fn window(&self, x: usize, y: usize, w: usize, h: usize) -> (f64, f64) {
        let (pw, s, q) = (self.w + 1, &self.s, &self.q);
        let (a, b) = (y * pw + x, (y + h) * pw + x);
        (s[b + w] - s[b] - s[a + w] + s[a], q[b + w] - q[b] - q[a + w] + q[a])
    }
}

// ---- FFT machinery -------------------------------------------------------------------------------------------------
/// A 2-D real FFT plan for images up to (h, w): rows with realfft, columns with rustfft (orthonormal both
/// ways, so forward o inverse is the identity). Spectra are stored column-major: spec[kx * nh + ky].
struct Plan {
    nh: usize,
    nw: usize,
    half: usize,
    r2c: Arc<dyn RealToComplex<f32>>,
    c2r: Arc<dyn ComplexToReal<f32>>,
    cf: Arc<dyn Fft<f32>>,
    ci: Arc<dyn Fft<f32>>,
}

fn fast_len(n: usize) -> usize {
    let mut best = usize::MAX;
    for a in 0..=24 {
        for b in 0..=8 {
            for c in 0..=6 {
                for d in 0..=3 {
                    let v = 2usize.pow(a) * 3usize.pow(b) * 5usize.pow(c) * 7usize.pow(d);
                    if v >= n && v < best {
                        best = v;
                    }
                }
            }
        }
    }
    best
}

impl Plan {
    fn for_size(h: usize, w: usize) -> Result<Plan> {
        let (nh, nw) = (fast_len(h), fast_len(w.max(2)));
        let mut rp = RealFftPlanner::<f32>::new();
        let mut cp = FftPlanner::<f32>::new();
        Ok(Plan {
            nh,
            nw,
            half: nw / 2 + 1,
            r2c: rp.plan_fft_forward(nw),
            c2r: rp.plan_fft_inverse(nw),
            cf: cp.plan_fft_forward(nh),
            ci: cp.plan_fft_inverse(nh),
        })
    }

    fn rows(&self, img: &Img) -> Vec<Complex32> {
        // image zero-padded to (nh, nw); each row -> half spectrum; then transposed to column-major
        let (nh, nw, half) = (self.nh, self.nw, self.half);
        let mut rows = vec![0.0f32; img.h * nw];
        for y in 0..img.h {
            rows[y * nw..y * nw + img.w].copy_from_slice(&img.d[y * img.w..(y + 1) * img.w]);
        }
        let mut rm = vec![Complex32::new(0.0, 0.0); nh * half];
        let scratch_len = self.r2c.get_scratch_len();
        rows.par_chunks_mut(nw).zip(rm.par_chunks_exact_mut(half)).for_each(|(input, out_row)| {
            let mut out = vec![Complex32::new(0.0, 0.0); half];
            let mut scratch = vec![Complex32::new(0.0, 0.0); scratch_len];
            self.r2c.process_with_scratch(input, &mut out, &mut scratch).expect("r2c");
            out_row.copy_from_slice(&out);
        });
        let mut spec = vec![Complex32::new(0.0, 0.0); nh * half];
        spec.par_chunks_exact_mut(nh).enumerate().for_each(|(kx, col)| {
            for y in 0..img.h {
                col[y] = rm[y * half + kx];
            }
        });
        spec
    }

    fn columns(&self, spec: &mut [Complex32], fft: &dyn Fft<f32>) {
        let len = fft.get_inplace_scratch_len();
        spec.par_chunks_exact_mut(self.nh).for_each(|col| {
            let mut scratch = vec![Complex32::new(0.0, 0.0); len];
            fft.process_with_scratch(col, &mut scratch);
        });
    }

    fn forward(&self, img: &Img) -> Vec<Complex32> {
        let mut spec = self.rows(img);
        self.columns(&mut spec, self.cf.as_ref());
        spec
    }

    /// Inverse real FFT keeping only the first `keep` rows (the valid correlation area).
    fn inverse_rows(&self, spec: &[Complex32], keep: usize) -> Vec<f32> {
        let (nh, nw, half) = (self.nh, self.nw, self.half);
        let mut s = spec.to_vec();
        self.columns(&mut s, self.ci.as_ref());
        // the DC and Nyquist columns are real-valued: drop the floating-point noise in their imaginary parts
        for kx in [0usize, half - 1] {
            for ky in 0..nh {
                s[kx * nh + ky] = Complex32::new(s[kx * nh + ky].re, 0.0);
            }
        }
        let mut out = vec![0.0f32; keep * nw];
        // these planner versions hand out un-normalised inverse transforms: undo the nh * nw scaling here
        let inv = 1.0 / (nh * nw) as f32;
        let scratch_len = self.c2r.get_scratch_len();
        out.par_chunks_exact_mut(nw).enumerate().for_each(|(y, row)| {
            let mut input: Vec<Complex32> = (0..half).map(|kx| s[kx * nh + y]).collect();
            let mut scratch = vec![Complex32::new(0.0, 0.0); scratch_len];
            if let Err(e) = self.c2r.process_with_scratch(&mut input, row, &mut scratch) {
                if !matches!(e, realfft::FftError::InputValues(_, _)) {
                    panic!("{e}");
                }
            }
            row.iter_mut().for_each(|v| *v *= inv);
        });
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 33) as f32 / (1u64 << 31) as f32) - 1.0
        }
    }

    fn rand_img(w: usize, h: usize, seed: u64) -> Img {
        let mut r = Rng(seed);
        Img { w, h, d: (0..w * h).map(|_| r.next()).collect() }
    }

    #[test]
    fn fft_roundtrip() {
        let img = rand_img(100, 70, 1);
        let plan = Plan::for_size(img.h, img.w).unwrap();
        let back = plan.inverse_rows(&plan.forward(&img), img.h);
        let mut err = 0f32;
        for y in 0..img.h {
            for x in 0..img.w {
                err = err.max((back[y * plan.nw + x] - img.d[y * img.w + x]).abs());
            }
        }
        assert!(err < 1e-4, "roundtrip max err {err}");
    }

    #[test]
    fn fft_correlation_matches_direct() {
        let (img, tpl) = (rand_img(64, 48, 2), rand_img(11, 7, 3));
        let plan = Plan::for_size(img.h, img.w).unwrap();
        let product: Vec<Complex32> = plan.forward(&img).iter().zip(plan.forward(&tpl).iter()).map(|(a, b)| a * b.conj()).collect();
        let corr = plan.inverse_rows(&product, img.h - tpl.h + 1);
        let mut max_err = 0f32;
        for v in 0..img.h - tpl.h + 1 {
            for u in 0..img.w - tpl.w + 1 {
                let mut acc = 0f32;
                for i in 0..tpl.h {
                    for j in 0..tpl.w {
                        acc += img.d[(v + i) * img.w + u + j] * tpl.d[i * tpl.w + j];
                    }
                }
                max_err = max_err.max((acc - corr[v * plan.nw + u]).abs());
            }
        }
        assert!(max_err < 1e-3, "correlation max err {max_err}");
    }

    #[test]
    fn integral_matches_direct() {
        let img = rand_img(40, 30, 4);
        let integ = Integral::of(&img);
        for (x, y, w, h) in [(0, 0, 5, 7), (10, 3, 20, 10), (35, 25, 5, 5)] {
            let (mut s1, mut s2) = (0f64, 0f64);
            for yy in y..y + h {
                for xx in x..x + w {
                    s1 += img.d[yy * img.w + xx] as f64;
                    s2 += (img.d[yy * img.w + xx] * img.d[yy * img.w + xx]) as f64;
                }
            }
            let (a, b) = integ.window(x, y, w, h);
            assert!((a - s1).abs() < 1e-6 && (b - s2).abs() < 1e-6);
        }
    }

    #[test]
    fn ncc_matches_direct() {
        let det = Detector::new().unwrap();
        // contrast well above the MIN_CONTRAST gate, otherwise every window is zeroed
        let img = Img { w: 64, h: 48, d: rand_img(64, 48, 5).d.iter().map(|v| v * 50.0).collect() };
        let tpl = Img { w: 11, h: 7, d: rand_img(11, 7, 6).d.iter().map(|v| v * 50.0).collect() };
        let mut t = tpl.clone();
        let mean = t.d.iter().sum::<f32>() / t.d.len() as f32;
        t.d.iter_mut().for_each(|v| *v -= mean);
        let hp = highpass(&img, &det.kernel);
        let integ = Integral::of(&hp);
        let plan = Plan::for_size(img.h, img.w).unwrap();
        let f_hp = plan.forward(&hp);
        let (mn, mx, mn_at, mx_at) = det.ncc(&plan, &f_hp, &integ, &t);
        let direct = |x: usize, y: usize| {
            let (mut s1, mut s2, mut cross) = (0f64, 0f64, 0f64);
            for i in 0..t.h {
                for j in 0..t.w {
                    let v = hp.d[(y + i) * img.w + x + j] as f64;
                    s1 += v;
                    s2 += v * v;
                    cross += v * t.d[i * t.w + j] as f64;
                }
            }
            let n = (t.w * t.h) as f64;
            let tn = t.d.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>().sqrt();
            cross / (tn * (s2 - s1 * s1 / n).max(0.0).sqrt())
        };
        let (e1, e2) = ((direct(mn_at.0, mn_at.1) - mn as f64).abs(), (direct(mx_at.0, mx_at.1) - mx as f64).abs());
        assert!(e1 < 1e-3 && e2 < 1e-3, "ncc at min/max: {e1} {e2} (mn {mn} mx {mx}, at {mn_at:?} {mx_at:?})");
    }
}

#[cfg(test)]
mod isolation {
    use super::*;
    #[test]
    fn row_roundtrip() {
        let n = 16usize;
        let mut rp = RealFftPlanner::<f32>::new();
        let (r2c, c2r) = (rp.plan_fft_forward(n), rp.plan_fft_inverse(n));
        let mut input: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin()).collect();
        let original = input.clone();
        let mut spec = vec![Complex32::new(0.0, 0.0); n / 2 + 1];
        let mut scratch = vec![Complex32::new(0.0, 0.0); r2c.get_scratch_len()];
        r2c.process_with_scratch(&mut input, &mut spec, &mut scratch).unwrap();
        let mut out = vec![0.0; n];
        let mut scratch2 = vec![Complex32::new(0.0, 0.0); c2r.get_scratch_len()];
        c2r.process_with_scratch(&mut spec, &mut out, &mut scratch2).unwrap();
        // documents the behaviour the plan compensates for: realfft's inverse here is NOT scaled by 1/n
        let err = out.iter().zip(original.iter()).map(|(a, b)| (a / n as f32 - b).abs()).fold(0.0f32, f32::max);
        assert!(err < 1e-5, "row roundtrip err {err}: {out:?}");
    }
    #[test]
    fn col_roundtrip() {
        let n = 12usize;
        let mut cp = FftPlanner::<f32>::new();
        let (cf, ci) = (cp.plan_fft_forward(n), cp.plan_fft_inverse(n));
        let mut col: Vec<Complex32> = (0..n).map(|i| Complex32::new((i as f32).sin(), (i as f32 * 0.5).cos())).collect();
        let original = col.clone();
        let mut scratch = vec![Complex32::new(0.0, 0.0); cf.get_inplace_scratch_len().max(ci.get_inplace_scratch_len())];
        cf.process_with_scratch(&mut col, &mut scratch);
        ci.process_with_scratch(&mut col, &mut scratch);
        let err = col.iter().zip(original.iter()).map(|(a, b)| (*a / n as f32 - b).norm()).fold(0.0f32, f32::max);
        assert!(err < 1e-5, "col roundtrip err {err}");
    }
}
