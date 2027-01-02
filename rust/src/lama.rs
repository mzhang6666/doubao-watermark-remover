//! LaMa inpainting through ONNX Runtime, with the exported model (export/export_lama.py) embedded in the
//! executable. Only the standard CPU execution provider is used; LaMa is fast enough on a CPU.

use anyhow::{Context, Result};
use ndarray::{Array2, Array3};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;

static MODEL: &[u8] = include_bytes!("../../models/lama.onnx");

pub struct Lama {
    session: Session,
    pub threads: usize,
}

impl Lama {
    pub fn new() -> Result<Lama> {
        let env = ort::init().build().map_err(ort_err).context("ONNX Runtime could not be initialised")?;
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        // ort::Error is not Send + Sync, so it is turned into a plain message for anyhow
        let session = Session::builder(&env)
            .map_err(ort_err)?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(ort_err)?
            .with_intra_threads(threads)
            .map_err(ort_err)?
            .commit_from_memory(MODEL)
            .map_err(ort_err)?;
        Ok(Lama { session, threads })
    }

    /// rgb: [H, W, 3] in 0..1; mask: [H, W] (non-zero = repaint). Returns [H, W, 3] in 0..1.
    /// The input is padded to a multiple of 8 with reflected borders, exactly like the Python version.
    pub fn inpaint(&mut self, rgb: &Array3<f32>, mask: &Array2<f32>) -> Result<Array3<f32>> {
        let (h, w, _) = rgb.dim();
        let (ph, pw) = (ceil8(h), ceil8(w));
        let reflect = |i: usize, n: usize| if i < n { i } else { 2 * n - 2 - i };
        let mut img = vec![0f32; 3 * ph * pw];
        let mut msk = vec![0f32; ph * pw];
        for y in 0..ph {
            for x in 0..pw {
                let (sy, sx) = (reflect(y, h), reflect(x, w));
                msk[y * pw + x] = if mask[[sy, sx]] > 0.0 { 1.0 } else { 0.0 };
                for c in 0..3 {
                    img[c * ph * pw + y * pw + x] = rgb[[sy, sx, c]];
                }
            }
        }
        let image = Tensor::from_array(([1usize, 3, ph, pw], img)).map_err(ort_err)?;
        let mask_t = Tensor::from_array(([1usize, 1, ph, pw], msk)).map_err(ort_err)?;
        let outputs = self.session.run(ort::inputs!["image" => image, "mask" => mask_t]).map_err(ort_err)?;
        let out = outputs["out"].try_extract_array::<f32>().map_err(ort_err)?;
        let mut res = Array3::<f32>::zeros((h, w, 3));
        for c in 0..3 {
            for y in 0..h {
                for x in 0..w {
                    res[[y, x, c]] = out[[0, c, y, x]].clamp(0.0, 1.0);
                }
            }
        }
        Ok(res)
    }
}

fn ort_err(e: impl std::fmt::Debug) -> anyhow::Error {
    anyhow::anyhow!("ONNX Runtime: {e:?}")
}

fn ceil8(x: usize) -> usize {
    x.div_ceil(8) * 8
}
