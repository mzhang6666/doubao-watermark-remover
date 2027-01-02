//! Image file I/O: decode with EXIF orientation applied and the ICC profile kept, encode PNG / JPEG / WebP.

use anyhow::{Context, Result};
use image::{DynamicImage, ImageEncoder, RgbImage};
use std::fs;
use std::io::{BufWriter, Cursor, Read, Write};
use std::path::{Path, PathBuf};
use std::borrow::Cow;

pub const IMAGE_EXTS: &[&str] = &["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff"];

pub struct Loaded {
    pub rgb: RgbImage,
    pub icc: Option<Vec<u8>>,
}

pub fn is_image(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| IMAGE_EXTS.contains(&e.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

pub fn load(path: &Path) -> Result<Loaded> {
    let data = fs::read(path).with_context(|| format!("读取失败: {}", path.display()))?;
    let icc = extract_icc(&data);
    let img = image::load_from_memory(&data).with_context(|| format!("无法解码: {}", path.display()))?;
    let mut img = match img {
        DynamicImage::ImageRgb8(rgb) => DynamicImage::ImageRgb8(rgb),
        other => DynamicImage::ImageRgb8(other.into_rgb8()),
    };
    if let Some(o) = exif_orientation(&data) {
        img.apply_orientation(o);
    }
    Ok(Loaded { rgb: img.to_rgb8(), icc })
}

fn exif_orientation(data: &[u8]) -> Option<image::metadata::Orientation> {
    use image::metadata::Orientation::*;
    let exif = exif::Reader::new().read_from_container(&mut Cursor::new(data)).ok()?;
    let v = exif.get_field(exif::Tag::Orientation, exif::In::PRIMARY)?.value.get_uint(0)?;
    Some(match v {
        2 => FlipHorizontal,
        3 => Rotate180,
        4 => FlipVertical,
        5 => Rotate90FlipH,
        6 => Rotate90,
        7 => Rotate270FlipH,
        8 => Rotate270,
        _ => return None,
    })
}

/// The embedded ICC profile of a PNG (iCCP chunk), JPEG (APP2) or WebP (ICCP chunk), if any.
fn extract_icc(data: &[u8]) -> Option<Vec<u8>> {
    if data.starts_with(b"\x89PNG") {
        let mut pos = 8;
        while pos + 8 <= data.len() {
            let len = u32::from_be_bytes(data[pos..pos + 4].try_into().ok()?) as usize;
            let kind = &data[pos + 4..pos + 8];
            let body = data.get(pos + 8..pos + 8 + len)?;
            if kind == b"iCCP" {
                let name_end = body.iter().position(|&b| b == 0)?;
                let mut out = Vec::new();
                flate2::read::ZlibDecoder::new(&body[name_end + 2..]).read_to_end(&mut out).ok()?;
                return Some(out);
            }
            pos += 12 + len;
        }
    } else if data.starts_with(&[0xFF, 0xD8]) {
        let mut pos = 2;
        let mut segments: Vec<(u8, Vec<u8>)> = Vec::new();
        while pos + 4 <= data.len() {
            if data[pos] != 0xFF {
                pos += 1;
                continue;
            }
            let (marker, len) = (data[pos + 1], u16::from_be_bytes([data[pos + 2], data[pos + 3]]) as usize);
            if marker == 0xDA || marker == 0xD9 {
                break;
            }
            let body = data.get(pos + 4..pos + 2 + len)?;
            if marker == 0xE2 && body.starts_with(b"ICC_PROFILE\x00") && body.len() > 14 {
                segments.push((body[12], body[14..].to_vec()));
            }
            pos += 2 + len;
        }
        if !segments.is_empty() {
            segments.sort_by_key(|(seq, _)| *seq);
            return Some(segments.into_iter().flat_map(|(_, s)| s).collect());
        }
    } else if data.starts_with(b"RIFF") && data[8..12] == *b"WEBP" {
        let mut pos = 12;
        while pos + 8 <= data.len() {
            let kind = &data[pos..pos + 4];
            let len = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().ok()?) as usize;
            let body = data.get(pos + 8..pos + 8 + len)?;
            if kind == b"ICCP" || kind == b"ICC " {
                return Some(body.to_vec());
            }
            pos += 8 + len + (len & 1);
        }
    }
    None
}

/// Save in the format the destination extension says (JPEG at the given quality with 4:4:4 so the rest of the
/// photo is barely touched; BMP / TIFF inputs become PNG). Returns the path actually written.
pub fn save(rgb: &RgbImage, icc: Option<&[u8]>, dst: &Path, jpeg_quality: u8) -> Result<PathBuf> {
    if let Some(dir) = dst.parent() {
        fs::create_dir_all(dir)?;
    }
    let ext = dst.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    let file = || fs::File::create(dst).with_context(|| format!("无法写入: {}", dst.display()));
    let (w, h) = rgb.dimensions();
    match ext.as_str() {
        "jpg" | "jpeg" => {
            let mut enc = jpeg_encoder::Encoder::new(BufWriter::new(file()?), jpeg_quality.min(100));
            enc.set_sampling_factor(jpeg_encoder::SamplingFactor::F_1_1);   // 4:4:4
            enc.encode(rgb.as_raw(), w as u16, h as u16, jpeg_encoder::ColorType::Rgb)?;
        }
        "webp" => {
            let mut out = BufWriter::new(file()?);
            image::codecs::webp::WebPEncoder::new_lossless(&mut out).write_image(rgb.as_raw(), w, h, image::ExtendedColorType::Rgb8)?;
            out.flush()?;
        }
        _ => {
            let mut info = png::Info::with_size(w, h);
            info.color_type = png::ColorType::Rgb;
            info.bit_depth = png::BitDepth::Eight;
            if let Some(icc) = icc {
                info.icc_profile = Some(Cow::Owned(icc.to_vec()));
            }
            let mut enc = png::Encoder::with_info(BufWriter::new(file()?), info)?;
            enc.set_compression(png::Compression::Fast);
            enc.set_filter(png::Filter::Adaptive);
            let mut writer = enc.write_header()?;
            writer.write_image_data(rgb.as_raw())?;
        }
    }
    Ok(dst.to_path_buf())
}
