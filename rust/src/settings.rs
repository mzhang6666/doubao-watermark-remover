//! Persistent user settings, saved as settings.json next to the executable (next to the binary during development).

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub threshold: f32,
    /// when nothing scores above the threshold, use the standard bottom-right position
    pub fallback: bool,
    /// "beside" (a 去水印 sub-folder next to the input) or "custom"
    pub output_mode: String,
    pub output_dir: String,
    /// "keep" the file name or add a "suffix"
    pub naming: String,
    pub suffix: String,
    /// "keep" the input format, or always "png" / "jpg"
    pub format: String,
    pub jpeg_quality: u8,
    /// what to do when the output exists: "skip" / "overwrite" / "number"
    pub on_exist: String,
    pub recursive: bool,
    pub show_box: bool,
    pub window: Option<[f32; 4]>,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            threshold: 0.4,
            fallback: true,
            output_mode: "beside".into(),
            output_dir: String::new(),
            naming: "keep".into(),
            suffix: "_去水印".into(),
            format: "keep".into(),
            jpeg_quality: 95,
            on_exist: "skip".into(),
            recursive: false,
            show_box: true,
            window: None,
        }
    }
}

impl Settings {
    pub fn load() -> Settings {
        match std::fs::read(path()) {
            Ok(bytes) => serde_json::from_slice(&bytes).unwrap_or_default(),
            Err(_) => Settings::default(),
        }
    }

    pub fn save(&self) -> Result<()> {
        std::fs::write(path(), serde_json::to_string_pretty(self)?)?;
        Ok(())
    }

    pub fn output_path(&self, src: &std::path::Path) -> Option<PathBuf> {
        crate::pipeline::output_path(src, &self.output_mode, &self.output_dir, &self.naming, &self.suffix, &self.format, &self.on_exist)
    }
}

fn path() -> PathBuf {
    std::env::var_os("DOUBAO_WM_SETTINGS")
        .map(PathBuf::from)
        .unwrap_or_else(|| crate::app_dir().join("settings.json"))
}
