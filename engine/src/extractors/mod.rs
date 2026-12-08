pub mod code;
pub mod media;
pub mod text;

use crate::config::{FileKind, Modality};
use crate::storage::{NewSegment, SymbolDef};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use unicode_normalization::UnicodeNormalization;

/// Input payload handed to the pluggable embedder backend for a single segment.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum EmbedInput {
    Text {
        title: String,
        text: String,
        #[serde(default)]
        is_code: bool,
    },
    Image {
        path: String,
        budget: usize,
    },
    Audio {
        path: String,
    },
}

/// Extracted representation of one file ready for embedding + atomic commit.
#[derive(Debug, Clone)]
pub struct ExtractedFile {
    pub path: String,
    pub canonical_path: String,
    pub kind: FileKind,
    pub size: i64,
    pub mtime: f64,
    pub device: u64,
    pub inode: u64,
    pub content_hash: [u8; 32],
    pub info_json: Option<String>,
    pub segments: Vec<NewSegment>,
    pub embed_inputs: Vec<Option<EmbedInput>>,
    pub symbols: Vec<(usize, SymbolDef)>,
    pub temp_files: Vec<PathBuf>,
}

/// Normalize macOS paths to NFC Unicode while resolving symlinks on parent directories
/// so `/var/...` vs `/private/var/...` and NFD vs NFC filenames never create duplicate records.
pub fn canonicalize_nfc(path: &Path) -> String {
    let resolved = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    resolved.to_string_lossy().nfc().collect()
}

/// Detect iCloud dataless placeholders on macOS (`SF_DATALESS = 0x4000_0000` or `.icloud` suffix)
/// so indexing NEVER triggers background cloud downloads.
pub fn is_dataless_placeholder(path: &Path) -> bool {
    if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
        if name.starts_with('.') && name.ends_with(".icloud") {
            return true;
        }
    }
    #[cfg(target_os = "macos")]
    {
        use std::os::macos::fs::MetadataExt as MacMetadataExt;
        const SF_DATALESS: u32 = 0x4000_0000;
        if let Ok(meta) = fs::symlink_metadata(path) {
            if (meta.st_flags() & SF_DATALESS) != 0 {
                return true;
            }
        }
    }
    false
}

/// Compute BLAKE3 content hash streaming in 64 KB blocks.
pub fn blake3_file(path: &Path) -> Result<[u8; 32]> {
    let mut file = fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut hasher = blake3::Hasher::new();
    std::io::copy(&mut file, &mut hasher)?;
    Ok(*hasher.finalize().as_bytes())
}

pub fn should_skip_dir(name: &str) -> bool {
    matches!(
        name,
        ".git"
            | ".hg"
            | ".svn"
            | ".ssh"
            | ".gnupg"
            | "node_modules"
            | "target"
            | ".build"
            | ".venv"
            | "venv"
            | "__pycache__"
            | ".Trash"
            | "Library"
            | "DerivedData"
            | ".Spotlight-V100"
            | ".fseventsd"
            | "dist"
            | "build"
    ) || name.starts_with('.')
}

pub fn classify_file(path: &Path) -> Option<FileKind> {
    let ext = path.extension()?.to_str()?.to_lowercase();
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_lowercase();

    // Never index keys, certificates, credentials, or lockfiles.
    if matches!(
        ext.as_str(),
        "pem" | "key" | "p12" | "pfx" | "kdbx" | "keystore" | "jks" | "env" | "lock"
    ) || name == ".env"
        || name.starts_with(".env.")
        || name.ends_with(".key")
    {
        return None;
    }

    match ext.as_str() {
        "txt" | "md" | "markdown" | "rst" | "org" | "typ" | "html" | "htm" | "csv" | "json"
        | "toml" | "yaml" | "yml" => Some(FileKind::Document),
        "pdf" => Some(FileKind::Pdf),
        "jpg" | "jpeg" | "png" | "heic" | "heif" | "webp" | "tiff" | "tif" | "bmp" => {
            if name.contains("screenshot")
                || name.contains("screen shot")
                || name.starts_with("shot_")
                || path
                    .parent()
                    .and_then(|p| p.file_name())
                    .and_then(|s| s.to_str())
                    .is_some_and(|p| p.to_lowercase().contains("screenshot"))
            {
                Some(FileKind::Screenshot)
            } else {
                Some(FileKind::Image)
            }
        }
        "wav" | "mp3" | "m4a" | "aac" | "flac" | "ogg" | "opus" => Some(FileKind::Audio),
        "mp4" | "mov" | "mkv" | "webm" | "m4v" | "avi" => Some(FileKind::Video),
        "ts" => {
            // Disambiguate MPEG-TS transport stream (sync byte 0x47 every 188 bytes) vs TypeScript source!
            if let Ok(buf) = fs::read(path) {
                if buf.len() >= 376 && buf[0] == 0x47 && buf[188] == 0x47 {
                    return Some(FileKind::Video);
                }
            }
            Some(FileKind::Code)
        }
        "rs" | "py" | "swift" | "tsx" | "js" | "jsx" | "mjs" | "go" | "c" | "h" | "cc"
        | "cpp" | "hpp" | "java" | "kt" | "rb" | "sh" | "zsh" | "sql" | "ipynb" => {
            Some(FileKind::Code)
        }
        _ => None,
    }
}

/// Safe directory walker with `(device, inode)` symlink-loop guard and iCloud dataless skip.
pub fn walk_files_safe(root: &Path) -> Vec<PathBuf> {
    let mut visited_dirs: HashSet<(u64, u64)> = HashSet::new();
    let mut files = Vec::new();
    walk_recursive(root, &mut visited_dirs, &mut files);
    files.sort();
    files
}

fn walk_recursive(dir: &Path, visited: &mut HashSet<(u64, u64)>, out: &mut Vec<PathBuf>) {
    if is_dataless_placeholder(dir) {
        return;
    }
    let Ok(meta) = fs::metadata(dir) else {
        return;
    };
    if !meta.is_dir() {
        if meta.is_file() && classify_file(dir).is_some() {
            out.push(dir.to_path_buf());
        }
        return;
    }
    let key = (meta.dev(), meta.ino());
    if !visited.insert(key) {
        // Symlink cycle detected — break cleanly without infinite recursion.
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if is_dataless_placeholder(&path) {
            continue;
        }
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if let Ok(sm) = fs::symlink_metadata(&path) {
            if sm.file_type().is_symlink() {
                // Follow symlink only if target doesn't loop.
                if let Ok(tm) = fs::metadata(&path) {
                    if tm.is_dir() {
                        if !should_skip_dir(name) {
                            walk_recursive(&path, visited, out);
                        }
                    } else if tm.is_file() && classify_file(&path).is_some() {
                        out.push(path);
                    }
                }
                continue;
            }
            if sm.is_dir() {
                if !should_skip_dir(name) {
                    walk_recursive(&path, visited, out);
                }
            } else if sm.is_file() && classify_file(&path).is_some() {
                out.push(path);
            }
        }
    }
}

/// Extract segments, embed inputs, and symbols for any supported file.
pub fn extract_file(
    path: &Path,
    temp_dir: &Path,
    swift_helper: Option<&Path>,
    vad_helper: Option<&Path>,
) -> Result<Option<ExtractedFile>> {
    if is_dataless_placeholder(path) {
        return Ok(None);
    }
    let Some(kind) = classify_file(path) else {
        return Ok(None);
    };
    let meta = fs::metadata(path).with_context(|| format!("stat {}", path.display()))?;
    if !meta.is_file() || meta.len() == 0 {
        return Ok(None);
    }
    let content_hash = blake3_file(path)?;
    let canonical_path = canonicalize_nfc(path);
    let path_str = path.to_string_lossy().to_string();
    let mtime = meta.mtime() as f64 + (meta.mtime_nsec() as f64) * 1e-9;
    let size = meta.len() as i64;
    let device = meta.dev();
    let inode = meta.ino();

    let mut temp_files = Vec::new();
    let mut symbols = Vec::new();
    let mut info_json = None;

    let (segments, embed_inputs) = match kind {
        FileKind::Code => {
            let Some((segs, inputs, syms)) = code::extract_code(path)? else {
                return Ok(None);
            };
            symbols = syms;
            (segs, inputs)
        }
        FileKind::Document => {
            let Some((segs, inputs)) = text::extract_document(path)? else {
                return Ok(None);
            };
            (segs, inputs)
        }
        FileKind::Image | FileKind::Screenshot => {
            let is_shot = kind == FileKind::Screenshot;
            let ocr = if is_shot {
                media::run_vision_ocr(path, swift_helper).unwrap_or_default()
            } else {
                String::new()
            };
            let title = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string();
            let seg = NewSegment {
                kind: if is_shot { "screenshot" } else { "image" }.to_string(),
                modality: if is_shot {
                    Modality::Screenshot
                } else {
                    Modality::Image
                },
                loc: None,
                loc_end: None,
                title,
                symbols: String::new(),
                excerpt: text::make_excerpt(&ocr, 200),
                body: String::new(),
                ocr_text: ocr,
            };
            let budget = if is_shot { 280 } else { 140 };
            (
                vec![seg],
                vec![Some(EmbedInput::Image {
                    path: canonical_path.clone(),
                    budget,
                })],
            )
        }
        FileKind::Pdf => {
            let (segs, inputs, temps, info) =
                media::extract_pdf_dual(path, temp_dir, swift_helper)?;
            temp_files = temps;
            info_json = info;
            (segs, inputs)
        }
        FileKind::Audio => {
            let (segs, inputs, temps, info) =
                media::extract_audio_vad(path, temp_dir, vad_helper)?;
            temp_files = temps;
            info_json = info;
            (segs, inputs)
        }
        FileKind::Video => {
            let (segs, inputs, temps, info) =
                media::extract_video_shots(path, temp_dir, vad_helper)?;
            temp_files = temps;
            info_json = info;
            (segs, inputs)
        }
    };

    if segments.is_empty() {
        return Ok(None);
    }

    Ok(Some(ExtractedFile {
        path: path_str,
        canonical_path,
        kind,
        size,
        mtime,
        device,
        inode,
        content_hash,
        info_json,
        segments,
        embed_inputs,
        symbols,
        temp_files,
    }))
}
