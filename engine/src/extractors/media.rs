use crate::config::Modality;
use crate::extractors::EmbedInput;
use crate::extractors::text::make_excerpt;
use crate::storage::NewSegment;
use anyhow::Result;
use serde::Deserialize;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Deserialize)]
struct PdfPageOut {
    page: usize,
    text: String,
    ocr_text: String,
    image_path: Option<String>,
}

#[derive(Debug, Deserialize)]
struct VadSegment {
    start: f64,
    end: f64,
}

/// Run Apple Vision OCR on an image via our native Swift helper (`fathom-runtime ocr <path>`).
pub fn run_vision_ocr(path: &Path, swift_helper: Option<&Path>) -> Option<String> {
    let helper = swift_helper?;
    let out = Command::new(helper)
        .args(["ocr", &path.to_string_lossy()])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if s.is_empty() { None } else { Some(s) }
}

/// Dual-representation PDF extractor:
/// Emits BOTH a `PdfVisual` rendered page image segment (for tables, charts, diagrams, scans,
/// and complex layouts) AND a `PdfText` segment fused with Apple Vision OCR text per page.
pub fn extract_pdf_dual(
    path: &Path,
    temp_dir: &Path,
    swift_helper: Option<&Path>,
) -> Result<(Vec<NewSegment>, Vec<Option<EmbedInput>>, Vec<PathBuf>, Option<String>)> {
    let page_dir = temp_dir.join(format!(
        "pdf_{}",
        blake3::hash(path.to_string_lossy().as_bytes()).to_hex()
    ));
    fs::create_dir_all(&page_dir)?;

    let mut pages: Vec<PdfPageOut> = Vec::new();
    if let Some(helper) = swift_helper {
        if let Ok(out) = Command::new(helper)
            .args([
                "pdf-extract",
                &path.to_string_lossy(),
                &page_dir.to_string_lossy(),
                "60",
            ])
            .output()
        {
            if out.status.success() {
                if let Ok(parsed) = serde_json::from_slice::<Vec<PdfPageOut>>(&out.stdout) {
                    pages = parsed;
                }
            }
        }
    }

    let doc_title = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("pdf")
        .to_string();

    let mut segments = Vec::new();
    let mut inputs = Vec::new();
    let mut temp_files = Vec::new();

    for p in &pages {
        let combined_text = if p.ocr_text.trim().is_empty() {
            p.text.trim().to_string()
        } else if p.text.trim().len() < 40 {
            p.ocr_text.trim().to_string()
        } else {
            format!("{}\n{}", p.text.trim(), p.ocr_text.trim())
        };

        // 1. Text representation (when page has meaningful text/OCR).
        if combined_text.chars().count() >= 25 {
            let page_title = format!("{} — p.{}", doc_title, p.page);
            inputs.push(Some(EmbedInput::Text {
                title: page_title.clone(),
                text: combined_text.clone(),
                is_code: false,
            }));
            segments.push(NewSegment {
                kind: "pdf_page_text".to_string(),
                modality: Modality::PdfText,
                loc: Some(p.page as f64),
                loc_end: Some(p.page as f64),
                title: page_title,
                symbols: String::new(),
                excerpt: make_excerpt(&combined_text, 220),
                body: p.text.clone(),
                ocr_text: p.ocr_text.clone(),
            });
        }

        // 2. Visual representation (rendered page image — captures tables/charts/scans directly).
        if let Some(img_path) = &p.image_path {
            let img_pb = PathBuf::from(img_path);
            if img_pb.exists() {
                temp_files.push(img_pb);
                let page_title = format!("{} — p.{} (visual)", doc_title, p.page);
                inputs.push(Some(EmbedInput::Image {
                    path: img_path.clone(),
                    budget: 280,
                }));
                segments.push(NewSegment {
                    kind: "pdf_page_visual".to_string(),
                    modality: Modality::PdfVisual,
                    loc: Some(p.page as f64),
                    loc_end: Some(p.page as f64),
                    title: page_title,
                    symbols: String::new(),
                    excerpt: make_excerpt(&combined_text, 220),
                    body: String::new(),
                    ocr_text: p.ocr_text.clone(),
                });
            }
        }
    }

    let info = Some(serde_json::json!({ "pages": pages.len() }).to_string());
    Ok((segments, inputs, temp_files, info))
}

/// Speech-boundary-aligned audio extraction using Silero VAD (`runtime/vad_helper.py`),
/// packing contiguous speech utterances into <= 30 s windows without slicing mid-word.
/// Falls back cleanly to silence-aware RMS windowing when VAD helper isn't configured.
pub fn extract_audio_vad(
    path: &Path,
    temp_dir: &Path,
    vad_helper: Option<&Path>,
) -> Result<(Vec<NewSegment>, Vec<Option<EmbedInput>>, Vec<PathBuf>, Option<String>)> {
    let work_dir = temp_dir.join(format!(
        "aud_{}",
        blake3::hash(path.to_string_lossy().as_bytes()).to_hex()
    ));
    fs::create_dir_all(&work_dir)?;
    let mono_wav = work_dir.join("mono16k.wav");

    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-i",
            &path.to_string_lossy(),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "wav",
            &mono_wav.to_string_lossy(),
        ])
        .status()?;
    if !status.success() || !mono_wav.exists() {
        return Ok((Vec::new(), Vec::new(), Vec::new(), None));
    }

    let duration = wav_duration_secs(&mono_wav).unwrap_or(0.0);
    if duration < 0.2 {
        let _ = fs::remove_file(&mono_wav);
        return Ok((Vec::new(), Vec::new(), Vec::new(), None));
    }

    // Attempt Silero VAD speech-boundary windows first; fallback to adaptive energy boundaries.
    let windows = run_silero_vad(&mono_wav, vad_helper)
        .filter(|w| !w.is_empty())
        .unwrap_or_else(|| energy_boundary_windows(&mono_wav, duration, 28.0));

    let title = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("audio")
        .to_string();

    let mut segments = Vec::new();
    let mut inputs = Vec::new();
    let mut temp_files = vec![mono_wav.clone()];

    for (idx, w) in windows.iter().enumerate() {
        let seg_len = (w.end - w.start).clamp(0.5, 30.0);
        let seg_wav = work_dir.join(format!("seg_{:04}.wav", idx));
        let st = Command::new("ffmpeg")
            .args([
                "-y",
                "-v",
                "error",
                "-ss",
                &format!("{:.3}", w.start),
                "-t",
                &format!("{:.3}", seg_len),
                "-i",
                &mono_wav.to_string_lossy(),
                "-ac",
                "1",
                "-ar",
                "16000",
                &seg_wav.to_string_lossy(),
            ])
            .status()?;
        if !st.success() || !seg_wav.exists() {
            continue;
        }
        temp_files.push(seg_wav.clone());
        inputs.push(Some(EmbedInput::Audio {
            path: seg_wav.to_string_lossy().to_string(),
        }));
        segments.push(NewSegment {
            kind: "audio_vad".to_string(),
            modality: Modality::Audio,
            loc: Some(w.start),
            loc_end: Some(w.end),
            title: format!("{} ({:.0}s–{:.0}s)", title, w.start, w.end),
            symbols: String::new(),
            excerpt: format!("Audio segment {:.1}s – {:.1}s", w.start, w.end),
            body: String::new(),
            ocr_text: String::new(),
        });
    }

    let info = Some(serde_json::json!({ "duration": duration, "windows": segments.len() }).to_string());
    Ok((segments, inputs, temp_files, info))
}

fn run_silero_vad(wav: &Path, vad_helper: Option<&Path>) -> Option<Vec<VadSegment>> {
    let helper = vad_helper?;
    let out = Command::new("uv")
        .args([
            "run",
            "--project",
            helper.parent()?.to_str()?,
            "python",
            helper.to_str()?,
            wav.to_str()?,
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    serde_json::from_slice(&out.stdout).ok()
}

fn wav_duration_secs(wav: &Path) -> Option<f64> {
    let meta = fs::metadata(wav).ok()?;
    let pcm_bytes = meta.len().saturating_sub(44);
    Some((pcm_bytes as f64) / (16_000.0 * 2.0))
}

/// Fallback silence-aware boundary windowing over 16 kHz mono 16-bit PCM WAV:
/// searches for minimum-RMS troughs near `max_win` seconds so cuts happen on pauses.
fn energy_boundary_windows(wav: &Path, duration: f64, max_win: f64) -> Vec<VadSegment> {
    if duration <= max_win {
        return vec![VadSegment {
            start: 0.0,
            end: duration,
        }];
    }
    let Ok(bytes) = fs::read(wav) else {
        return fixed_fallback_windows(duration, max_win);
    };
    if bytes.len() <= 44 {
        return fixed_fallback_windows(duration, max_win);
    }
    let pcm = &bytes[44..];
    let n_samples = pcm.len() / 2;
    let frame_samples = 1600usize; // 100 ms frames
    let n_frames = n_samples / frame_samples;
    let mut rms = Vec::with_capacity(n_frames);
    for f in 0..n_frames {
        let mut sum = 0.0f64;
        for s in 0..frame_samples {
            let off = (f * frame_samples + s) * 2;
            let sample = i16::from_le_bytes([pcm[off], pcm[off + 1]]) as f64 / 32768.0;
            sum += sample * sample;
        }
        rms.push((sum / frame_samples as f64).sqrt());
    }

    let mut out = Vec::new();
    let mut start_sec = 0.0f64;
    while start_sec + 0.5 < duration {
        let ideal_end = (start_sec + max_win).min(duration);
        if ideal_end >= duration - 1.0 {
            out.push(VadSegment {
                start: start_sec,
                end: duration,
            });
            break;
        }
        // Look back up to 6 seconds for the quietest pause boundary.
        let search_lo = ((ideal_end - 6.0).max(start_sec + 8.0) * 10.0) as usize;
        let search_hi = ((ideal_end * 10.0) as usize).min(rms.len().saturating_sub(1));
        let best_frame = (search_lo..=search_hi)
            .min_by(|&a, &b| {
                rms[a]
                    .partial_cmp(&rms[b])
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or(search_hi);
        let cut_sec = (best_frame as f64) / 10.0;
        out.push(VadSegment {
            start: start_sec,
            end: cut_sec,
        });
        start_sec = cut_sec;
    }
    out
}

fn fixed_fallback_windows(duration: f64, max_win: f64) -> Vec<VadSegment> {
    let mut out = Vec::new();
    let mut s = 0.0;
    while s + 0.5 < duration {
        let e = (s + max_win).min(duration);
        out.push(VadSegment { start: s, end: e });
        if e >= duration {
            break;
        }
        s += max_win - 3.0;
    }
    out
}

/// Content-adaptive shot-boundary video extraction via FFmpeg scene-change filter +
/// guaranteed periodic coverage (max 10 s gap) + VAD-aligned soundtrack extraction.
pub fn extract_video_shots(
    path: &Path,
    temp_dir: &Path,
    vad_helper: Option<&Path>,
) -> Result<(Vec<NewSegment>, Vec<Option<EmbedInput>>, Vec<PathBuf>, Option<String>)> {
    let work_dir = temp_dir.join(format!(
        "vid_{}",
        blake3::hash(path.to_string_lossy().as_bytes()).to_hex()
    ));
    fs::create_dir_all(&work_dir)?;

    // Extract keyframes on visual scene changes (`gt(scene,0.25)`) OR at least once every 8 seconds,
    // printing exact PTS timestamps via `showinfo`.
    let frame_pattern = work_dir.join("frame_%05d.jpg");
    let out = Command::new("ffmpeg")
        .args([
            "-y",
            "-i",
            &path.to_string_lossy(),
            "-vf",
            "select='eq(n,0)+gt(scene,0.25)+gte(t-prev_selected_t,8.0)',scale='min(768,iw)':-2,showinfo",
            "-vsync",
            "vfr",
            "-q:v",
            "4",
            &frame_pattern.to_string_lossy(),
        ])
        .output()?;

    let stderr = String::from_utf8_lossy(&out.stderr);
    let timestamps = parse_showinfo_pts(&stderr);
    let mut frame_paths: Vec<PathBuf> = fs::read_dir(&work_dir)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n.starts_with("frame_") && n.ends_with(".jpg"))
        })
        .collect();
    frame_paths.sort();

    let title = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("video")
        .to_string();

    let mut segments = Vec::new();
    let mut inputs = Vec::new();
    let mut temp_files = Vec::new();

    for (idx, fp) in frame_paths.into_iter().enumerate() {
        let ts = timestamps.get(idx).copied().unwrap_or((idx as f64) * 4.0);
        let ts_end = timestamps
            .get(idx + 1)
            .copied()
            .unwrap_or(ts + 4.0);
        temp_files.push(fp.clone());
        inputs.push(Some(EmbedInput::Image {
            path: fp.to_string_lossy().to_string(),
            budget: 140,
        }));
        segments.push(NewSegment {
            kind: "video_shot".to_string(),
            modality: Modality::VideoFrame,
            loc: Some(ts),
            loc_end: Some(ts_end),
            title: format!("{} @ {:.1}s", title, ts),
            symbols: String::new(),
            excerpt: format!("Video shot at {:.1}s – {:.1}s", ts, ts_end),
            body: String::new(),
            ocr_text: String::new(),
        });
    }

    // Also extract soundtrack via VAD-aligned audio pipeline so spoken topics are searchable too.
    if let Ok((aud_segs, aud_inputs, aud_temps, _)) = extract_audio_vad(path, temp_dir, vad_helper)
    {
        segments.extend(aud_segs);
        inputs.extend(aud_inputs);
        temp_files.extend(aud_temps);
    }

    let info = Some(serde_json::json!({ "shots": segments.len() }).to_string());
    Ok((segments, inputs, temp_files, info))
}

fn parse_showinfo_pts(stderr: &str) -> Vec<f64> {
    let mut pts = Vec::new();
    for line in stderr.lines() {
        if let Some(pos) = line.find("pts_time:") {
            let rest = &line[pos + 9..];
            let token = rest.split_whitespace().next().unwrap_or("");
            if let Ok(t) = token.parse::<f64>() {
                pts.push(t);
            }
        }
    }
    pts
}
