use crate::config::FileKind;
use crate::engine::FathomEngine;
use crate::watcher::{FsChange, SubtreeWatcher};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::io::{BufRead, BufReader, ErrorKind, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::time::Duration;

#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum DaemonRequest {
    Ping,
    Status,
    Search {
        query: String,
        #[serde(default)]
        kinds: Option<Vec<FileKind>>,
        #[serde(default = "default_limit")]
        limit: usize,
    },
    IndexFolder {
        path: String,
    },
    IndexFile {
        path: String,
    },
    Compact,
}

fn default_limit() -> usize {
    20
}

#[derive(Debug, Serialize)]
struct DaemonResponse<T: Serialize> {
    ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    data: Option<T>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

/// Serve local Unix-domain socket RPC for Fathom.app (SwiftUI) and fast CLI queries,
/// while incrementally processing macOS FSEvents changes on any watched folders.
pub fn serve_unix_socket(
    engine: &mut FathomEngine,
    socket_path: &Path,
    watch_paths: &[PathBuf],
) -> Result<()> {
    if socket_path.exists() {
        let _ = std::fs::remove_file(socket_path);
    }
    if let Some(parent) = socket_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let listener = UnixListener::bind(socket_path)?;
    listener.set_nonblocking(true)?;
    let watcher = if watch_paths.is_empty() {
        None
    } else {
        Some(SubtreeWatcher::start(watch_paths)?)
    };
    eprintln!(
        "fathom daemon listening on {} (watching {} folder(s) via FSEvents)",
        socket_path.display(),
        watch_paths.len()
    );

    loop {
        match listener.accept() {
            Ok((stream, _)) => {
                let _ = stream.set_nonblocking(false);
                let _ = handle_client(engine, stream);
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => {
                if let Some(ref w) = watcher {
                    let changes = w.poll_debounced(Duration::from_millis(120));
                    for ch in changes {
                        match ch {
                            FsChange::Upsert(p) => {
                                if let Ok((idx, ren, _, segs)) = engine.index_file(&p) {
                                    if idx {
                                        eprintln!("[fsevents] indexed {} ({} segs)", p.display(), segs);
                                    } else if ren {
                                        eprintln!("[fsevents] renamed in-place {}", p.display());
                                    }
                                }
                            }
                            FsChange::Remove(p) => {
                                if let Ok(true) = engine.remove_path(&p) {
                                    eprintln!("[fsevents] removed {}", p.display());
                                }
                            }
                        }
                    }
                } else {
                    std::thread::sleep(Duration::from_millis(40));
                }
            }
            Err(_) => {
                std::thread::sleep(Duration::from_millis(40));
            }
        }
    }
}

fn handle_client(engine: &mut FathomEngine, mut stream: UnixStream) -> Result<()> {
    let reader = BufReader::new(stream.try_clone()?);
    for line in reader.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let resp_json = match serde_json::from_str::<DaemonRequest>(&line) {
            Ok(req) => dispatch(engine, req),
            Err(e) => serde_json::to_string(&DaemonResponse::<()> {
                ok: false,
                data: None,
                error: Some(format!("invalid request: {}", e)),
            })?,
        };
        stream.write_all(resp_json.as_bytes())?;
        stream.write_all(b"\n")?;
        stream.flush()?;
    }
    Ok(())
}

fn dispatch(engine: &mut FathomEngine, req: DaemonRequest) -> String {
    match req {
        DaemonRequest::Ping => serde_json::to_string(&DaemonResponse {
            ok: true,
            data: Some("pong"),
            error: None,
        })
        .unwrap(),
        DaemonRequest::Status => match engine.stats() {
            Ok((idx, vec)) => serde_json::to_string(&DaemonResponse {
                ok: true,
                data: Some(serde_json::json!({
                    "files_total": idx.files_total,
                    "files_done": idx.files_done,
                    "segments_active": idx.segments_active,
                    "symbols_total": idx.symbols_total,
                    "vector_watermark": idx.vector_watermark,
                    "model_fingerprint": idx.model_fingerprint,
                    "vector_active_slots": vec.active_slots,
                    "resident_mmap_bytes": vec.resident_mmap_bytes,
                    "on_disk_bytes": vec.on_disk_bytes,
                })),
                error: None,
            })
            .unwrap(),
            Err(e) => err_json(e),
        },
        DaemonRequest::Search {
            query,
            kinds,
            limit,
        } => {
            let filter: Option<HashSet<FileKind>> =
                kinds.map(|v| v.into_iter().collect());
            match engine.search(&query, filter.as_ref(), limit) {
                Ok(res) => serde_json::to_string(&DaemonResponse {
                    ok: true,
                    data: Some(res),
                    error: None,
                })
                .unwrap(),
                Err(e) => err_json(e),
            }
        }
        DaemonRequest::IndexFolder { path } => match engine.index_folder(Path::new(&path)) {
            Ok(rep) => serde_json::to_string(&DaemonResponse {
                ok: true,
                data: Some(rep),
                error: None,
            })
            .unwrap(),
            Err(e) => err_json(e),
        },
        DaemonRequest::IndexFile { path } => match engine.index_file(Path::new(&path)) {
            Ok((indexed, renamed, skipped, segs)) => serde_json::to_string(&DaemonResponse {
                ok: true,
                data: Some(serde_json::json!({
                    "indexed": indexed,
                    "renamed": renamed,
                    "skipped": skipped,
                    "segments": segs
                })),
                error: None,
            })
            .unwrap(),
            Err(e) => err_json(e),
        },
        DaemonRequest::Compact => match engine.compact() {
            Ok(n) => serde_json::to_string(&DaemonResponse {
                ok: true,
                data: Some(serde_json::json!({ "compacted_slots": n })),
                error: None,
            })
            .unwrap(),
            Err(e) => err_json(e),
        },
    }
}

fn err_json(e: anyhow::Error) -> String {
    serde_json::to_string(&DaemonResponse::<()> {
        ok: false,
        data: None,
        error: Some(e.to_string()),
    })
    .unwrap()
}

pub fn default_socket_path(index_dir: &Path) -> PathBuf {
    index_dir.join("fathom.sock")
}
