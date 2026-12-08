use crate::extractors::{classify_file, is_dataless_placeholder, should_skip_dir};
use anyhow::Result;
use notify::{Config, Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub enum FsChange {
    Upsert(PathBuf),
    Remove(PathBuf),
}

/// Incremental macOS FSEvents subtree watcher.
/// Only emits the specific files that changed, were created, renamed, or deleted —
/// eliminating DigUp's full-folder resync overhead (issue #110).
pub struct SubtreeWatcher {
    _watcher: RecommendedWatcher,
    rx: Receiver<notify::Result<Event>>,
}

impl SubtreeWatcher {
    pub fn start(roots: &[PathBuf]) -> Result<Self> {
        let (tx, rx) = mpsc::channel();
        let mut watcher = RecommendedWatcher::new(
            move |res| {
                let _ = tx.send(res);
            },
            Config::default().with_poll_interval(Duration::from_millis(500)),
        )?;
        for root in roots {
            if root.exists() {
                watcher.watch(root, RecursiveMode::Recursive)?;
            }
        }
        Ok(Self {
            _watcher: watcher,
            rx,
        })
    }

    /// Collect and coalesce filesystem events over `debounce` duration.
    pub fn poll_debounced(&self, debounce: Duration) -> Vec<FsChange> {
        let mut changed: HashSet<PathBuf> = HashSet::new();
        let mut removed: HashSet<PathBuf> = HashSet::new();

        let Ok(first) = self.rx.recv_timeout(debounce) else {
            return Vec::new();
        };
        Self::ingest_event(first, &mut changed, &mut removed);

        let deadline = Instant::now() + debounce;
        while let Some(rem) = deadline.checked_duration_since(Instant::now()) {
            match self.rx.recv_timeout(rem) {
                Ok(ev) => Self::ingest_event(ev, &mut changed, &mut removed),
                Err(_) => break,
            }
        }

        let mut out = Vec::new();
        for p in removed {
            if !changed.contains(&p) {
                out.push(FsChange::Remove(p));
            }
        }
        for p in changed {
            out.push(FsChange::Upsert(p));
        }
        out
    }

    fn ingest_event(
        ev: notify::Result<Event>,
        changed: &mut HashSet<PathBuf>,
        removed: &mut HashSet<PathBuf>,
    ) {
        let Ok(event) = ev else { return };
        for path in event.paths {
            if is_ignored_path(&path) || is_dataless_placeholder(&path) {
                continue;
            }
            match event.kind {
                EventKind::Remove(_) => {
                    changed.remove(&path);
                    removed.insert(path);
                }
                EventKind::Create(_) | EventKind::Modify(_) => {
                    if path.exists() {
                        if path.is_file() && classify_file(&path).is_some() {
                            removed.remove(&path);
                            changed.insert(path);
                        }
                    } else {
                        changed.remove(&path);
                        removed.insert(path);
                    }
                }
                _ => {}
            }
        }
    }
}

fn is_ignored_path(path: &Path) -> bool {
    path.components().any(|c| {
        c.as_os_str()
            .to_str()
            .is_some_and(should_skip_dir)
    })
}
