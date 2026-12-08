use crate::config::ModelSpec;
use crate::extractors::EmbedInput;
use crate::lexical::tokenize_multilingual;
use crate::vector_index::l2_normalize;
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

/// Pluggable, versioned multimodal embedder + optional second-stage reranker interface.
pub trait Embedder: Send {
    fn spec(&self) -> &ModelSpec;
    fn embed_query(&mut self, query: &str, is_code: bool) -> Result<Vec<f32>>;
    fn embed_batch(&mut self, inputs: &[EmbedInput]) -> Result<Vec<Vec<f32>>>;

    /// Optional second-stage multimodal reranker returning calibrated relevance probabilities in `[0, 1]`.
    fn rerank(
        &mut self,
        _query: &str,
        _candidates: &[(i64, String, Option<String>)],
    ) -> Result<HashMap<i64, f64>> {
        Ok(HashMap::new())
    }
}

/// Deterministic, zero-dependency feature-hashing embedder for CI, chaos tests,
/// property tests, and 1M-segment scale benchmarks.
/// Maps lexical tokens + character trigrams onto a reproducible unit sphere so
/// semantically overlapping texts reliably achieve high cosine similarity.
pub struct DeterministicEmbedder {
    spec: ModelSpec,
}

impl DeterministicEmbedder {
    pub fn new(dim: usize) -> Self {
        Self {
            spec: ModelSpec::deterministic_test(dim),
        }
    }

    fn hash_project(&self, text: &str) -> Vec<f32> {
        let dim = self.spec.dim;
        let mut vec = vec![0.0f32; dim];
        let tokens = tokenize_multilingual(text);
        for tok in &tokens {
            let h = blake3::hash(tok.as_bytes());
            let b = h.as_bytes();
            // Project each token onto 4 signed coordinates (sparse random projection).
            for k in 0..4 {
                let idx_raw = u32::from_le_bytes(b[k * 4..k * 4 + 4].try_into().unwrap()) as usize;
                let idx = idx_raw % dim;
                let sign = if (b[16 + k] & 1) == 0 { 1.0f32 } else { -1.0f32 };
                vec[idx] += sign;
            }
            // Also populate the MRL prefix (first mrl_dim dims) so MRL truncation preserves signal!
            let mrl = self.spec.mrl_dim;
            for k in 0..4 {
                let idx_raw =
                    u32::from_le_bytes(b[16 + k * 4..16 + k * 4 + 4].try_into().unwrap()) as usize;
                let idx = idx_raw % mrl;
                let sign = if (b[k] & 1) == 0 { 1.5f32 } else { -1.5f32 };
                vec[idx] += sign;
            }
        }
        if vec.iter().all(|&x| x == 0.0) {
            vec[0] = 1.0;
        }
        l2_normalize(&vec)
    }
}

impl Embedder for DeterministicEmbedder {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    fn embed_query(&mut self, query: &str, _is_code: bool) -> Result<Vec<f32>> {
        Ok(self.hash_project(query))
    }

    fn embed_batch(&mut self, inputs: &[EmbedInput]) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(inputs.len());
        for inp in inputs {
            let v = match inp {
                EmbedInput::Text { title, text, .. } => {
                    self.hash_project(&format!("{} {}", title, text))
                }
                EmbedInput::Image { path, .. } => self.hash_project(path),
                EmbedInput::Audio { path } => self.hash_project(path),
            };
            out.push(v);
        }
        Ok(out)
    }
}

#[derive(Serialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum WorkerRequest<'a> {
    Info,
    EmbedQuery {
        query: &'a str,
        is_code: bool,
    },
    EmbedBatch {
        inputs: &'a [EmbedInput],
    },
    Rerank {
        query: &'a str,
        candidates: Vec<RerankItem<'a>>,
    },
}

#[derive(Serialize)]
struct RerankItem<'a> {
    segment_id: i64,
    text: &'a str,
    image_path: Option<&'a str>,
}

#[derive(Deserialize)]
struct WorkerResponse {
    ok: bool,
    error: Option<String>,
    spec: Option<ModelSpec>,
    vector: Option<Vec<f32>>,
    vectors: Option<Vec<Vec<f32>>>,
    scores: Option<HashMap<i64, f64>>,
}

/// Long-lived stdio JSON-RPC worker client supporting Core ML ANE (`fathom-runtime`),
/// MLX (`runtime/mlx_worker.py`), llama.cpp Metal (`runtime/llamacpp_worker.py`),
/// and PyTorch bf16 oracle (`runtime/oracle_worker.py`).
pub struct SubprocessEmbedder {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    spec: ModelSpec,
}

impl SubprocessEmbedder {
    pub fn spawn(program: &str, args: &[String]) -> Result<Self> {
        let mut child = Command::new(program)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .with_context(|| format!("spawning embedder worker: {} {:?}", program, args))?;

        let stdin = child.stdin.take().context("worker stdin missing")?;
        let stdout = BufReader::new(child.stdout.take().context("worker stdout missing")?);
        let mut worker = Self {
            child,
            stdin,
            stdout,
            spec: ModelSpec::default(),
        };
        let resp = worker.call(&WorkerRequest::Info)?;
        worker.spec = resp.spec.context("worker Info response missing ModelSpec")?;
        Ok(worker)
    }

    fn call(&mut self, req: &WorkerRequest<'_>) -> Result<WorkerResponse> {
        let mut line = serde_json::to_string(req)?;
        line.push('\n');
        self.stdin.write_all(line.as_bytes())?;
        self.stdin.flush()?;

        let mut resp_line = String::new();
        let n = self.stdout.read_line(&mut resp_line)?;
        if n == 0 {
            bail!("embedder worker closed stdout unexpectedly");
        }
        let resp: WorkerResponse = serde_json::from_str(&resp_line)
            .with_context(|| format!("parsing worker JSON response: {}", resp_line.trim()))?;
        if !resp.ok {
            bail!(
                "embedder worker error: {}",
                resp.error.unwrap_or_else(|| "unknown error".to_string())
            );
        }
        Ok(resp)
    }
}

impl Drop for SubprocessEmbedder {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Embedder for SubprocessEmbedder {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    fn embed_query(&mut self, query: &str, is_code: bool) -> Result<Vec<f32>> {
        let resp = self.call(&WorkerRequest::EmbedQuery { query, is_code })?;
        resp.vector.context("worker missing vector in EmbedQuery")
    }

    fn embed_batch(&mut self, inputs: &[EmbedInput]) -> Result<Vec<Vec<f32>>> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        let resp = self.call(&WorkerRequest::EmbedBatch { inputs })?;
        resp.vectors.context("worker missing vectors in EmbedBatch")
    }

    fn rerank(
        &mut self,
        query: &str,
        candidates: &[(i64, String, Option<String>)],
    ) -> Result<HashMap<i64, f64>> {
        if candidates.is_empty() {
            return Ok(HashMap::new());
        }
        let items: Vec<RerankItem<'_>> = candidates
            .iter()
            .map(|(id, txt, img)| RerankItem {
                segment_id: *id,
                text: txt.as_str(),
                image_path: img.as_deref(),
            })
            .collect();
        let resp = self.call(&WorkerRequest::Rerank {
            query,
            candidates: items,
        })?;
        Ok(resp.scores.unwrap_or_default())
    }
}
