use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Fine-grained modality of an indexed segment vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum Modality {
    None = 0,
    Text = 1,
    PdfText = 2,
    PdfVisual = 3,
    Image = 4,
    Screenshot = 5,
    Audio = 6,
    VideoFrame = 7,
    Code = 8,
}

impl Modality {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Text => "text",
            Self::PdfText => "pdf_text",
            Self::PdfVisual => "pdf_visual",
            Self::Image => "image",
            Self::Screenshot => "screenshot",
            Self::Audio => "audio",
            Self::VideoFrame => "video_frame",
            Self::Code => "code",
        }
    }

    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Text,
            2 => Self::PdfText,
            3 => Self::PdfVisual,
            4 => Self::Image,
            5 => Self::Screenshot,
            6 => Self::Audio,
            7 => Self::VideoFrame,
            8 => Self::Code,
            _ => Self::None,
        }
    }

    pub fn from_str_lossy(s: &str) -> Self {
        match s {
            "text" => Self::Text,
            "pdf_text" => Self::PdfText,
            "pdf_visual" => Self::PdfVisual,
            "image" => Self::Image,
            "screenshot" => Self::Screenshot,
            "audio" => Self::Audio,
            "video_frame" => Self::VideoFrame,
            "code" => Self::Code,
            _ => Self::None,
        }
    }

    pub fn all_vector_modalities() -> &'static [Modality] {
        &[
            Self::Text,
            Self::PdfText,
            Self::PdfVisual,
            Self::Image,
            Self::Screenshot,
            Self::Audio,
            Self::VideoFrame,
            Self::Code,
        ]
    }

    /// Coarse calibration group so modalities with distinct cosine distributions
    /// are calibrated independently while avoiding tiny-bucket variance.
    pub fn calibration_group(&self) -> &'static str {
        match self {
            Self::Text | Self::PdfText => "text",
            Self::PdfVisual => "pdf_visual",
            Self::Image | Self::Screenshot | Self::VideoFrame => "visual",
            Self::Audio => "audio",
            Self::Code => "code",
            Self::None => "none",
        }
    }
}

/// Top-level file kind exposed in search results and filters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileKind {
    Document,
    Pdf,
    Image,
    Screenshot,
    Audio,
    Video,
    Code,
}

impl FileKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Document => "document",
            Self::Pdf => "pdf",
            Self::Image => "image",
            Self::Screenshot => "screenshot",
            Self::Audio => "audio",
            Self::Video => "video",
            Self::Code => "code",
        }
    }

    pub fn from_str_lossy(s: &str) -> Self {
        match s {
            "pdf" => Self::Pdf,
            "image" => Self::Image,
            "screenshot" => Self::Screenshot,
            "audio" => Self::Audio,
            "video" => Self::Video,
            "code" => Self::Code,
            _ => Self::Document,
        }
    }
}

/// Versioned model specification recorded in the index so mismatched vector spaces are never mixed.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelSpec {
    pub model_id: String,
    pub revision: String,
    pub runtime: String,
    pub quantization: String,
    pub dim: usize,
    pub mrl_dim: usize,
    pub supports_audio: bool,
    pub vector_version: u32,
}

impl Default for ModelSpec {
    fn default() -> Self {
        Self::embedding_gemma2_coreml()
    }
}

impl ModelSpec {
    pub fn embedding_gemma2_coreml() -> Self {
        Self {
            model_id: "google/embeddinggemma-2".to_string(),
            revision: "main".to_string(),
            runtime: "coreml-ane".to_string(),
            quantization: "fp16-ane".to_string(),
            dim: 768,
            mrl_dim: 256,
            supports_audio: true,
            vector_version: 1,
        }
    }

    pub fn embedding_gemma2_mlx(quant: &str) -> Self {
        Self {
            model_id: "google/embeddinggemma-2".to_string(),
            revision: "main".to_string(),
            runtime: "mlx".to_string(),
            quantization: quant.to_string(),
            dim: 768,
            mrl_dim: 256,
            supports_audio: true,
            vector_version: 1,
        }
    }

    pub fn openembed_2b_mlx() -> Self {
        Self {
            model_id: "UCSC-VLAA/OpenEmbed-2B".to_string(),
            revision: "main".to_string(),
            runtime: "mlx".to_string(),
            quantization: "bf16".to_string(),
            dim: 2048,
            mrl_dim: 256,
            supports_audio: false,
            vector_version: 1,
        }
    }

    pub fn clipstral_1b_mlx() -> Self {
        Self {
            model_id: "mistralai/Mistral-Multimodal-Embed-1B".to_string(),
            revision: "main".to_string(),
            runtime: "mlx".to_string(),
            quantization: "bf16".to_string(),
            dim: 1024,
            mrl_dim: 256,
            supports_audio: false,
            vector_version: 1,
        }
    }

    pub fn deterministic_test(dim: usize) -> Self {
        Self {
            model_id: "fathom/deterministic-test".to_string(),
            revision: "v1".to_string(),
            runtime: "deterministic".to_string(),
            quantization: "fp32".to_string(),
            dim,
            mrl_dim: dim.min(256),
            supports_audio: true,
            vector_version: 1,
        }
    }

    pub fn fingerprint(&self) -> String {
        format!(
            "{}@{}:{}:{}:d{}:mrl{}:v{}",
            self.model_id,
            self.revision,
            self.runtime,
            self.quantization,
            self.dim,
            self.mrl_dim,
            self.vector_version
        )
    }
}

/// Vector retrieval execution strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VectorSearchMode {
    /// Three-stage bounded-memory funnel:
    /// FWHT-rotated MRL-256 1-bit binary (32 B/vec mmap) -> MRL-256 SQ8 pread -> Full fp16 pread.
    MrlThreeStage,
    /// Two-stage SQ8 mmap scan -> exact fp16 rescore.
    Sq8ThenFp16,
    /// Exact brute-force fp16 scan (used for oracle & DigUp baseline comparisons).
    ExactFp16,
}

/// Engine runtime configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineConfig {
    pub index_dir: PathBuf,
    pub model: ModelSpec,
    pub vector_mode: VectorSearchMode,
    /// Stage 1 binary candidates forwarded to Stage 2 SQ8 rescoring.
    pub binary_candidates: usize,
    /// Stage 2 SQ8 candidates forwarded to Stage 3 exact fp16 rescoring.
    pub sq8_candidates: usize,
    /// Lexical BM25F candidates retrieved per query.
    pub lexical_candidates: usize,
    /// Weight of calibrated dense probability in hybrid convex fusion (1 - alpha goes to BM25F).
    pub dense_weight: f64,
    /// Calibrated probability floor below which results are suppressed as "no confident match".
    pub abstention_threshold: f64,
    /// Minimum temporal separation (seconds) between distinct video moments returned for the same video.
    pub video_nms_window_secs: f64,
    /// Maximum distinct moments returned per video file.
    pub max_moments_per_video: usize,
    /// Optional second-stage multimodal reranker top-K (0 disables reranking).
    pub rerank_top_k: usize,
}

impl EngineConfig {
    pub fn new(index_dir: PathBuf, model: ModelSpec) -> Self {
        Self {
            index_dir,
            model,
            vector_mode: VectorSearchMode::MrlThreeStage,
            binary_candidates: 2048,
            sq8_candidates: 256,
            lexical_candidates: 200,
            dense_weight: 0.65,
            abstention_threshold: 0.38,
            video_nms_window_secs: 10.0,
            max_moments_per_video: 3,
            rerank_top_k: 0,
        }
    }

    pub fn default_mac_dir() -> PathBuf {
        let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
        PathBuf::from(home)
            .join("Library")
            .join("Application Support")
            .join("Fathom")
    }
}
