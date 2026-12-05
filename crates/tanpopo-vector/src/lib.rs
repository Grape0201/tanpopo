pub mod doc_text;
pub mod embed;
pub mod store;

pub use doc_text::{DocText, doc_representative_text};
pub use embed::{EmbedConfig, EmbedPreset, Embedder, EmbedderInfo, HttpEmbedder};
pub use store::{MmapVectorStore, VectorHit};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum VectorError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("dimension mismatch: expected {expected}, got {got}")]
    DimensionMismatch { expected: usize, got: usize },
    #[error("embedding model mismatch: expected {expected}, got {got}")]
    ModelMismatch { expected: String, got: String },
    #[error("embedding error: {0}")]
    Embed(String),
    #[error("corrupted vector store: {0}")]
    Corrupted(String),
}

pub type Result<T> = std::result::Result<T, VectorError>;
