use std::env;
use std::time::Duration;

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use crate::doc_text::DocText;
use crate::{Result, VectorError};

/// Default max body characters per document (fits embeddinggemma's 2048-token window).
pub const DEFAULT_DOC_EMBED_CHARS: usize = 4000;

/// Built-in prompt templates for Japanese / multilingual embedding models.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EmbedPreset {
    /// Nagoya Univ. `ruri` (`ruri-v3`, `ruri-base`, `ruri-large`, `ruri-small`).
    /// Uses `"検索クエリ: "` and `"検索文書: "`.
    Ruri,
    /// Google `EmbeddingGemma` (`embeddinggemma-300m`).
    /// Uses `"task: search result | query: "` and `"title: {title} | text: "`.
    Gemma,
    /// Custom or raw pass-through prefixes.
    Custom {
        query_prefix: String,
        passage_prefix: String,
    },
}

impl EmbedPreset {
    pub fn from_model_name(model: &str) -> Self {
        let lower = model.to_ascii_lowercase();
        if lower.contains("ruri") {
            Self::Ruri
        } else if lower.contains("gemma") {
            Self::Gemma
        } else {
            Self::Custom {
                query_prefix: String::new(),
                passage_prefix: String::new(),
            }
        }
    }

    pub fn format_query(&self, query: &str) -> String {
        match self {
            Self::Ruri => format!("検索クエリ: {}", query.trim()),
            Self::Gemma => format!("task: search result | query: {}", query.trim()),
            Self::Custom { query_prefix, .. } => {
                if query_prefix.is_empty() {
                    query.trim().to_string()
                } else {
                    format!("{query_prefix}{}", query.trim())
                }
            }
        }
    }

    pub fn format_passage(&self, title: Option<&str>, text: &str) -> String {
        let clean_title = title.map(str::trim).filter(|t| !t.is_empty());
        let clean_text = text.trim();
        match self {
            Self::Ruri => match clean_title {
                Some(t) => format!("検索文書: {t}\n{clean_text}"),
                None => format!("検索文書: {clean_text}"),
            },
            Self::Gemma => {
                let t = clean_title.unwrap_or("none");
                format!("title: {t} | text: {clean_text}")
            }
            Self::Custom { passage_prefix, .. } => match clean_title {
                Some(t) => format!("{passage_prefix}{t}\n{clean_text}"),
                None => format!("{passage_prefix}{clean_text}"),
            },
        }
    }
}

#[derive(Debug, Clone)]
pub struct EmbedConfig {
    pub url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub preset: EmbedPreset,
    pub batch_size: usize,
    /// Max characters of document body embedded per document.
    pub doc_embed_chars: usize,
}

impl EmbedConfig {
    pub fn new(url: impl Into<String>, model: impl Into<String>) -> Self {
        let url = url.into();
        let model = model.into();
        let preset = EmbedPreset::from_model_name(&model);
        Self {
            url,
            model,
            api_key: None,
            preset,
            batch_size: 32,
            doc_embed_chars: DEFAULT_DOC_EMBED_CHARS,
        }
    }

    /// Reads embedding configuration from `TANPOPO_EMBED_*` environment variables.
    /// Returns `None` if `TANPOPO_EMBED_URL` is unset or empty.
    pub fn from_env() -> Option<Self> {
        let url = env::var("TANPOPO_EMBED_URL")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())?;
        let model = match env::var("TANPOPO_EMBED_MODEL")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
        {
            Some(m) => m,
            None => {
                let default_model = "cl-nagoya/ruri-v3-310m".to_string();
                tracing::info!(
                    "TANPOPO_EMBED_MODEL is not set; using default embedding model: {}",
                    default_model
                );
                default_model
            }
        };
        let api_key = env::var("TANPOPO_EMBED_API_KEY")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        let preset = if env::var("TANPOPO_EMBED_QUERY_PREFIX").is_ok()
            || env::var("TANPOPO_EMBED_PASSAGE_PREFIX").is_ok()
        {
            EmbedPreset::Custom {
                query_prefix: env::var("TANPOPO_EMBED_QUERY_PREFIX").unwrap_or_default(),
                passage_prefix: env::var("TANPOPO_EMBED_PASSAGE_PREFIX").unwrap_or_default(),
            }
        } else {
            EmbedPreset::from_model_name(&model)
        };

        let batch_size = env::var("TANPOPO_EMBED_BATCH_SIZE")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(32)
            .max(1);

        let doc_embed_chars = env::var("TANPOPO_DOC_EMBED_CHARS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(DEFAULT_DOC_EMBED_CHARS)
            .max(100);

        Some(Self {
            url,
            model,
            api_key,
            preset,
            batch_size,
            doc_embed_chars,
        })
    }
}

#[derive(Debug, Clone)]
pub struct EmbedderInfo {
    pub model: String,
    pub available_models: Vec<String>,
    pub dim: usize,
}

#[async_trait]
pub trait Embedder: Send + Sync {
    async fn embed_query(&self, query: &str) -> Result<Vec<f32>>;
    /// Embeds one representative text per document (1 document = 1 vector), preserving order.
    async fn embed_documents(&self, docs: &[DocText]) -> Result<Vec<Vec<f32>>>;
    /// Embeds a query using the specified model (defaults to `embed_query`).
    async fn embed_query_with_model(&self, _model: &str, query: &str) -> Result<Vec<f32>> {
        self.embed_query(query).await
    }
    /// Embeds documents using the specified model (defaults to `embed_documents`).
    async fn embed_documents_with_model(
        &self,
        _model: &str,
        docs: &[DocText],
    ) -> Result<Vec<Vec<f32>>> {
        self.embed_documents(docs).await
    }
    /// Max characters of document body fed to `embed_documents`.
    fn doc_embed_chars(&self) -> usize {
        DEFAULT_DOC_EMBED_CHARS
    }
    /// Default embedding model identifier used by this embedder.
    fn model_name(&self) -> &str {
        ""
    }
    /// Lists available model identifiers from the embedding endpoint.
    async fn fetch_available_models(&self) -> Result<Vec<String>> {
        let m = self.model_name().to_string();
        Ok(if m.is_empty() { Vec::new() } else { vec![m] })
    }
    /// Probes the vector dimension for `model` by embedding a single short string.
    async fn probe_model_dim(&self, model: &str) -> Result<usize> {
        let vec = self.embed_query_with_model(model, "tanpopo").await?;
        let dim = vec.len();
        if dim == 0 {
            return Err(VectorError::Embed(format!(
                "embedding probe for '{model}' returned 0-dimensional vector"
            )));
        }
        Ok(dim)
    }
    /// Probes available models and vector dimension for the default model.
    async fn probe_info(&self) -> Result<EmbedderInfo> {
        let model = self.model_name().to_string();
        let available_models = self.fetch_available_models().await?;
        let dim = self.probe_model_dim(&model).await?;
        Ok(EmbedderInfo {
            model,
            available_models,
            dim,
        })
    }
}

/// Lightweight OpenAI-compatible `/v1/embeddings` client.
pub struct HttpEmbedder {
    cfg: EmbedConfig,
}

impl HttpEmbedder {
    pub fn new(cfg: EmbedConfig) -> Self {
        Self { cfg }
    }

    pub fn config(&self) -> &EmbedConfig {
        &self.cfg
    }

    fn preset_for_model(&self, model: &str) -> EmbedPreset {
        if model.is_empty() || model == self.cfg.model {
            self.cfg.preset.clone()
        } else {
            EmbedPreset::from_model_name(model)
        }
    }

    async fn embed_raw_batch(&self, model: &str, inputs: &[String]) -> Result<Vec<Vec<f32>>> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        let effective_model = if model.is_empty() {
            &self.cfg.model
        } else {
            model
        };
        let payload = json!({
            "model": effective_model,
            "input": inputs,
        });
        let body_bytes =
            serde_json::to_vec(&payload).map_err(|e| VectorError::Embed(e.to_string()))?;

        tracing::debug!(
            model = %effective_model,
            batch_size = inputs.len(),
            "Sending embedding batch request"
        );
        let resp_bytes = http_request(
            "POST",
            &self.cfg.url,
            self.cfg.api_key.as_deref(),
            Some(&body_bytes),
        )
        .await
        .inspect_err(|e| {
            tracing::warn!(model = %effective_model, url = %self.cfg.url, "Embedding HTTP request failed: {e}");
        })?;

        #[derive(Deserialize)]
        struct EmbedItem {
            index: usize,
            embedding: Vec<f32>,
        }
        #[derive(Deserialize)]
        struct EmbedResponse {
            data: Vec<EmbedItem>,
        }

        let mut parsed: EmbedResponse = serde_json::from_slice(&resp_bytes).map_err(|e| {
            let preview = String::from_utf8_lossy(&resp_bytes);
            VectorError::Embed(format!("invalid /v1/embeddings response ({e}): {preview}"))
        })?;

        parsed.data.sort_by_key(|d| d.index);
        if parsed.data.len() != inputs.len() {
            return Err(VectorError::Embed(format!(
                "expected {} embeddings, got {}",
                inputs.len(),
                parsed.data.len()
            )));
        }
        Ok(parsed.data.into_iter().map(|d| d.embedding).collect())
    }
}

#[async_trait]
impl Embedder for HttpEmbedder {
    async fn embed_query(&self, query: &str) -> Result<Vec<f32>> {
        self.embed_query_with_model(&self.cfg.model, query).await
    }

    async fn embed_documents(&self, docs: &[DocText]) -> Result<Vec<Vec<f32>>> {
        self.embed_documents_with_model(&self.cfg.model, docs).await
    }

    async fn embed_query_with_model(&self, model: &str, query: &str) -> Result<Vec<f32>> {
        let preset = self.preset_for_model(model);
        let formatted = preset.format_query(query);
        let mut res = self.embed_raw_batch(model, &[formatted]).await?;
        res.pop()
            .ok_or_else(|| VectorError::Embed("empty embedding response".into()))
    }

    async fn embed_documents_with_model(
        &self,
        model: &str,
        docs: &[DocText],
    ) -> Result<Vec<Vec<f32>>> {
        if docs.is_empty() {
            return Ok(Vec::new());
        }
        let preset = self.preset_for_model(model);
        let formatted: Vec<String> = docs
            .iter()
            .map(|d| preset.format_passage(d.title.as_deref(), &d.text))
            .collect();

        let mut all_vectors = Vec::with_capacity(formatted.len());
        for batch in formatted.chunks(self.cfg.batch_size.max(1)) {
            let vecs = self.embed_raw_batch(model, batch).await?;
            all_vectors.extend(vecs);
        }
        Ok(all_vectors)
    }

    fn doc_embed_chars(&self) -> usize {
        self.cfg.doc_embed_chars
    }

    fn model_name(&self) -> &str {
        &self.cfg.model
    }

    async fn fetch_available_models(&self) -> Result<Vec<String>> {
        let models_url = derive_models_url(&self.cfg.url);
        let resp_bytes =
            http_request("GET", &models_url, self.cfg.api_key.as_deref(), None).await?;

        #[derive(Deserialize)]
        struct ModelEntry {
            id: String,
        }
        #[derive(Deserialize)]
        struct ModelsResponse {
            data: Vec<ModelEntry>,
        }

        let parsed: ModelsResponse = serde_json::from_slice(&resp_bytes).map_err(|e| {
            let preview = String::from_utf8_lossy(&resp_bytes);
            VectorError::Embed(format!(
                "invalid {models_url} response ({e}): {preview}"
            ))
        })?;
        Ok(parsed.data.into_iter().map(|m| m.id).collect())
    }

    async fn probe_model_dim(&self, model: &str) -> Result<usize> {
        let vec = self
            .embed_raw_batch(model, &["tanpopo".to_string()])
            .await?
            .pop()
            .ok_or_else(|| VectorError::Embed("empty embedding probe response".into()))?;
        let dim = vec.len();
        if dim == 0 {
            return Err(VectorError::Embed(format!(
                "embedding probe for '{model}' returned 0-dimensional vector"
            )));
        }
        Ok(dim)
    }

    async fn probe_info(&self) -> Result<EmbedderInfo> {
        let available_models = self.fetch_available_models().await?;
        if !available_models.iter().any(|id| id == &self.cfg.model) {
            let models_url = derive_models_url(&self.cfg.url);
            return Err(VectorError::Embed(format!(
                "configured model '{}' not found in {} (available: {:?})",
                self.cfg.model, models_url, available_models
            )));
        }
        let dim = self.probe_model_dim(&self.cfg.model).await?;
        Ok(EmbedderInfo {
            model: self.cfg.model.clone(),
            available_models,
            dim,
        })
    }
}

fn derive_models_url(embed_url: &str) -> String {
    let trimmed = embed_url.trim_end_matches('/');
    if let Some(prefix) = trimmed.strip_suffix("/embeddings") {
        format!("{prefix}/models")
    } else if trimmed.ends_with("/v1") {
        format!("{trimmed}/models")
    } else {
        format!("{trimmed}/models")
    }
}

async fn http_request(
    method: &str,
    url: &str,
    api_key: Option<&str>,
    body: Option<&[u8]>,
) -> Result<Vec<u8>> {
    // shortcut: HTTPS URLs delegate to system curl to avoid pulling in TLS crates; use http:// for local TEI/vLLM/Ollama
    if url.starts_with("https://") {
        let method_owned = method.to_string();
        let url_owned = url.to_string();
        let key_owned = api_key.map(String::from);
        let body_owned = body.map(|b| b.to_vec());
        return tokio::task::spawn_blocking(move || {
            use std::io::Write;
            let mut cmd = std::process::Command::new("curl");
            cmd.arg("-sS")
                .arg("--fail-with-body")
                .arg("-X")
                .arg(&method_owned)
                .arg(&url_owned);
            if body_owned.is_some() {
                cmd.arg("-H").arg("Content-Type: application/json");
            }
            if let Some(key) = key_owned {
                cmd.arg("-H").arg(format!("Authorization: Bearer {key}"));
            }
            if body_owned.is_some() {
                cmd.arg("--data-binary").arg("@-");
                cmd.stdin(std::process::Stdio::piped());
            }
            cmd.stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped());
            let mut child = cmd
                .spawn()
                .map_err(|e| VectorError::Embed(format!("failed to spawn curl for https: {e}")))?;
            if let Some(bytes) = body_owned {
                if let Some(mut stdin) = child.stdin.take() {
                    stdin.write_all(&bytes)?;
                }
            }
            let out = child.wait_with_output()?;
            if !out.status.success() {
                let err = String::from_utf8_lossy(&out.stderr);
                return Err(VectorError::Embed(format!("HTTPS embedding error: {err}")));
            }
            Ok(out.stdout)
        })
        .await
        .map_err(|e| VectorError::Embed(e.to_string()))?;
    }

    let rest = url
        .strip_prefix("http://")
        .ok_or_else(|| VectorError::Embed(format!("unsupported URL scheme: {url}")))?;
    let (host_port, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    let connect_addr = if host_port.contains(':') {
        host_port.to_string()
    } else {
        format!("{host_port}:80")
    };

    let mut stream =
        tokio::time::timeout(Duration::from_secs(30), TcpStream::connect(&connect_addr))
            .await
            .map_err(|_| VectorError::Embed(format!("timeout connecting to {connect_addr}")))?
            .map_err(|e| VectorError::Embed(format!("failed connecting to {connect_addr}: {e}")))?;

    let mut req_header = format!(
        "{method} {path} HTTP/1.1\r\nHost: {host_port}\r\nConnection: close\r\n"
    );
    if let Some(b) = body {
        req_header.push_str(&format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            b.len()
        ));
    }
    if let Some(key) = api_key {
        req_header.push_str(&format!("Authorization: Bearer {key}\r\n"));
    }
    req_header.push_str("\r\n");

    stream.write_all(req_header.as_bytes()).await?;
    if let Some(b) = body {
        stream.write_all(b).await?;
    }
    stream.flush().await?;

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await?;

    let header_end = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| {
            VectorError::Embed("malformed HTTP response from embedding server".into())
        })?;

    let headers_str = String::from_utf8_lossy(&raw[..header_end]);
    let status_line = headers_str.lines().next().unwrap_or("");
    let status_code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(500);

    let payload_slice = &raw[header_end + 4..];
    let is_chunked = headers_str.lines().any(|l| {
        l.to_ascii_lowercase()
            .contains("transfer-encoding: chunked")
    });

    let decoded = if is_chunked {
        decode_chunked(payload_slice)?
    } else {
        payload_slice.to_vec()
    };

    if !(200..300).contains(&status_code) {
        let msg = String::from_utf8_lossy(&decoded);
        return Err(VectorError::Embed(format!(
            "embedding server returned HTTP {status_code}: {msg}"
        )));
    }

    Ok(decoded)
}

fn decode_chunked(mut input: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    while let Some(line_end) = input.windows(2).position(|w| w == b"\r\n") {
        let size_str = std::str::from_utf8(&input[..line_end])
            .unwrap_or("0")
            .split(';')
            .next()
            .unwrap_or("0")
            .trim();
        let chunk_size = usize::from_str_radix(size_str, 16)
            .map_err(|e| VectorError::Embed(format!("invalid chunked size: {e}")))?;
        input = &input[line_end + 2..];
        if chunk_size == 0 {
            break;
        }
        if input.len() < chunk_size {
            return Err(VectorError::Embed("truncated chunked HTTP body".into()));
        }
        out.extend_from_slice(&input[..chunk_size]);
        input = &input[chunk_size..];
        if input.starts_with(b"\r\n") {
            input = &input[2..];
        }
    }
    Ok(out)
}
