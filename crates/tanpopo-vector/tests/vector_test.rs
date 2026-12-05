use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use axum::routing::post;
use axum::{Json, Router};
use serde_json::{Value, json};
use tanpopo_vector::{
    DocText, EmbedConfig, EmbedPreset, Embedder, HttpEmbedder, MmapVectorStore,
    doc_representative_text,
};
use tempfile::TempDir;

#[test]
fn test_doc_representative_text() {
    // summary wins over content; title returned separately
    let d = json!({"title": "T", "summary": "要約", "content": "本文"});
    assert_eq!(
        doc_representative_text(&d, 100),
        Some(DocText {
            title: Some("T".into()),
            text: "要約".into()
        })
    );
    // content truncated by chars (multibyte safe)
    let d = json!({"title": "T", "content": "あいうえお"});
    assert_eq!(doc_representative_text(&d, 3).unwrap().text, "あいう");
    // title-only fallback, and empty doc
    assert_eq!(
        doc_representative_text(&json!({"title": "T"}), 10)
            .unwrap()
            .text,
        "T"
    );
    assert!(doc_representative_text(&json!({"n": 1}), 10).is_none());
}

#[test]
fn test_ruri_and_gemma_presets() {
    let ruri = EmbedPreset::from_model_name("cl-nagoya/ruri-v3-310m");
    assert_eq!(ruri, EmbedPreset::Ruri);
    assert_eq!(ruri.format_query("耐震設計"), "検索クエリ: 耐震設計");
    assert_eq!(
        ruri.format_passage(Some("川内原発審査資料"), "基準地震動の評価"),
        "検索文書: 川内原発審査資料\n基準地震動の評価"
    );

    let gemma = EmbedPreset::from_model_name("google/embeddinggemma-300m");
    assert_eq!(gemma, EmbedPreset::Gemma);
    assert_eq!(
        gemma.format_query("耐震設計"),
        "task: search result | query: 耐震設計"
    );
    assert_eq!(
        gemma.format_passage(Some("川内原発審査資料"), "基準地震動の評価"),
        "title: 川内原発審査資料 | text: 基準地震動の評価"
    );
}

#[test]
fn test_mmap_vector_store_sq8_persistence_and_compaction() {
    let tmp = TempDir::new().unwrap();

    {
        let store = MmapVectorStore::open(tmp.path()).unwrap();
        store.upsert_doc("doc1", &[0.0, 1.0, 0.0, 0.0]).unwrap();
        store.upsert_doc("doc2", &[0.0, 0.0, 1.0, 0.0]).unwrap();
        assert_eq!(store.active_doc_count(), 2);

        let hits = store.search(&[0.05, 0.98, 0.0, 0.0], 10, None).unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].doc_id, "doc1");
        assert!(hits[0].score > 0.95);

        let mut allowed = HashSet::new();
        allowed.insert("doc2".to_string());
        let filtered = store
            .search(&[0.05, 0.98, 0.0, 0.0], 10, Some(&allowed))
            .unwrap();
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].doc_id, "doc2");
    }

    // Reopen from disk, then update + delete + compaction
    {
        let store = MmapVectorStore::open(tmp.path()).unwrap();
        assert_eq!(store.dim(), 4);
        assert_eq!(store.active_doc_count(), 2);

        store.upsert_doc("doc1", &[0.0, 0.0, 0.0, 1.0]).unwrap();
        assert_eq!(store.active_doc_count(), 2);

        assert!(store.delete_doc("doc2").unwrap());
        assert_eq!(store.active_doc_count(), 1);
        assert!(!store.delete_doc("doc2").unwrap());

        store.compact().unwrap();
        let hits = store.search(&[0.0, 0.0, 0.0, 1.0], 10, None).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].doc_id, "doc1");
    }

    // Replay after compaction/tombstones yields the same state
    let store = MmapVectorStore::open(tmp.path()).unwrap();
    assert_eq!(store.active_doc_count(), 1);
}

#[tokio::test]
async fn test_http_embedder_with_batching() {
    let seen_inputs: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_clone = seen_inputs.clone();

    let app = Router::new().route(
        "/v1/embeddings",
        post(move |Json(body): Json<Value>| {
            let seen = seen_clone.clone();
            async move {
                let arr = body["input"].as_array().unwrap();
                let mut data = Vec::new();
                for (i, item) in arr.iter().enumerate() {
                    let s = item.as_str().unwrap().to_string();
                    seen.lock().unwrap().push(s);
                    data.push(json!({
                        "object": "embedding",
                        "index": i,
                        "embedding": [1.0, (i as f32) + 0.5, 0.0, 0.0]
                    }));
                }
                Json(json!({
                    "object": "list",
                    "data": data,
                    "model": body["model"],
                }))
            }
        }),
    );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let mut cfg = EmbedConfig::new(
        format!("http://{addr}/v1/embeddings"),
        "cl-nagoya/ruri-v3-310m",
    );
    cfg.batch_size = 2;
    let embedder = HttpEmbedder::new(cfg);

    let q_vec = embedder.embed_query("MCNP 解析").await.unwrap();
    assert_eq!(q_vec.len(), 4);

    let p_vecs = embedder
        .embed_documents(&[DocText {
            title: Some("遮蔽解析説明書".into()),
            text: "第1行\n第2行".into(),
        }])
        .await
        .unwrap();
    assert_eq!(p_vecs.len(), 1);

    let log = seen_inputs.lock().unwrap();
    assert_eq!(log[0], "検索クエリ: MCNP 解析");
    assert_eq!(log[1], "検索文書: 遮蔽解析説明書\n第1行\n第2行");
}

#[test]
fn test_mmap_vector_store_model_metadata_and_mismatch() {
    use tanpopo_vector::VectorError;

    let tmp = TempDir::new().unwrap();
    {
        let store = MmapVectorStore::open(tmp.path()).unwrap();
        assert_eq!(store.model(), None);
        store
            .upsert_batch_with_model(
                &[("doc1".to_string(), vec![1.0, 0.0, 0.0, 0.0])],
                "cl-nagoya/ruri-v3-310m",
            )
            .unwrap();
        assert_eq!(store.model().as_deref(), Some("cl-nagoya/ruri-v3-310m"));

        let err = store
            .upsert_batch_with_model(
                &[("doc2".to_string(), vec![0.0, 1.0, 0.0, 0.0])],
                "google/embeddinggemma-300m",
            )
            .unwrap_err();
        assert!(matches!(err, VectorError::ModelMismatch { .. }));
    }

    // Reopen and compact preserve model metadata
    {
        let store = MmapVectorStore::open(tmp.path()).unwrap();
        assert_eq!(store.dim(), 4);
        assert_eq!(store.model().as_deref(), Some("cl-nagoya/ruri-v3-310m"));
        store.compact().unwrap();
        assert_eq!(store.model().as_deref(), Some("cl-nagoya/ruri-v3-310m"));
    }

    // Legacy TPV2 file must fail to open (breaking change)
    let legacy_dir = TempDir::new().unwrap();
    std::fs::write(
        legacy_dir.path().join("vectors.meta"),
        [b"TPV2".as_slice(), &4u32.to_le_bytes()].concat(),
    )
    .unwrap();
    let err = MmapVectorStore::open(legacy_dir.path())
        .err()
        .expect("legacy TPV2 should fail");
    assert!(matches!(err, VectorError::Corrupted(_)));
}

#[tokio::test]
async fn test_http_embedder_probe_info() {
    use axum::routing::get;

    let app = Router::new()
        .route(
            "/v1/models",
            get(|| async {
                Json(json!({
                    "object": "list",
                    "data": [
                        { "id": "cl-nagoya/ruri-v3-310m", "object": "model" }
                    ]
                }))
            }),
        )
        .route(
            "/v1/embeddings",
            post(|Json(body): Json<Value>| async move {
                Json(json!({
                    "object": "list",
                    "data": [{ "object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3, 0.4] }],
                    "model": body["model"],
                }))
            }),
        );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let embed_url = format!("http://{addr}/v1/embeddings");
    let ok_embedder = HttpEmbedder::new(EmbedConfig::new(&embed_url, "cl-nagoya/ruri-v3-310m"));
    let info = ok_embedder.probe_info().await.unwrap();
    assert_eq!(info.model, "cl-nagoya/ruri-v3-310m");
    assert_eq!(info.dim, 4);
    assert_eq!(info.available_models, vec!["cl-nagoya/ruri-v3-310m"]);

    let missing_embedder = HttpEmbedder::new(EmbedConfig::new(&embed_url, "unknown/model"));
    assert!(missing_embedder.probe_info().await.is_err());
}

#[tokio::test]
async fn test_http_embedder_with_model_switches_model_and_preset() {
    let seen: Arc<Mutex<Vec<(String, String)>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_clone = seen.clone();

    let app = Router::new().route(
        "/v1/embeddings",
        post(move |Json(body): Json<Value>| {
            let seen = seen_clone.clone();
            async move {
                let model = body["model"].as_str().unwrap().to_string();
                let input = body["input"][0].as_str().unwrap().to_string();
                seen.lock().unwrap().push((model.clone(), input));
                Json(json!({
                    "object": "list",
                    "data": [{ "object": "embedding", "index": 0, "embedding": [1.0, 0.0, 0.0, 0.0] }],
                    "model": model,
                }))
            }
        }),
    );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let embedder = HttpEmbedder::new(EmbedConfig::new(
        format!("http://{addr}/v1/embeddings"),
        "cl-nagoya/ruri-v3-310m",
    ));
    embedder
        .embed_query_with_model("google/embeddinggemma-300m", "東京駅")
        .await
        .unwrap();
    embedder
        .embed_documents_with_model(
            "google/embeddinggemma-300m",
            &[DocText {
                title: Some("案内".into()),
                text: "本文".into(),
            }],
        )
        .await
        .unwrap();

    let log = seen.lock().unwrap();
    assert_eq!(log[0].0, "google/embeddinggemma-300m");
    assert_eq!(log[0].1, "task: search result | query: 東京駅");
    assert_eq!(log[1].0, "google/embeddinggemma-300m");
    assert_eq!(log[1].1, "title: 案内 | text: 本文");
}

#[tokio::test]
async fn test_http_embedder_api_key() {
    use axum::http::{HeaderMap, StatusCode};
    use axum::routing::get;

    fn is_authorized(headers: &HeaderMap) -> bool {
        headers
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            == Some("Bearer test-secret-key")
    }

    let app = Router::new()
        .route(
            "/v1/models",
            get(|headers: HeaderMap| async move {
                if !is_authorized(&headers) {
                    return (StatusCode::UNAUTHORIZED, Json(json!({ "error": "unauthorized" })));
                }
                (
                    StatusCode::OK,
                    Json(json!({
                        "object": "list",
                        "data": [
                            { "id": "text-embedding-3-small", "object": "model" }
                        ]
                    })),
                )
            }),
        )
        .route(
            "/v1/embeddings",
            post(|headers: HeaderMap, Json(body): Json<Value>| async move {
                if !is_authorized(&headers) {
                    return (StatusCode::UNAUTHORIZED, Json(json!({ "error": "unauthorized" })));
                }
                (
                    StatusCode::OK,
                    Json(json!({
                        "object": "list",
                        "data": [{ "object": "embedding", "index": 0, "embedding": [0.25, 0.5, 0.75, 1.0] }],
                        "model": body["model"],
                    })),
                )
            }),
        );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let embed_url = format!("http://{addr}/v1/embeddings");

    let unauth_embedder = HttpEmbedder::new(EmbedConfig::new(&embed_url, "text-embedding-3-small"));
    assert!(unauth_embedder.probe_info().await.is_err());
    assert!(unauth_embedder.embed_query("hello").await.is_err());

    let mut cfg = EmbedConfig::new(&embed_url, "text-embedding-3-small");
    cfg.api_key = Some("test-secret-key".to_string());
    let auth_embedder = HttpEmbedder::new(cfg);
    let info = auth_embedder.probe_info().await.unwrap();
    assert_eq!(info.model, "text-embedding-3-small");
    assert_eq!(info.dim, 4);
    let vec = auth_embedder.embed_query("hello").await.unwrap();
    assert_eq!(vec, vec![0.25, 0.5, 0.75, 1.0]);
}
