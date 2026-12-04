use std::collections::HashSet;
use std::sync::Arc;

use serde_json::json;
use tanpopo_bm25::index::{CreateIndexRequest, IndexManager};
use tanpopo_bm25::query::{SearchRequest, evaluate_filter_doc_ids, execute_search_arc};
use tanpopo_bm25::tokenizer::{
    SplitMode, SudachiTokenizer, SudachiTokenizerConfig, TokenForm, build_fallback_dictionary,
    discover_dictionaries,
};
use tempfile::TempDir;

#[test]
fn test_sudachi_tokenizer_modes_normalization_and_presets() {
    let dict = build_fallback_dictionary().unwrap();

    // Mode C keeps compound noun "関西国際空港" together
    let tok_c = SudachiTokenizer::new(
        dict.clone(),
        SudachiTokenizerConfig::with_mode(SplitMode::C),
    );
    let tokens_c: Vec<String> = tok_c
        .analyze("関西国際空港に行く。")
        .into_iter()
        .map(|t| t.token)
        .collect();
    assert_eq!(tokens_c, vec!["関西国際空港", "に", "行く"]);

    // Mode A splits into short units: "関西", "国際", "空港"
    let tok_a = SudachiTokenizer::new(
        dict.clone(),
        SudachiTokenizerConfig::with_mode(SplitMode::A),
    );
    let tokens_a: Vec<String> = tok_a
        .analyze("関西国際空港に行く。")
        .into_iter()
        .map(|t| t.token)
        .collect();
    assert_eq!(tokens_a, vec!["関西", "国際", "空港", "に", "行く"]);

    // Mode B splits into middle units: "関西", "国際空港"
    let tok_b = SudachiTokenizer::new(
        dict.clone(),
        SudachiTokenizerConfig::with_mode(SplitMode::B),
    );
    let tokens_b: Vec<String> = tok_b
        .analyze("関西国際空港に行く。")
        .into_iter()
        .map(|t| t.token)
        .collect();
    assert_eq!(tokens_b, vec!["関西", "国際空港", "に", "行く"]);

    // Normalized form unifies spelling variants
    let norm_tokens: Vec<String> = tok_a
        .analyze("しょうゆを打込む、蒲公英")
        .into_iter()
        .map(|t| t.token)
        .collect();
    assert_eq!(norm_tokens, vec!["醤油", "を", "打ち込む", "タンポポ"]);

    // Surface form preserves original surface
    let tok_surface = SudachiTokenizer::new(
        dict.clone(),
        SudachiTokenizerConfig {
            mode: SplitMode::A,
            form: TokenForm::Surface,
            ..Default::default()
        },
    );
    let surf_tokens: Vec<String> = tok_surface
        .analyze("しょうゆを打込む")
        .into_iter()
        .map(|t| t.token)
        .collect();
    assert_eq!(surf_tokens, vec!["しょうゆ", "を", "打込む"]);

    // sudachi_search preset drops particles/aux verbs
    let search_cfg = SudachiTokenizerConfig::from_preset("sudachi_search").unwrap();
    let tok_search = SudachiTokenizer::new(dict, search_cfg);
    let search_tokens: Vec<String> = tok_search
        .analyze("関西国際空港に行く。")
        .into_iter()
        .map(|t| t.token)
        .collect();
    assert_eq!(search_tokens, vec!["関西", "国際", "空港", "行く"]);
    assert!(SudachiTokenizerConfig::from_preset("unknown_preset").is_none());
}

#[test]
fn test_discover_dictionaries() {
    let temp_dir = TempDir::new().unwrap();
    let dir = temp_dir.path();

    std::fs::write(dir.join("readme.txt"), "info").unwrap();
    std::fs::write(dir.join("system.dic"), b"fake_sys").unwrap();
    std::fs::write(dir.join("user_b.dic"), b"fake_u2").unwrap();
    std::fs::write(dir.join("user_a.dic"), b"fake_u1").unwrap();
    std::fs::write(dir.join("system_core.dic"), b"fake_core").unwrap();

    let discovered = discover_dictionaries(dir).unwrap();
    assert_eq!(
        discovered.system_dict.as_deref(),
        Some(dir.join("system.dic").as_path())
    );

    let user_names: Vec<String> = discovered
        .user_dicts
        .iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().to_string())
        .collect();
    assert_eq!(
        user_names,
        vec![
            "system_core.dic".to_string(),
            "user_a.dic".to_string(),
            "user_b.dic".to_string()
        ]
    );
}

#[test]
fn test_fast_field_filter_ids_and_multi_index_pagination() {
    let tmp = TempDir::new().unwrap();
    let dict = build_fallback_dictionary().unwrap();
    let mgr = Arc::new(IndexManager::new(tmp.path().to_path_buf(), dict, 15_000_000).unwrap());

    let schema_req: CreateIndexRequest = serde_json::from_value(json!({
        "mappings": {
            "properties": {
                "title": { "type": "text", "analyzer": "sudachi_a" },
                "category": { "type": "keyword" }
            }
        }
    }))
    .unwrap();

    let idx_a = mgr.create_index("idx_a", schema_req.clone()).unwrap();
    let idx_b = mgr.create_index("idx_b", schema_req).unwrap();

    // Commit across multiple segments + delete one doc to verify fast-field StrColumn & alive handling
    idx_a
        .index_document(
            Some("a1".into()),
            json!({"title": "関西国際空港", "category": "keep"}),
            true,
        )
        .unwrap();
    idx_a
        .index_document(
            Some("a2".into()),
            json!({"title": "関西の空港", "category": "keep"}),
            true,
        )
        .unwrap();
    idx_a
        .index_document(
            Some("a3".into()),
            json!({"title": "東京の案内", "category": "drop"}),
            true,
        )
        .unwrap();
    assert!(idx_a.doc_exists("a2").unwrap());
    assert!(idx_a.delete_document("a2", true).unwrap());
    assert!(!idx_a.doc_exists("a2").unwrap());

    idx_b
        .index_document(
            Some("b1".into()),
            json!({"title": "空港と京都と空港", "category": "keep"}),
            true,
        )
        .unwrap();
    idx_b
        .index_document(
            Some("b2".into()),
            json!({"title": "大阪の空港", "category": "keep"}),
            true,
        )
        .unwrap();

    // Verify fast-field filter pushdown excludes deleted doc "a2" and non-matching "a3"
    let filter_dsl = json!({ "term": { "category": "keep" } });
    let matched_ids = evaluate_filter_doc_ids(&idx_a, Some(&filter_dsl))
        .unwrap()
        .unwrap();
    assert_eq!(matched_ids, HashSet::from(["a1".to_string()]));

    // Verify multi-index BM25 pagination (from=1, size=1 across 3 matching docs: a1, b1, b2)
    let indices = mgr.resolve_indices(Some("idx_*")).unwrap();
    let page1 = execute_search_arc(
        &indices,
        SearchRequest {
            from: Some(0),
            size: Some(3),
            ..Default::default()
        },
        Some("空港"),
    )
    .unwrap();
    assert_eq!(page1["hits"]["total"]["value"], 3);
    let full_ids: Vec<&str> = page1["hits"]["hits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|h| h["_id"].as_str().unwrap())
        .collect();
    let top_score = page1["hits"]["max_score"].as_f64().unwrap();

    let page2 = execute_search_arc(
        &indices,
        SearchRequest {
            from: Some(1),
            size: Some(1),
            ..Default::default()
        },
        Some("空港"),
    )
    .unwrap();
    assert_eq!(page2["hits"]["total"]["value"], 3);
    assert_eq!(page2["hits"]["hits"].as_array().unwrap().len(), 1);
    assert_eq!(page2["hits"]["hits"][0]["_id"], full_ids[1]);
    assert!((page2["hits"]["max_score"].as_f64().unwrap() - top_score).abs() < 1e-6);
}
