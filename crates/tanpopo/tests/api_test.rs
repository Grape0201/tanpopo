use std::sync::Arc;

use axum::body::{Body, to_bytes};
use axum::http::{Method, Request, StatusCode};
use serde_json::{Value, json};
use tanpopo::engine::HybridManager;
use tanpopo::index::IndexManager;
use tanpopo::server::{build_router, build_router_with_ui};
use tanpopo::tokenizer::{
    SplitMode, SudachiTokenizer, SudachiTokenizerConfig, build_fallback_dictionary,
    build_fallback_system_dic_bytes, load_dictionary_from_dir, load_dictionary_with_fingerprint,
};
use tanpopo::vector::{DocText, Embedder, Result as VecResult};
use tempfile::TempDir;
use tower::ServiceExt;

fn build_bm25_router(mgr: Arc<IndexManager>) -> axum::Router {
    let hybrid = Arc::new(HybridManager::new(mgr, None).unwrap());
    build_router(hybrid)
}

async fn send_json(
    app: &axum::Router,
    method: Method,
    uri: &str,
    body: Option<Value>,
) -> (StatusCode, Value) {
    let body_str = body.map(|v| v.to_string()).unwrap_or_default();
    send_raw(app, method, uri, "application/json", body_str).await
}

async fn send_raw(
    app: &axum::Router,
    method: Method,
    uri: &str,
    content_type: &str,
    body: String,
) -> (StatusCode, Value) {
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", content_type)
        .body(Body::from(body))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    let val: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, val)
}

#[tokio::test]
async fn test_rest_api_e2e_and_persistence() {
    let tmp_dir = TempDir::new().unwrap();
    let dict = build_fallback_dictionary().unwrap();

    // 1. Initialize server in pure BM25 mode (embedder = None)
    {
        let mgr = Arc::new(
            IndexManager::new(tmp_dir.path().to_path_buf(), dict.clone(), 15_000_000).unwrap(),
        );
        let app = build_bm25_router(mgr);

        let (status, health_res) = send_json(&app, Method::GET, "/_cluster/health", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(health_res["status"], "green");
        assert_eq!(health_res["cluster_name"], "tanpopo");

        let (status, analyze_res) = send_json(
            &app,
            Method::POST,
            "/_analyze",
            Some(json!({
                "text": "全文検索エンジン",
                "mode": "A"
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let analyzed_tokens: Vec<&str> = analyze_res["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["token"].as_str().unwrap())
            .collect();
        assert_eq!(analyzed_tokens, vec!["全文", "検索", "エンジン"]);

        // Create index with explicit mappings & custom analyzer
        let (status, _) = send_json(
            &app,
            Method::PUT,
            "/articles",
            Some(json!({
                "settings": {
                    "analysis": {
                        "analyzer": {
                            "ja_short": {
                                "mode": "A",
                                "form": "normalized",
                                "stop_tags": ["補助記号", "空白", "助詞", "助動詞"]
                            }
                        }
                    }
                },
                "mappings": {
                    "properties": {
                        "title": { "type": "text", "analyzer": "ja_short" },
                        "body": { "type": "text", "analyzer": "sudachi_a" },
                        "category": { "type": "keyword" },
                        "views": { "type": "long" },
                        "published": { "type": "boolean" },
                        "created_at": { "type": "date" }
                    }
                }
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);

        // Pure BM25 mode should not create empty vector files
        assert!(!tmp_dir.path().join("articles/vectors.meta").exists());

        // Bulk index documents
        let bulk_ndjson = [
            r#"{"index": {"_id": "1"}}"#,
            r#"{"title": "関西国際空港の案内", "body": "大阪と京都から関西国際空港に行く方法。", "category": "travel", "views": 120, "published": true, "created_at": "2026-10-01T10:00:00Z"}"#,
            r#"{"index": {"_id": "2"}}"#,
            r#"{"title": "日本語の全文検索エンジン", "body": "省メモリで高速な形態素解析と検索を実現します。", "category": "tech", "views": 500, "published": true, "created_at": "2026-10-15T12:00:00Z"}"#,
            r#"{"index": {"_id": "3"}}"#,
            r#"{"title": "たんぽぽとしょうゆ", "body": "蒲公英の観察記録を打込む。", "category": "nature", "views": 30, "published": false, "created_at": "2026-10-20T08:00:00Z"}"#,
        ]
        .join("\n")
            + "\n";

        let (status, bulk_res) = send_raw(
            &app,
            Method::POST,
            "/articles/_bulk",
            "application/x-ndjson",
            bulk_ndjson,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(bulk_res["errors"], false);
        assert_eq!(bulk_res["items"].as_array().unwrap().len(), 3);

        // Match search using Mode A sub-token ("空港" hits "関西国際空港") + wildcard index pattern
        let (status, search_res) = send_json(
            &app,
            Method::POST,
            "/art*/_search",
            Some(json!({
                "query": {
                    "match": { "title": "空港" }
                }
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(search_res["hits"]["total"]["value"], 1);
        assert_eq!(search_res["hits"]["hits"][0]["_id"], "1");

        // Normalized form search ("醤油" matches "しょうゆ", "打ち込む" matches "打込む")
        let (status, norm_res) = send_json(
            &app,
            Method::POST,
            "/articles/_search",
            Some(json!({
                "query": {
                    "bool": {
                        "must": [
                            { "match": { "title": "醤油" } },
                            { "match": { "body": "打ち込む" } }
                        ]
                    }
                }
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(norm_res["hits"]["total"]["value"], 1);
        assert_eq!(norm_res["hits"]["hits"][0]["_id"], "3");

        // Bool + Range + Term filter
        let (status, bool_res) = send_json(
            &app,
            Method::POST,
            "/articles/_search",
            Some(json!({
                "query": {
                    "bool": {
                        "must": { "term": { "published": true } },
                        "filter": { "range": { "views": { "gte": 200 } } }
                    }
                }
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(bool_res["hits"]["total"]["value"], 1);
        assert_eq!(bool_res["hits"]["hits"][0]["_id"], "2");
    }

    // 2. Re-open IndexManager from disk and verify persistence
    {
        let mgr =
            Arc::new(IndexManager::new(tmp_dir.path().to_path_buf(), dict, 15_000_000).unwrap());
        let app = build_bm25_router(mgr);

        let (status, doc_res) = send_json(&app, Method::GET, "/articles/_doc/2", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(doc_res["found"], true);
        assert_eq!(doc_res["_source"]["category"], "tech");

        let (status, _) = send_json(&app, Method::DELETE, "/articles/_doc/3", None).await;
        assert_eq!(status, StatusCode::OK);

        let (status, all_res) = send_json(&app, Method::GET, "/articles/_search", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(all_res["hits"]["total"]["value"], 2);

        // 3. Test /_mapping and /{index}/_mapping
        let (status, map_all) = send_json(&app, Method::GET, "/_mapping", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            map_all["articles"]["mappings"]["properties"]["created_at"]["type"],
            "date"
        );
        assert_eq!(
            map_all["articles"]["mappings"]["properties"]["category"]["type"],
            "keyword"
        );

        let (status, map_idx) = send_json(&app, Method::GET, "/articles/_mapping", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            map_idx["articles"]["mappings"]["properties"]["views"]["type"],
            "long"
        );

        let (status, _) = send_json(&app, Method::GET, "/nonexistent/_mapping", None).await;
        assert_eq!(status, StatusCode::NOT_FOUND);

        // 4. Test /_msearch and /{index}/_msearch with Grafana query patterns
        let msearch_ndjson = [
            r#"{"search_type":"query_then_fetch","ignore_unavailable":true,"index":""}"#,
            r#"{"size":500,"query":{"bool":{"filter":[{"range":{"@timestamp":{"gte":1790000000000,"lte":1800000000000,"format":"epoch_millis"}}},{"query_string":{"analyze_wildcard":true,"query":"空港"}}]}},"sort":[{"created_at":{"order":"desc","unmapped_type":"boolean"}},{"_doc":{"order":"desc"}}],"docvalue_fields":[{"field":"created_at","format":"epoch_millis"}]}"#,
            r#"{"search_type":"query_then_fetch","ignore_unavailable":true,"index":["articles"]}"#,
            r#"{"size":0,"query":{"bool":{"filter":[{"range":{"created_at":{"gte":"2026-10-01T00:00:00Z","lte":"2026-10-31T23:59:59Z"}}}]}},"aggs":{"by_cat":{"terms":{"field":"category","size":10},"aggs":{"avg_views":{"avg":{"field":"views"}}}},"over_time":{"date_histogram":{"field":"created_at","fixed_interval":"1d","min_doc_count":0}}}}"#,
            r#"{"index":"missing_idx","ignore_unavailable":false}"#,
            r#"{"query":{"match_all":{}}}"#,
        ]
        .join("\n")
            + "\n";

        let (status, msearch_res) = send_raw(
            &app,
            Method::POST,
            "/_msearch?max_concurrent_shard_requests=5",
            "application/x-ndjson",
            msearch_ndjson,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let responses = msearch_res["responses"].as_array().unwrap();
        assert_eq!(responses.len(), 3);

        assert_eq!(responses[0]["status"], 200);
        assert_eq!(responses[0]["hits"]["total"]["value"], 1);
        assert_eq!(responses[0]["hits"]["hits"][0]["_id"], "1");
        assert!(responses[0]["hits"]["hits"][0]["fields"]["created_at"][0].is_i64());

        assert_eq!(responses[1]["status"], 200);
        assert_eq!(responses[1]["hits"]["total"]["value"], 2);
        assert_eq!(
            responses[1]["aggregations"]["by_cat"]["buckets"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        assert_eq!(
            responses[1]["aggregations"]["over_time"]["buckets"]
                .as_array()
                .unwrap()
                .len(),
            2
        );

        assert_eq!(responses[2]["status"], 404);
        assert_eq!(responses[2]["error"]["type"], "index_not_found_exception");
    }
}

#[tokio::test]
async fn test_user_dictionary_from_dir_and_rest_analyze() {
    use sudachi::dic::binary_loader::LoadedDictionary;
    use sudachi::dic::build::DictBuilder;

    let dict_dir = TempDir::new().unwrap();
    let data_dir = TempDir::new().unwrap();

    let sys_bytes = build_fallback_system_dic_bytes().unwrap();
    std::fs::write(dict_dir.path().join("system.dic"), &sys_bytes).unwrap();

    let loaded_sys = LoadedDictionary::load_system(&sys_bytes).unwrap();
    let mut user_builder = DictBuilder::new_user(&loaded_sys);

    let user_csv = concat!(
        "たんぽぽ検索,1,1,1000,たんぽぽ検索,名詞,固有名詞,一般,*,*,*,タンポポケンサク,たんぽぽ検索,*,A,*,*,*,*\n",
        "超高速検索,1,1,1000,超高速検索,名詞,固有名詞,一般,*,*,*,チョウコウソクケンサク,超高速検索,*,A,*,*,*,*\n"
    );
    user_builder.read_lexicon(user_csv.as_bytes()).unwrap();
    user_builder.resolve().unwrap();

    let mut user_bytes = Vec::new();
    user_builder.compile(&mut user_bytes).unwrap();
    std::fs::write(dict_dir.path().join("custom_user.dic"), user_bytes).unwrap();

    let dict = load_dictionary_from_dir(Some(dict_dir.path()), None).unwrap();

    let tok = SudachiTokenizer::new(
        dict.clone(),
        SudachiTokenizerConfig::with_mode(SplitMode::C),
    );
    let tokens: Vec<String> = tok
        .analyze("たんぽぽ検索で超高速検索を実現する")
        .into_iter()
        .map(|t| t.token)
        .collect();
    assert!(tokens.contains(&"たんぽぽ検索".to_string()));
    assert!(tokens.contains(&"超高速検索".to_string()));

    let mgr = Arc::new(IndexManager::new(data_dir.path().to_path_buf(), dict, 15_000_000).unwrap());
    let app = build_bm25_router(mgr);

    let (status, res) = send_json(
        &app,
        Method::POST,
        "/_analyze",
        Some(json!({
            "text": "たんぽぽ検索を導入",
            "mode": "C"
        })),
    )
    .await;

    assert_eq!(status, StatusCode::OK);
    let resp_tokens = res["tokens"].as_array().unwrap();
    assert_eq!(resp_tokens[0]["token"], "たんぽぽ検索");
    assert_eq!(resp_tokens[0]["normalized_form"], "たんぽぽ検索");

    let (status, _) = send_json(
        &app,
        Method::PUT,
        "/articles",
        Some(json!({
            "mappings": {
                "properties": {
                    "title": { "type": "text", "analyzer": "sudachi" }
                }
            }
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    send_json(
        &app,
        Method::POST,
        "/articles/_doc/1",
        Some(json!({ "title": "たんぽぽ検索の導入事例について" })),
    )
    .await;
    send_json(
        &app,
        Method::POST,
        "/articles/_doc/2",
        Some(json!({ "title": "一般的な全文検索エンジンの比較" })),
    )
    .await;
    send_json(&app, Method::POST, "/articles/_refresh", None).await;

    let (status, search_res) = send_json(
        &app,
        Method::POST,
        "/articles/_search",
        Some(json!({
            "query": { "match": { "title": "たんぽぽ検索" } }
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(search_res["hits"]["total"]["value"], 1);
    assert_eq!(search_res["hits"]["hits"][0]["_id"], "1");
}

#[tokio::test]
async fn test_mcp_jsonrpc_endpoints() {
    let tmp_dir = TempDir::new().unwrap();
    let dict = build_fallback_dictionary().unwrap();
    let mgr = Arc::new(IndexManager::new(tmp_dir.path().to_path_buf(), dict, 15_000_000).unwrap());
    let app = build_bm25_router(mgr);

    send_json(
        &app,
        Method::PUT,
        "/articles/_doc/1",
        Some(json!({ "title": "関西国際空港の案内", "views": 120 })),
    )
    .await;

    let rpc = |id: u64, method: &str, params: Value| {
        Some(json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params }))
    };
    let call =
        |name: &str, args: Value| rpc(2, "tools/call", json!({ "name": name, "arguments": args }));

    let (status, res) =
        send_json(&app, Method::POST, "/mcp", rpc(1, "initialize", json!({}))).await;
    assert_eq!(status, StatusCode::OK);
    assert!(res["result"]["capabilities"]["tools"].is_object());

    let (status, _) = send_json(
        &app,
        Method::POST,
        "/mcp",
        Some(json!({ "jsonrpc": "2.0", "method": "notifications/initialized" })),
    )
    .await;
    assert_eq!(status, StatusCode::ACCEPTED);

    let (_, res) = send_json(&app, Method::POST, "/mcp", rpc(1, "tools/list", json!({}))).await;
    assert_eq!(res["result"]["tools"].as_array().unwrap().len(), 5);

    let tool_text = |res: &Value| -> Value {
        assert_eq!(res["result"]["isError"], false, "{res}");
        serde_json::from_str(res["result"]["content"][0]["text"].as_str().unwrap()).unwrap()
    };

    let (_, res) = send_json(&app, Method::POST, "/mcp", call("list_indices", json!({}))).await;
    let v = tool_text(&res);
    assert_eq!(v[0]["index"], "articles");
    assert_eq!(v[0]["docs_count"], 1);

    let (_, res) = send_json(
        &app,
        Method::POST,
        "/mcp",
        call(
            "search",
            json!({ "index": "articles", "q": "関西国際空港" }),
        ),
    )
    .await;
    let v = tool_text(&res);
    assert_eq!(v["hits"]["total"]["value"], 1);
    assert_eq!(v["hits"]["hits"][0]["_source"]["views"], 120);

    let (_, res) = send_json(
        &app,
        Method::POST,
        "/mcp",
        call("get_document", json!({ "index": "articles", "id": "1" })),
    )
    .await;
    assert_eq!(tool_text(&res)["_source"]["title"], "関西国際空港の案内");

    let (_, res) = send_json(
        &app,
        Method::POST,
        "/mcp",
        call(
            "analyze_text",
            json!({ "text": "全文検索エンジン", "mode": "A" }),
        ),
    )
    .await;
    assert_eq!(tool_text(&res)["tokens"].as_array().unwrap().len(), 3);

    let (_, res) = send_json(
        &app,
        Method::POST,
        "/mcp",
        call("get_document", json!({ "index": "nope", "id": "1" })),
    )
    .await;
    assert_eq!(res["result"]["isError"], true);
}

#[tokio::test]
async fn test_agentic_search_features_mcp_and_query() {
    let tmp_dir = TempDir::new().unwrap();
    let dict = build_fallback_dictionary().unwrap();
    let mgr = Arc::new(IndexManager::new(tmp_dir.path().to_path_buf(), dict, 15_000_000).unwrap());
    let app = build_bm25_router(mgr);

    send_json(
        &app,
        Method::PUT,
        "/docs",
        Some(json!({
            "mappings": {
                "properties": {
                    "title": { "type": "text", "analyzer": "sudachi_a" },
                    "content": { "type": "text", "analyzer": "sudachi_a" },
                    "category": { "type": "keyword" }
                }
            }
        })),
    )
    .await;

    let mut long_lines = vec![
        "# 審査報告書".to_string(),
        "1. はじめに".to_string(),
        "本資料は関西国際空港および京都・大阪エリアの案内です。".to_string(),
    ];
    for i in 4..=30 {
        long_lines.push(format!(
            "ダミー段落 {i}: ここは長文テスト用のテキスト行です。文字数を増やすためのパディングを含みます。"
        ));
    }
    long_lines.push("## 2. 観察と記録".to_string());
    long_lines.push("蒲公英の観察記録をしょうゆと一緒に打込む手順について解説します。".to_string());
    for i in 33..=45 {
        long_lines.push(format!("付録行 {i}: 追加の補足説明テキストです。"));
    }
    let long_content = long_lines.join("\n");
    assert!(long_content.chars().count() > 600);

    send_json(
        &app,
        Method::PUT,
        "/docs/_doc/doc1",
        Some(json!({
            "title": "蒲公英の観察レポート",
            "category": "nature",
            "content": long_content,
        })),
    )
    .await;

    send_json(
        &app,
        Method::PUT,
        "/docs/_doc/doc2",
        Some(json!({
            "title": "関西国際空港のアクセス",
            "category": "travel",
            "content": "関西国際空港から大阪や京都へ行く鉄道の案内。",
        })),
    )
    .await;

    send_json(&app, Method::POST, "/docs/_refresh", None).await;

    let rpc_call = |name: &str, args: Value| {
        Some(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": { "name": name, "arguments": args }
        }))
    };
    let parse_tool = |res: &Value| -> Value {
        assert_eq!(res["result"]["isError"], false, "{res}");
        serde_json::from_str(res["result"]["content"][0]["text"].as_str().unwrap()).unwrap()
    };

    let (_, res) = send_json(
        &app,
        Method::POST,
        "/mcp",
        rpc_call("search", json!({ "index": "docs", "q": "醤油 打ち込む" })),
    )
    .await;
    let v = parse_tool(&res);
    assert_eq!(v["hits"]["total"]["value"], 1);
    let hit = &v["hits"]["hits"][0];
    assert_eq!(hit["_id"], "doc1");

    let truncated_content = hit["_source"]["content"].as_str().unwrap();
    assert!(truncated_content.contains("... [truncated: total "));
    assert!(truncated_content.contains("45 lines]"));

    let hl_arr = hit["highlight"]["content"].as_array().unwrap();
    let snippet = hl_arr[0].as_str().unwrap();
    assert!(snippet.starts_with("[L32]"));
    assert!(snippet.contains("<em>しょうゆ</em>"));
    assert!(snippet.contains("<em>打込む</em>"));
    assert!(
        !v["diagnostics"]["query_tokens"]
            .as_array()
            .unwrap()
            .is_empty()
    );

    let (_, res) = send_json(
        &app,
        Method::POST,
        "/mcp",
        rpc_call(
            "search",
            json!({ "index": "docs", "q": "関西国際空港", "exclude_fields": ["content"] }),
        ),
    )
    .await;
    let v = parse_tool(&res);
    assert!(v["hits"]["hits"][0]["_source"]["content"].is_null());
    assert!(v["hits"]["hits"][0]["_source"]["title"].is_string());

    let (_, res) = send_json(
        &app,
        Method::POST,
        "/mcp",
        rpc_call(
            "get_document",
            json!({ "index": "docs", "id": "doc1", "outline": true }),
        ),
    )
    .await;
    let v = parse_tool(&res);
    assert_eq!(v["outline"]["field"], "content");
    assert_eq!(v["outline"]["total_lines"], 45);
    let headings = v["outline"]["headings"].as_array().unwrap();
    assert_eq!(headings.len(), 3);
    assert_eq!(headings[0]["line"], 1);
    assert_eq!(headings[2]["line"], 31);
    assert!(v["_source"]["content"].is_null());

    let (_, res) = send_json(
        &app,
        Method::POST,
        "/mcp",
        rpc_call(
            "get_document",
            json!({ "index": "docs", "id": "doc1", "start_line": 31, "end_line": 32 }),
        ),
    )
    .await;
    let v = parse_tool(&res);
    let slice_text = v["slice"]["content"].as_str().unwrap();
    assert!(slice_text.contains("31: ## 2. 観察と記録"));
    assert!(slice_text.contains("32: 蒲公英の観察記録をしょうゆと一緒に打込む"));

    let (_, res) = send_json(
        &app,
        Method::POST,
        "/mcp",
        rpc_call(
            "search_in_document",
            json!({
                "index": "docs",
                "id": "doc1",
                "field": "content",
                "query": "タンポポ 打ち込む",
                "context_lines": 1
            }),
        ),
    )
    .await;
    let v = parse_tool(&res);
    assert_eq!(v["total_matches"], 1);
    let m = &v["matches"][0];
    assert_eq!(m["start_line"], 31);
    assert_eq!(m["end_line"], 33);
    assert!(
        m["snippet"]
            .as_str()
            .unwrap()
            .contains("32: <em>蒲公英</em>の観察記録をしょうゆと一緒に<em>打込む</em>")
    );

    let (_, res) = send_json(
        &app,
        Method::POST,
        "/mcp",
        rpc_call(
            "search",
            json!({
                "index": "docs",
                "q": "関西 空港 醤油 東京",
                "minimum_should_match": "75%"
            }),
        ),
    )
    .await;
    let v = parse_tool(&res);
    assert_eq!(v["hits"]["total"]["value"], 1);
    assert_eq!(v["hits"]["hits"][0]["_id"], "doc1");

    let (_, res) = send_json(
        &app,
        Method::POST,
        "/mcp",
        rpc_call(
            "search",
            json!({
                "index": "docs",
                "query": {
                    "multi_match": {
                        "query": "関西国際空港",
                        "fields": ["title^5", "content"]
                    }
                }
            }),
        ),
    )
    .await;
    let v = parse_tool(&res);
    assert_eq!(v["hits"]["total"]["value"], 2);
    assert_eq!(v["hits"]["hits"][0]["_id"], "doc2");
}

#[tokio::test]
async fn test_web_ui_toggle() {
    let tmp_dir = TempDir::new().unwrap();
    let dict = build_fallback_dictionary().unwrap();
    let mgr = Arc::new(IndexManager::new(tmp_dir.path().to_path_buf(), dict, 15_000_000).unwrap());
    let hybrid = Arc::new(HybridManager::new(mgr, None).unwrap());

    let get_ui = |app: axum::Router| async move {
        let req = Request::builder().uri("/_ui").body(Body::empty()).unwrap();
        let resp = app.oneshot(req).await.unwrap();
        let status = resp.status();
        let ct = resp
            .headers()
            .get("content-type")
            .map(|v| v.to_str().unwrap().to_string())
            .unwrap_or_default();
        let body = String::from_utf8(
            to_bytes(resp.into_body(), usize::MAX)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap();
        (status, ct, body)
    };

    let (status, ct, body) = get_ui(build_router(hybrid.clone())).await;
    assert_eq!(status, StatusCode::OK);
    assert!(ct.starts_with("text/html"));
    assert!(body.contains("<title>Tanpopo UI</title>"));

    let (status, _, body) = get_ui(build_router_with_ui(hybrid, false)).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert!(!body.contains("<title>Tanpopo UI</title>"));
}

#[tokio::test]
async fn test_auto_rebuild_on_dictionary_mismatch() {
    use sudachi::dic::binary_loader::LoadedDictionary;
    use sudachi::dic::build::DictBuilder;

    let dict_dir = TempDir::new().unwrap();
    let data_dir = TempDir::new().unwrap();

    let sys_bytes = build_fallback_system_dic_bytes().unwrap();
    std::fs::write(dict_dir.path().join("system.dic"), &sys_bytes).unwrap();

    let loaded_v1 = load_dictionary_with_fingerprint(Some(dict_dir.path()), None).unwrap();
    let fp_v1 = loaded_v1.fingerprint.clone();
    {
        let mgr = Arc::new(
            IndexManager::new_with_fingerprint(
                data_dir.path().to_path_buf(),
                loaded_v1.dict,
                fp_v1.clone(),
                15_000_000,
            )
            .unwrap(),
        );
        let app = build_bm25_router(mgr);

        send_json(
            &app,
            Method::PUT,
            "/docs",
            Some(json!({
                "mappings": {
                    "properties": {
                        "title": { "type": "text", "analyzer": "sudachi" }
                    }
                }
            })),
        )
        .await;

        let (status, _) = send_json(
            &app,
            Method::POST,
            "/docs/_doc/d1?refresh=true",
            Some(json!({ "title": "新語テストワードと東京" })),
        )
        .await;
        assert!(status.is_success());

        let (status, res) = send_json(
            &app,
            Method::POST,
            "/docs/_search",
            Some(json!({ "query": { "term": { "title": "新語テストワード" } } })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(res["hits"]["total"]["value"], 0);
    }

    let loaded_sys = LoadedDictionary::load_system(&sys_bytes).unwrap();
    let mut user_builder = DictBuilder::new_user(&loaded_sys);
    let user_csv = "新語テストワード,1,1,1000,新語テストワード,名詞,固有名詞,一般,*,*,*,シンゴテストワード,新語テストワード,*,A,*,*,*,*\n";
    user_builder.read_lexicon(user_csv.as_bytes()).unwrap();
    user_builder.resolve().unwrap();
    let mut user_bytes = Vec::new();
    user_builder.compile(&mut user_bytes).unwrap();
    std::fs::write(dict_dir.path().join("user.dic"), user_bytes).unwrap();

    let loaded_v2 = load_dictionary_with_fingerprint(Some(dict_dir.path()), None).unwrap();
    assert_ne!(loaded_v2.fingerprint, fp_v1);
    let fp_v2 = loaded_v2.fingerprint.clone();

    {
        let mgr = Arc::new(
            IndexManager::new_with_fingerprint(
                data_dir.path().to_path_buf(),
                loaded_v2.dict,
                fp_v2.clone(),
                15_000_000,
            )
            .unwrap(),
        );
        let app = build_bm25_router(mgr);

        let (status, res) = send_json(
            &app,
            Method::POST,
            "/docs/_search",
            Some(json!({ "query": { "term": { "title": "新語テストワード" } } })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(res["hits"]["total"]["value"], 1);

        let (status, doc_res) = send_json(&app, Method::GET, "/docs/_doc/d1", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(doc_res["_source"]["title"], "新語テストワードと東京");
    }

    let loaded_v2_again = load_dictionary_with_fingerprint(Some(dict_dir.path()), None).unwrap();
    assert_eq!(loaded_v2_again.fingerprint, fp_v2);
}

#[tokio::test]
async fn test_vector_dimension_mismatch_returns_400() {
    struct ChangingDimEmbedder;

    #[async_trait::async_trait]
    impl Embedder for ChangingDimEmbedder {
        async fn embed_query(&self, _query: &str) -> VecResult<Vec<f32>> {
            Ok(vec![1.0, 0.0]) // 2-dim query vs 4-dim stored document
        }
        async fn embed_documents(&self, docs: &[DocText]) -> VecResult<Vec<Vec<f32>>> {
            Ok(docs.iter().map(|_| vec![1.0, 0.0, 0.0, 0.0]).collect())
        }
    }

    let tmp = TempDir::new().unwrap();
    let dict = build_fallback_dictionary().unwrap();
    let bm25 = Arc::new(IndexManager::new(tmp.path().to_path_buf(), dict, 15_000_000).unwrap());
    let hybrid = Arc::new(HybridManager::new(bm25, Some(Arc::new(ChangingDimEmbedder))).unwrap());
    let app = build_router(hybrid);

    let (status, _) = send_json(
        &app,
        Method::PUT,
        "/items/_doc/1",
        Some(json!({ "title": "東京の案内" })),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);

    let (status, err_res) = send_json(
        &app,
        Method::POST,
        "/items/_search",
        Some(json!({ "query": { "match": { "title": "東京" } } })),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(err_res["error"]["type"], "illegal_argument_exception");
}
