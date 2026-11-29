use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

use serde_json::{Value, json};

mod common;
use common::TestDir;

struct Fixture {
    dir: TestDir,
    local_app_data: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let dir = TestDir::new();
        let local_app_data = dir.0.join("appdata");
        Self {
            dir,
            local_app_data,
        }
    }

    fn data(&self) -> PathBuf {
        self.local_app_data.join("pi_session_rag")
    }

    fn run(&self, args: &[&str], code: i32) -> Value {
        self.run_in(&self.dir.0, args, code)
    }

    fn run_in(&self, dir: &Path, args: &[&str], code: i32) -> Value {
        let output = Command::new(env!("CARGO_BIN_EXE_pi-rag"))
            .env("LOCALAPPDATA", &self.local_app_data)
            .current_dir(dir)
            .args(args)
            .output()
            .unwrap();
        assert_eq!(
            output.status.code(),
            Some(code),
            "{} / {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let (json, other) = if !output.stdout.is_empty() && code <= 1 {
            (&output.stdout, &output.stderr)
        } else {
            (&output.stderr, &output.stdout)
        };
        assert!(other.is_empty());
        assert_eq!(String::from_utf8_lossy(json).lines().count(), 1);
        let response: Value = serde_json::from_slice(json).unwrap();
        match response["status"].as_str() {
            Some("ok") => assert!(code == 0 && !output.stdout.is_empty()),
            Some("partial") => assert!(code == 1 && !output.stdout.is_empty()),
            Some("error") => assert!(code != 0 && !output.stderr.is_empty()),
            status => panic!("unexpected status {status:?}"),
        }
        response
    }

    fn write(&self, path: &str, body: impl AsRef<[u8]>) {
        let file = self.dir.0.join(path);
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::write(file, body).unwrap();
    }
}

const HEADER: &str = "{\"type\":\"session\",\"version\":3,\"id\":\"test-session\"}\n";

#[test]
fn argument_errors_and_missing_data_never_create_the_db() {
    let f = Fixture::new();
    for args in [
        vec!["search", " \u{3000} "],
        vec!["search", "hello", "--limit", "31"],
        vec!["search", "hello", "--limit", "0"],
        vec!["search", "hello", "--semantic"],
        vec!["search"],
        vec!["import"],
    ] {
        assert_eq!(f.run(&args, 2)["error"]["code"], "INVALID_ARGUMENT");
    }
    assert_eq!(
        f.run(&["search", "hello"], 1)["error"]["code"],
        "DB_NOT_FOUND"
    );
    assert_eq!(
        f.run(&["import", "unknown.jsonl"], 1)["error"]["code"],
        "INPUT_NOT_FOUND"
    );
    assert!(!f.data().exists());
    let help = Command::new(env!("CARGO_BIN_EXE_pi-rag"))
        .args(["search", "--help"])
        .env("LOCALAPPDATA", &f.local_app_data)
        .current_dir(&f.dir.0)
        .output()
        .unwrap();
    assert!(help.status.success() && help.stderr.is_empty());
    assert!(String::from_utf8(help.stdout).unwrap().contains("Usage:"));
}

#[test]
fn empty_partial_and_all_failed_imports_report_their_counts_and_lines() {
    let f = Fixture::new();
    fs::create_dir(f.dir.0.join("empty")).unwrap();
    assert_eq!(
        f.run(&["import", "empty"], 0)["counts"],
        json!({"created":0,"updated":0,"unchanged":0,"failed":0})
    );
    f.write("batch/good.jsonl", HEADER);
    f.write("batch/bad.jsonl", format!("{HEADER}{{broken\n"));
    let partial = f.run(&["import", "batch"], 1);
    assert_eq!(partial["status"], "partial");
    assert_eq!(
        partial["counts"],
        json!({"created":1,"updated":0,"unchanged":0,"failed":1})
    );
    assert_eq!(partial["new_embeddings"], 0);
    let failure = &partial["failures"][0];
    assert!(
        failure["source_path"]
            .as_str()
            .unwrap()
            .ends_with("bad.jsonl")
    );
    assert_eq!(failure["code"], "INVALID_SESSION");
    assert!(!failure["message"].as_str().unwrap().is_empty());
    assert_eq!(failure["line"], 2);
    let error = f.run(&["import", "batch/bad.jsonl"], 1);
    assert_eq!(error["error"]["code"], "IMPORT_FAILED");
    assert_eq!(error["error"]["details"]["failures"][0], *failure);

    assert_eq!(
        f.run(&["search", "hello"], 0),
        json!({"status":"ok","results":[]})
    );
}

#[test]
fn cli_search_ranks_multiple_results_and_checks_onnx_contracts() {
    let f = Fixture::new();
    let mut history = HEADER.to_owned();
    for n in 0..13 {
        let (role, content) = match n {
            11 => ("toolResult", "exact".to_owned()),
            10 => ("assistant", "related".to_owned()),
            0 | 12 => ("user", "plain".to_owned()),
            // Unknown tokens have ID 0, keeping the same reranker score
            // while giving each of these passages a distinct embedding ID.
            _ => ("user", format!("plain filler-{n}")),
        };
        history.push_str(&format!("{}\n", json!({
            "type":"message","id":format!("entry-{n:02}"),"message":{"role":role,"toolName":"bash","content":content}
        })));
    }
    f.write("test.jsonl", history);
    let no_config = f.run(&["import", "test.jsonl"], 1);
    assert_eq!(
        no_config["error"]["details"]["failures"][0]["code"],
        "CONFIG_NOT_FOUND"
    );

    // These tiny synthetic ONNX graphs exercise the real tokenizer and ORT I/O,
    // not the numerical behavior, quality, or performance of actual Ruri models.
    f.write("embedder.onnx", embedder_onnx());
    f.write("reranker.onnx", reranker_onnx());
    f.write("tokenizer.json", tokenizer_json().to_string());
    f.write(
        "appdata/pi_session_rag/config.toml",
        r#"
[embedder]
onnx = '../../embedder.onnx'
tokenizer = '../../tokenizer.json'
[reranker]
onnx = '../../missing.onnx'
tokenizer = '../../tokenizer.json'
"#,
    );
    let imported = f.run(&["import", "test.jsonl"], 0);
    assert_eq!(imported["new_embeddings"], 12);
    assert_eq!(imported["counts"]["created"], 1);
    let missing = f.run(&["search", "query"], 1);
    assert_eq!(missing["error"]["code"], "MODEL_FILE_NOT_FOUND");
    assert_eq!(missing["error"]["details"]["setting"], "reranker.onnx");
    assert!(
        missing["error"]["details"]["path"]
            .as_str()
            .unwrap()
            .ends_with("missing.onnx")
    );

    // An existing ONNX file with the wrong output is a model error, not a panic.
    fs::copy(f.dir.0.join("embedder.onnx"), f.dir.0.join("missing.onnx")).unwrap();
    assert_eq!(
        f.run(&["search", "query"], 1)["error"]["code"],
        "MODEL_ERROR"
    );
    fs::copy(f.dir.0.join("reranker.onnx"), f.dir.0.join("missing.onnx")).unwrap();
    let limited = f.run(&["search", "query", "--limit", "2"], 0);
    let hits = limited["results"].as_array().unwrap();
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0]["pi_session_id"], "test-session");
    assert_eq!(hits[0]["pi_entry_id"], "entry-10");
    assert_eq!(hits[0]["snippet"], "related");
    assert_eq!(hits[0]["kind"], "assistant");
    assert_eq!(hits[0]["reranker_logit"].as_f64(), Some(3.0));
    assert_eq!(
        Path::new(hits[0]["source_path"].as_str().unwrap()),
        f.dir.0.join("test.jsonl")
    );
    assert_eq!(hits[1]["pi_entry_id"], "entry-00");
    assert_eq!(hits[1]["kind"], "user");
    assert_eq!(hits[1]["snippet"], "plain");
    assert_eq!(hits[1]["reranker_logit"].as_f64(), Some(2.0));
    for hit in hits {
        let cosine = hit["cosine_similarity"].as_f64().unwrap();
        assert!((cosine - 1.0).abs() < 1e-6, "cosine similarity: {cosine}");
        assert!(hit.get("score").is_none());
        assert!(hit.get("tool_name").is_none());
    }
    assert_eq!(
        f.run(&["search", "query"], 0)["results"]
            .as_array()
            .unwrap()
            .len(),
        10
    );
    let full = f.run_in(&f.data(), &["search", "query", "--limit", "30"], 0);
    let all_hits = full["results"].as_array().unwrap();
    assert_eq!(all_hits.len(), 11);
    assert!(all_hits.iter().all(|hit| hit["pi_entry_id"] != "entry-11"));
    assert!(all_hits.iter().all(|hit| hit["pi_entry_id"] != "entry-12"));
    assert_eq!(
        f.run(&["search", "query", "--limit", "1"], 0)["results"],
        json!([hits[0]])
    );
    // An unchanged import doesn't use its tokenizer or ONNX at all.
    fs::remove_file(f.dir.0.join("embedder.onnx")).unwrap();
    assert_eq!(
        f.run(&["import", "test.jsonl"], 0)["counts"]["unchanged"],
        1
    );
    let missing = f.run(&["search", "query"], 1);
    assert_eq!(missing["error"]["details"]["setting"], "embedder.onnx");
    let header = json!({"type":"session","version":3,"id":"different-session"});
    let entry = json!({"type":"message","id":"new","message":{"role":"user","content":"new"}});
    f.write("new.jsonl", format!("{header}\n{entry}\n"));
    let failed = f.run(&["import", "new.jsonl"], 1);
    assert_eq!(failed["error"]["code"], "IMPORT_FAILED");
    let failure = &failed["error"]["details"]["failures"][0];
    assert_eq!(failure["code"], "MODEL_FILE_NOT_FOUND");
    assert_eq!(failure["details"]["setting"], "embedder.onnx");
}

#[test]
fn cli_search_skips_model_configuration_when_only_tool_results_have_chunks() {
    let f = Fixture::new();
    let tool = json!({
        "type":"message","id":"tool","message":{"role":"toolResult","toolName":"bash","content":"exact"}
    });
    f.write("tool.jsonl", format!("{HEADER}{tool}\n"));
    f.write("embedder.onnx", embedder_onnx());
    f.write("tokenizer.json", tokenizer_json().to_string());
    let config_path = "appdata/pi_session_rag/config.toml";
    f.write(
        config_path,
        r#"
[embedder]
onnx = '../../embedder.onnx'
tokenizer = '../../tokenizer.json'
"#,
    );
    assert_eq!(f.run(&["import", "tool.jsonl"], 0)["new_embeddings"], 1);
    {
        let db = pi_rag::db::open_search(&f.data().join("pi-rag.db")).unwrap();
        let kinds: Vec<String> = db
            .prepare("SELECT e.kind FROM chunks c JOIN entries e ON c.entry_id = e.id")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        assert_eq!(kinds, ["toolResult"]);
    }
    fs::remove_file(f.dir.0.join(config_path)).unwrap();
    assert_eq!(
        f.run(&["search", "exact"], 0),
        json!({"status":"ok","results":[]})
    );
}

fn tokenizer_json() -> Value {
    json!({
        "version":"1.0",
        "truncation":null,
        "padding":null,
        "added_tokens":[],
        "normalizer":null,
        "pre_tokenizer":{"type":"WhitespaceSplit"},
        "post_processor":{
            "type":"TemplateProcessing",
            "single":[
                {"SpecialToken":{"id":"[CLS]","type_id":0}},
                {"Sequence":{"id":"A","type_id":0}}
            ],
            "pair":[
                {"SpecialToken":{"id":"[CLS]","type_id":0}},
                {"Sequence":{"id":"A","type_id":0}},
                {"Sequence":{"id":"B","type_id":1}}
            ],
            "special_tokens":{"[CLS]":{"id":"[CLS]","ids":[5],"tokens":["[CLS]"]}}
        },
        "decoder":null,
        "model":{"type":"WordLevel","vocab":{"[UNK]":0,"query":1,"plain":2,"related":3,"exact":4,"[CLS]":5},"unk_token":"[UNK]"}
    })
}

// Minimal protobuf encoding for the synthetic ONNX fixtures (IR 8, opset 13).
fn varint(mut value: u64) -> Vec<u8> {
    let mut bytes = Vec::new();
    while value >= 128 {
        bytes.push((value as u8 & 127) | 128);
        value >>= 7;
    }
    bytes.push(value as u8);
    bytes
}

fn integer(field: u64, value: u64) -> Vec<u8> {
    [varint(field << 3), varint(value)].concat()
}

fn bytes(field: u64, value: impl AsRef<[u8]>) -> Vec<u8> {
    let value = value.as_ref();
    [
        varint((field << 3) | 2),
        varint(value.len() as u64),
        value.to_vec(),
    ]
    .concat()
}

fn value_info(field: u64, name: &str, ty: u64, dimensions: &[u64]) -> Vec<u8> {
    let shape = dimensions
        .iter()
        .flat_map(|&dim| {
            if dim == 0 {
                bytes(1, bytes(2, "tokens"))
            } else {
                bytes(1, integer(1, dim))
            }
        })
        .collect::<Vec<_>>();
    bytes(
        field,
        [
            bytes(1, name),
            bytes(2, bytes(1, [integer(1, ty), bytes(2, shape)].concat())),
        ]
        .concat(),
    )
}

fn node(inputs: &[&str], output: &str, op: &str, attr: Option<Vec<u8>>) -> Vec<u8> {
    let mut node = inputs
        .iter()
        .flat_map(|name| bytes(1, name))
        .collect::<Vec<_>>();
    node.extend(bytes(2, output));
    node.extend(bytes(4, op));
    if let Some(attr) = attr {
        node.extend(bytes(5, attr));
    }
    bytes(1, node)
}

fn model(nodes: Vec<u8>, output: Vec<u8>, initializer: Vec<u8>, extra_input: Vec<u8>) -> Vec<u8> {
    let graph = [
        nodes,
        bytes(2, "test"),
        initializer,
        value_info(11, "input_ids", 7, &[1, 0]),
        value_info(11, "attention_mask", 7, &[1, 0]),
        extra_input,
        output,
    ]
    .concat();
    [integer(1, 8), bytes(7, graph), bytes(8, integer(2, 13))].concat()
}

fn embedder_onnx() -> Vec<u8> {
    let dims = bytes(
        5,
        [
            integer(1, 1),
            integer(2, 7),
            bytes(8, "width"),
            bytes(9, 512_i64.to_le_bytes()),
        ]
        .concat(),
    );
    let axis = [bytes(1, "axis"), integer(3, 0), integer(20, 2)].concat();
    let ones = [integer(1, 1), integer(2, 1), bytes(9, 1_f32.to_le_bytes())].concat();
    let fill = [bytes(1, "value"), bytes(5, ones), integer(20, 4)].concat();
    model(
        [
            node(&["input_ids"], "input_shape", "Shape", None),
            node(
                &["input_shape", "width"],
                "output_shape",
                "Concat",
                Some(axis),
            ),
            node(
                &["output_shape"],
                "last_hidden_state",
                "ConstantOfShape",
                Some(fill),
            ),
        ]
        .concat(),
        value_info(12, "last_hidden_state", 1, &[1, 0, 512]),
        dims,
        vec![],
    )
}

fn reranker_onnx() -> Vec<u8> {
    let float = [bytes(1, "to"), integer(3, 1), integer(20, 2)].concat();
    model(
        [
            // Only segment B contributes to the score. Passing a concatenated
            // single sequence would yield ties, failing the ranking assertions.
            node(&["input_ids", "token_type_ids"], "passage_ids", "Mul", None),
            node(&["passage_ids"], "floats", "Cast", Some(float)),
            node(&["floats"], "logits", "ReduceSum", None),
        ]
        .concat(),
        value_info(12, "logits", 1, &[1, 1]),
        vec![],
        value_info(11, "token_type_ids", 7, &[1, 0]),
    )
}
