//! Added by kanaformer (not part of mitsume): prints mitsume's first answer for every item
//! of an AJIMEE-format JSON file, one JSON string per line, with the same runtime setup as
//! mitsume-ggml-eval's defaults (CPU, q8_0 CharLM).
//!
//! Usage: kanaformer-dump MODEL_DIR ITEMS.json
use std::path::PathBuf;

use mitsume_ggml::{DeviceMode, GgmlRuntime, RuntimeOptions};
use serde::Deserialize;

#[derive(Deserialize)]
struct Item {
    input: String,
    #[serde(default)]
    context_text: Option<String>,
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut opts = RuntimeOptions::default();
    opts.device = DeviceMode::Cpu;
    let mut rt = GgmlRuntime::open(&PathBuf::from(&args[1]), opts).expect("open GgmlRuntime");
    let items: Vec<Item> =
        serde_json::from_str(&std::fs::read_to_string(&args[2]).expect("read items")).expect("parse items");
    for item in &items {
        let ctx = item.context_text.as_deref().unwrap_or("");
        let (cands, _) = rt.convert(ctx, &item.input, 5).expect("convert");
        let out = cands.first().map(|c| c.text.as_str()).unwrap_or("");
        println!("{}", serde_json::to_string(out).unwrap());
    }
}
