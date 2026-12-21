use crate::engine::{self, Job, MODELS, Msg, Res, Status};
use serde_json::{Value, json};
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

fn send(v: Value) {
    let mut o = std::io::stdout().lock();
    writeln!(o, "{v}").ok();
    o.flush().ok();
}

fn tools() -> Value {
    let models: Vec<&str> = MODELS.iter().map(|m| m.tag).collect();
    json!([
        {
            "name": "upscale",
            "description": "Upscale images locally with AI on this computer's GPU. Writes PNG or JPG files and returns their paths. Missing models (UltraSharp 30-50 MB, SeedVR2 ~7 GB) are downloaded from Hugging Face on first use.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "images": { "type": "array", "items": { "type": "string" }, "description": "Absolute paths of image files or folders of images" },
                    "model": { "type": "string", "enum": models, "default": "ultrasharp-lite", "description": "ultrasharp-lite: good quality, fastest. ultrasharp: high quality. seedvr2 (Windows only): highest quality, slower, needs a strong GPU" },
                    "resolution": { "type": "string", "default": "3k", "description": format!("x2, x3, x4 multiply the size; 2k, 3k, 4k set the long edge to 2000/3000/4000 px; or a pixel count for the long edge ({}-{}). The long edge is capped at {} px.", engine::MIN_EDGE, engine::MAX_EDGE, engine::MAX_EDGE) },
                    "format": { "type": "string", "enum": engine::FORMATS, "default": "png", "description": "png: lossless. jpg: quality 95, much smaller" },
                    "output_dir": { "type": "string", "description": "Folder for the results. Omit to write next to each source image" }
                },
                "required": ["images"]
            }
        },
        {
            "name": "list_models",
            "description": "List the upscaling models, their size and whether they are downloaded",
            "inputSchema": { "type": "object", "properties": {} }
        }
    ])
}

fn list_models() -> String {
    MODELS.iter().map(|m| format!("{}: {}, {} MB, {}", m.tag, m.name, m.size() >> 20, if m.ready() { "downloaded" } else { "not downloaded" })).collect::<Vec<_>>().join("\n")
}

fn upscale(args: &Value, token: Option<&Value>) -> Result<String, String> {
    let paths = args["images"].as_array().ok_or("images is required")?.iter().filter_map(|v| v.as_str()).map(PathBuf::from);
    let files = engine::collect(paths);
    if files.is_empty() {
        return Err("No image files found (png, jpg, webp, bmp, tif)".into());
    }
    let tag = args["model"].as_str().unwrap_or("ultrasharp-lite");
    let model = MODELS.iter().position(|m| m.tag == tag).ok_or(format!("Unknown model {tag}"))?;
    let r = args["resolution"].as_u64().map(|n| n.to_string()).or(args["resolution"].as_str().map(str::to_string)).unwrap_or("3k".into());
    let res = Res::parse(&r).ok_or(format!("Unknown resolution {r}"))?;
    let f = args["format"].as_str().unwrap_or("png").to_lowercase().replace("jpeg", "jpg");
    let format = engine::FORMATS.iter().position(|x| *x == f).ok_or(format!("Unknown format {f}"))?;
    let out = args["output_dir"].as_str().filter(|s| !s.is_empty()).map(PathBuf::from);
    let n = files.len();
    let (tx, rx) = mpsc::channel();
    engine::spawn(Job { items: files.iter().cloned().enumerate().collect(), model, res, format, out }, tx, Arc::default(), || {});
    let mut lines = vec![String::new(); n];
    let (mut done, mut ok) = (0, 0);
    let mut last = Instant::now();
    for m in rx {
        match m {
            Msg::Item(i, Status::Done(p)) => {
                lines[i] = p.display().to_string();
                done += 1;
                ok += 1;
            }
            Msg::Item(i, Status::Err(e)) => {
                lines[i] = format!("ERROR {}: {e}", files[i].display());
                done += 1;
            }
            Msg::Item(_, s @ (Status::Work(_) | Status::Download(_))) => {
                if let Some(t) = token
                    && last.elapsed() > Duration::from_secs(1)
                {
                    last = Instant::now();
                    let (f, what) = match s {
                        Status::Download(f) => (f, "downloading model"),
                        Status::Work(f) => (f, "upscaling"),
                        _ => (0.0, ""),
                    };
                    send(json!({ "jsonrpc": "2.0", "method": "notifications/progress", "params": { "progressToken": t, "progress": done as f32 + f, "total": n, "message": format!("{what} {}/{n}", done + 1) } }));
                }
            }
            Msg::Finished => break,
            _ => {}
        }
    }
    if ok == 0 { Err(lines.join("\n")) } else { Ok(lines.join("\n")) }
}

/// MCP qua stdio: mỗi dòng 1 JSON-RPC
pub fn serve() {
    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        let Ok(req) = serde_json::from_str::<Value>(&line) else { continue };
        let Some(id) = req.get("id").cloned() else { continue };
        let p = &req["params"];
        let result = match req["method"].as_str().unwrap_or_default() {
            "initialize" => json!({
                "protocolVersion": p["protocolVersion"].as_str().unwrap_or("2025-06-18"),
                "capabilities": { "tools": {} },
                "serverInfo": { "name": "kickscale", "version": env!("CARGO_PKG_VERSION") }
            }),
            "ping" => json!({}),
            "tools/list" => json!({ "tools": tools() }),
            "tools/call" => {
                let r = match p["name"].as_str() {
                    Some("upscale") => upscale(&p["arguments"], p["_meta"].get("progressToken")),
                    Some("list_models") => Ok(list_models()),
                    other => Err(format!("Unknown tool {other:?}")),
                };
                let (text, err) = r.map_or_else(|e| (e, true), |t| (t, false));
                json!({ "content": [{ "type": "text", "text": text }], "isError": err })
            }
            _ => {
                send(json!({ "jsonrpc": "2.0", "id": id, "error": { "code": -32601, "message": "Method not found" } }));
                continue;
            }
        };
        send(json!({ "jsonrpc": "2.0", "id": id, "result": result }));
    }
}
