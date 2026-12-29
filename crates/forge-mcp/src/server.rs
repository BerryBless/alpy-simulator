use crate::protocol::{JsonRpcRequest, JsonRpcResponse, McpToolSpec, parse_jsonrpc_request};
use forge_core::ForgeCommand;
use schemars::{JsonSchema, schema_for};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::io::{BufRead, Read, Write};
use std::sync::mpsc;
use std::thread;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct EmptyArgs {}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ExecuteCommandArgs {
    pub command: ForgeCommand,
    #[serde(default = "default_client")]
    pub client: String,
}

fn default_client() -> String {
    "mcp-agent".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct StepSimArgs {
    #[serde(default = "default_frames")]
    pub frames: u32,
    #[serde(default = "default_dt")]
    pub dt: f32,
}

fn default_frames() -> u32 {
    1
}
fn default_dt() -> f32 {
    1.0 / 60.0
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CaptureViewportArgs {
    pub output_path: String,
    #[serde(default = "default_w")]
    pub width: u32,
    #[serde(default = "default_h")]
    pub height: u32,
}

fn default_w() -> u32 {
    1280
}
fn default_h() -> u32 {
    720
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct SessionPathArgs {
    pub path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ExternalMcpCallArgs {
    pub server_name: String,
    pub tool_name: String,
    #[serde(default)]
    pub arguments: Value,
}

/// Callback trait implemented by the live GUI or headless studio runner.
pub trait McpBackend {
    fn inspect_scene(&mut self) -> Result<Value, String>;
    fn execute_command(&mut self, args: ExecuteCommandArgs) -> Result<Value, String>;
    fn undo(&mut self) -> Result<Value, String>;
    fn redo(&mut self) -> Result<Value, String>;
    fn step_simulation(&mut self, args: StepSimArgs) -> Result<Value, String>;
    fn capture_viewport(&mut self, args: CaptureViewportArgs) -> Result<Value, String>;
    fn save_session(&mut self, path: &str) -> Result<Value, String>;
    fn load_session(&mut self, path: &str) -> Result<Value, String>;
    fn list_external_mcps(&mut self) -> Result<Value, String>;
    fn call_external_mcp(&mut self, args: ExternalMcpCallArgs) -> Result<Value, String>;
}

pub fn builtin_tool_specs() -> Vec<McpToolSpec> {
    vec![
        McpToolSpec {
            name: "forge_scene_inspect".into(),
            description: "Inspect the active Physics Forge document, actor stats, live 240Hz soft-tissue telemetry, CoM/Fulcrum, and barefoot contact metrics.".into(),
            input_schema: serde_json::to_value(schema_for!(EmptyArgs)).unwrap_or_else(|_| json!({"type": "object"})),
        },
        McpToolSpec {
            name: "forge_execute_command".into(),
            description: "Execute any undoable ForgeCommand (camera, shading, body sliders, soft-tissue, motion, bone pose override, shockwave, actor load) through the shared Undo/Redo stack.".into(),
            input_schema: serde_json::to_value(schema_for!(ExecuteCommandArgs)).unwrap_or_else(|_| json!({"type": "object"})),
        },
        McpToolSpec {
            name: "forge_undo".into(),
            description: "Undo the most recent human or AI authoring command.".into(),
            input_schema: serde_json::to_value(schema_for!(EmptyArgs)).unwrap_or_else(|_| json!({"type": "object"})),
        },
        McpToolSpec {
            name: "forge_redo".into(),
            description: "Redo the most recently undone authoring command.".into(),
            input_schema: serde_json::to_value(schema_for!(EmptyArgs)).unwrap_or_else(|_| json!({"type": "object"})),
        },
        McpToolSpec {
            name: "forge_step_simulation".into(),
            description: "Advance the deterministic 240 Hz physics & IK simulation by N frames.".into(),
            input_schema: serde_json::to_value(schema_for!(StepSimArgs)).unwrap_or_else(|_| json!({"type": "object"})),
        },
        McpToolSpec {
            name: "forge_capture_viewport".into(),
            description: "Render the live wgpu 3D viewport to a PNG image for visual inspection.".into(),
            input_schema: serde_json::to_value(schema_for!(CaptureViewportArgs)).unwrap_or_else(|_| json!({"type": "object"})),
        },
        McpToolSpec {
            name: "forge_save_session".into(),
            description: "Atomically save and validate the current .forge.json session file.".into(),
            input_schema: serde_json::to_value(schema_for!(SessionPathArgs)).unwrap_or_else(|_| json!({"type": "object"})),
        },
        McpToolSpec {
            name: "forge_load_session".into(),
            description: "Strictly load and validate a .forge.json session file.".into(),
            input_schema: serde_json::to_value(schema_for!(SessionPathArgs)).unwrap_or_else(|_| json!({"type": "object"})),
        },
        McpToolSpec {
            name: "forge_list_external_mcps".into(),
            description: "List configured external 3D generation/tool MCP servers (e.g. Tripo3D, Meshy, Blender MCP).".into(),
            input_schema: serde_json::to_value(schema_for!(EmptyArgs)).unwrap_or_else(|_| json!({"type": "object"})),
        },
        McpToolSpec {
            name: "forge_call_external_mcp".into(),
            description: "Invoke a tool on a registered external MCP server (e.g. Tripo3D text_to_model / image_to_model).".into(),
            input_schema: serde_json::to_value(schema_for!(ExternalMcpCallArgs)).unwrap_or_else(|_| json!({"type": "object"})),
        },
    ]
}

pub fn dispatch_jsonrpc(req: &JsonRpcRequest, backend: &mut dyn McpBackend) -> JsonRpcResponse {
    match req.method.as_str() {
        "initialize" => JsonRpcResponse::ok(
            req.id.clone(),
            json!({
                "protocolVersion": "2024-11-05",
                "serverInfo": {
                    "name": "physics-forge-studio",
                    "version": env!("CARGO_PKG_VERSION")
                },
                "capabilities": {
                    "tools": { "listChanged": false }
                }
            }),
        ),
        "notifications/initialized" | "ping" => JsonRpcResponse::ok(req.id.clone(), json!({})),
        "tools/list" => JsonRpcResponse::ok(
            req.id.clone(),
            json!({ "tools": builtin_tool_specs() }),
        ),
        "tools/call" => {
            let name = req
                .params
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let args_val = req
                .params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));

            let call_res = match name {
                "forge_scene_inspect" => backend.inspect_scene(),
                "forge_execute_command" => serde_json::from_value::<ExecuteCommandArgs>(args_val)
                    .map_err(|e| format!("invalid arguments: {e}"))
                    .and_then(|a| backend.execute_command(a)),
                "forge_undo" => backend.undo(),
                "forge_redo" => backend.redo(),
                "forge_step_simulation" => serde_json::from_value::<StepSimArgs>(args_val)
                    .map_err(|e| format!("invalid arguments: {e}"))
                    .and_then(|a| backend.step_simulation(a)),
                "forge_capture_viewport" => serde_json::from_value::<CaptureViewportArgs>(args_val)
                    .map_err(|e| format!("invalid arguments: {e}"))
                    .and_then(|a| backend.capture_viewport(a)),
                "forge_save_session" => serde_json::from_value::<SessionPathArgs>(args_val)
                    .map_err(|e| format!("invalid arguments: {e}"))
                    .and_then(|a| backend.save_session(&a.path)),
                "forge_load_session" => serde_json::from_value::<SessionPathArgs>(args_val)
                    .map_err(|e| format!("invalid arguments: {e}"))
                    .and_then(|a| backend.load_session(&a.path)),
                "forge_list_external_mcps" => backend.list_external_mcps(),
                "forge_call_external_mcp" => {
                    serde_json::from_value::<ExternalMcpCallArgs>(args_val)
                        .map_err(|e| format!("invalid arguments: {e}"))
                        .and_then(|a| backend.call_external_mcp(a))
                }
                other => Err(format!("unknown tool '{other}'")),
            };

            match call_res {
                Ok(val) => JsonRpcResponse::ok(
                    req.id.clone(),
                    json!({
                        "content": [{
                            "type": "text",
                            "text": serde_json::to_string_pretty(&val).unwrap_or_default()
                        }],
                        "structuredContent": val,
                        "isError": false
                    }),
                ),
                Err(msg) => JsonRpcResponse::ok(
                    req.id.clone(),
                    json!({
                        "content": [{
                            "type": "text",
                            "text": msg
                        }],
                        "isError": true
                    }),
                ),
            }
        }
        other => JsonRpcResponse::err(req.id.clone(), -32601, format!("method not found: {other}")),
    }
}

/// Runs a blocking line-delimited JSON-RPC 2.0 MCP server on stdin/stdout (`--mcp-stdio`).
pub fn serve_stdio(backend: &mut dyn McpBackend) -> std::io::Result<()> {
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout().lock();
    for line_res in stdin.lock().lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = match parse_jsonrpc_request(trimmed) {
            Ok(req) => {
                let is_notification = req.id.is_none();
                let r = dispatch_jsonrpc(&req, backend);
                if is_notification {
                    continue;
                }
                r
            }
            Err(err_resp) => err_resp,
        };
        let encoded = serde_json::to_string(&resp).unwrap_or_default();
        writeln!(stdout, "{encoded}")?;
        stdout.flush()?;
    }
    Ok(())
}

/// Linearizable lifecycle gate between HTTP timeout and Studio state commit (M4-06).
/// Guarantees HTTP 504 timeout and late state mutation can NEVER both happen!
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RpcGate {
    Open,
    Committed,
    TimedOut,
}

pub struct PendingRpc {
    pub request: JsonRpcRequest,
    pub reply: mpsc::Sender<JsonRpcResponse>,
    pub gate: std::sync::Arc<std::sync::Mutex<RpcGate>>,
}

const MAX_HTTP_BODY_BYTES: usize = 2 * 1024 * 1024;

fn generate_bridge_token() -> String {
    let mut out = String::with_capacity(64);
    let t_ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id() as u64;
    for round in 0u64..4 {
        let state = RandomState::new();
        let mut h = state.build_hasher();
        h.write_u64(pid ^ round.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        h.write_u128(t_ns);
        h.write_u128(Instant::now().elapsed().as_nanos());
        out.push_str(&format!("{:016x}", h.finish()));
    }
    out
}

fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn is_allowed_origin(origin: &str, bound_port: u16) -> bool {
    let trimmed = origin.trim();
    trimmed == "http://127.0.0.1"
        || trimmed == "http://localhost"
        || trimmed == format!("http://127.0.0.1:{bound_port}")
        || trimmed == format!("http://localhost:{bound_port}")
}

/// Non-blocking localhost HTTP JSON-RPC 2.0 bridge (`127.0.0.1:<port>`) for live GUI AI control.
/// Enforces Bearer token auth, strict localhost `Origin` check (preventing browser CSRF/DNS rebinding),
/// `POST`-only method, 2 MiB body cap, and HTTP 204 for JSON-RPC notifications.
pub struct LiveHttpBridge {
    pub rx: mpsc::Receiver<PendingRpc>,
    pub bound_addr: String,
    pub auth_token: String,
}

impl LiveHttpBridge {
    pub fn start(port: u16) -> Result<Self, String> {
        Self::start_with_token(port, None)
    }

    pub fn start_with_token(port: u16, explicit_token: Option<String>) -> Result<Self, String> {
        let addr = format!("127.0.0.1:{port}");
        let server = tiny_http::Server::http(&addr)
            .map_err(|e| format!("failed to bind live MCP HTTP bridge on {addr}: {e}"))?;
        let bound_port = server
            .server_addr()
            .to_ip()
            .map(|a| a.port())
            .unwrap_or(port);
        let bound_addr = format!("127.0.0.1:{bound_port}");
        let auth_token = explicit_token
            .filter(|t| t.len() >= 16)
            .unwrap_or_else(generate_bridge_token);
        let expected_auth = format!("Bearer {auth_token}");

        let (tx, rx) = mpsc::channel::<PendingRpc>();
        thread::Builder::new()
            .name("forge-mcp-http".to_string())
            .spawn(move || {
                for mut http_req in server.incoming_requests() {
                    let json_header = tiny_http::Header::from_bytes(
                        &b"Content-Type"[..],
                        &b"application/json; charset=utf-8"[..],
                    )
                    .unwrap();

                    if *http_req.method() != tiny_http::Method::Post {
                        let _ = http_req.respond(
                            tiny_http::Response::from_string(
                                r#"{"error":"method not allowed; use POST"}"#,
                            )
                            .with_status_code(405)
                            .with_header(json_header),
                        );
                        continue;
                    }

                    // Strict Origin validation per MCP HTTP transport spec (prevents cross-origin browser CSRF)
                    let origin_bad = http_req.headers().iter().any(|h| {
                        h.field.equiv("Origin") && !is_allowed_origin(h.value.as_str(), bound_port)
                    });
                    if origin_bad {
                        let _ = http_req.respond(
                            tiny_http::Response::from_string(r#"{"error":"forbidden origin"}"#)
                                .with_status_code(403)
                                .with_header(json_header),
                        );
                        continue;
                    }

                    // Mandatory Bearer token authentication (constant-time comparison)
                    let auth_ok = http_req.headers().iter().any(|h| {
                        h.field.equiv("Authorization")
                            && ct_eq(h.value.as_str().as_bytes(), expected_auth.as_bytes())
                    });
                    if !auth_ok {
                        let _ = http_req.respond(
                            tiny_http::Response::from_string(
                                r#"{"error":"unauthorized: missing or invalid Bearer token"}"#,
                            )
                            .with_status_code(401)
                            .with_header(json_header),
                        );
                        continue;
                    }

                    // Bounded body read (max 2 MiB)
                    let mut raw_bytes = Vec::new();
                    let read_res = http_req
                        .as_reader()
                        .take((MAX_HTTP_BODY_BYTES + 1) as u64)
                        .read_to_end(&mut raw_bytes);
                    if read_res.is_err() || raw_bytes.len() > MAX_HTTP_BODY_BYTES {
                        let _ = http_req.respond(
                            tiny_http::Response::from_string(r#"{"error":"payload too large"}"#)
                                .with_status_code(413)
                                .with_header(json_header),
                        );
                        continue;
                    }
                    let Ok(body) = String::from_utf8(raw_bytes) else {
                        let resp = JsonRpcResponse::err(None, -32700, "invalid UTF-8 body");
                        let payload = serde_json::to_string(&resp).unwrap_or_default();
                        let _ = http_req.respond(
                            tiny_http::Response::from_string(payload).with_header(json_header),
                        );
                        continue;
                    };

                    match parse_jsonrpc_request(body.trim()) {
                        Ok(rpc_req) => {
                            let is_notification = rpc_req.id.is_none();
                            let req_id = rpc_req.id.clone();
                            let gate = std::sync::Arc::new(std::sync::Mutex::new(RpcGate::Open));
                            let (rtx, rrx) = mpsc::channel();
                            if tx
                                .send(PendingRpc {
                                    request: rpc_req,
                                    reply: rtx,
                                    gate: gate.clone(),
                                })
                                .is_ok()
                            {
                                // H-04 + M4-06: Bounded 20s timeout coordinated via linearizable RpcGate!
                                match rrx.recv_timeout(std::time::Duration::from_secs(20)) {
                                    Ok(resp_json) => {
                                        if is_notification {
                                            let _ = http_req.respond(tiny_http::Response::empty(
                                                tiny_http::StatusCode(204),
                                            ));
                                        } else {
                                            let payload = serde_json::to_string(&resp_json)
                                                .unwrap_or_default();
                                            let _ = http_req.respond(
                                                tiny_http::Response::from_string(payload)
                                                    .with_header(json_header),
                                            );
                                        }
                                    }
                                    Err(mpsc::RecvTimeoutError::Timeout) => {
                                        // Atomically claim TimedOut ONLY if studio has not yet committed!
                                        let timed_out = {
                                            let mut g = gate.lock().unwrap_or_else(|e| e.into_inner());
                                            if *g == RpcGate::Open {
                                                *g = RpcGate::TimedOut;
                                                true
                                            } else {
                                                false
                                            }
                                        };
                                        if !timed_out {
                                            // M4-06: Studio already committed -> wait for its reply instead of ever returning 504!
                                            match rrx.recv() {
                                                Ok(resp_json) => {
                                                    if is_notification {
                                                        let _ = http_req.respond(
                                                            tiny_http::Response::empty(
                                                                tiny_http::StatusCode(204),
                                                            ),
                                                        );
                                                    } else {
                                                        let payload =
                                                            serde_json::to_string(&resp_json)
                                                                .unwrap_or_default();
                                                        let _ = http_req.respond(
                                                            tiny_http::Response::from_string(
                                                                payload,
                                                            )
                                                            .with_header(json_header),
                                                        );
                                                    }
                                                }
                                                Err(_) => {
                                                    let resp = JsonRpcResponse::err(
                                                        req_id,
                                                        -32603,
                                                        "studio channel closed after commit",
                                                    );
                                                    let payload = serde_json::to_string(&resp)
                                                        .unwrap_or_default();
                                                    let _ = http_req.respond(
                                                        tiny_http::Response::from_string(payload)
                                                            .with_status_code(503)
                                                            .with_header(json_header),
                                                    );
                                                }
                                            }
                                            continue;
                                        }
                                        let resp = JsonRpcResponse::err(
                                            req_id,
                                            -32000,
                                            "request timed out waiting for studio backend",
                                        );
                                        let payload =
                                            serde_json::to_string(&resp).unwrap_or_default();
                                        let _ = http_req.respond(
                                            tiny_http::Response::from_string(payload)
                                                .with_status_code(504)
                                                .with_header(json_header),
                                        );
                                    }
                                    Err(mpsc::RecvTimeoutError::Disconnected) => {
                                        let resp = JsonRpcResponse::err(
                                            req_id,
                                            -32603,
                                            "studio channel closed",
                                        );
                                        let payload =
                                            serde_json::to_string(&resp).unwrap_or_default();
                                        let _ = http_req.respond(
                                            tiny_http::Response::from_string(payload)
                                                .with_status_code(503)
                                                .with_header(json_header),
                                        );
                                    }
                                }
                            } else {
                                let resp =
                                    JsonRpcResponse::err(req_id, -32603, "studio channel closed");
                                let payload = serde_json::to_string(&resp).unwrap_or_default();
                                let _ = http_req.respond(
                                    tiny_http::Response::from_string(payload)
                                        .with_status_code(503)
                                        .with_header(json_header),
                                );
                            }
                        }
                        Err(err_resp) => {
                            let payload = serde_json::to_string(&err_resp).unwrap_or_default();
                            let _ = http_req.respond(
                                tiny_http::Response::from_string(payload).with_header(json_header),
                            );
                        }
                    }
                }
            })
            .map_err(|e| format!("spawn http thread failed: {e}"))?;

        Ok(Self {
            rx,
            bound_addr,
            auth_token,
        })
    }
}
