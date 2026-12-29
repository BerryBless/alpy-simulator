use crate::protocol::{JsonRpcRequest, JsonRpcResponse};
use forge_core::{ExternalMcpConfig, ExternalMcpTransport};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

const DEFAULT_EXT_MCP_TIMEOUT: Duration = Duration::from_secs(15);

/// RAII child guard guaranteeing every spawned external MCP process is ALWAYS killed & reaped
/// on every return or error path (zero leaked orphan processes!).
struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// Lightweight zero-Tokio MCP Client Host enabling Physics Forge Studio to invoke
/// explicitly user-trusted external 3D generation / DCC MCP servers (e.g. Tripo3D, Meshy,
/// or Blender MCP) with full MCP 2024-11-05 lifecycle, bounded timeouts, and RAII cleanup.
pub struct ExternalMcpHost;

impl ExternalMcpHost {
    pub fn call_tool(
        cfg: &ExternalMcpConfig,
        tool_name: &str,
        arguments: Value,
    ) -> Result<Value, String> {
        Self::call_tool_cancellable(cfg, tool_name, arguments, DEFAULT_EXT_MCP_TIMEOUT, None)
    }

    pub fn call_tool_with_timeout(
        cfg: &ExternalMcpConfig,
        tool_name: &str,
        arguments: Value,
        timeout: Duration,
    ) -> Result<Value, String> {
        Self::call_tool_cancellable(cfg, tool_name, arguments, timeout, None)
    }

    /// Cancellable external MCP call: polls `cancel` every 50ms during writes and reads so
    /// shutting down the host immediately kills & reaps the child process via `ChildGuard`!
    pub fn call_tool_cancellable(
        cfg: &ExternalMcpConfig,
        tool_name: &str,
        arguments: Value,
        timeout: Duration,
        cancel: Option<&AtomicBool>,
    ) -> Result<Value, String> {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(format!("external MCP '{}' cancelled before launch", cfg.name));
        }
        if !cfg.enabled {
            return Err(format!(
                "external MCP '{}' is disabled in trusted_mcp_hosts.json (explicitly enable it first)",
                cfg.name
            ));
        }
        if cfg.command.trim().is_empty() {
            return Err(format!("external MCP '{}' has empty command", cfg.name));
        }
        match cfg.transport {
            ExternalMcpTransport::Stdio => {
                Self::call_stdio_tool(cfg, tool_name, arguments, timeout, cancel)
            }
            ExternalMcpTransport::StreamableHttp => Err(format!(
                "StreamableHttp transport for '{}' is not enabled in Phase 1; configure Stdio command in trusted_mcp_hosts.json",
                cfg.name
            )),
        }
    }

    fn call_stdio_tool(
        cfg: &ExternalMcpConfig,
        tool_name: &str,
        arguments: Value,
        timeout: Duration,
        cancel: Option<&AtomicBool>,
    ) -> Result<Value, String> {
        let mut guard = ChildGuard(
            Command::new(&cfg.command)
                .args(&cfg.args)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
                .map_err(|e| format!("failed to launch external MCP '{}': {e}", cfg.name))?,
        );

        let stdin = guard
            .0
            .stdin
            .take()
            .ok_or_else(|| "failed to open child stdin".to_string())?;
        let stdout = guard
            .0
            .stdout
            .take()
            .ok_or_else(|| "failed to open child stdout".to_string())?;

        // H-04: Dedicated stdin writer thread so writes are strictly bounded by the same overall deadline!
        let (write_tx, write_rx) = mpsc::channel::<(String, mpsc::Sender<Result<(), String>>)>();
        thread::Builder::new()
            .name(format!("ext-mcp-write-{}", cfg.name))
            .spawn(move || {
                let mut stdin = stdin;
                while let Ok((line, ack)) = write_rx.recv() {
                    let res = writeln!(stdin, "{line}")
                        .and_then(|_| stdin.flush())
                        .map_err(|e| format!("stdin write failed: {e}"));
                    let is_err = res.is_err();
                    let _ = ack.send(res);
                    if is_err {
                        break;
                    }
                }
            })
            .map_err(|e| format!("failed to spawn MCP writer thread: {e}"))?;

        // Dedicated non-blocking stdout reader thread so recv_timeout bounds EVERY wait!
        let (line_tx, line_rx) = mpsc::channel::<Result<String, String>>();
        thread::Builder::new()
            .name(format!("ext-mcp-read-{}", cfg.name))
            .spawn(move || {
                let mut reader = BufReader::new(stdout);
                loop {
                    let mut buf = String::new();
                    match reader.read_line(&mut buf) {
                        Ok(0) => {
                            let _ = line_tx
                                .send(Err("external MCP closed stdout unexpectedly".into()));
                            break;
                        }
                        Ok(_) => {
                            if line_tx.send(Ok(buf)).is_err() {
                                break;
                            }
                        }
                        Err(e) => {
                            let _ = line_tx.send(Err(format!("stdout read failed: {e}")));
                            break;
                        }
                    }
                }
            })
            .map_err(|e| format!("failed to spawn MCP reader thread: {e}"))?;

        // Single overall deadline bounding BOTH writes and reads across the entire handshake + call.
        let deadline = std::time::Instant::now() + timeout;
        let remaining = || -> Result<Duration, String> {
            deadline
                .checked_duration_since(std::time::Instant::now())
                .ok_or_else(|| {
                    format!(
                        "external MCP '{}' timed out after {}s",
                        cfg.name,
                        timeout.as_secs()
                    )
                })
        };

        let send_line = |req: &JsonRpcRequest| -> Result<(), String> {
            let line = serde_json::to_string(req).map_err(|e| e.to_string())?;
            let (ack_tx, ack_rx) = mpsc::channel();
            write_tx
                .send((line, ack_tx))
                .map_err(|_| "external MCP writer thread terminated".to_string())?;
            loop {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    return Err(format!("external MCP '{}' cancelled during write", cfg.name));
                }
                let rem = remaining()?;
                let slice = rem.min(Duration::from_millis(50));
                match ack_rx.recv_timeout(slice) {
                    Ok(res) => return res,
                    Err(mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(mpsc::RecvTimeoutError::Disconnected) => {
                        return Err("external MCP writer thread terminated".into());
                    }
                }
            }
        };

        let recv_matching = |expected_id: &Value| -> Result<JsonRpcResponse, String> {
            loop {
                let raw_line = loop {
                    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                        return Err(format!("external MCP '{}' cancelled during read", cfg.name));
                    }
                    let rem = remaining()?;
                    let slice = rem.min(Duration::from_millis(50));
                    match line_rx.recv_timeout(slice) {
                        Ok(res) => break res?,
                        Err(mpsc::RecvTimeoutError::Timeout) => continue,
                        Err(mpsc::RecvTimeoutError::Disconnected) => {
                            return Err("external MCP closed stdout unexpectedly".into());
                        }
                    }
                };
                let trimmed = raw_line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                // Parse raw JSON Value first to handle server notifications AND distinguish missing vs null fields!
                let raw_val: Value = serde_json::from_str(trimmed)
                    .map_err(|e| format!("invalid JSON-RPC message: {e}"))?;
                let Some(obj) = raw_val.as_object() else {
                    return Err(format!(
                        "external MCP '{}' returned non-object JSON-RPC message",
                        cfg.name
                    ));
                };
                if obj.get("jsonrpc").and_then(|v| v.as_str()) != Some("2.0") {
                    return Err(format!(
                        "external MCP '{}' returned non-2.0 jsonrpc",
                        cfg.name
                    ));
                }
                // 추가-02: Valid server-initiated JSON-RPC notifications (has `method`, omits `id`) are skipped per MCP spec!
                if obj.contains_key("method") && !obj.contains_key("id") {
                    continue;
                }
                // M-11: JSON-RPC 2.0 Section 5 requires EXACTLY ONE of `"result"` or `"error"` keys
                // (even `"error": null` alongside `"result"` is invalid!).
                let has_result_key = obj.contains_key("result");
                let has_error_key = obj.contains_key("error");
                if has_result_key == has_error_key {
                    return Err(format!(
                        "external MCP '{}' response must contain exactly one of 'result' or 'error' (has_result={has_result_key}, has_error={has_error_key})",
                        cfg.name
                    ));
                }
                let resp = serde_json::from_value::<JsonRpcResponse>(raw_val)
                    .map_err(|e| format!("invalid JSON-RPC response: {e}"))?;
                if &resp.id != expected_id {
                    return Err(format!(
                        "external MCP '{}' response id mismatch: expected {}, got {}",
                        cfg.name, expected_id, resp.id
                    ));
                }
                return Ok(resp);
            }
        };

        // 1. initialize
        let init_id = json!(1);
        let init_req = JsonRpcRequest {
            jsonrpc: "2.0".into(),
            id: Some(init_id.clone()),
            method: "initialize".into(),
            params: json!({
                "protocolVersion": "2024-11-05",
                "clientInfo": { "name": "physics-forge-studio", "version": "0.1.0" },
                "capabilities": {}
            }),
        };
        send_line(&init_req)?;
        let init_resp = recv_matching(&init_id)?;
        if let Some(err) = init_resp.error {
            return Err(format!("initialize failed ({}): {}", err.code, err.message));
        }
        let _init_result = init_resp
            .result
            .ok_or_else(|| "initialize response missing result".to_string())?;

        // 2. notifications/initialized (H-03: id is None -> omitted from JSON per JSON-RPC 2.0!)
        let init_notif = JsonRpcRequest {
            jsonrpc: "2.0".into(),
            id: None,
            method: "notifications/initialized".into(),
            params: json!({}),
        };
        send_line(&init_notif)?;

        // 3. tools/call
        let call_id = json!(2);
        let call_req = JsonRpcRequest {
            jsonrpc: "2.0".into(),
            id: Some(call_id.clone()),
            method: "tools/call".into(),
            params: json!({
                "name": tool_name,
                "arguments": arguments
            }),
        };
        send_line(&call_req)?;
        let call_resp = recv_matching(&call_id)?;
        if let Some(err) = call_resp.error {
            return Err(format!("tool call error ({}): {}", err.code, err.message));
        }
        let result = call_resp
            .result
            .ok_or_else(|| format!("external MCP '{}' missing 'result' object", cfg.name))?;
        if result.get("isError").and_then(|v| v.as_bool()) == Some(true) {
            let msg = result
                .pointer("/content/0/text")
                .and_then(|v| v.as_str())
                .unwrap_or("external tool returned isError=true");
            return Err(format!("external tool '{}' failed: {msg}", tool_name));
        }
        Ok(result)
    }
}
