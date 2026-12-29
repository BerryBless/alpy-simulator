use crate::protocol::{JsonRpcRequest, JsonRpcResponse};
use forge_core::{ExternalMcpConfig, ExternalMcpTransport};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const DEFAULT_EXT_MCP_TIMEOUT: Duration = Duration::from_secs(15);

#[cfg(windows)]
fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(not(windows))]
fn now_epoch_ms() -> u64 {
    let _ = (SystemTime::now(), UNIX_EPOCH);
    0
}

/// H2-03: Kills orphaned Windows descendants whose parent (`root_pid`) already exited before
/// cancellation (where `taskkill /PID <root_pid> /T /F` fails with "not found" because the parent
/// is gone, even though `Win32_Process.ParentProcessId` still records `root_pid`!).
/// Guards against PID reuse by filtering `CreationDate >= launch_epoch_ms - 2000`.
#[cfg(windows)]
fn kill_orphaned_windows_descendants(root_pid: u32, launch_epoch_ms: u64) {
    let min_start_ms = launch_epoch_ms.saturating_sub(2_000);
    let script = format!(
        "$root = [uint32]{root_pid}; \
         $minStart = [DateTimeOffset]::FromUnixTimeMilliseconds({min_start_ms}).LocalDateTime; \
         $procs = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue; \
         $children = @{{}}; \
         foreach ($p in $procs) {{ \
           if ($null -ne $p.ParentProcessId) {{ \
             $pp = [uint32]$p.ParentProcessId; \
             if (-not $children.ContainsKey($pp)) {{ $children[$pp] = New-Object System.Collections.Generic.List[object] }}; \
             $children[$pp].Add($p) \
           }} \
         }}; \
         $q = New-Object System.Collections.Generic.Queue[uint32]; \
         $seen = New-Object System.Collections.Generic.HashSet[uint32]; \
         $toKill = New-Object System.Collections.Generic.List[uint32]; \
         $q.Enqueue($root); [void]$seen.Add($root); \
         while ($q.Count -gt 0) {{ \
           $cur = $q.Dequeue(); \
           if ($children.ContainsKey($cur)) {{ \
             foreach ($c in $children[$cur]) {{ \
               $cid = [uint32]$c.ProcessId; \
               if ($seen.Contains($cid)) {{ continue }}; \
               if ($c.CreationDate -and $c.CreationDate -lt $minStart) {{ continue }}; \
               [void]$seen.Add($cid); \
               $toKill.Add($cid); \
               $q.Enqueue($cid) \
             }} \
           }} \
         }}; \
         for ($i = $toKill.Count - 1; $i -ge 0; $i--) {{ \
           $tid = $toKill[$i]; \
           & taskkill.exe /PID $tid /T /F 2>$null | Out-Null; \
           Stop-Process -Id $tid -Force -ErrorAction SilentlyContinue \
         }}"
    );
    let _ = Command::new("powershell.exe")
        .args(["-NoProfile", "-NonInteractive", "-Command", &script])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

/// RAII child guard guaranteeing every spawned external MCP process — AND its entire
/// descendant process tree on Windows (`taskkill /PID /T /F` + orphaned-descendant `Win32_Process`
/// BFS fallback when the direct parent already exited, H2-03) — is killed & reaped on every
/// return or error path so inherited grandchild pipe handles cannot leak or hang `join()`!
struct ChildGuard {
    child: Child,
    #[cfg(windows)]
    launch_epoch_ms: u64,
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        #[cfg(windows)]
        {
            let pid = self.child.id();
            let tk_ok = Command::new("taskkill")
                .args(["/PID", &pid.to_string(), "/T", "/F"])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            let _ = self.child.kill();
            let _ = self.child.wait();
            // H2-03: If the direct parent already exited before cancel (`!tk_ok`), any spawned
            // grandchild still has `ParentProcessId == pid` and may still be alive / holding pipes!
            if !tk_ok {
                kill_orphaned_windows_descendants(pid, self.launch_epoch_ms);
            }
            return;
        }
        #[cfg(not(windows))]
        {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

/// P5-5 + H-05 + H2-03: RAII thread-join guard declared BEFORE `ChildGuard` (so `ChildGuard` drops
/// FIRST, killing the entire process tree and breaking pipes, and THEN both I/O helper threads are
/// explicitly joined; if a pipe is still held by a late-spawned orphan on Windows, runs one final
/// `Win32_Process` descendant sweep before joining!).
struct IoThreadsGuard {
    writer: Option<(thread::JoinHandle<()>, mpsc::Receiver<()>)>,
    reader: Option<(thread::JoinHandle<()>, mpsc::Receiver<()>)>,
    #[cfg(windows)]
    child_pid: Option<u32>,
    #[cfg(windows)]
    launch_epoch_ms: u64,
}

impl Drop for IoThreadsGuard {
    fn drop(&mut self) {
        #[cfg(windows)]
        let mut orphan_swept = false;
        for slot in [&mut self.writer, &mut self.reader] {
            if let Some((h, done_rx)) = slot.take() {
                if done_rx.recv_timeout(Duration::from_millis(150)).is_ok() {
                    let _ = h.join();
                    continue;
                }
                #[cfg(windows)]
                if !orphan_swept
                    && let Some(pid) = self.child_pid
                {
                    orphan_swept = true;
                    kill_orphaned_windows_descendants(pid, self.launch_epoch_ms);
                }
                if done_rx.recv_timeout(Duration::from_secs(3)).is_ok() {
                    let _ = h.join();
                }
            }
        }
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
        let launch_epoch_ms = now_epoch_ms();
        // P5-5 + H2-03: Declare `IoThreadsGuard` BEFORE `ChildGuard` and channels so Rust's reverse drop order:
        // 1) drops `write_tx` & `line_rx`, 2) drops `ChildGuard` (kills & reaps child + orphaned descendants),
        // 3) drops `IoThreadsGuard` (explicitly `join()`s both writer & reader threads with zero leaks!).
        let mut io_threads = IoThreadsGuard {
            writer: None,
            reader: None,
            #[cfg(windows)]
            child_pid: None,
            #[cfg(windows)]
            launch_epoch_ms,
        };

        let child = Command::new(&cfg.command)
            .args(&cfg.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("failed to launch external MCP '{}': {e}", cfg.name))?;
        #[cfg(windows)]
        {
            io_threads.child_pid = Some(child.id());
        }
        let mut guard = ChildGuard {
            child,
            #[cfg(windows)]
            launch_epoch_ms,
        };

        let stdin = guard
            .child
            .stdin
            .take()
            .ok_or_else(|| "failed to open child stdin".to_string())?;
        let stdout = guard
            .child
            .stdout
            .take()
            .ok_or_else(|| "failed to open child stdout".to_string())?;

        // H-04 + H-05: Dedicated stdin writer thread with explicit exit signal for bounded `join()`
        let (write_tx, write_rx) = mpsc::channel::<(String, mpsc::Sender<Result<(), String>>)>();
        let (writer_done_tx, writer_done_rx) = mpsc::channel::<()>();
        let writer_handle = thread::Builder::new()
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
                let _ = writer_done_tx.send(());
            })
            .map_err(|e| format!("failed to spawn MCP writer thread: {e}"))?;
        io_threads.writer = Some((writer_handle, writer_done_rx));

        // Dedicated non-blocking stdout reader thread with explicit exit signal for bounded `join()`
        let (line_tx, line_rx) = mpsc::channel::<Result<String, String>>();
        let (reader_done_tx, reader_done_rx) = mpsc::channel::<()>();
        let reader_handle = thread::Builder::new()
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
                let _ = reader_done_tx.send(());
            })
            .map_err(|e| format!("failed to spawn MCP reader thread: {e}"))?;
        io_threads.reader = Some((reader_handle, reader_done_rx));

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
