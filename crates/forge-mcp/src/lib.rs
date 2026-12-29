#![forbid(unsafe_code)]

pub mod ext_client;
pub mod protocol;
pub mod server;

pub use ext_client::ExternalMcpHost;
pub use protocol::{
    JsonRpcError, JsonRpcRequest, JsonRpcResponse, McpToolSpec, parse_jsonrpc_request,
};
pub use server::{
    CaptureViewportArgs, EmptyArgs, ExecuteCommandArgs, ExternalMcpCallArgs, LiveHttpBridge,
    McpBackend, PendingRpc, RpcGate, SessionPathArgs, StepSimArgs, builtin_tool_specs,
    dispatch_jsonrpc, serve_stdio,
};

#[cfg(test)]
mod tests {
    use super::*;
    use forge_core::{
        ActionSource, CommandStack, ForgeCommand, ForgeDocument, ShadingMode, TrustedMcpRegistry,
    };
    use serde_json::{Value, json};
    use std::io::{Read, Write};
    use std::net::TcpStream;

    struct MockStudio {
        doc: ForgeDocument,
        stack: CommandStack,
        trusted: TrustedMcpRegistry,
    }

    impl McpBackend for MockStudio {
        fn inspect_scene(&mut self) -> Result<Value, String> {
            Ok(json!({
                "actor_id": self.doc.actor_id,
                "shading_mode": self.doc.viewport.shading_mode,
                "undo_len": self.stack.undo_len(),
            }))
        }
        fn execute_command(&mut self, args: ExecuteCommandArgs) -> Result<Value, String> {
            self.stack
                .execute(&mut self.doc, args.command, ActionSource::AiMcp { client: args.client })?;
            Ok(json!({ "ok": true, "undo_len": self.stack.undo_len() }))
        }
        fn undo(&mut self) -> Result<Value, String> {
            Ok(json!({ "undone": self.stack.undo(&mut self.doc).is_some() }))
        }
        fn redo(&mut self) -> Result<Value, String> {
            Ok(json!({ "redone": self.stack.redo(&mut self.doc).is_some() }))
        }
        fn step_simulation(&mut self, args: StepSimArgs) -> Result<Value, String> {
            Ok(json!({ "stepped_frames": args.frames }))
        }
        fn capture_viewport(&mut self, args: CaptureViewportArgs) -> Result<Value, String> {
            Ok(json!({ "saved": args.output_path, "w": args.width, "h": args.height }))
        }
        fn save_session(&mut self, path: &str) -> Result<Value, String> {
            Ok(json!({ "saved": path }))
        }
        fn load_session(&mut self, path: &str) -> Result<Value, String> {
            Ok(json!({ "loaded": path }))
        }
        fn list_external_mcps(&mut self) -> Result<Value, String> {
            Ok(serde_json::to_value(&self.trusted.servers).unwrap())
        }
        fn call_external_mcp(&mut self, args: ExternalMcpCallArgs) -> Result<Value, String> {
            let cfg = self
                .trusted
                .servers
                .iter()
                .find(|s| s.name == args.server_name)
                .ok_or_else(|| format!("unknown external MCP '{}'", args.server_name))?;
            ExternalMcpHost::call_tool(cfg, &args.tool_name, args.arguments)
        }
    }

    #[test]
    fn mcp_initialize_list_execute_undo_and_ext_registry() {
        let mut studio = MockStudio {
            doc: ForgeDocument::default(),
            stack: CommandStack::default(),
            trusted: TrustedMcpRegistry::default(),
        };

        let init = dispatch_jsonrpc(
            &JsonRpcRequest {
                jsonrpc: "2.0".into(),
                id: Some(json!(1)),
                method: "initialize".into(),
                params: json!({}),
            },
            &mut studio,
        );
        assert!(init.error.is_none());

        let list = dispatch_jsonrpc(
            &JsonRpcRequest {
                jsonrpc: "2.0".into(),
                id: Some(json!(2)),
                method: "tools/list".into(),
                params: json!({}),
            },
            &mut studio,
        );
        let tools = list.result.unwrap()["tools"].as_array().unwrap().len();
        assert_eq!(tools, 10);

        let exec = dispatch_jsonrpc(
            &JsonRpcRequest {
                jsonrpc: "2.0".into(),
                id: Some(json!(3)),
                method: "tools/call".into(),
                params: json!({
                    "name": "forge_execute_command",
                    "arguments": {
                        "command": ForgeCommand::SetShadingMode { mode: ShadingMode::SilverPalace },
                        "client": "test-ai"
                    }
                }),
            },
            &mut studio,
        );
        assert_eq!(exec.result.unwrap()["isError"], false);
        assert_eq!(studio.doc.viewport.shading_mode, ShadingMode::SilverPalace);

        let undo = dispatch_jsonrpc(
            &JsonRpcRequest {
                jsonrpc: "2.0".into(),
                id: Some(json!(4)),
                method: "tools/call".into(),
                params: json!({ "name": "forge_undo", "arguments": {} }),
            },
            &mut studio,
        );
        assert_eq!(undo.result.unwrap()["structuredContent"]["undone"], true);
        assert_eq!(studio.doc.viewport.shading_mode, ShadingMode::StandardPbr);

        // External MCP list comes from TrustedMcpRegistry (never ForgeDocument!) and defaults disabled
        let ext = dispatch_jsonrpc(
            &JsonRpcRequest {
                jsonrpc: "2.0".into(),
                id: Some(json!(5)),
                method: "tools/call".into(),
                params: json!({ "name": "forge_list_external_mcps", "arguments": {} }),
            },
            &mut studio,
        );
        let arr = ext.result.unwrap()["structuredContent"].as_array().unwrap().clone();
        assert_eq!(arr[0]["name"], "tripo3d");
        assert_eq!(arr[0]["enabled"], false);
    }

    #[test]
    fn jsonrpc_strict_validation_and_http_bridge_auth_origin() {
        // Parse error -> -32700, id: null
        let e1 = parse_jsonrpc_request("{bad").unwrap_err();
        assert_eq!(e1.error.unwrap().code, -32700);
        assert_eq!(e1.id, Value::Null);

        // Wrong jsonrpc version -> -32600 echoing valid id
        let e2 = parse_jsonrpc_request(r#"{"jsonrpc":"1.0","id":7,"method":"ping"}"#).unwrap_err();
        assert_eq!(e2.error.unwrap().code, -32600);
        assert_eq!(e2.id, json!(7));

        // Invalid boolean id -> -32600
        let e3 = parse_jsonrpc_request(r#"{"jsonrpc":"2.0","id":true,"method":"ping"}"#).unwrap_err();
        assert_eq!(e3.error.unwrap().code, -32600);

        // H-03: JSON-RPC 2.0 notification (`id: None`) MUST omit `"id"` when serialized!
        let notif = JsonRpcRequest {
            jsonrpc: "2.0".into(),
            id: None,
            method: "notifications/initialized".into(),
            params: json!({}),
        };
        let notif_json = serde_json::to_string(&notif).unwrap();
        assert!(
            !notif_json.contains("\"id\""),
            "notification must omit id field, got: {notif_json}"
        );

        // Live HTTP Bridge enforces Bearer token + Origin + 204 notification
        let bridge = LiveHttpBridge::start_with_token(0, Some("test-secret-token-123456".into()))
            .expect("bind loopback");
        let addr = bridge.bound_addr.clone();

        let send_raw = |req_str: &str| -> String {
            let mut s = TcpStream::connect(&addr).unwrap();
            s.write_all(req_str.as_bytes()).unwrap();
            let mut out = String::new();
            let _ = s.read_to_string(&mut out);
            out
        };

        // Missing auth -> 401
        let r401 = send_raw(
            "POST / HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
        );
        assert!(r401.starts_with("HTTP/1.1 401"), "got: {r401}");

        // Cross-origin -> 403
        let r403 = send_raw(
            "POST / HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://evil.example\r\nAuthorization: Bearer test-secret-token-123456\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
        );
        assert!(r403.starts_with("HTTP/1.1 403"), "got: {r403}");
    }

    #[test]
    fn ext_mcp_host_rejects_disabled_empty_and_unsupported_transport() {
        use forge_core::{ExternalMcpConfig, ExternalMcpTransport};
        let disabled = ExternalMcpConfig {
            name: "tripo3d".into(),
            transport: ExternalMcpTransport::Stdio,
            command: "npx".into(),
            args: vec![],
            endpoint_url: None,
            enabled: false,
        };
        let e_dis = ExternalMcpHost::call_tool(&disabled, "text_to_model", json!({}))
            .expect_err("disabled external MCP must be rejected");
        assert!(
            e_dis.contains("disabled"),
            "expected disabled rejection message, got: {e_dis}"
        );

        let empty_cmd = ExternalMcpConfig {
            name: "empty".into(),
            transport: ExternalMcpTransport::Stdio,
            command: "   ".into(),
            args: vec![],
            endpoint_url: None,
            enabled: true,
        };
        let e_emp = ExternalMcpHost::call_tool(&empty_cmd, "text_to_model", json!({}))
            .expect_err("empty external MCP command must be rejected");
        assert!(
            e_emp.contains("empty command"),
            "expected empty command rejection message, got: {e_emp}"
        );

        let http_cfg = ExternalMcpConfig {
            name: "http_mock".into(),
            transport: ExternalMcpTransport::StreamableHttp,
            command: "https://example.invalid".into(),
            args: vec![],
            endpoint_url: Some("https://example.invalid".into()),
            enabled: true,
        };
        let e_http = ExternalMcpHost::call_tool(&http_cfg, "text_to_model", json!({}))
            .expect_err("StreamableHttp transport must be rejected");
        assert!(
            e_http.contains("StreamableHttp"),
            "expected StreamableHttp rejection message, got: {e_http}"
        );
    }
}
