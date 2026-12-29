use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JsonRpcRequest {
    pub jsonrpc: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<Value>,
    pub method: String,
    #[serde(default)]
    pub params: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JsonRpcError {
    pub code: i32,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JsonRpcResponse {
    pub jsonrpc: String,
    pub id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<JsonRpcError>,
}

impl JsonRpcResponse {
    pub fn ok(id: Option<Value>, result: Value) -> Self {
        Self {
            jsonrpc: "2.0".to_string(),
            id: id.unwrap_or(Value::Null),
            result: Some(result),
            error: None,
        }
    }

    pub fn err(id: Option<Value>, code: i32, message: impl Into<String>) -> Self {
        Self {
            jsonrpc: "2.0".to_string(),
            id: id.unwrap_or(Value::Null),
            result: None,
            error: Some(JsonRpcError {
                code,
                message: message.into(),
                data: None,
            }),
        }
    }
}

/// Strictly parses and validates a JSON-RPC 2.0 request per specification:
/// - Syntax errors return `-32700` (Parse error) with `id: null`.
/// - Missing/wrong `jsonrpc`, missing/non-string `method`, invalid `id` type, or non-object root
///   return `-32600` (Invalid Request) echoing a valid `id` if present.
pub fn parse_jsonrpc_request(raw: &str) -> Result<JsonRpcRequest, JsonRpcResponse> {
    let val: Value = serde_json::from_str(raw)
        .map_err(|e| JsonRpcResponse::err(None, -32700, format!("parse error: {e}")))?;
    let Some(obj) = val.as_object() else {
        return Err(JsonRpcResponse::err(
            None,
            -32600,
            "invalid request: expected JSON object",
        ));
    };

    // Per JSON-RPC 2.0 section 4: id, if included, MUST be String, Number, or Null (never Bool/Array/Object)
    let id = match obj.get("id") {
        None => None,
        Some(v) if v.is_string() || v.is_number() || v.is_null() => Some(v.clone()),
        Some(_) => {
            return Err(JsonRpcResponse::err(
                None,
                -32600,
                "invalid request: 'id' must be string, number, or null",
            ));
        }
    };

    if obj.get("jsonrpc").and_then(|v| v.as_str()) != Some("2.0") {
        return Err(JsonRpcResponse::err(
            id,
            -32600,
            "invalid request: 'jsonrpc' must be \"2.0\"",
        ));
    }

    let Some(method) = obj.get("method").and_then(|v| v.as_str()) else {
        return Err(JsonRpcResponse::err(
            id,
            -32600,
            "invalid request: 'method' must be a string",
        ));
    };

    let params = match obj.get("params") {
        None => Value::Object(serde_json::Map::new()),
        Some(v) if v.is_object() || v.is_array() => v.clone(),
        Some(_) => {
            return Err(JsonRpcResponse::err(
                id,
                -32600,
                "invalid request: 'params' must be an object or array",
            ));
        }
    };

    Ok(JsonRpcRequest {
        jsonrpc: "2.0".to_string(),
        id,
        method: method.to_string(),
        params,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpToolSpec {
    pub name: String,
    pub description: String,
    #[serde(rename = "inputSchema")]
    pub input_schema: Value,
}
