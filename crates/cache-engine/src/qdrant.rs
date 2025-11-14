//! Qdrant implementation of [`VectorIndex`] over the REST API.
//!
//! REST (via reqwest) instead of the gRPC client keeps the dependency tree
//! small; semantic lookups are one request each, so gRPC brings no
//! measurable benefit at this scale.

use std::time::Duration;

use async_trait::async_trait;
use reqwest::{Method, StatusCode};
use serde_json::{Value, json};

use crate::StoreError;
use crate::vector::{SemanticFilter, SemanticMatch, SemanticPayload, VectorIndex, check_vector};

pub struct QdrantIndex {
    http: reqwest::Client,
    base_url: String,
    collection: String,
    dimension: usize,
    api_key: Option<String>,
}

impl std::fmt::Debug for QdrantIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QdrantIndex")
            .field("base_url", &self.base_url)
            .field("collection", &self.collection)
            .field("dimension", &self.dimension)
            .field("api_key", &self.api_key.as_ref().map(|_| "[redacted]"))
            .finish()
    }
}

fn map_err(err: reqwest::Error) -> StoreError {
    if err.is_timeout() {
        StoreError::Timeout
    } else if err.is_connect() || err.is_request() {
        StoreError::Unavailable(err.without_url().to_string())
    } else {
        StoreError::Backend(err.without_url().to_string())
    }
}

impl QdrantIndex {
    pub fn new(
        base_url: &str,
        collection: &str,
        dimension: usize,
        api_key: Option<String>,
        timeout: Duration,
    ) -> Result<Self, StoreError> {
        if dimension == 0 {
            return Err(StoreError::Schema("dimension must be > 0".into()));
        }
        let http = reqwest::Client::builder()
            .timeout(timeout)
            .connect_timeout(timeout)
            .build()
            .map_err(|e| StoreError::Backend(e.to_string()))?;
        Ok(Self {
            http,
            base_url: base_url.trim_end_matches('/').to_owned(),
            collection: collection.to_owned(),
            dimension,
            api_key,
        })
    }

    fn url(&self, path: &str) -> String {
        format!("{}/collections/{}{path}", self.base_url, self.collection)
    }

    async fn call(
        &self,
        method: Method,
        url: String,
        body: Option<Value>,
    ) -> Result<(StatusCode, Value), StoreError> {
        let mut req = self.http.request(method, url);
        if let Some(key) = &self.api_key {
            req = req.header("api-key", key);
        }
        if let Some(body) = body {
            req = req.json(&body);
        }
        let resp = req.send().await.map_err(map_err)?;
        let status = resp.status();
        let value = resp.json::<Value>().await.unwrap_or(Value::Null);
        Ok((status, value))
    }

    async fn expect_ok(
        &self,
        method: Method,
        url: String,
        body: Option<Value>,
    ) -> Result<Value, StoreError> {
        let (status, value) = self.call(method, url, body).await?;
        if status.is_success() {
            Ok(value)
        } else {
            Err(backend_error(status, &value))
        }
    }

    /// Verify an existing collection matches the configured vector params.
    fn verify(&self, info: &Value) -> Result<(), StoreError> {
        let vectors = &info["result"]["config"]["params"]["vectors"];
        let size = vectors["size"].as_u64();
        let distance = vectors["distance"].as_str();
        if size != Some(self.dimension as u64) || distance != Some("Cosine") {
            return Err(StoreError::Schema(format!(
                "collection '{}' has size={size:?} distance={distance:?}; expected size={} distance=Cosine. \
                 Refusing to recreate it automatically — choose another RIFT_QDRANT_COLLECTION or migrate manually",
                self.collection, self.dimension
            )));
        }
        Ok(())
    }

    async fn ensure_indexes(&self) -> Result<(), StoreError> {
        // Creating an existing index with the same schema is a no-op in Qdrant.
        let indexes = [
            ("tenant_id", json!({"type": "keyword", "is_tenant": true})),
            ("expires_at", json!("integer")),
        ];
        for (field, schema) in indexes {
            self.expect_ok(
                Method::PUT,
                self.url("/index?wait=true"),
                Some(json!({"field_name": field, "field_schema": schema})),
            )
            .await?;
        }
        Ok(())
    }

    fn filter_json(filter: &SemanticFilter) -> Value {
        let mut must: Vec<Value> = filter
            .keyword_conditions()
            .iter()
            .map(|(key, value)| json!({"key": key, "match": {"value": value}}))
            .collect();
        must.push(json!({"key": "generation", "match": {"value": filter.generation}}));
        must.push(json!({"key": "schema", "match": {"value": crate::vector::PAYLOAD_SCHEMA}}));
        must.push(json!({"key": "expires_at", "range": {"gt": filter.now}}));
        json!({"must": must})
    }
}

fn backend_error(status: StatusCode, body: &Value) -> StoreError {
    let detail: String = body["status"]["error"]
        .as_str()
        .unwrap_or("no detail")
        .chars()
        .take(200)
        .collect();
    if status.is_server_error() {
        StoreError::Unavailable(format!("qdrant {status}: {detail}"))
    } else {
        StoreError::Backend(format!("qdrant {status}: {detail}"))
    }
}

#[async_trait]
impl VectorIndex for QdrantIndex {
    fn dimension(&self) -> usize {
        self.dimension
    }

    async fn ensure_collection(&self) -> Result<(), StoreError> {
        let (status, info) = self.call(Method::GET, self.url(""), None).await?;
        match status {
            s if s.is_success() => self.verify(&info)?,
            StatusCode::NOT_FOUND => {
                let body = json!({"vectors": {"size": self.dimension, "distance": "Cosine"}});
                let (status, value) = self.call(Method::PUT, self.url(""), Some(body)).await?;
                if status.is_success() {
                    tracing::info!(collection = %self.collection, dimension = self.dimension, "qdrant collection created");
                } else if status == StatusCode::CONFLICT
                    || (status == StatusCode::BAD_REQUEST
                        && value.to_string().contains("already exists"))
                {
                    // Created concurrently by another instance: verify instead.
                    let info = self.expect_ok(Method::GET, self.url(""), None).await?;
                    self.verify(&info)?;
                } else {
                    return Err(backend_error(status, &value));
                }
            }
            s => return Err(backend_error(s, &info)),
        }
        self.ensure_indexes().await
    }

    async fn upsert(
        &self,
        id: &str,
        vector: Vec<f32>,
        payload: &SemanticPayload,
    ) -> Result<(), StoreError> {
        check_vector(&vector, self.dimension)?;
        let payload =
            serde_json::to_value(payload).map_err(|e| StoreError::Serialization(e.to_string()))?;
        self.expect_ok(
            Method::PUT,
            self.url("/points?wait=true"),
            Some(json!({"points": [{"id": id, "vector": vector, "payload": payload}]})),
        )
        .await
        .map(|_| ())
    }

    async fn search(
        &self,
        vector: &[f32],
        filter: &SemanticFilter,
        limit: usize,
        threshold: f32,
    ) -> Result<Vec<SemanticMatch>, StoreError> {
        check_vector(vector, self.dimension)?;
        let body = json!({
            "query": vector,
            "filter": Self::filter_json(filter),
            "limit": limit.max(1),
            "score_threshold": threshold,
            "with_payload": true,
        });
        let value = self
            .expect_ok(Method::POST, self.url("/points/query"), Some(body))
            .await?;
        let points = value["result"]["points"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        let mut out = Vec::with_capacity(points.len());
        for p in points {
            let id = match &p["id"] {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            let score = p["score"].as_f64().unwrap_or(0.0) as f32;
            // Entries with an unknown payload shape are skipped, not trusted.
            if let Ok(payload) = serde_json::from_value::<SemanticPayload>(p["payload"].clone()) {
                out.push(SemanticMatch { id, score, payload });
            }
        }
        Ok(out)
    }

    async fn delete(&self, id: &str) -> Result<(), StoreError> {
        self.expect_ok(
            Method::POST,
            self.url("/points/delete?wait=true"),
            Some(json!({"points": [id]})),
        )
        .await
        .map(|_| ())
    }

    async fn purge_expired(&self, now: u64) -> Result<(), StoreError> {
        self.expect_ok(
            Method::POST,
            self.url("/points/delete?wait=true"),
            Some(json!({"filter": {"must": [{"key": "expires_at", "range": {"lte": now}}]}})),
        )
        .await
        .map(|_| ())
    }

    async fn delete_tenant(&self, tenant_id: &str) -> Result<(), StoreError> {
        self.expect_ok(
            Method::POST,
            self.url("/points/delete?wait=true"),
            Some(
                json!({"filter": {"must": [{"key": "tenant_id", "match": {"value": tenant_id}}]}}),
            ),
        )
        .await
        .map(|_| ())
    }

    async fn health(&self) -> Result<(), StoreError> {
        let value = self
            .expect_ok(Method::GET, self.url("/exists"), None)
            .await?;
        if value["result"]["exists"].as_bool() == Some(true) {
            Ok(())
        } else {
            Err(StoreError::Unavailable(format!(
                "collection '{}' does not exist",
                self.collection
            )))
        }
    }
}
