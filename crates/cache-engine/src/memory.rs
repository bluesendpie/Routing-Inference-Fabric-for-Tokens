//! In-memory backends for tests and development. Support fault injection
//! (`set_available(false)`) and artificial latency to exercise failure paths.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use tokio::time::Instant;

use crate::StoreError;
use crate::kv::KvStore;
use crate::vector::{SemanticFilter, SemanticMatch, SemanticPayload, VectorIndex, check_vector};

type KvEntry = (Vec<u8>, Option<Instant>);

#[derive(Debug, Default)]
pub struct MemoryKv {
    data: Mutex<HashMap<String, KvEntry>>,
    unavailable: AtomicBool,
    delay_ms: AtomicU64,
    gets: AtomicUsize,
}

impl MemoryKv {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_available(&self, available: bool) {
        self.unavailable.store(!available, Ordering::SeqCst);
    }

    pub fn set_delay(&self, delay: Duration) {
        self.delay_ms
            .store(delay.as_millis() as u64, Ordering::SeqCst);
    }

    /// Number of `get` calls served (used to verify request coalescing).
    pub fn get_calls(&self) -> usize {
        self.gets.load(Ordering::SeqCst)
    }

    pub fn keys(&self) -> Vec<String> {
        let now = Instant::now();
        let map = self.data.lock().unwrap_or_else(|e| e.into_inner());
        map.iter()
            .filter(|(_, (_, exp))| exp.is_none_or(|e| e > now))
            .map(|(k, _)| k.clone())
            .collect()
    }

    async fn gate(&self) -> Result<(), StoreError> {
        let delay = self.delay_ms.load(Ordering::SeqCst);
        if delay > 0 {
            tokio::time::sleep(Duration::from_millis(delay)).await;
        }
        if self.unavailable.load(Ordering::SeqCst) {
            Err(StoreError::Unavailable(
                "memory kv marked unavailable".into(),
            ))
        } else {
            Ok(())
        }
    }
}

#[async_trait]
impl KvStore for MemoryKv {
    async fn get(&self, key: &str) -> Result<Option<Vec<u8>>, StoreError> {
        self.gets.fetch_add(1, Ordering::SeqCst);
        self.gate().await?;
        let now = Instant::now();
        let mut map = self.data.lock().unwrap_or_else(|e| e.into_inner());
        match map.get(key) {
            Some((_, Some(exp))) if *exp <= now => {
                map.remove(key);
                Ok(None)
            }
            Some((v, _)) => Ok(Some(v.clone())),
            None => Ok(None),
        }
    }

    async fn set(&self, key: &str, value: &[u8], ttl: Duration) -> Result<(), StoreError> {
        self.gate().await?;
        let exp = Instant::now() + ttl;
        self.data
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key.to_owned(), (value.to_vec(), Some(exp)));
        Ok(())
    }

    async fn delete(&self, key: &str) -> Result<bool, StoreError> {
        self.gate().await?;
        Ok(self
            .data
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(key)
            .is_some())
    }

    async fn incr(&self, key: &str) -> Result<u64, StoreError> {
        self.gate().await?;
        let mut map = self.data.lock().unwrap_or_else(|e| e.into_inner());
        let entry = map
            .entry(key.to_owned())
            .or_insert_with(|| (b"0".to_vec(), None));
        let current: u64 = std::str::from_utf8(&entry.0)
            .ok()
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| StoreError::Backend("value is not an integer".into()))?;
        let next = current + 1;
        entry.0 = next.to_string().into_bytes();
        Ok(next)
    }

    async fn ttl(&self, key: &str) -> Result<Option<Duration>, StoreError> {
        self.gate().await?;
        let now = Instant::now();
        let map = self.data.lock().unwrap_or_else(|e| e.into_inner());
        Ok(map
            .get(key)
            .and_then(|(_, exp)| *exp)
            .filter(|e| *e > now)
            .map(|e| e - now))
    }

    async fn ping(&self) -> Result<(), StoreError> {
        self.gate().await
    }
}

#[derive(Debug)]
pub struct MemoryIndex {
    dimension: usize,
    points: Mutex<HashMap<String, (Vec<f32>, SemanticPayload)>>,
    unavailable: AtomicBool,
    collection_ready: AtomicBool,
}

impl MemoryIndex {
    pub fn new(dimension: usize) -> Self {
        Self {
            dimension,
            points: Mutex::new(HashMap::new()),
            unavailable: AtomicBool::new(false),
            collection_ready: AtomicBool::new(false),
        }
    }

    pub fn set_available(&self, available: bool) {
        self.unavailable.store(!available, Ordering::SeqCst);
    }

    pub fn len(&self) -> usize {
        self.points.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn gate(&self) -> Result<(), StoreError> {
        if self.unavailable.load(Ordering::SeqCst) {
            Err(StoreError::Unavailable(
                "memory index marked unavailable".into(),
            ))
        } else {
            Ok(())
        }
    }
}

#[async_trait]
impl VectorIndex for MemoryIndex {
    fn dimension(&self) -> usize {
        self.dimension
    }

    async fn ensure_collection(&self) -> Result<(), StoreError> {
        self.gate()?;
        self.collection_ready.store(true, Ordering::SeqCst);
        Ok(())
    }

    async fn upsert(
        &self,
        id: &str,
        vector: Vec<f32>,
        payload: &SemanticPayload,
    ) -> Result<(), StoreError> {
        self.gate()?;
        check_vector(&vector, self.dimension)?;
        self.points
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id.to_owned(), (vector, payload.clone()));
        Ok(())
    }

    async fn search(
        &self,
        vector: &[f32],
        filter: &SemanticFilter,
        limit: usize,
        threshold: f32,
    ) -> Result<Vec<SemanticMatch>, StoreError> {
        self.gate()?;
        check_vector(vector, self.dimension)?;
        let points = self.points.lock().unwrap_or_else(|e| e.into_inner());
        let mut out: Vec<SemanticMatch> = points
            .iter()
            .filter(|(_, (_, p))| filter.matches(p))
            .map(|(id, (v, p))| SemanticMatch {
                id: id.clone(),
                score: rift_embedding_engine::cosine(vector, v),
                payload: p.clone(),
            })
            .filter(|m| m.score >= threshold)
            .collect();
        out.sort_by(|a, b| b.score.total_cmp(&a.score));
        out.truncate(limit.max(1));
        Ok(out)
    }

    async fn delete(&self, id: &str) -> Result<(), StoreError> {
        self.gate()?;
        self.points
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(id);
        Ok(())
    }

    async fn purge_expired(&self, now: u64) -> Result<(), StoreError> {
        self.gate()?;
        self.points
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|_, (_, p)| p.expires_at > now);
        Ok(())
    }

    async fn delete_tenant(&self, tenant_id: &str) -> Result<(), StoreError> {
        self.gate()?;
        self.points
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|_, (_, p)| p.tenant_id != tenant_id);
        Ok(())
    }

    async fn health(&self) -> Result<(), StoreError> {
        self.gate()?;
        if self.collection_ready.load(Ordering::SeqCst) {
            Ok(())
        } else {
            Err(StoreError::Unavailable("collection does not exist".into()))
        }
    }
}
