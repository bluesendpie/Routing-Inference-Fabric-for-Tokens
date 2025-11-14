//! Redis / Valkey implementation of [`KvStore`].
//!
//! The connection is established lazily and re-established automatically by
//! `ConnectionManager`, so the gateway can start before Redis is reachable.
//! Every operation is bounded by a timeout.

use std::future::Future;
use std::time::Duration;

use async_trait::async_trait;
use redis::aio::{ConnectionManager, ConnectionManagerConfig};
use tokio::sync::OnceCell;

use crate::StoreError;
use crate::kv::KvStore;

pub struct RedisKv {
    client: redis::Client,
    manager: OnceCell<ConnectionManager>,
    connect_timeout: Duration,
    op_timeout: Duration,
}

impl std::fmt::Debug for RedisKv {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The URL may embed a password: never print it.
        f.debug_struct("RedisKv")
            .field("connected", &self.manager.initialized())
            .field("op_timeout", &self.op_timeout)
            .finish()
    }
}

fn map_err(err: redis::RedisError) -> StoreError {
    if err.is_timeout() {
        StoreError::Timeout
    } else if err.is_io_error() || err.is_connection_refusal() || err.is_connection_dropped() {
        StoreError::Unavailable(err.to_string())
    } else {
        StoreError::Backend(err.to_string())
    }
}

impl RedisKv {
    pub fn new(
        url: &str,
        connect_timeout: Duration,
        op_timeout: Duration,
    ) -> Result<Self, StoreError> {
        let client = redis::Client::open(url)
            .map_err(|e| StoreError::Backend(format!("invalid redis url ({:?})", e.kind())))?;
        Ok(Self {
            client,
            manager: OnceCell::new(),
            connect_timeout,
            op_timeout,
        })
    }

    async fn conn(&self) -> Result<ConnectionManager, StoreError> {
        let init = self.manager.get_or_try_init(|| async {
            let cfg = ConnectionManagerConfig::new()
                .set_connection_timeout(Some(self.connect_timeout))
                .set_response_timeout(Some(self.op_timeout))
                .set_number_of_retries(1);
            ConnectionManager::new_with_config(self.client.clone(), cfg)
                .await
                .map_err(map_err)
        });
        tokio::time::timeout(self.connect_timeout, init)
            .await
            .map_err(|_| StoreError::Timeout)?
            .cloned()
    }

    async fn bounded<T, F>(&self, fut: F) -> Result<T, StoreError>
    where
        F: Future<Output = redis::RedisResult<T>>,
    {
        tokio::time::timeout(self.op_timeout, fut)
            .await
            .map_err(|_| StoreError::Timeout)?
            .map_err(map_err)
    }
}

#[async_trait]
impl KvStore for RedisKv {
    async fn get(&self, key: &str) -> Result<Option<Vec<u8>>, StoreError> {
        let mut c = self.conn().await?;
        self.bounded(redis::cmd("GET").arg(key).query_async(&mut c))
            .await
    }

    async fn set(&self, key: &str, value: &[u8], ttl: Duration) -> Result<(), StoreError> {
        let ms = ttl.as_millis().max(1) as u64;
        let mut c = self.conn().await?;
        self.bounded(
            redis::cmd("SET")
                .arg(key)
                .arg(value)
                .arg("PX")
                .arg(ms)
                .query_async::<()>(&mut c),
        )
        .await
    }

    async fn delete(&self, key: &str) -> Result<bool, StoreError> {
        let mut c = self.conn().await?;
        let n: i64 = self
            .bounded(redis::cmd("DEL").arg(key).query_async(&mut c))
            .await?;
        Ok(n > 0)
    }

    async fn incr(&self, key: &str) -> Result<u64, StoreError> {
        let mut c = self.conn().await?;
        self.bounded(redis::cmd("INCR").arg(key).query_async(&mut c))
            .await
    }

    async fn ttl(&self, key: &str) -> Result<Option<Duration>, StoreError> {
        let mut c = self.conn().await?;
        let ms: i64 = self
            .bounded(redis::cmd("PTTL").arg(key).query_async(&mut c))
            .await?;
        Ok((ms >= 0).then(|| Duration::from_millis(ms as u64)))
    }

    async fn ping(&self) -> Result<(), StoreError> {
        let mut c = self.conn().await?;
        let pong: String = self.bounded(redis::cmd("PING").query_async(&mut c)).await?;
        if pong == "PONG" {
            Ok(())
        } else {
            Err(StoreError::Backend(format!(
                "unexpected PING reply {pong:?}"
            )))
        }
    }
}
