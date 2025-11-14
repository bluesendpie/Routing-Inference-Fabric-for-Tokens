use std::process::ExitCode;

use rift_common::AppConfig;
use rift_gateway::{bootstrap, build_router, telemetry};
use tokio::net::TcpListener;
use tokio::signal;

#[tokio::main]
async fn main() -> ExitCode {
    let config = match AppConfig::from_env() {
        Ok(cfg) => cfg,
        Err(err) => {
            eprintln!("configuration error: {err}");
            return ExitCode::from(2);
        }
    };
    if let Err(err) = telemetry::init(&config.log) {
        eprintln!("logging error: {err}");
        return ExitCode::from(2);
    }

    let addr = config.server.socket_addr();
    let grace = config.server.shutdown_grace;
    let listener = match TcpListener::bind(addr).await {
        Ok(l) => l,
        Err(err) => {
            tracing::error!(%addr, error = %err, "failed to bind listener");
            return ExitCode::FAILURE;
        }
    };
    tracing::info!(%addr, version = env!("CARGO_PKG_VERSION"), "rift-gateway listening");

    let state = match bootstrap::build_state(config) {
        Ok(state) => state,
        Err(err) => {
            tracing::error!(error = %err, "cache initialization failed");
            return ExitCode::from(2);
        }
    };
    let app = build_router(state);
    let serve = axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .into_future();
    tokio::pin!(serve);

    // Graceful shutdown with a hard deadline so a stuck connection cannot hang the process.
    let result = tokio::select! {
        r = &mut serve => r,
        _ = async { shutdown_signal().await; tokio::time::sleep(grace).await } => {
            tracing::warn!("shutdown grace period elapsed; forcing exit");
            Ok(())
        }
    };
    match result {
        Ok(()) => {
            tracing::info!("rift-gateway stopped");
            ExitCode::SUCCESS
        }
        Err(err) => {
            tracing::error!(error = %err, "server error");
            ExitCode::FAILURE
        }
    }
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        match signal::unix::signal(signal::unix::SignalKind::terminate()) {
            Ok(mut s) => {
                s.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    tracing::info!("shutdown signal received");
}
