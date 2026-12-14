mod ace_pipeline;
mod ffi;
mod yue2_pipeline;

use ace_pipeline::{AcePipeline, GenerationRequest, StageMetrics};
use yue2_pipeline::Yue2Pipeline;
use axum::{
    extract::{Path, State},
    http::{header, HeaderMap, StatusCode},
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    env,
    path::PathBuf,
    sync::{Arc, Mutex},
};
use tokio::sync::mpsc;
use tower_http::cors::CorsLayer;
use uuid::Uuid;

#[derive(Deserialize)]
struct ApiGenRequest {
    style: String,
    #[serde(default)]
    lyrics: String,
    #[serde(default = "default_duration")]
    duration_seconds: f64,
    #[serde(default = "default_seed")]
    seed: u64,
    #[serde(default)]
    generate_score: bool,
}
fn default_duration() -> f64 { 30.0 }
fn default_seed() -> u64 { 42 }

#[derive(Clone, Serialize)]
struct JobRecord {
    id: String,
    job_id: String,
    model: String,
    status: String,
    created_at: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    completed_at: Option<f64>,
    status_url: String,
    audio_url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    metrics: Option<StageMetrics>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    #[serde(skip)]
    wav: Option<Vec<u8>>,
}

fn unix_now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

enum MusicPipeline {
    Ace(AcePipeline),
    Yue2(Yue2Pipeline),
}

impl MusicPipeline {
    fn load(model_dir: &std::path::Path) -> Result<(Self, String, String), String> {
        let is_yue2 = model_dir.join("yue2_nar_bf16.safetensors").is_file()
            || env::var("HALO_MODEL_FAMILY").map(|v| v == "yue2").unwrap_or(false);
        if is_yue2 {
            let p = Yue2Pipeline::load(model_dir)?;
            let prof = p.profile.clone();
            Ok((Self::Yue2(p), "yue2".to_string(), prof))
        } else {
            let p = AcePipeline::load(model_dir)?;
            let prof = if model_dir.join("ace_lm_u4a16.safetensors").is_file() {
                "ace-ms".to_string()
            } else {
                "ace-hp".to_string()
            };
            Ok((Self::Ace(p), "ace-music-v1-flash".to_string(), prof))
        }
    }

    fn generate(&mut self, req: &GenerationRequest) -> Result<(Vec<u8>, StageMetrics), String> {
        match self {
            Self::Ace(p) => p.generate(req),
            Self::Yue2(p) => p.generate(req),
        }
    }
}

struct AppState {
    jobs: Mutex<HashMap<String, JobRecord>>,
    tx: mpsc::Sender<(String, GenerationRequest)>,
    bearer_token: Option<String>,
    model_name: String,
    profile_name: String,
}

fn check_auth(headers: &HeaderMap, expected: &Option<String>) -> bool {
    let Some(token) = expected else { return true; };
    let Some(val) = headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()) else {
        return false;
    };
    val.strip_prefix("Bearer ").map(|t| t.trim() == token).unwrap_or(false)
}

async fn health(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    Json(serde_json::json!({
        "status": "ok",
        "engine": "txt2music-halo",
        "model": state.model_name,
        "profile": state.profile_name
    }))
}

async fn create_generation(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<ApiGenRequest>,
) -> impl IntoResponse {
    if !check_auth(&headers, &state.bearer_token) {
        return (StatusCode::UNAUTHORIZED, Json(serde_json::json!({"error": "unauthorized"}))).into_response();
    }
    let job_id = Uuid::new_v4().simple().to_string();
    let status_url = format!("/v1/jobs/{job_id}");
    let audio_url = format!("/v1/jobs/{job_id}/audio");
    let rec = JobRecord {
        id: job_id.clone(),
        job_id: job_id.clone(),
        model: state.model_name.clone(),
        status: "queued".to_string(),
        created_at: unix_now(),
        completed_at: None,
        status_url: status_url.clone(),
        audio_url: audio_url.clone(),
        metrics: None,
        error: None,
        wav: None,
    };
    state.jobs.lock().unwrap().insert(job_id.clone(), rec);
    let req = GenerationRequest {
        style: body.style,
        lyrics: body.lyrics,
        duration_seconds: body.duration_seconds,
        seed: body.seed,
        generate_score: body.generate_score,
    };
    if state.tx.try_send((job_id.clone(), req)).is_err() {
        return (StatusCode::TOO_MANY_REQUESTS, Json(serde_json::json!({"error": "queue full"}))).into_response();
    }
    (
        StatusCode::ACCEPTED,
        Json(serde_json::json!({
            "id": job_id,
            "job_id": job_id,
            "model": state.model_name,
            "status": "queued",
            "status_url": status_url,
            "audio_url": audio_url
        })),
    )
        .into_response()
}

async fn get_job(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> impl IntoResponse {
    if !check_auth(&headers, &state.bearer_token) {
        return (StatusCode::UNAUTHORIZED, Json(serde_json::json!({"error": "unauthorized"}))).into_response();
    }
    let jobs = state.jobs.lock().unwrap();
    match jobs.get(&id) {
        Some(rec) => (StatusCode::OK, Json(rec.clone())).into_response(),
        None => (StatusCode::NOT_FOUND, Json(serde_json::json!({"error": "not found"}))).into_response(),
    }
}

async fn get_audio(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> impl IntoResponse {
    if !check_auth(&headers, &state.bearer_token) {
        return (StatusCode::UNAUTHORIZED, "unauthorized").into_response();
    }
    let jobs = state.jobs.lock().unwrap();
    match jobs.get(&id).and_then(|r| r.wav.clone()) {
        Some(bytes) => ([(header::CONTENT_TYPE, "audio/wav")], bytes).into_response(),
        None => (StatusCode::NOT_FOUND, "audio not ready").into_response(),
    }
}

fn run_cli(args: &[String], model_dir: PathBuf) -> Result<(), String> {
    let mut style = "Warm acoustic piano and cello trio, 92 BPM, D minor".to_string();
    let mut lyrics = String::new();
    let mut duration = 30.0f64;
    let mut seed = 42u64;
    let mut generate_score = false;
    let mut out_path = PathBuf::from("/tmp/out.wav");

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--style" if i + 1 < args.len() => { style = args[i + 1].clone(); i += 2; }
            "--lyrics" if i + 1 < args.len() => { lyrics = args[i + 1].clone(); i += 2; }
            "--duration" if i + 1 < args.len() => { duration = args[i + 1].parse().unwrap_or(30.0); i += 2; }
            "--seed" if i + 1 < args.len() => { seed = args[i + 1].parse().unwrap_or(42); i += 2; }
            "--out" if i + 1 < args.len() => { out_path = PathBuf::from(&args[i + 1]); i += 2; }
            "--score" => { generate_score = true; i += 1; }
            _ => { i += 1; }
        }
    }

    let (mut pipe, _, _) = MusicPipeline::load(&model_dir)?;
    let req = GenerationRequest { style, lyrics, duration_seconds: duration, seed, generate_score };
    let (wav, metrics) = pipe.generate(&req)?;
    std::fs::write(&out_path, &wav).map_err(|e| format!("failed writing {}: {e}", out_path.display()))?;
    println!("{}", serde_json::to_string_pretty(&metrics).unwrap());
    Ok(())
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(env::var("RUST_LOG").unwrap_or_else(|_| "info".to_string()))
        .init();

    let model_dir = PathBuf::from(env::var("HALO_MODEL_DIR").unwrap_or_else(|_| "/models".to_string()));
    let args: Vec<String> = env::args().skip(1).collect();
    if args.iter().any(|a| a == "--cli") {
        if let Err(e) = run_cli(&args, model_dir) {
            eprintln!("CLI error: {e}");
            std::process::exit(1);
        }
        return;
    }

    let bearer_token = env::var("AUDIO_API_BEARER_TOKEN_FILE")
        .ok()
        .and_then(|p| std::fs::read_to_string(p).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let (mut pipeline, model_name, profile_name) =
        MusicPipeline::load(&model_dir).expect("failed to load music pipeline");
    let (tx, mut rx) = mpsc::channel::<(String, GenerationRequest)>(8);
    let state = Arc::new(AppState {
        jobs: Mutex::new(HashMap::new()),
        tx,
        bearer_token,
        model_name,
        profile_name,
    });

    // Dedicated GPU worker thread (strictly serialized GPU execution)
    let worker_state = state.clone();
    std::thread::spawn(move || {
        while let Some((job_id, req)) = rx.blocking_recv() {
            if let Some(r) = worker_state.jobs.lock().unwrap().get_mut(&job_id) {
                r.status = "running".to_string();
            }
            match pipeline.generate(&req) {
                Ok((wav, metrics)) => {
                    tracing::info!(
                        "job={job_id} done in {:.2}s (RTF={:.2}, lm={:.1} tok/s, dit={:.2}s, dec={:.2}s)",
                        metrics.total_sec, metrics.rtf, metrics.lm_music_tok_s, metrics.dit_sec, metrics.decoder_sec
                    );
                    if let Some(r) = worker_state.jobs.lock().unwrap().get_mut(&job_id) {
                        r.status = "succeeded".to_string();
                        r.completed_at = Some(unix_now());
                        r.metrics = Some(metrics);
                        r.wav = Some(wav);
                    }
                }
                Err(err) => {
                    tracing::error!("job={job_id} failed: {err}");
                    if let Some(r) = worker_state.jobs.lock().unwrap().get_mut(&job_id) {
                        r.status = "failed".to_string();
                        r.completed_at = Some(unix_now());
                        r.error = Some(err);
                    }
                }
            }
        }
    });

    let port: u16 = env::var("HALO_PORT").ok().and_then(|v| v.parse().ok()).unwrap_or(8080);
    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/music/generations", post(create_generation))
        .route("/v1/jobs/:id", get(get_job))
        .route("/v1/jobs/:id/audio", get(get_audio))
        .layer(CorsLayer::permissive())
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(("0.0.0.0", port)).await.expect("bind failed");
    tracing::info!("txt2music-halo listening on 0.0.0.0:{port}");
    axum::serve(listener, app).await.expect("server error");
}
