use super::*;
use axum::extract::Path as UrlPath;
use std::collections::HashMap;
use std::process::{Child, Command};
#[derive(Default)]
pub(crate) struct Jobs {
    children: Mutex<HashMap<String, Child>>,
}
fn locked(out: &std::path::Path) -> bool {
    let Ok(f) = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(out.join("lock"))
    else {
        return false;
    };
    fs2::FileExt::try_lock_exclusive(&f).is_err()
}
fn review_folder(out: &std::path::Path) -> Result<PathBuf, ApiError> {
    let status: Value =
        read_json(&out.join("status.json")).map_err(|e| err(StatusCode::CONFLICT, e))?;
    if status["state"] != "awaiting_review" {
        return Err(err(StatusCode::CONFLICT, "no pending review"));
    }
    let checkpoint: Value =
        read_json(&out.join("pending-review.json")).map_err(|e| err(StatusCode::CONFLICT, e))?;
    let step = checkpoint["step"]
        .as_u64()
        .ok_or_else(|| err(StatusCode::CONFLICT, "invalid pending review"))?;
    Ok(if checkpoint["split"] == "test" {
        out.join(format!("review-test-{step}"))
    } else {
        out.join(format!("review-{step}"))
    })
}
fn root() -> Result<PathBuf, ApiError> {
    std::env::var_os("HEARTH_JOBS")
        .map(PathBuf::from)
        .ok_or_else(|| {
            err(
                StatusCode::NOT_FOUND,
                "Set HEARTH_JOBS to a directory of approved run specifications.",
            )
        })
}
fn paths(id: &str) -> Result<(PathBuf, PathBuf), ApiError> {
    if id.is_empty()
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(err(StatusCode::BAD_REQUEST, "invalid job name"));
    }
    let dir = root()?;
    let cfg = dir.join(format!("{id}.json"));
    let c: training::Run = read_json(&cfg).map_err(|e| err(StatusCode::NOT_FOUND, e))?;
    Ok((cfg, dir.join(c.output)))
}
fn conflict(e: impl ToString) -> ApiError {
    err(StatusCode::CONFLICT, e)
}

async fn list(State(s): State<App>) -> Result<Json<Value>, ApiError> {
    let Ok(root) = root() else {
        return Ok(Json(json!([])));
    };
    let mut items = vec![];
    let mut children = s.jobs.children.lock().await;
    for file in std::fs::read_dir(root).map_err(conflict)? {
        let path = file.map_err(conflict)?.path();
        if path.extension().is_none_or(|s| s != "json") {
            continue;
        }
        let Some(id) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let Ok((_, dir)) = paths(id) else {
            continue;
        };
        let mut status =
            read_json::<Value>(&dir.join("status.json")).unwrap_or(json!({"state":"ready"}));
        let exit = children
            .get_mut(id)
            .map(Child::try_wait)
            .transpose()
            .map_err(conflict)?
            .flatten();
        let active = children.contains_key(id) && exit.is_none();
        if active && status["state"] != "running" {
            status = json!({"state":"starting"});
        } else if status["state"] == "running" && !active && !locked(&dir) {
            status = json!({"state":"interrupted"});
        } else if status["state"] == "ready" && exit.is_some_and(|e| !e.success()) {
            status = json!({"state":"start_failed","error":"Check the server log."});
        }
        items.push(json!({"id":id,"status":status}));
    }
    Ok(Json(json!(items)))
}

async fn review(UrlPath(id): UrlPath<String>) -> Result<Json<Value>, ApiError> {
    let (_, out) = paths(&id)?;
    let folder = review_folder(&out)?;
    Ok(Json(
        read_json(&folder.join("review.json")).map_err(conflict)?,
    ))
}

async fn operate(
    State(s): State<App>,
    UrlPath((id, operation)): UrlPath<(String, String)>,
    Json(payload): Json<Value>,
) -> Result<Json<Value>, ApiError> {
    let (cfg, out) = paths(&id)?;
    let mut children = s.jobs.children.lock().await;
    children.retain(|_, p| matches!(p.try_wait(), Ok(None)));
    if operation == "cancel" {
        if !children.contains_key(&id) && !locked(&out) {
            return Err(conflict("job inactive"));
        }
        std::fs::write(out.join("cancel"), b"").map_err(conflict)?;
        return Ok(Json(json!({"state":"cancelling"})));
    }
    let command = match operation.as_str() {
        "train" => "train",
        "rate" | "resume" => "resume",
        _ => return Err(err(StatusCode::BAD_REQUEST, "unknown operation")),
    };
    if !children.is_empty() || locked(&out) {
        return Err(conflict("training worker active"));
    }
    if command == "train" && out.exists()
        || command == "resume" && !out.join("identity.json").is_file()
    {
        return Err(conflict("run directory incompatible with requested action"));
    }
    let run = training::Run::open(&cfg).map_err(|e| err(StatusCode::BAD_REQUEST, e))?;
    if !run.model.is_file() || !run.dataset.is_file() {
        return Err(err(
            StatusCode::BAD_REQUEST,
            "model or dataset path unavailable",
        ));
    }
    let serving = std::env::var("HEARTH_DEVICE").unwrap_or_else(|_| {
        if cfg!(feature = "cuda") {
            "cuda:0".into()
        } else {
            "cpu".into()
        }
    });
    let overlaps = |cfg: &training::Run| {
        if cfg.devices.is_empty() {
            cfg.device == serving
        } else {
            cfg.devices.contains(&serving)
        }
    };
    let mut occupied = overlaps(&run);
    if s.engine.is_some() && serving.starts_with("cuda:") {
        for peer in &run.workers {
            if peer.host.is_none() {
                if let Some(spec) = &peer.run {
                    occupied |= overlaps(
                        &training::Run::open(spec).map_err(|e| err(StatusCode::BAD_REQUEST, e))?,
                    );
                }
            }
        }
    }
    if s.engine.is_some() && serving.starts_with("cuda:") && occupied {
        return Err(conflict(
            "choose separate trainer devices or start the dashboard without a loaded model",
        ));
    }
    if operation == "rate" {
        let folder = review_folder(&out)?;
        let key: Value = read_json(&folder.join("key.json")).map_err(conflict)?;
        training::grade_values(&key, &payload).map_err(|e| err(StatusCode::BAD_REQUEST, e))?;
        let temp = folder.join(".ratings.pending");
        std::fs::write(&temp, payload.to_string())
            .and_then(|_| std::fs::rename(temp, folder.join("ratings.json")))
            .map_err(conflict)?;
    }
    let binary = std::env::current_exe().map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    let child = Command::new(binary)
        .arg(command)
        .arg(cfg)
        .spawn()
        .map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    children.insert(id, child);
    Ok(Json(json!({"state":"starting"})))
}
pub(crate) fn routes() -> Router<App> {
    Router::new()
        .route("/api/jobs", get(list))
        .route("/api/jobs/{id}/review", get(review))
        .route("/api/jobs/{id}/{operation}", post(operate))
}
