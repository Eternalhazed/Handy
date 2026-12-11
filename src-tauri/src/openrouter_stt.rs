//! Fixed-endpoint OpenRouter speech-to-text client.
//!
//! This is the only cloud transcription path in Handy: the model catalog comes
//! from OpenRouter's public `?output_modalities=transcription` listing and audio
//! is uploaded to `/audio/transcriptions`. Both URLs are compile-time constants
//! — there is deliberately no configurable base URL and no environment override,
//! so an authenticated upload can never be aimed at another origin.
//!
//! The API key is the one shared with post-processing
//! ([`crate::settings::AppSettings::post_process_api_keys`]); the transcription
//! model is stored separately so neither pipeline can change the other's choice.

use crate::settings::{AppSettings, PostProcessProvider};
use log::{debug, info, warn};
use serde_json::{json, Value};
use std::future::Future;
use std::sync::LazyLock;
use std::time::Duration;

/// Provider id owning the shared OpenRouter API key and attribution headers.
pub(crate) const PROVIDER_ID: &str = "openrouter";

/// OpenRouter API root. Kept only for provider metadata; requests use the
/// explicit endpoint constants below.
const PROVIDER_BASE_URL: &str = "https://openrouter.ai/api/v1";

/// Public model catalog filtered to speech-to-text models (no API key required).
const MODELS_URL: &str = "https://openrouter.ai/api/v1/models?output_modalities=transcription";
/// Audio transcription endpoint.
const TRANSCRIPTIONS_URL: &str = "https://openrouter.ai/api/v1/audio/transcriptions";

const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const DISCOVERY_TIMEOUT: Duration = Duration::from_secs(20);
/// Total budget for one transcription, covering every retry attempt.
const TRANSCRIPTION_BUDGET: Duration = Duration::from_secs(90);
/// The first upload plus up to three automatic retries.
const MAX_TRANSCRIPTION_ATTEMPTS: usize = 4;
/// Minimum wait before each retry. A provider-supplied `Retry-After` raises it
/// (never lowers it).
const RETRY_BACKOFF: [Duration; MAX_TRANSCRIPTION_ATTEMPTS - 1] = [
    Duration::from_millis(300),
    Duration::from_millis(600),
    Duration::from_millis(900),
];
/// Total time spent waiting between attempts, so a recoverable dictation is
/// recovered within about two seconds. A `Retry-After` that does not fit in
/// what is left ends the retries instead of stretching the wait.
const RETRY_WINDOW: Duration = Duration::from_secs(2);

/// Range accepted for the fallback hand-off delay
/// ([`AppSettings::openrouter_transcription_fallback_after_ms`]). Below a
/// second the fallback would run on nearly every dictation (a healthy answer
/// takes 0.3–2 s); past 30 s the user has long since given up waiting.
pub(crate) const FALLBACK_AFTER_MS_MIN: u64 = 1_000;
pub(crate) const FALLBACK_AFTER_MS_MAX: u64 = 30_000;

/// A failed upload, classified by the bounded retry policy.
struct UploadError {
    message: String,
    /// The attempt produced no transcript for a reason a repeat can fix: no
    /// response, HTTP 429/5xx, or a success body without text. Deterministic
    /// rejections (4xx), timeouts and local errors are final. A repeat can
    /// upload audio the provider already processed — accepted: it costs a
    /// fraction of a cent, and a lost dictation costs far more.
    retryable: bool,
    /// Delay the provider asked for (`Retry-After`, in seconds), if any.
    retry_after: Option<Duration>,
    /// The failure belongs to the shared API key or account (401, 402) or to
    /// this machine, not to the model: the fallback model would fail the same
    /// way, so it is not started.
    affects_every_model: bool,
}

impl UploadError {
    fn retryable(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            retryable: true,
            retry_after: None,
            affects_every_model: false,
        }
    }

    fn fatal(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            retryable: false,
            retry_after: None,
            affects_every_model: false,
        }
    }

    fn shared(message: impl Into<String>) -> Self {
        Self {
            affects_every_model: true,
            ..Self::fatal(message)
        }
    }
}

/// Shared client: connection pooling, no default headers (the key is attached
/// per request so a client can never carry a credential the caller did not pass)
/// and no redirect following (an authenticated upload must not be replayed to
/// another origin).
static CLIENT: LazyLock<Result<reqwest::Client, String>> = LazyLock::new(|| {
    reqwest::Client::builder()
        .connect_timeout(CONNECT_TIMEOUT)
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|e| {
            crate::llm_client::report_reqwest_error(
                "Failed to build the OpenRouter HTTP client",
                &e,
            )
        })
});

fn client() -> Result<&'static reqwest::Client, String> {
    CLIENT.as_ref().map_err(Clone::clone)
}

/// Provider metadata used only to derive the shared attribution/auth headers.
fn provider() -> PostProcessProvider {
    PostProcessProvider {
        id: PROVIDER_ID.to_string(),
        label: "OpenRouter".to_string(),
        base_url: PROVIDER_BASE_URL.to_string(),
        allow_base_url_edit: false,
        models_endpoint: Some("/models".to_string()),
        supports_structured_output: true,
    }
}

/// The language hint to send for the current settings, or `None` for
/// auto-detect. Chinese script variants are not ISO-639-1 codes, so they are
/// reduced to `zh`; the script intent is applied to the output downstream.
pub(crate) fn language_hint(settings: &AppSettings) -> Option<String> {
    let language = settings.selected_language.trim();
    if language.is_empty() || language.eq_ignore_ascii_case("auto") {
        return None;
    }
    Some(crate::managers::model::recognition_language(language).to_string())
}

/// Fetch every speech-to-text model OpenRouter currently offers.
///
/// The listing is public, so no API key is sent. A malformed envelope is an
/// error; a well-formed empty list is a valid answer (no STT models offered).
pub(crate) async fn fetch_models() -> Result<Vec<String>, String> {
    fetch_models_from(MODELS_URL, DISCOVERY_TIMEOUT).await
}

async fn fetch_models_from(url: &str, timeout: Duration) -> Result<Vec<String>, String> {
    let client = client()?;
    let headers = crate::llm_client::build_headers(&provider(), "")?;
    let deadline = tokio::time::Instant::now() + timeout;

    // Discovery is not retried: the ui has an explicit Refresh action, and a
    // stale list is never worse than a delayed one.
    let body = exchange(
        "Failed to fetch the OpenRouter model list",
        "model list",
        client.get(url).headers(headers),
        deadline,
    )
    .await
    .map_err(|error| error.message)?;

    let parsed: Value = serde_json::from_slice(&body)
        .map_err(|_| "OpenRouter returned a malformed model list".to_string())?;
    parse_models(&parsed)
}

/// Run one HTTP exchange — send, status check and body read — under a shared
/// deadline.
///
/// The deadline covers the whole exchange, so a slow response cannot take twice
/// the configured time. Each failure is classified under the retry policy.
async fn exchange(
    context: &str,
    label: &str,
    request: reqwest::RequestBuilder,
    deadline: tokio::time::Instant,
) -> Result<Vec<u8>, UploadError> {
    let response = match tokio::time::timeout_at(deadline, request.send()).await {
        Ok(Ok(response)) => response,
        // No response arrived, so no transcript did either: retry.
        Ok(Err(error)) => {
            return Err(UploadError::retryable(
                crate::llm_client::report_reqwest_error(context, &error),
            ));
        }
        // The shared deadline is spent, so there is nothing left to retry with.
        Err(_) => {
            return Err(UploadError::fatal(format!("{} ({})", TIMED_OUT, label)));
        }
    };

    let status = response.status();
    if !status.is_success() {
        return Err(status_error(label, status, response.headers()));
    }

    // A body that fails to arrive yields no transcript either: retry.
    match tokio::time::timeout_at(deadline, response.bytes()).await {
        Ok(Ok(bytes)) => Ok(bytes.to_vec()),
        Ok(Err(error)) => Err(UploadError::retryable(
            crate::llm_client::report_reqwest_error(
                "Failed to read the OpenRouter response",
                &error,
            ),
        )),
        Err(_) => Err(UploadError::fatal(format!(
            "{} ({} response)",
            TIMED_OUT, label
        ))),
    }
}

/// Keep only entries that are speech-to-text capable: audio in, transcription
/// out. Chat models that merely mention audio are not transcription models.
fn parse_models(parsed: &Value) -> Result<Vec<String>, String> {
    let data = parsed
        .get("data")
        .and_then(Value::as_array)
        .ok_or_else(|| "OpenRouter model list response has no data array".to_string())?;

    let mut ids: Vec<String> = Vec::new();
    for entry in data {
        if !lists_modality(entry, "input_modalities", "audio")
            || !lists_modality(entry, "output_modalities", "transcription")
        {
            continue;
        }
        if let Some(id) = entry
            .get("id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|id| !id.is_empty())
        {
            ids.push(id.to_string());
        }
    }

    ids.sort_by(|a, b| {
        a.to_lowercase()
            .cmp(&b.to_lowercase())
            .then_with(|| a.cmp(b))
    });
    ids.dedup();
    Ok(ids)
}

fn lists_modality(entry: &Value, key: &str, modality: &str) -> bool {
    entry
        .get("architecture")
        .and_then(|architecture| architecture.get(key))
        .and_then(Value::as_array)
        .is_some_and(|modalities| {
            modalities
                .iter()
                .any(|value| value.as_str() == Some(modality))
        })
}

/// Transcribe recorded samples through OpenRouter.
///
/// `samples` are 16 kHz mono f32 (the app's recording format). Empty audio
/// returns empty text without contacting the network, matching the local
/// engines' "no speech" handling.
pub(crate) async fn transcribe(
    samples: Vec<f32>,
    settings: &AppSettings,
) -> anyhow::Result<String> {
    transcribe_to(TRANSCRIPTIONS_URL, samples, settings).await
}

/// [`transcribe`] against an explicit endpoint. Production always passes the
/// fixed constant; tests use a loopback address so the upload path and its retry
/// behaviour are exercised for real (there is no runtime override).
async fn transcribe_to(
    endpoint: &str,
    samples: Vec<f32>,
    settings: &AppSettings,
) -> anyhow::Result<String> {
    transcribe_with_budget(endpoint, samples, settings, TRANSCRIPTION_BUDGET).await
}

/// The configured fallback model, or `None` when it is off: blank, or the same
/// model as the primary (racing a model against itself only doubles the bill).
fn fallback_model(settings: &AppSettings) -> Option<String> {
    let fallback = settings.openrouter_transcription_fallback_model.trim();
    (!fallback.is_empty() && fallback != settings.openrouter_transcription_model.trim())
        .then(|| fallback.to_string())
}

/// How long the primary model may go without a transcript before the fallback
/// starts alongside it, clamped to the supported range (the store can be
/// edited by hand).
fn fallback_after(settings: &AppSettings) -> Duration {
    Duration::from_millis(
        settings
            .openrouter_transcription_fallback_after_ms
            .clamp(FALLBACK_AFTER_MS_MIN, FALLBACK_AFTER_MS_MAX),
    )
}

/// Transcribe through the selected model, handing off to the fallback model
/// when one is configured and the primary is failing or slow.
///
/// Both models share one network deadline, and each runs the silent retry
/// policy of [`upload`] on its own. The hand-off rules live in
/// [`race_with_fallback`]. Validation, audio encoding and the empty-audio
/// shortcut happen once, before either model is contacted.
async fn transcribe_with_budget(
    endpoint: &str,
    samples: Vec<f32>,
    settings: &AppSettings,
    budget: Duration,
) -> anyhow::Result<String> {
    let model = settings.openrouter_transcription_model.trim().to_string();
    if model.is_empty() {
        anyhow::bail!("No OpenRouter transcription model is selected");
    }

    let api_key = settings
        .post_process_api_keys
        .get(PROVIDER_ID)
        .cloned()
        .unwrap_or_default();
    if api_key.trim().is_empty() {
        anyhow::bail!("OpenRouter transcription needs an API key");
    }

    if samples.is_empty() {
        return Ok(String::new());
    }

    let language = language_hint(settings);
    let sample_count = samples.len();
    let fallback = fallback_model(settings);

    // Encoding, base64 and the JSON bodies are pure CPU work; keep them off the
    // async worker so a long recording cannot stall other tasks. The audio is
    // encoded once; the fallback body is built up front so a hand-off does not
    // wait for it.
    let primary_model = model.clone();
    let fallback_for_payload = fallback.clone();
    let (payload, fallback_payload) = tauri::async_runtime::spawn_blocking(move || {
        let audio = encode_audio(&samples)?;
        let primary = build_payload(&audio, &primary_model, language.as_deref())?;
        let fallback = fallback_for_payload
            .map(|model| build_payload(&audio, &model, language.as_deref()))
            .transpose()?;
        Ok::<_, String>((primary, fallback))
    })
    .await
    .map_err(|e| anyhow::anyhow!("Audio encoding task failed: {e}"))?
    .map_err(anyhow::Error::msg)?;

    debug!(
        "Uploading {} samples ({} bytes encoded) to OpenRouter for transcription",
        sample_count,
        payload.len()
    );

    let deadline = tokio::time::Instant::now() + budget;
    let primary = upload(endpoint, &api_key, &model, payload, deadline);
    let (Some(fallback), Some(fallback_payload)) = (fallback, fallback_payload) else {
        return primary
            .await
            .map_err(|error| anyhow::anyhow!(error.message));
    };

    race_with_fallback(
        primary,
        || upload(endpoint, &api_key, &fallback, fallback_payload, deadline),
        fallback_after(settings),
        &model,
        &fallback,
    )
    .await
    .map_err(anyhow::Error::msg)
}

/// Run the primary upload, starting the fallback when it qualifies, and return
/// the first transcript.
///
/// The fallback starts:
/// - after `after` without a transcript from the primary — counted from the
///   start of the upload and including the primary's own retries, so a model
///   that answers within normal latency (or recovers on a quick retry) never
///   triggers it; or
/// - at once, when the primary fails before then for a reason tied to the model
///   or its provider (no response, 429/5xx, 403/404/413, a body without text).
///
/// It never starts for an empty transcript (a valid "no speech" answer), nor
/// for a key or credit rejection, which the fallback would get as well.
///
/// A slow primary is not abandoned: once the fallback starts, both run and the
/// first transcript wins, so a primary that answers a moment later still
/// counts. The other upload is dropped, which aborts its request (the provider
/// may still bill it). Only when both fail does an error surface, naming both.
async fn race_with_fallback<P, F, Q>(
    primary: P,
    start_fallback: F,
    after: Duration,
    primary_model: &str,
    fallback_model: &str,
) -> Result<String, String>
where
    P: Future<Output = Result<String, UploadError>>,
    F: FnOnce() -> Q,
    Q: Future<Output = Result<String, UploadError>>,
{
    tokio::pin!(primary);
    let early_failure = tokio::select! {
        result = &mut primary => match result {
            Ok(text) => return Ok(text),
            Err(error) if error.affects_every_model => return Err(error.message),
            Err(error) => {
                warn!(
                    "OpenRouter model '{}' failed ({}); handing off to fallback '{}'",
                    primary_model, error.message, fallback_model
                );
                Some(error)
            }
        },
        () = tokio::time::sleep(after) => {
            warn!(
                "OpenRouter model '{}' has not answered after {:?}; starting fallback '{}' alongside it",
                primary_model, after, fallback_model
            );
            None
        }
    };

    let fallback = start_fallback();
    tokio::pin!(fallback);
    let both_failed = |primary: UploadError, fallback: UploadError| {
        format!(
            "{} The fallback model ({}) also failed: {}",
            sentence(&primary.message),
            fallback_model,
            fallback.message
        )
    };

    if let Some(primary_error) = early_failure {
        let text = fallback
            .await
            .map_err(|fallback_error| both_failed(primary_error, fallback_error))?;
        info!("Fallback model '{}' answered", fallback_model);
        return Ok(text);
    }

    tokio::select! {
        result = &mut primary => match result {
            Ok(text) => {
                info!("OpenRouter model '{}' answered before the fallback", primary_model);
                Ok(text)
            }
            Err(primary_error) => {
                let text = fallback
                    .await
                    .map_err(|fallback_error| both_failed(primary_error, fallback_error))?;
                info!("Fallback model '{}' answered", fallback_model);
                Ok(text)
            }
        },
        result = &mut fallback => match result {
            Ok(text) => {
                info!("Fallback model '{}' answered first", fallback_model);
                Ok(text)
            }
            Err(fallback_error) => primary
                .await
                .map_err(|primary_error| both_failed(primary_error, fallback_error)),
        },
    }
}

/// `message` ending in a full stop, so a second sentence can follow it.
fn sentence(message: &str) -> String {
    let message = message.trim_end();
    if message.ends_with(['.', '!', '?']) {
        message.to_string()
    } else {
        format!("{message}.")
    }
}

/// Upload one model's request, silently retrying up to three times when no
/// transcript came back.
///
/// A failed attempt — no response, HTTP 429 or 5xx, or a success body without
/// text — is repeated automatically (see [`retry_delay`]); the caller only sees
/// a slightly longer "transcribing" phase, with no toast and no history entry.
/// Deterministic rejections (bad key, credits, model, size), timeouts, and an
/// empty transcript (a 200 with `"text": ""` is a valid "no speech" answer) are
/// final. A retry can upload audio the provider already processed; this is not
/// an exactly-once or billing guarantee. Only once the retries (and any
/// fallback) are used up does the error surface: the recording is preserved
/// and History offers a manual retry.
async fn upload(
    endpoint: &str,
    api_key: &str,
    model: &str,
    payload: Vec<u8>,
    deadline: tokio::time::Instant,
) -> Result<String, UploadError> {
    let mut attempt = 1;
    let mut waited = Duration::ZERO;
    loop {
        match transcribe_attempt(endpoint, api_key, payload.clone(), deadline).await {
            Ok(text) => {
                if attempt > 1 {
                    info!(
                        "OpenRouter transcription with '{}' succeeded on attempt {}",
                        model, attempt
                    );
                }
                return Ok(text);
            }
            Err(error) => {
                let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
                let Some(wait) = retry_delay(&error, attempt, waited, remaining) else {
                    return Err(error);
                };
                warn!(
                    "OpenRouter transcription with '{}', attempt {} of {} failed ({}); retrying in {:?}",
                    model, attempt, MAX_TRANSCRIPTION_ATTEMPTS, error.message, wait
                );
                tokio::time::sleep(wait).await;
                waited += wait;
                attempt += 1;
            }
        }
    }
}

/// How long to wait before the next attempt, or `None` when the error must
/// surface instead: not retryable, retries used up, the wait (the larger of the
/// backoff and the provider's `Retry-After`) would push the total past
/// [`RETRY_WINDOW`], or it would consume the rest of the network budget and
/// leave no time for the request itself.
fn retry_delay(
    error: &UploadError,
    attempt: usize,
    waited: Duration,
    remaining: Duration,
) -> Option<Duration> {
    if !error.retryable || attempt >= MAX_TRANSCRIPTION_ATTEMPTS {
        return None;
    }
    let wait = error
        .retry_after
        .unwrap_or_default()
        .max(RETRY_BACKOFF[attempt - 1]);
    (waited + wait <= RETRY_WINDOW && wait < remaining).then_some(wait)
}

/// One upload attempt; the retry policy lives in [`upload`].
async fn transcribe_attempt(
    url: &str,
    api_key: &str,
    payload: Vec<u8>,
    deadline: tokio::time::Instant,
) -> Result<String, UploadError> {
    // Local failures: a fallback request would hit them too.
    let client = client().map_err(UploadError::shared)?;
    let headers =
        crate::llm_client::build_headers(&provider(), api_key).map_err(UploadError::shared)?;

    let body = exchange(
        "OpenRouter transcription request failed",
        "transcription",
        client.post(url).headers(headers).body(payload),
        deadline,
    )
    .await?;

    // Without a usable body there is no transcript: retry.
    let parsed: Value = serde_json::from_slice(&body).map_err(|_| {
        UploadError::retryable("OpenRouter returned a malformed transcription response")
    })?;

    parsed
        .get("text")
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| {
            UploadError::retryable("OpenRouter transcription response contained no text")
        })
}

/// The recording as base64 16 kHz mono WAV, encoded once per transcription and
/// shared by the primary and fallback request bodies.
fn encode_audio(samples: &[f32]) -> Result<String, String> {
    use base64::Engine as _;

    let wav = crate::audio_toolkit::encode_wav(samples)
        .map_err(|e| format!("Failed to encode the recording as WAV: {e}"))?;
    Ok(base64::engine::general_purpose::STANDARD.encode(&wav))
}

fn build_payload(audio: &str, model: &str, language: Option<&str>) -> Result<Vec<u8>, String> {
    let mut body = json!({
        "model": model,
        "input_audio": {
            "data": audio,
            "format": "wav",
        },
        "response_format": "json",
    });
    if let Some(language) = language {
        body["language"] = Value::String(language.to_string());
    }

    serde_json::to_vec(&body).map_err(|e| format!("Failed to serialize the request: {e}"))
}

/// Single-attempt transport, used by tests to observe one exchange at a time.
/// Production goes through [`transcribe_attempt`] via [`upload`]'s retry loop.
#[cfg(test)]
async fn transcribe_request(
    url: &str,
    api_key: &str,
    payload: Vec<u8>,
    timeout: Duration,
) -> Result<String, String> {
    transcribe_attempt(url, api_key, payload, tokio::time::Instant::now() + timeout)
        .await
        .map_err(|error| error.message)
}

const TIMED_OUT: &str = "OpenRouter request timed out";

/// Map a non-2xx status to an actionable message. The response body is never
/// included: it can echo request data and would leak into logs and toasts.
///
/// HTTP 429 and 5xx returned no transcript for reasons outside the request, so
/// they are retried, and carry the provider's `Retry-After` when it sent one.
/// Every other 4xx rejects the request itself and would fail the same way
/// again. 401 and 402 reject the shared key or account, so they also rule out
/// the fallback model; other 4xx are specific to the model and do not.
fn status_error(
    context: &str,
    status: reqwest::StatusCode,
    headers: &reqwest::header::HeaderMap,
) -> UploadError {
    let message = match status.as_u16() {
        401 => {
            "OpenRouter rejected the API key (401). Re-enter it in Settings → Models.".to_string()
        }
        402 => "OpenRouter has insufficient credits for this request (402).".to_string(),
        403 => "OpenRouter denied access to this model (403).".to_string(),
        404 => "This transcription model is unavailable on OpenRouter (404). Pick another model."
            .to_string(),
        413 => "The recording is too large for OpenRouter (413).".to_string(),
        429 => "OpenRouter rate-limited the request (429). Try again in a moment.".to_string(),
        _ => format!("{context} failed with status {status}"),
    };

    if status == reqwest::StatusCode::TOO_MANY_REQUESTS || status.is_server_error() {
        let mut error = UploadError::retryable(message);
        error.retry_after = parse_retry_after(headers);
        error
    } else if matches!(status.as_u16(), 401 | 402) {
        UploadError::shared(message)
    } else {
        UploadError::fatal(message)
    }
}

/// `Retry-After` as delta-seconds, the form OpenRouter sends. The HTTP-date
/// form and anything unparsable are ignored, which leaves the backoff floor.
fn parse_retry_after(headers: &reqwest::header::HeaderMap) -> Option<Duration> {
    headers
        .get(reqwest::header::RETRY_AFTER)?
        .to_str()
        .ok()?
        .trim()
        .parse::<u64>()
        .ok()
        .map(Duration::from_secs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::managers::transcription::{
        post_process_transcription_text, resolve_output_language_evidence,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    fn settings_for(provider: crate::settings::TranscriptionProvider) -> AppSettings {
        AppSettings {
            transcription_provider: provider,
            openrouter_transcription_model: "openai/whisper-large-v3".to_string(),
            ..Default::default()
        }
    }

    fn settings_with_key(key: &str) -> AppSettings {
        let mut settings = settings_for(crate::settings::TranscriptionProvider::OpenRouter);
        settings
            .post_process_api_keys
            .insert(PROVIDER_ID.to_string(), key.to_string());
        settings
    }

    fn catalog(entries: Value) -> Value {
        json!({ "data": entries })
    }

    fn stt_entry(id: &str) -> Value {
        json!({
            "id": id,
            "architecture": {
                "input_modalities": ["audio"],
                "output_modalities": ["transcription"]
            }
        })
    }

    #[test]
    fn openrouter_stt_catalog_keeps_only_transcription_models() {
        let parsed = catalog(json!([
            stt_entry("openai/whisper-large-v3"),
            // Chat model that accepts audio but answers with text: not STT.
            json!({
                "id": "some/audio-chat",
                "architecture": {
                    "input_modalities": ["audio", "text"],
                    "output_modalities": ["text"]
                }
            }),
            // Transcription-capable list endpoint without audio input.
            json!({
                "id": "some/text-to-text",
                "architecture": {
                    "input_modalities": ["text"],
                    "output_modalities": ["transcription"]
                }
            }),
            // No architecture block at all.
            json!({ "id": "some/unknown" }),
            json!({ "id": "   " }),
            json!({ "name": "missing id" }),
            stt_entry("nvidia/parakeet-tdt-0.6b-v3"),
        ]));

        let ids = parse_models(&parsed).unwrap();
        assert_eq!(
            ids,
            vec![
                "nvidia/parakeet-tdt-0.6b-v3".to_string(),
                "openai/whisper-large-v3".to_string()
            ]
        );
    }

    #[test]
    fn openrouter_stt_catalog_deduplicates_and_requires_data_array() {
        let duplicated = catalog(json!([
            stt_entry("b/second"),
            stt_entry("a/first"),
            stt_entry("b/second"),
        ]));
        assert_eq!(
            parse_models(&duplicated).unwrap(),
            vec!["a/first".to_string(), "b/second".to_string()]
        );

        assert!(parse_models(&json!({ "error": "nope" })).is_err());
        assert!(parse_models(&json!([stt_entry("a/first")])).is_err());
    }

    #[test]
    fn openrouter_stt_language_hint_maps_script_variants() {
        let hint = |selected: &str| {
            let settings = AppSettings {
                selected_language: selected.to_string(),
                ..Default::default()
            };
            language_hint(&settings)
        };

        assert_eq!(hint("auto"), None);
        assert_eq!(hint("  Auto "), None);
        assert_eq!(hint("zh-Hans"), Some("zh".to_string()));
        assert_eq!(hint("zh-Hant"), Some("zh".to_string()));
        assert_eq!(hint("pt-BR"), Some("pt-BR".to_string()));
    }

    #[tokio::test]
    async fn openrouter_stt_empty_audio_is_not_uploaded() {
        let hits = Arc::new(AtomicUsize::new(0));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let hits_for_server = Arc::clone(&hits);
        tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                hits_for_server.fetch_add(1, Ordering::SeqCst);
                let _ = stream.shutdown().await;
            }
        });

        // The guard lives on the real upload path, so the loopback server is what
        // would see empty audio if it were ever sent.
        let settings = settings_with_key("test-key");
        let text = transcribe_to(
            &format!("http://{address}/audio/transcriptions"),
            Vec::new(),
            &settings,
        )
        .await
        .unwrap();

        assert!(text.is_empty());
        assert_eq!(hits.load(Ordering::SeqCst), 0, "empty audio sent a request");
    }

    #[tokio::test]
    async fn openrouter_stt_upload_sends_pcm16_mono_16k_wav_and_returns_text() {
        let (base_url, received) =
            serve_once("200 OK", r#"{"text":"OpenRouter transcription test."}"#).await;
        let endpoint = format!("{base_url}/audio/transcriptions");

        let samples: Vec<f32> = (0..1600)
            .map(|i| if i % 2 == 0 { 0.5 } else { -0.5 })
            .collect();

        let payload = build_payload(
            &encode_audio(&samples).unwrap(),
            "openai/whisper-large-v3",
            Some("en"),
        )
        .unwrap();
        let text = transcribe_request(&endpoint, "test-key", payload, Duration::from_secs(5))
            .await
            .unwrap();

        assert_eq!(text, "OpenRouter transcription test.");

        let request = received.await.unwrap();
        let (head, body) = split_request(&request);
        let head = String::from_utf8_lossy(head);
        assert!(head.starts_with("POST /audio/transcriptions "));
        assert!(
            head.to_lowercase()
                .contains("authorization: bearer test-key"),
            "the API key was not attached: {head}"
        );

        let json: Value = serde_json::from_slice(body).unwrap();
        assert_eq!(json["model"], "openai/whisper-large-v3");
        assert_eq!(json["response_format"], "json");
        assert_eq!(json["language"], "en");
        assert_eq!(json["input_audio"]["format"], "wav");

        use base64::Engine as _;
        let wav = base64::engine::general_purpose::STANDARD
            .decode(json["input_audio"]["data"].as_str().unwrap())
            .unwrap();
        let mut reader = hound::WavReader::new(std::io::Cursor::new(wav)).unwrap();
        let spec = reader.spec();
        assert_eq!(spec.sample_rate, 16_000);
        assert_eq!(spec.channels, 1);
        assert_eq!(spec.bits_per_sample, 16);
        assert_eq!(spec.sample_format, hound::SampleFormat::Int);

        let decoded: Vec<i16> = reader.samples::<i16>().map(|s| s.unwrap()).collect();
        assert_eq!(decoded.len(), samples.len());
        assert_eq!(decoded[0], (0.5 * i16::MAX as f32) as i16);
        assert_eq!(decoded[1], (-0.5 * i16::MAX as f32) as i16);
    }

    #[tokio::test]
    async fn openrouter_stt_error_status_is_reported_without_response_body() {
        let (base_url, _received) = serve_once(
            "401 Unauthorized",
            r#"{"error":"PRIVATE PROVIDER DETAIL sk-or-secret"}"#,
        )
        .await;

        let error = transcribe_request(
            &format!("{base_url}/audio/transcriptions"),
            "test-key",
            br#"{"model":"m"}"#.to_vec(),
            Duration::from_secs(5),
        )
        .await
        .unwrap_err();

        assert!(error.contains("401"), "unexpected error: {error}");
        assert!(!error.contains("PRIVATE PROVIDER DETAIL"));
        assert!(!error.contains("sk-or-secret"));
    }

    #[tokio::test]
    async fn openrouter_stt_malformed_response_is_rejected() {
        let (base_url, _received) = serve_once("200 OK", r#"{"choices":[]}"#).await;

        let error = transcribe_request(
            &format!("{base_url}/audio/transcriptions"),
            "test-key",
            br#"{"model":"m"}"#.to_vec(),
            Duration::from_secs(5),
        )
        .await
        .unwrap_err();

        assert!(
            error.contains("no text"),
            "expected a missing-text error, got: {error}"
        );
    }

    #[tokio::test]
    async fn openrouter_stt_stalled_upload_times_out() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        // Accept the connection, read the request, then never answer.
        let stall = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut buffer = [0_u8; 1024];
            let _ = stream.read(&mut buffer).await;
            std::future::pending::<()>().await;
        });

        let error = transcribe_request(
            &format!("http://{address}/audio/transcriptions"),
            "test-key",
            br#"{"model":"m"}"#.to_vec(),
            Duration::from_millis(300),
        )
        .await
        .unwrap_err();

        assert!(error.contains("timed out"), "unexpected error: {error}");
        stall.abort();
    }

    #[tokio::test]
    async fn openrouter_stt_model_list_parses_public_catalog() {
        let (base_url, _received) = serve_once(
            "200 OK",
            r#"{"data":[
                {"id":"openai/whisper-large-v3","architecture":{"input_modalities":["audio"],"output_modalities":["transcription"]}},
                {"id":"acme/chat","architecture":{"input_modalities":["audio","text"],"output_modalities":["text"]}}
            ]}"#,
        )
        .await;

        let ids = fetch_models_from(&base_url, Duration::from_secs(5))
            .await
            .unwrap();

        assert_eq!(ids, vec!["openai/whisper-large-v3".to_string()]);
    }

    #[tokio::test]
    async fn openrouter_stt_upload_is_cleaned_up_like_local_output() {
        let (base_url, received) = serve_once(
            "200 OK",
            r#"{"text":"  um openrouter transcription test.  "}"#,
        )
        .await;

        let mut settings = settings_with_key("test-key");
        // Custom words and filler removal are configured, so the finished
        // transcript must come out with the same cleanup a local model's output
        // gets — this is the exact sequence the transcription dispatcher runs.
        settings.custom_words = vec!["OpenRouter".to_string()];
        settings.filler_word_removal_enabled = true;
        settings.selected_language = "en".to_string();

        let payload = build_payload(
            &encode_audio(&[0.25_f32; 800]).unwrap(),
            &settings.openrouter_transcription_model,
            language_hint(&settings).as_deref(),
        )
        .unwrap();
        let raw = transcribe_request(
            &format!("{base_url}/audio/transcriptions"),
            "test-key",
            payload,
            Duration::from_secs(5),
        )
        .await
        .unwrap();

        let hint = language_hint(&settings);
        let evidence = resolve_output_language_evidence(&settings, hint.as_deref(), &[], false);
        let cleaned = post_process_transcription_text(raw, &settings, false, &evidence, &[]);

        // Filler removed, custom word restored to its configured spelling,
        // surrounding whitespace normalized.
        assert_eq!(cleaned, "OpenRouter transcription test.");
        let request = received.await.unwrap();
        assert!(split_request(&request).1.starts_with(b"{"));
    }

    #[tokio::test]
    async fn openrouter_stt_cancelled_upload_produces_no_late_result() {
        // A stalled upload that is abandoned (what cancelling does: the app drops
        // the in-flight future) must not yield text afterwards, and must leave
        // the client usable for the next request.
        let stalled = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let stalled_address = stalled.local_addr().unwrap();
        let stall = tokio::spawn(async move {
            let (mut stream, _) = stalled.accept().await.unwrap();
            let mut buffer = [0_u8; 1024];
            let _ = stream.read(&mut buffer).await;
            std::future::pending::<()>().await;
        });

        let cancelled = tokio::time::timeout(
            Duration::from_millis(150),
            transcribe_request(
                &format!("http://{stalled_address}/audio/transcriptions"),
                "test-key",
                build_payload(&encode_audio(&[0.1_f32; 160]).unwrap(), "m", None).unwrap(),
                Duration::from_secs(30),
            ),
        )
        .await;
        assert!(cancelled.is_err(), "the stalled upload should not complete");

        // The next request still works: no cancelled state is carried over.
        let (base_url, _received) = serve_once("200 OK", r#"{"text":"second"}"#).await;
        let text = transcribe_request(
            &format!("{base_url}/audio/transcriptions"),
            "test-key",
            build_payload(&encode_audio(&[0.1_f32; 160]).unwrap(), "m", None).unwrap(),
            Duration::from_secs(5),
        )
        .await
        .unwrap();

        assert_eq!(text, "second");
        stall.abort();
    }

    #[tokio::test]
    async fn openrouter_stt_retries_rate_limit_then_succeeds() {
        let (endpoint, hits) = serve_sequence(vec![
            ("429 Too Many Requests", r#"{"error":"rate limited"}"#),
            ("200 OK", r#"{"text":"recovered"}"#),
        ])
        .await;

        let settings = settings_with_key("test-key");
        let text = transcribe_with_budget(
            &endpoint,
            vec![0.1_f32; 800],
            &settings,
            Duration::from_secs(10),
        )
        .await
        .unwrap();

        assert_eq!(text, "recovered");
        assert_eq!(hits.load(Ordering::SeqCst), 2, "expected one retry");
    }

    #[tokio::test]
    async fn openrouter_stt_rate_limit_waits_for_retry_after() {
        // The provider said when it will accept the upload again. Retrying
        // sooner only burns an attempt on a request it has already said it
        // will refuse.
        let (endpoint, hits) = serve_sequence(vec![
            (
                "429 Too Many Requests\r\nRetry-After: 1",
                r#"{"error":"rate limited"}"#,
            ),
            ("200 OK", r#"{"text":"recovered"}"#),
        ])
        .await;

        let started = tokio::time::Instant::now();
        let text = transcribe_with_budget(
            &endpoint,
            vec![0.1_f32; 800],
            &settings_with_key("test-key"),
            Duration::from_secs(10),
        )
        .await
        .unwrap();

        assert_eq!(text, "recovered");
        assert_eq!(hits.load(Ordering::SeqCst), 2);
        assert!(
            started.elapsed() >= Duration::from_secs(1),
            "retried before Retry-After elapsed: {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn openrouter_stt_retry_delay_policy() {
        let failure = |asked: Option<u64>| UploadError {
            retry_after: asked.map(Duration::from_secs),
            ..UploadError::retryable("")
        };
        let ms = Duration::from_millis;
        let secs = Duration::from_secs;
        let plenty = secs(60);
        let none = Duration::ZERO;

        // Without a hint the backoff schedule applies, one step per retry.
        assert_eq!(retry_delay(&failure(None), 1, none, plenty), Some(ms(300)));
        assert_eq!(
            retry_delay(&failure(None), 2, ms(300), plenty),
            Some(ms(600))
        );
        assert_eq!(
            retry_delay(&failure(None), 3, ms(900), plenty),
            Some(ms(900))
        );

        // Retry-After raises the wait but never lowers it.
        assert_eq!(
            retry_delay(&failure(Some(1)), 1, none, plenty),
            Some(secs(1))
        );

        // Waits never total more than the two-second window: a second 1 s hint
        // still fits (1 + 1), a third does not, and a hint longer than the
        // window ends the retries at once.
        assert_eq!(
            retry_delay(&failure(Some(1)), 2, secs(1), plenty),
            Some(secs(1))
        );
        assert_eq!(retry_delay(&failure(Some(1)), 3, secs(2), plenty), None);
        assert_eq!(
            retry_delay(&failure(Some(2)), 1, none, plenty),
            Some(secs(2))
        );
        assert_eq!(retry_delay(&failure(Some(3)), 1, none, plenty), None);

        // Three retries, so the fourth failure surfaces.
        assert!(retry_delay(
            &failure(None),
            MAX_TRANSCRIPTION_ATTEMPTS - 1,
            ms(900),
            plenty
        )
        .is_some());
        assert!(
            retry_delay(&failure(None), MAX_TRANSCRIPTION_ATTEMPTS, ms(1800), plenty).is_none()
        );

        // A wait that would eat the rest of the network budget leaves no time
        // to send.
        assert_eq!(retry_delay(&failure(None), 1, none, ms(300)), None);

        assert_eq!(
            retry_delay(&UploadError::fatal("rejected"), 1, none, plenty),
            None
        );
    }

    #[test]
    fn openrouter_stt_retry_after_accepts_only_delta_seconds() {
        let parse = |value: &str| {
            let mut headers = reqwest::header::HeaderMap::new();
            headers.insert(
                reqwest::header::RETRY_AFTER,
                value.parse::<reqwest::header::HeaderValue>().unwrap(),
            );
            parse_retry_after(&headers)
        };

        assert_eq!(parse(" 2 "), Some(Duration::from_secs(2)));
        assert_eq!(parse("Wed, 21 Oct 2026 07:28:00 GMT"), None);
        assert_eq!(parse("-1"), None);
        assert_eq!(parse_retry_after(&reqwest::header::HeaderMap::new()), None);
    }

    #[tokio::test]
    async fn openrouter_stt_server_error_is_retried_until_text_arrives() {
        let (endpoint, hits) = serve_sequence(vec![
            (
                "503 Service Unavailable",
                r#"{"error":"PRIVATE PROVIDER DETAIL"}"#,
            ),
            ("200 OK", r#"{"text":"recovered"}"#),
        ])
        .await;

        let text = transcribe_with_budget(
            &endpoint,
            vec![0.1_f32; 800],
            &settings_with_key("test-key"),
            Duration::from_secs(5),
        )
        .await
        .unwrap();

        assert_eq!(text, "recovered");
        assert_eq!(hits.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn openrouter_stt_retries_are_capped_and_stay_within_the_window() {
        // Never answers with text: exactly the first upload plus three retries,
        // then the last error surfaces, all inside the two-second window.
        let (endpoint, hits) =
            serve_sequence(vec![
                ("429 Too Many Requests", r#"{"error":"rate limited"}"#);
                MAX_TRANSCRIPTION_ATTEMPTS + 1
            ])
            .await;

        let started = tokio::time::Instant::now();
        let error = transcribe_with_budget(
            &endpoint,
            vec![0.1_f32; 800],
            &settings_with_key("test-key"),
            Duration::from_secs(30),
        )
        .await
        .unwrap_err();

        assert!(error.to_string().contains("429"), "got: {error}");
        assert_eq!(hits.load(Ordering::SeqCst), MAX_TRANSCRIPTION_ATTEMPTS);
        assert!(
            started.elapsed() < RETRY_WINDOW + Duration::from_secs(1),
            "retries ran past the window: {:?}",
            started.elapsed()
        );
    }

    #[tokio::test]
    async fn openrouter_stt_client_errors_are_not_retried() {
        // A rejected upload (bad key) must never be repeated: it would upload the
        // recording again for the same outcome.
        let (endpoint, hits) =
            serve_sequence(vec![("401 Unauthorized", r#"{"error":"invalid key"}"#)]).await;

        let settings = settings_with_key("test-key");
        let error = transcribe_with_budget(
            &endpoint,
            vec![0.1_f32; 800],
            &settings,
            Duration::from_secs(3),
        )
        .await
        .unwrap_err();

        assert!(error.to_string().contains("401"), "got: {error}");
        assert_eq!(hits.load(Ordering::SeqCst), 1, "upload was repeated");
    }

    #[tokio::test]
    async fn openrouter_stt_dropped_response_is_retried() {
        // The connection closes after the upload went out and no answer comes
        // back: no transcript arrived, so the upload is repeated.
        let hits = Arc::new(AtomicUsize::new(0));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let hits_for_server = Arc::clone(&hits);
        tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let nth = hits_for_server.fetch_add(1, Ordering::SeqCst) + 1;
                if nth == 1 {
                    // Drain the whole request (headers + body) before closing
                    // without answering, so the client's failure is "no
                    // response" rather than "the request could not be sent".
                    let mut buffer = [0_u8; 4096];
                    while let Ok(Ok(read)) =
                        tokio::time::timeout(Duration::from_millis(50), stream.read(&mut buffer))
                            .await
                    {
                        if read == 0 {
                            break;
                        }
                    }
                    let _ = stream.shutdown().await;
                } else {
                    let _ = read_request(&mut stream).await;
                    let body = r#"{"text":"recovered"}"#;
                    let response = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = stream.write_all(response.as_bytes()).await;
                    let _ = stream.flush().await;
                }
            }
        });

        let text = transcribe_with_budget(
            &format!("http://{address}/audio/transcriptions"),
            vec![0.1_f32; 800],
            &settings_with_key("test-key"),
            Duration::from_secs(5),
        )
        .await
        .unwrap();

        assert_eq!(text, "recovered");
        assert_eq!(hits.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn openrouter_stt_response_without_text_is_retried() {
        let (endpoint, hits) = serve_sequence(vec![
            ("200 OK", r#"{"choices":[]}"#),
            ("200 OK", r#"{"text":"recovered"}"#),
        ])
        .await;

        let text = transcribe_with_budget(
            &endpoint,
            vec![0.1_f32; 800],
            &settings_with_key("test-key"),
            Duration::from_secs(5),
        )
        .await
        .unwrap();

        assert_eq!(text, "recovered");
        assert_eq!(hits.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn openrouter_stt_empty_transcript_is_a_final_answer() {
        // `"text": ""` is the provider saying "no speech"; repeating the upload
        // cannot change that, so it is returned as-is.
        let (endpoint, hits) = serve_sequence(vec![
            ("200 OK", r#"{"text":""}"#),
            ("200 OK", r#"{"text":"unexpected"}"#),
        ])
        .await;

        let text = transcribe_with_budget(
            &endpoint,
            vec![0.1_f32; 800],
            &settings_with_key("test-key"),
            Duration::from_secs(5),
        )
        .await
        .unwrap();

        assert_eq!(text, "");
        assert_eq!(hits.load(Ordering::SeqCst), 1, "upload was repeated");
    }

    const PRIMARY: &str = "primary/model";
    const FALLBACK: &str = "fallback/model";

    fn settings_with_fallback(after_ms: u64) -> AppSettings {
        let mut settings = settings_with_key("test-key");
        settings.openrouter_transcription_model = PRIMARY.to_string();
        settings.openrouter_transcription_fallback_model = FALLBACK.to_string();
        settings.openrouter_transcription_fallback_after_ms = after_ms;
        settings
    }

    /// How one model's requests are answered by [`serve_models`]: after
    /// `delay` (`None` = never), with this status and body.
    #[derive(Clone, Copy)]
    struct Reply {
        delay: Option<Duration>,
        status: &'static str,
        body: &'static str,
    }

    fn reply(delay_ms: u64, status: &'static str, body: &'static str) -> Reply {
        Reply {
            delay: Some(Duration::from_millis(delay_ms)),
            status,
            body,
        }
    }

    fn stall() -> Reply {
        Reply {
            delay: None,
            status: "",
            body: "",
        }
    }

    /// Answer every request by the `model` in its JSON body, concurrently, so a
    /// primary and a fallback upload can be in flight at once. Returns the
    /// endpoint and per-model request counters.
    async fn serve_models(
        primary: Reply,
        fallback: Reply,
    ) -> (String, Arc<AtomicUsize>, Arc<AtomicUsize>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let primary_hits = Arc::new(AtomicUsize::new(0));
        let fallback_hits = Arc::new(AtomicUsize::new(0));
        let (primary_count, fallback_count) =
            (Arc::clone(&primary_hits), Arc::clone(&fallback_hits));

        tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let (primary_count, fallback_count) =
                    (Arc::clone(&primary_count), Arc::clone(&fallback_count));
                tokio::spawn(async move {
                    let request = read_request(&mut stream).await;
                    let body: Value =
                        serde_json::from_slice(split_request(&request).1).unwrap_or(Value::Null);
                    let reply = if body["model"] == FALLBACK {
                        fallback_count.fetch_add(1, Ordering::SeqCst);
                        fallback
                    } else {
                        primary_count.fetch_add(1, Ordering::SeqCst);
                        primary
                    };
                    let Some(delay) = reply.delay else {
                        std::future::pending::<()>().await;
                        return;
                    };
                    tokio::time::sleep(delay).await;
                    let response = format!(
                        "HTTP/1.1 {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        reply.status,
                        reply.body.len(),
                        reply.body
                    );
                    let _ = stream.write_all(response.as_bytes()).await;
                    let _ = stream.flush().await;
                });
            }
        });

        (
            format!("http://{address}/audio/transcriptions"),
            primary_hits,
            fallback_hits,
        )
    }

    async fn transcribe_with_fallback(endpoint: &str, after_ms: u64) -> anyhow::Result<String> {
        transcribe_with_budget(
            endpoint,
            vec![0.1_f32; 800],
            &settings_with_fallback(after_ms),
            Duration::from_secs(10),
        )
        .await
    }

    #[test]
    fn openrouter_stt_fallback_is_off_when_blank_or_same_as_primary() {
        let mut settings = settings_with_fallback(4_000);
        assert_eq!(fallback_model(&settings), Some(FALLBACK.to_string()));

        settings.openrouter_transcription_fallback_model = "  ".to_string();
        assert_eq!(fallback_model(&settings), None);

        settings.openrouter_transcription_fallback_model = format!(" {PRIMARY} ");
        assert_eq!(fallback_model(&settings), None);

        // A hand-edited store cannot push the hand-off outside the range.
        settings.openrouter_transcription_fallback_after_ms = 0;
        assert_eq!(
            fallback_after(&settings),
            Duration::from_millis(FALLBACK_AFTER_MS_MIN)
        );
        settings.openrouter_transcription_fallback_after_ms = u64::MAX;
        assert_eq!(
            fallback_after(&settings),
            Duration::from_millis(FALLBACK_AFTER_MS_MAX)
        );
    }

    #[tokio::test]
    async fn openrouter_stt_stalled_primary_hands_off_after_the_delay() {
        let (endpoint, primary_hits, fallback_hits) =
            serve_models(stall(), reply(0, "200 OK", r#"{"text":"from fallback"}"#)).await;

        let started = tokio::time::Instant::now();
        let text = transcribe_with_fallback(&endpoint, 1_000).await.unwrap();

        assert_eq!(text, "from fallback");
        assert_eq!(primary_hits.load(Ordering::SeqCst), 1);
        assert_eq!(fallback_hits.load(Ordering::SeqCst), 1);
        let elapsed = started.elapsed();
        assert!(
            elapsed >= Duration::from_secs(1) && elapsed < Duration::from_secs(3),
            "hand-off did not happen at the configured delay: {elapsed:?}"
        );
    }

    #[tokio::test]
    async fn openrouter_stt_prompt_primary_never_starts_the_fallback() {
        let (endpoint, _primary_hits, fallback_hits) = serve_models(
            reply(100, "200 OK", r#"{"text":"from primary"}"#),
            reply(0, "200 OK", r#"{"text":"from fallback"}"#),
        )
        .await;

        let text = transcribe_with_fallback(&endpoint, 1_000).await.unwrap();

        assert_eq!(text, "from primary");
        assert_eq!(fallback_hits.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn openrouter_stt_slow_primary_still_wins_when_it_answers_first() {
        // The hand-off starts the fallback alongside the primary instead of
        // abandoning it: a primary that answers just after the delay is used.
        let (endpoint, _primary_hits, fallback_hits) = serve_models(
            reply(1_400, "200 OK", r#"{"text":"from primary"}"#),
            reply(3_000, "200 OK", r#"{"text":"from fallback"}"#),
        )
        .await;

        let text = transcribe_with_fallback(&endpoint, 1_000).await.unwrap();

        assert_eq!(text, "from primary");
        assert_eq!(fallback_hits.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn openrouter_stt_model_failure_hands_off_without_waiting() {
        let (endpoint, _primary_hits, fallback_hits) = serve_models(
            reply(0, "404 Not Found", r#"{"error":"no such model"}"#),
            reply(0, "200 OK", r#"{"text":"from fallback"}"#),
        )
        .await;

        let started = tokio::time::Instant::now();
        let text = transcribe_with_fallback(&endpoint, 20_000).await.unwrap();

        assert_eq!(text, "from fallback");
        assert_eq!(fallback_hits.load(Ordering::SeqCst), 1);
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "waited for the hand-off delay after a model failure: {:?}",
            started.elapsed()
        );
    }

    #[tokio::test]
    async fn openrouter_stt_key_rejection_does_not_start_the_fallback() {
        // The fallback shares the key and the account; it would be rejected too.
        let (endpoint, _primary_hits, fallback_hits) = serve_models(
            reply(0, "401 Unauthorized", r#"{"error":"bad key"}"#),
            reply(0, "200 OK", r#"{"text":"from fallback"}"#),
        )
        .await;

        let error = transcribe_with_fallback(&endpoint, 20_000)
            .await
            .unwrap_err();

        assert!(error.to_string().contains("401"), "got: {error}");
        assert_eq!(fallback_hits.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn openrouter_stt_empty_transcript_does_not_start_the_fallback() {
        let (endpoint, _primary_hits, fallback_hits) = serve_models(
            reply(0, "200 OK", r#"{"text":""}"#),
            reply(0, "200 OK", r#"{"text":"invented"}"#),
        )
        .await;

        let text = transcribe_with_fallback(&endpoint, 20_000).await.unwrap();

        assert_eq!(text, "");
        assert_eq!(fallback_hits.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn openrouter_stt_failed_fallback_waits_for_the_primary() {
        // The fallback failing first must not end the dictation while the
        // primary can still answer.
        let (endpoint, _primary_hits, _fallback_hits) = serve_models(
            reply(1_800, "200 OK", r#"{"text":"from primary"}"#),
            reply(0, "403 Forbidden", r#"{"error":"denied"}"#),
        )
        .await;

        let text = transcribe_with_fallback(&endpoint, 1_000).await.unwrap();

        assert_eq!(text, "from primary");
    }

    #[tokio::test]
    async fn openrouter_stt_both_failures_are_reported_together() {
        let (endpoint, _primary_hits, fallback_hits) = serve_models(
            reply(0, "404 Not Found", r#"{"error":"gone"}"#),
            reply(0, "403 Forbidden", r#"{"error":"denied"}"#),
        )
        .await;

        let error = transcribe_with_fallback(&endpoint, 20_000)
            .await
            .unwrap_err()
            .to_string();

        assert_eq!(fallback_hits.load(Ordering::SeqCst), 1);
        assert!(error.contains("404"), "primary error missing: {error}");
        assert!(error.contains("403"), "fallback error missing: {error}");
        assert!(error.contains(FALLBACK), "fallback model missing: {error}");
    }

    /// Serve `responses` in order (one request each), counting the requests that
    /// actually arrived.
    async fn serve_sequence(
        responses: Vec<(&'static str, &'static str)>,
    ) -> (String, Arc<AtomicUsize>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let hits = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&hits);

        tokio::spawn(async move {
            for (status, body) in responses {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                counter.fetch_add(1, Ordering::SeqCst);
                let _ = read_request(&mut stream).await;
                let response = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(response.as_bytes()).await;
                let _ = stream.flush().await;
            }
        });

        (format!("http://{address}/audio/transcriptions"), hits)
    }

    /// Accept one HTTP request, capture its raw bytes, and answer with `body`.
    /// Returns the base URL and a receiver for the captured request.
    async fn serve_once(
        status_line: &str,
        body: &str,
    ) -> (String, tokio::sync::oneshot::Receiver<Vec<u8>>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let (tx, rx) = tokio::sync::oneshot::channel();
        let response = format!(
            "HTTP/1.1 {status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );

        tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let request = read_request(&mut stream).await;
            let _ = tx.send(request);
            let _ = stream.write_all(response.as_bytes()).await;
            let _ = stream.flush().await;
        });

        (format!("http://{address}"), rx)
    }

    async fn read_request(stream: &mut tokio::net::TcpStream) -> Vec<u8> {
        let mut raw = Vec::new();
        let mut buffer = [0_u8; 8192];
        let mut body_start = None;

        loop {
            match stream.read(&mut buffer).await {
                Ok(0) | Err(_) => break,
                Ok(read) => raw.extend_from_slice(&buffer[..read]),
            }
            if body_start.is_none() {
                body_start = find(&raw, b"\r\n\r\n").map(|position| position + 4);
            }
            if let Some(start) = body_start {
                let length = content_length(&raw[..start]).unwrap_or(0);
                if raw.len() >= start + length {
                    break;
                }
            }
        }

        raw
    }

    fn split_request(raw: &[u8]) -> (&[u8], &[u8]) {
        match find(raw, b"\r\n\r\n") {
            Some(position) => (&raw[..position], &raw[position + 4..]),
            None => (raw, &[]),
        }
    }

    fn content_length(head: &[u8]) -> Option<usize> {
        let head = String::from_utf8_lossy(head).to_lowercase();
        head.lines()
            .find_map(|line| line.strip_prefix("content-length:")?.trim().parse().ok())
    }

    fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
        haystack
            .windows(needle.len())
            .position(|window| window == needle)
    }
}
