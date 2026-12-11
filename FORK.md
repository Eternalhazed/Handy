# Fork notes — OpenRouter transcription

This [public fork](https://github.com/Eternalhazed/Handy) of
[Handy](https://github.com/cjpais/Handy) adds OpenRouter's hosted speech-to-text as
a second transcription backend, alongside the local models. It is unofficial;
upstream's MIT license and attribution are retained.

It is a fork on purpose: upstream does not accept remote STT providers
([cjpais/Handy#886](https://github.com/cjpais/Handy/pull/886) — "This is a local only
transcription app and it will stay that way"). Do not open upstream PRs for this work.

Everything here lives on the `openrouter-stt` branch. `main` stays a pristine copy of
upstream so merges stay boring.

## What the fork adds

- **Settings**: `transcription_provider` (`local` | `openrouter`) and
  `openrouter_transcription_model`. The local `selected_model` is untouched, so
  switching back restores the previous local choice. No settings-schema bump —
  the new fields are additive.
- **Client** (`src-tauri/src/openrouter_stt.rs`): keyless catalog discovery
  (`GET /api/v1/models?output_modalities=transcription`, filtered to audio→transcription),
  upload to `POST /api/v1/audio/transcriptions` as JSON + base64 16 kHz mono WAV.
  Fixed URLs and a shared 90-second network deadline, starting after audio encoding.
  When an attempt returns no transcript — no response, HTTP 429/5xx, or a success body
  without text — it is silently repeated: three retries at most, waiting the provider's
  `Retry-After` or a 0.3/0.6/0.9 s floor (whichever is longer), with total waiting capped
  at 2 s (a longer `Retry-After` ends the retries). Nothing is surfaced unless the
  retries run out. Other 4xx rejections, deadline timeouts, and an empty transcript
  (`"text": ""`, i.e. no speech) are final. A retry can resend audio the provider
  already processed (accepted; a fraction of a cent) — this is not an exactly-once or
  no-double-billing guarantee, and a manual History retry may do the same.
- **Fallback model** (`openrouter_transcription_fallback_model`, empty = off, and
  `openrouter_transcription_fallback_after_ms`, 1–30 s, default 4 s): a second
  OpenRouter model, picked on the OpenRouter tile. It starts when the selected model
  has returned no transcript after the delay (counted from the upload, including that
  model's own retries), or at once when it fails for a model/provider reason (no
  response, 429/5xx, 403/404/413, a body without text). It never starts for a key or
  credit rejection (401/402, the fallback shares the key), an empty transcript, or a
  cancelled dictation. A slow model is not abandoned: both run and the first
  transcript wins; the other request is dropped (and may still be billed). Both share
  the 90-second deadline; only when both fail does one error name both. 4 s is about
  twice the slowest healthy response measured (0.3–2.2 s over 33 dictations, flat in
  recording length), so a working model almost never triggers it. Picking the fallback
  as the main model swaps the two; the fallback cannot equal the main model. The
  policy lives in `openrouter_stt.rs::race_with_fallback`.
- **Dispatch** (`actions.rs::transcribe_audio`): one async entry point shared by
  dictation, history retry and the headless CLI. The cloud branch never loads the
  local engine; cleanup (custom words, fillers, spoken punctuation, normalization,
  Chinese variant conversion) runs on cloud output exactly as it does locally.
- **Spoken punctuation** (`audio_toolkit/text.rs::apply_spoken_punctuation`, called
  from `post_process_transcription_text` right after filler removal): "exclamation
  mark/point", "question mark", "comma" and "full stop" become `! ? , .`, absorbing
  the space and any stray punctuation the model put around the spoken name. It is
  always on, with no setting, and runs before LLM post-processing, so it applies to
  both hotkeys and every STT backend. "Period", "colon" and "dash" are left out
  because they are everyday words. Upstream rejected built-in replacements for V1
  (cjpais/Handy#455, #2210) and merged a stdin/stdout hook instead (#930), which is
  not documented for Windows.
- **Switching safety**: an operation gate on `TranscriptionManager` serializes
  record → transcribe → output against provider/model changes and history retries.
  A separate short settings lock serializes shared API-key saves with cloud
  activation, preventing that activation from overwriting a concurrent key edit.
  It does not lock an in-flight transcription or make all legacy settings writers
  transactional.
- **UI**: one OpenRouter tile on the Models page (searchable picker over the live
  catalog, shared API key, Use), one row in the footer model switcher, one tray item,
  cloud state in General settings, and onboarding support without any local download.
- `src/bindings.ts` is generated — run a debug build instead of editing it by hand.

## The key is shared with post-processing

The OpenRouter API key is the one already used for post-processing
(`post_process_api_keys.openrouter`). Choosing an STT model never changes the
post-processing provider, model, prompt or enable flag, and vice versa.

## Branch and review workflow

- `origin` remains `https://github.com/cjpais/Handy`; `fork` points at
  `https://github.com/Eternalhazed/Handy`.
- Keep `main` aligned with upstream. Develop and build on `openrouter-stt`.
- [Fork PR #1](https://github.com/Eternalhazed/Handy/pull/1) is the review record.
  Keep it unmerged while `main` is an upstream mirror; releases can target the
  feature branch without merging it.
- Do not publish personal settings, API keys, history, recordings, or portable
  `Data/` directories with an artifact.

## Updating from upstream

```powershell
cd C:\tmp\handy-src
git fetch origin                    # origin = https://github.com/cjpais/Handy
git switch openrouter-stt
git merge origin/main               # resolve conflicts, then:
bun install                         # only if package.json/lock changed
cd src-tauri; cargo test --lib      # full local suite
cd ..; bun run build; bun run lint
# Package locally using the unsigned Windows command below.
```

Prefer `git merge` over `git rebase` here: the branch is used daily, and merges keep
resolved conflicts visible instead of rewriting history.

### Conflict hotspots

These upstream files carry fork changes, so expect conflicts here first:

| Area | Files |
| --- | --- |
| Settings | `src-tauri/src/settings.rs` (enum, 4 fields, defaults, `openrouter_transcription_ready`) |
| Dispatch | `src-tauri/src/actions.rs` (`transcribe_audio`, start/stop wiring, `process_transcription_output` signature) |
| Engine/state | `src-tauri/src/managers/transcription.rs` (operation gate, two `pub(crate)` helpers) |
| Commands | `src-tauri/src/commands/{models,history}.rs` |
| App shell | `src-tauri/src/lib.rs` (module list, command registry, headless CLI, tray handler) |
| Tray | `src-tauri/src/tray.rs` (`MenuInputs` + model submenu) |
| Reused helpers | `src-tauri/src/llm_client.rs`, `managers/model.rs`, `audio_toolkit/**` |
| Backend config | `src-tauri/Cargo.toml` (`base64`, `tokio` features) |
| Frontend | `ModelsSettings.tsx`, `ModelSelector.tsx`, `ModelDropdown.tsx`, `ModelSettingsCard.tsx`, `AdvancedSettings.tsx`, `Onboarding.tsx`, `Footer.tsx`, `App.tsx`, `i18n/locales/en/translation.json` |
| Generated | `src/bindings.ts` — regenerate with a debug run, never hand-merge |

### Checklist after a merge

1. `cargo test --lib`, `cargo fmt --check`, and `cargo clippy --lib --tests`.
2. `bun run build`, `bun run lint`, and `bun run check:translations`.
3. Launch an isolated portable build: exercise the Models tile, focused keyboard
   search/Escape, footer source switch, local-to-cloud unload, restart/rescan
   persistence, missing-key rejection, and narrow-window layout.
4. Loopback tests cover upload encoding, response failures, retry counts, and
   cancellation. Never infer recognition quality from those tests. Any additional
   live dictation requires explicit approval of the model, audio, and call count.

## Building an unsigned Windows candidate

Keep the checked-in signing and updater configuration unchanged. Supply a
build-only override instead (PowerShell):

```powershell
$env:CMAKE = 'C:\Program Files\CMake\bin\cmake.exe'
$env:VULKAN_SDK = 'C:\VulkanSDK\1.4.357.0'
bun run tauri build --bundles nsis --config '{"bundle":{"createUpdaterArtifacts":false,"windows":{"signCommand":null}}}'
```

This produces `src-tauri/target/release/bundle/nsis/Handy_0.9.6_x64-setup.exe`.
It is unsigned and may trigger Windows SmartScreen. Building is not installation.
Record the source commit and SHA-256 before distributing it.

For isolated execution, place a sibling `portable` file containing exactly
`Handy Portable Mode` next to the test executable. Its data and Hugging Face cache
then live under sibling `Data/`. Do not copy a normal profile into this sandbox.
An ordinary `cargo build` debug executable uses `devUrl` and needs the Vite server;
`bun run tauri build --debug --no-bundle` or a release build embeds the frontend.

## Keeping updates out of the way of the updater

The bundled updater points at upstream releases, and installing one deletes this
feature — it happened once, when a release check installed upstream 0.9.7 over the
fork build (2026-09-18). The footer affordance is therefore gone:

- The `update-checker` component (footer button, automatic check on launch, the
  download/install path and the portable-installer dialog) was removed; the footer
  now shows only the version.
- The tray's "Check for Updates…" item is still built by upstream's tray code. It
  is unreachable while `show_tray_icon` is off — leave that off, or remove the
  item if the tray is ever enabled.
- The Debug "Check for Updates" toggle still persists `update_checks_enabled`, but
  nothing consumes it any more.

Updates to this fork arrive through the merge/build workflow above.
