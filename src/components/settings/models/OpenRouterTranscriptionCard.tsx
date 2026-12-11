import React, {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { useTranslation } from "react-i18next";
import { AlertTriangle, Check, Cloud, KeyRound, RefreshCw } from "lucide-react";
import type { SelectInstance } from "react-select";
import { commands, type Result } from "@/bindings";
import Badge from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import { Select, type SelectOption } from "@/components/ui/Select";
import { useSettings } from "@/hooks/useSettings";
import { ApiKeyField } from "../PostProcessingSettingsApi/ApiKeyField";

/** Provider id owning the shared OpenRouter API key (see settings.rs). */
const OPENROUTER_PROVIDER_ID = "openrouter";

/**
 * Hand-off delays offered for the fallback model, in seconds. A healthy answer
 * takes 0.3–2 s, so 1–2 s will often run both models (and bill both); the
 * backend accepts 1–30 s and defaults to 4 s.
 */
const FALLBACK_DELAY_SECONDS = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30];
const DEFAULT_FALLBACK_AFTER_MS = 4000;

interface OpenRouterTranscriptionCardProps {
  /**
   * Called after the cloud selection becomes active. Onboarding uses it to
   * advance without requiring a local model download.
   */
  onActivated?: () => void;
}

/**
 * In-flight catalog request, shared by every tile instance. Concurrent opens
 * (e.g. onboarding and the Models page mounting together) join one request
 * instead of each hitting the public catalog endpoint.
 */
let catalogRequest: Promise<Result<string[], string>> | null = null;

const fetchCatalog = () => {
  if (!catalogRequest) {
    catalogRequest = commands
      .fetchOpenrouterTranscriptionModels()
      .finally(() => {
        catalogRequest = null;
      });
  }
  return catalogRequest;
};

/**
 * The OpenRouter transcription source, presented as its own section next to the
 * local model sections.
 *
 * The tile deliberately mirrors the local `ModelCard` anatomy — border and
 * active tint, title + `Active` badge, description, hairline, then a metadata
 * row of icon chips with the actions pushed to the end — so a cloud selection
 * reads as one more model source rather than a separate kind of thing. What the
 * catalog cannot promise (a disk size, accuracy/speed scores, deletion) simply
 * has no chip here.
 *
 * Discovery lives in component state only: it is refetched on mount and on
 * demand, never persisted, so a stale list can't outlive the provider's
 * offerings. A saved model that the latest catalog lacks stays selected and is
 * called out with the warning chip instead of being silently replaced.
 */
export const OpenRouterTranscriptionCard: React.FC<
  OpenRouterTranscriptionCardProps
> = ({ onActivated }) => {
  const { t } = useTranslation();
  const {
    settings,
    refreshSettings,
    updatePostProcessApiKey,
    updateSetting,
    isUpdating,
  } = useSettings();

  const [catalog, setCatalog] = useState<string[]>([]);
  const [catalogLoading, setCatalogLoading] = useState(false);
  const [catalogError, setCatalogError] = useState<string | null>(null);
  /** True once a catalog request has completed successfully. */
  const [catalogLoaded, setCatalogLoaded] = useState(false);
  const [draftModel, setDraftModel] = useState<string | null>(null);
  const [menuOpen, setMenuOpen] = useState(false);
  const [fallbackMenuOpen, setFallbackMenuOpen] = useState(false);
  const [delayMenuOpen, setDelayMenuOpen] = useState(false);
  const selectRef = useRef<SelectInstance<SelectOption, false>>(null);
  const [keyEditing, setKeyEditing] = useState(false);
  const [activating, setActivating] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);

  const savedModel = settings?.openrouter_transcription_model ?? "";
  const apiKey =
    settings?.post_process_api_keys?.[OPENROUTER_PROVIDER_ID] ?? "";
  const hasKey = apiKey.trim().length > 0;
  const isActive = settings?.transcription_provider === "openrouter";
  const fallbackModel = settings?.openrouter_transcription_fallback_model ?? "";
  const fallbackAfterMs =
    settings?.openrouter_transcription_fallback_after_ms ??
    DEFAULT_FALLBACK_AFTER_MS;

  // The picker shows the pending choice while one exists, otherwise whatever is
  // saved — including a model that discovery no longer lists (it stays usable).
  const selectedModel = draftModel ?? savedModel;

  // A committed selection clears the draft so the picker follows the backend.
  useEffect(() => {
    setDraftModel(null);
  }, [savedModel, isActive]);

  const loadCatalog = useCallback(async () => {
    setCatalogLoading(true);
    setCatalogError(null);
    try {
      const result = await fetchCatalog();
      if (result.status === "ok") {
        setCatalog(result.data);
        setCatalogLoaded(true);
      } else {
        // Keep the previously fetched options visible; the error explains why
        // the list could not be refreshed.
        setCatalogError(result.error);
      }
    } catch (error) {
      setCatalogError(String(error));
    } finally {
      setCatalogLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadCatalog();
  }, [loadCatalog]);

  const options = useMemo<SelectOption[]>(
    () => catalog.map((id) => ({ value: id, label: id })),
    [catalog],
  );

  // The model transcribing now cannot also be its own fallback.
  const fallbackOptions = useMemo<SelectOption[]>(
    () => options.filter((option) => option.value !== selectedModel),
    [options, selectedModel],
  );

  const delayOptions = useMemo<SelectOption[]>(() => {
    const seconds = FALLBACK_DELAY_SECONDS.includes(fallbackAfterMs / 1000)
      ? FALLBACK_DELAY_SECONDS
      : // A hand-edited value outside the presets stays visible and selected.
        [...FALLBACK_DELAY_SECONDS, fallbackAfterMs / 1000].sort(
          (a, b) => a - b,
        );
    return seconds.map((count) => ({
      value: String(count * 1000),
      label: t("settings.models.openrouter.fallback.seconds", { count }),
    }));
  }, [fallbackAfterMs, t]);

  // A saved selection the last successful catalog does not contain is shown as
  // selected-but-missing instead of being replaced. An empty catalog counts:
  // nothing in it can match.
  const savedMissingFromCatalog =
    catalogLoaded &&
    selectedModel.trim().length > 0 &&
    !catalog.includes(selectedModel);

  const activate = useCallback(
    async (modelId: string) => {
      setActivating(true);
      setActionError(null);
      try {
        const result =
          await commands.selectOpenrouterTranscriptionModel(modelId);
        if (result.status === "error") {
          setActionError(result.error);
          // The selection never committed; show the model that is still saved
          // instead of leaving an uncommitted choice in the picker.
          setDraftModel(null);
        } else if (result.status === "ok") {
          await refreshSettings();
          onActivated?.();
        }
      } catch (error) {
        setActionError(String(error));
        setDraftModel(null);
      } finally {
        setActivating(false);
      }
    },
    [refreshSettings, onActivated],
  );

  const handleModelChange = (value: string | null) => {
    if (!value) return;
    setActionError(null);
    // Show the pending choice immediately — for an active selection the commit
    // round-trips through settings, and the picker must not lag behind the click.
    setDraftModel(value);
    if (isActive) {
      // Switching while active commits immediately; the old selection stays
      // persisted until the backend confirms the new one.
      void activate(value);
    }
  };

  const handleFallbackChange = (value: string | null) => {
    void updateSetting("openrouter_transcription_fallback_model", value ?? "");
  };

  const handleDelayChange = (value: string | null) => {
    if (!value) return;
    void updateSetting(
      "openrouter_transcription_fallback_after_ms",
      Number(value),
    );
  };

  const handleKeyBlur = async (value: string) => {
    setKeyEditing(false);
    await updatePostProcessApiKey(OPENROUTER_PROVIDER_ID, value);
  };

  const keyBusy = isUpdating(`post_process_api_key:${OPENROUTER_PROVIDER_ID}`);
  const fallbackBusy =
    isUpdating("openrouter_transcription_fallback_model") ||
    isUpdating("openrouter_transcription_fallback_after_ms");
  const hasFallback = fallbackModel.trim().length > 0;
  const anyMenuOpen = menuOpen || fallbackMenuOpen || delayMenuOpen;
  const canActivate =
    hasKey && selectedModel.trim().length > 0 && !activating && !keyBusy;
  const showKeyField = !hasKey || keyEditing;

  const borderClass = isActive
    ? "border-logo-primary/50 bg-logo-primary/10"
    : "border-mid-gray/20";

  const useLabel =
    selectedModel.trim().length > 0
      ? t("modelSelector.openrouter", { model: selectedModel })
      : t("settings.models.openrouter.use");

  /**
   * Card-level action, mirroring a local card's click-to-select: activating a
   * ready-but-inactive source is the same gesture as picking an `available`
   * model. Every other state opens the model menu instead, because for this
   * source the menu — not a re-click — is how the model changes.
   */
  const handleCardClick = () => {
    if (activating) return;
    if (!isActive && canActivate) {
      void activate(selectedModel);
    } else {
      selectRef.current?.focus();
      setMenuOpen(true);
    }
  };

  // Inner controls keep their own behavior (same as Delete/Cancel on a local
  // card); only the card body triggers the action above.
  const stopClick = (event: React.MouseEvent) => {
    event.stopPropagation();
  };
  return (
    // While the model menu is open the whole section rides above later siblings:
    // the card's hover-scale transform makes it a z-auto stacking context, so the
    // Select's own z-index cannot lift the menu past the model list's positioned
    // search bar and language filter on its own.
    <div className={`space-y-3 ${anyMenuOpen ? "relative z-[60]" : ""}`}>
      {/* Section header follows the local sections: label left, icon action
          right (same button as the models-header rescan control). */}
      <div className="flex items-center justify-between">
        <h2 className="text-sm font-medium text-text/60">
          {t("settings.models.openrouter.section")}
        </h2>
        <button
          type="button"
          onClick={() => void loadCatalog()}
          disabled={catalogLoading}
          title={t("settings.models.openrouter.refresh")}
          aria-label={t("settings.models.openrouter.refresh")}
          className="flex items-center justify-center w-8 h-8 text-sm font-medium rounded-lg bg-mid-gray/10 text-text/60 hover:bg-mid-gray/20 transition-colors disabled:opacity-50 disabled:cursor-not-allowed"
        >
          <RefreshCw
            className={`w-3.5 h-3.5 ${catalogLoading ? "animate-spin" : ""}`}
          />
        </button>
      </div>

      <div
        role="button"
        tabIndex={activating ? undefined : 0}
        onClick={handleCardClick}
        onKeyDown={(e) => {
          // Inner controls own their keys; only the card itself answers here.
          if (
            (e.key === "Enter" || e.key === " ") &&
            e.target === e.currentTarget
          ) {
            e.preventDefault();
            handleCardClick();
          }
        }}
        className={`flex flex-col rounded-xl px-4 py-3 gap-2 text-left transition-all duration-200 border-2 ${borderClass} ${
          activating
            ? "opacity-50 cursor-not-allowed"
            : "cursor-pointer hover:border-logo-primary/50 hover:bg-logo-primary/5 hover:shadow-lg hover:scale-[1.01] active:scale-[0.99]"
        }`}
      >
        {/* Title row: name + state badge, then the description — same as a
            local model card. */}
        <div className="flex justify-between items-center w-full">
          <div className="flex flex-col items-start flex-1 min-w-0">
            <div className="flex items-center gap-3 flex-wrap">
              {/* eslint-disable-next-line i18next/no-literal-string -- brand name */}
              <h3 className="text-base font-semibold text-text">OpenRouter</h3>
              {isActive && (
                <Badge variant="primary">
                  <Check className="w-3 h-3 mr-1" />
                  {t("modelSelector.active")}
                </Badge>
              )}
            </div>
            <p className="text-text/60 text-sm leading-relaxed">
              {t("settings.models.openrouter.description")}
            </p>
          </div>
        </div>

        <hr className="w-full border-mid-gray/20" />

        {/* Model picker — searchable, and able to show a saved model that the
            current catalog no longer contains. Compact control: this card
            stacks a picker, a key field and a metadata row. */}
        <div onClick={stopClick}>
          <Select
            selectRef={selectRef}
            value={selectedModel || null}
            options={options}
            onChange={handleModelChange}
            placeholder={t("settings.models.openrouter.modelPlaceholder")}
            isClearable={false}
            isLoading={catalogLoading}
            disabled={activating}
            size="sm"
            menuIsOpen={menuOpen}
            onMenuOpen={() => setMenuOpen(true)}
            onMenuClose={() => setMenuOpen(false)}
          />
        </div>

        {!catalogError &&
          !catalogLoading &&
          catalogLoaded &&
          catalog.length === 0 && (
            <p className="text-xs text-text/40">
              {t("settings.models.openrouter.noModels")}
            </p>
          )}

        {/* Fallback: a second model raced against this one when it fails or
            stalls. Needs the shared key, so it appears once a key exists. */}
        {hasKey && (
          <div className="flex flex-col gap-1" onClick={stopClick}>
            <div className="flex items-end gap-2">
              <div className="flex flex-col gap-1 flex-1 min-w-0">
                <label className="text-xs font-medium text-text/60">
                  {t("settings.models.openrouter.fallback.label")}
                </label>
                <Select
                  value={fallbackModel || null}
                  options={fallbackOptions}
                  onChange={handleFallbackChange}
                  placeholder={t(
                    "settings.models.openrouter.fallback.placeholder",
                  )}
                  isClearable
                  isLoading={catalogLoading}
                  disabled={fallbackBusy || activating}
                  size="sm"
                  onMenuOpen={() => setFallbackMenuOpen(true)}
                  onMenuClose={() => setFallbackMenuOpen(false)}
                />
              </div>
              <div className="flex flex-col gap-1 w-28 shrink-0">
                <label className="text-xs font-medium text-text/60">
                  {t("settings.models.openrouter.fallback.afterLabel")}
                </label>
                <Select
                  value={String(fallbackAfterMs)}
                  options={delayOptions}
                  onChange={handleDelayChange}
                  isClearable={false}
                  disabled={!hasFallback || fallbackBusy || activating}
                  size="sm"
                  onMenuOpen={() => setDelayMenuOpen(true)}
                  onMenuClose={() => setDelayMenuOpen(false)}
                />
              </div>
            </div>
            <p className="text-xs text-text/40">
              {hasFallback
                ? t("settings.models.openrouter.fallback.hint", {
                    count: fallbackAfterMs / 1000,
                  })
                : t("settings.models.openrouter.fallback.offHint")}
            </p>
          </div>
        )}

        {showKeyField && (
          <div className="flex flex-col gap-1" onClick={stopClick}>
            <label className="text-xs font-medium text-text/60">
              {t("settings.models.openrouter.apiKeyLabel")}
            </label>
            <ApiKeyField
              value={apiKey}
              onBlur={(value) => void handleKeyBlur(value)}
              disabled={keyBusy}
              placeholder={t("settings.models.openrouter.apiKeyPlaceholder")}
              className="!min-w-0 w-full"
            />
          </div>
        )}

        {/* Metadata chips + actions, matching a local card's bottom row. */}
        <div
          className="flex flex-wrap items-center gap-3 w-full -mb-0.5 mt-0.5 min-h-5"
          onClick={stopClick}
        >
          {hasKey ? (
            <div
              className="flex items-center gap-1 text-xs text-text/50"
              title={t("settings.models.openrouter.keyConfigured")}
            >
              <Check className="w-3.5 h-3.5 text-green-500" />
              <span>{t("settings.models.openrouter.keyConfigured")}</span>
            </div>
          ) : (
            <div
              className="flex items-center gap-1 text-xs text-text/50"
              title={t("settings.models.openrouter.apiKeyLabel")}
            >
              <KeyRound className="w-3.5 h-3.5" />
              <span>{t("settings.models.openrouter.keyMissing")}</span>
            </div>
          )}

          {savedMissingFromCatalog && (
            <div
              className="flex items-center gap-1 text-xs text-text/50"
              title={t("settings.models.openrouter.notInCatalog")}
            >
              <AlertTriangle className="w-3.5 h-3.5 text-orange-400" />
              <span className="max-w-[12rem] truncate">
                {t("settings.models.openrouter.notInCatalog")}
              </span>
            </div>
          )}

          {hasKey && !keyEditing && (
            <Button
              variant="ghost"
              size="sm"
              onClick={() => setKeyEditing(true)}
              className="flex items-center gap-1.5 ms-auto text-text/50 hover:text-text/80"
            >
              <KeyRound className="w-3.5 h-3.5" />
              <span>{t("settings.models.openrouter.changeKey")}</span>
            </Button>
          )}

          {!isActive && (
            <Button
              variant="ghost"
              size="sm"
              disabled={!canActivate}
              onClick={() => void activate(selectedModel)}
              title={useLabel}
              aria-label={useLabel}
              className={`flex items-center gap-1.5 text-logo-primary/85 hover:text-logo-primary hover:bg-logo-primary/10 ${
                hasKey && !keyEditing ? "" : "ms-auto"
              }`}
            >
              <Cloud className="w-3.5 h-3.5" />
              <span>
                {activating
                  ? t("settings.models.openrouter.activating")
                  : t("settings.models.openrouter.use")}
              </span>
            </Button>
          )}
        </div>

        {catalogError && (
          <p className="text-xs text-error break-all" aria-live="polite">
            {catalogError}
          </p>
        )}
        {actionError && (
          <p className="text-xs text-error break-all" aria-live="polite">
            {actionError}
          </p>
        )}

        <p className="text-xs text-text/40">
          {t("settings.models.openrouter.privacyNote")}
        </p>
      </div>
    </div>
  );
};

export default OpenRouterTranscriptionCard;
