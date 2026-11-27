"""Batched, context-aware, rate-limit-safe translation into natural Khmer (km-KH)."""

from __future__ import annotations

import gc
import json
import random
import re
import threading
import time
from typing import Callable, Optional, TypeVar

from config import AppSettings, ProjectState, Segment, save_project
from core.model_manager import is_nllb_downloaded, nllb_model_dir, resolve_device_and_compute_type

ProgressCallback = Optional[Callable[[str, float], None]]
_T = TypeVar("_T")

SYSTEM_PROMPT = (
    "You are an expert audiovisual dubbing translator converting video dialogue into natural, "
    "spoken Khmer (km-KH). Preserve speaker tone, emotion, and concise timing so lines fit spoken "
    "dubbing slots naturally. Use accurate Khmer Unicode script (no transliteration). "
    "Return ONLY valid JSON matching the exact schema requested."
)


def _is_retryable_api_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    retry_tokens = (
        "429",
        "rate limit",
        "quota",
        "resource_exhausted",
        "too many requests",
        "timeout",
        "timed out",
        "temporarily unavailable",
        "503",
        "502",
        "500",
        "connection",
    )
    return any(tok in msg for tok in retry_tokens)


def _retry_with_backoff(
    fn: Callable[[], _T],
    max_attempts: int = 5,
    base_delay: float = 2.0,
    max_delay: float = 45.0,
) -> _T:
    """Retry transient API/rate-limit (429) errors with exponential backoff and jitter."""
    last_exc: Optional[BaseException] = None
    for attempt in range(max_attempts):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if not _is_retryable_api_error(exc) or attempt >= max_attempts - 1:
                raise
            delay = min(max_delay, base_delay * (2**attempt)) + random.uniform(0.0, 0.75)
            time.sleep(delay)
    assert last_exc is not None
    raise last_exc


def _extract_json_payload(raw_text: str) -> dict:
    """Parse JSON from an LLM response, stripping optional markdown fences."""
    cleaned = (raw_text or "").strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def _build_batch_prompt(
    batch: list[Segment],
    before_ctx: list[Segment],
    after_ctx: list[Segment],
    source_lang: str,
) -> str:
    ctx_before_txt = "\n".join(f"- [{s.id}] {s.source_text}" for s in before_ctx) or "(none)"
    ctx_after_txt = "\n".join(f"- [{s.id}] {s.source_text}" for s in after_ctx) or "(none)"
    items_json = json.dumps(
        [
            {
                "id": s.id,
                "gender": s.gender,
                "slot_sec": round(s.slot_duration, 2),
                "text": s.source_text,
            }
            for s in batch
        ],
        ensure_ascii=False,
        indent=2,
    )
    return (
        f"Translate the target dialogue lines from {source_lang or 'auto-detected language'} into natural spoken Khmer (km-KH).\n"
        f"Use the surrounding lines ONLY for context (do NOT include context lines in your output).\n\n"
        f"Context BEFORE:\n{ctx_before_txt}\n\n"
        f"Context AFTER:\n{ctx_after_txt}\n\n"
        f"Target lines to translate:\n{items_json}\n\n"
        f'Return ONLY JSON in this exact format:\n{{"translations": [{{"id": <int>, "khmer": "<Khmer text>"}}]}}'
    )


def _apply_translation_response(batch: list[Segment], payload: dict) -> int:
    """Map translated Khmer lines back onto Segment objects by ID (with order fallback)."""
    items = payload.get("translations")
    if not isinstance(items, list):
        raise ValueError("LLM response JSON missing 'translations' list.")

    by_id: dict[int, str] = {}
    ordered: list[str] = []
    for entry in items:
        if isinstance(entry, dict):
            kh = str(entry.get("khmer", "")).strip()
            ordered.append(kh)
            if "id" in entry:
                try:
                    by_id[int(entry["id"])] = kh
                except (TypeError, ValueError):
                    pass

    updated = 0
    for idx, seg in enumerate(batch):
        kh_text = by_id.get(seg.id, "")
        if not kh_text and idx < len(ordered):
            kh_text = ordered[idx]
        if kh_text:
            seg.khmer_text = kh_text
            updated += 1
    return updated


def _translate_batch_gemini(
    settings: AppSettings,
    prompt: str,
) -> dict:
    if not (settings.gemini_api_key or "").strip():
        raise ValueError("Gemini API key is empty. Configure it in 'API & Engine Setup'.")

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=settings.gemini_api_key.strip())
    model_name = settings.effective_gemini_model()

    def _call() -> str:
        resp = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.25,
                response_mime_type="application/json",
            ),
        )
        return resp.text or ""

    return _extract_json_payload(_retry_with_backoff(_call))


def _translate_batch_gemini_chat(
    project: ProjectState,
    prompt: str,
    batch_index: int,
    total_batches: int,
    progress_cb: ProgressCallback = None,
) -> dict:
    """Translate one batch through the Gemini Chat website account pool.

    No Gemini API is used: the pool drives an isolated browser session of the
    normal Gemini Chat website for the assigned Google account. If Google shows
    a limit/restriction message the job pauses with progress saved - accounts
    are never rotated past limits automatically.
    """
    from core.gemini_pool import get_pool

    pool = get_pool()
    raw = pool.translate_batch_via_chat(
        project, prompt, batch_index, total_batches, progress_cb=progress_cb
    )
    return _extract_json_payload(raw)


def _translate_batch_custom_openai(
    settings: AppSettings,
    prompt: str,
) -> dict:
    base_url = (settings.custom_base_url or "").strip()
    api_key = (settings.custom_api_key or "").strip() or "ollama"
    model_name = (settings.custom_model or "").strip()

    if not base_url or not model_name:
        raise ValueError("Custom API Base URL and Model Name are required in 'API & Engine Setup'.")

    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url)

    def _call() -> str:
        resp = client.chat.completions.create(
            model=model_name,
            temperature=0.25,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        return resp.choices[0].message.content or ""

    return _extract_json_payload(_retry_with_backoff(_call))


def _guess_nllb_src_lang(text: str, lang_hint: str) -> str:
    hint = (lang_hint or "").lower()
    if hint.startswith("zh"):
        # Check simplified vs traditional heuristic only minimally; zho_Hans works broadly
        return "zho_Hans"
    if hint.startswith("en"):
        return "eng_Latn"
    if hint.startswith("ja"):
        return "jpn_Jpan"
    if hint.startswith("ko"):
        return "kor_Hang"
    if hint.startswith("th"):
        return "tha_Thai"
    if hint.startswith("vi"):
        return "vie_Latn"
    if hint.startswith("fr"):
        return "fra_Latn"
    if re.search(r"[\u4e00-\u9fff]", text):
        return "zho_Hans"
    return "eng_Latn"


def _translate_with_nllb200(
    project: ProjectState,
    settings: AppSettings,
    pending_indices: list[int],
    progress_cb: ProgressCallback = None,
    cancel_event: Optional[threading.Event] = None,
) -> int:
    if not is_nllb_downloaded():
        raise RuntimeError(
            "Offline NLLB-200 model is not downloaded. Open 'Models & Hardware' to download it first."
        )

    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    model_path = str(nllb_model_dir())
    device, _, _ = resolve_device_and_compute_type(settings)

    if progress_cb:
        progress_cb(f"Loading local NLLB-200 translator on {device}...", 0.05)

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path, local_files_only=True)
    if device == "cuda":
        model = model.to("cuda")
    model.eval()

    batch_size = max(1, min(16, int(settings.translation_batch_size or 16)))
    total_pending = len(pending_indices)
    translated_count = 0

    try:
        for pos in range(0, total_pending, batch_size):
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Translation cancelled by user.")

            chunk_indices = pending_indices[pos : pos + batch_size]
            sample_text = " ".join(project.segments[i].source_text for i in chunk_indices)
            src_code = _guess_nllb_src_lang(
                sample_text,
                project.detected_language or settings.source_language,
            )
            tokenizer.src_lang = src_code
            forced_bos = tokenizer.convert_tokens_to_ids("khm_Khmr")

            texts = [project.segments[i].source_text for i in chunk_indices]
            encoded = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=256)
            if device == "cuda":
                encoded = {k: v.to("cuda") for k, v in encoded.items()}

            with torch.no_grad():
                generated = model.generate(
                    **encoded,
                    forced_bos_token_id=forced_bos,
                    max_new_tokens=256,
                )
            outputs = tokenizer.batch_decode(generated, skip_special_tokens=True)

            for seg_idx, kh in zip(chunk_indices, outputs):
                project.segments[seg_idx].khmer_text = kh.strip()
                translated_count += 1

            project.translated_batches_done += 1
            save_project(project)

            if progress_cb:
                done = min(total_pending, pos + len(chunk_indices))
                progress_cb(
                    f"NLLB-200 translated {done}/{total_pending} lines...",
                    0.1 + 0.9 * (done / total_pending),
                )
    finally:
        del model
        del tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return translated_count


def translate_project_segments(
    project: ProjectState,
    settings: AppSettings,
    force: bool = False,
    progress_cb: ProgressCallback = None,
    cancel_event: Optional[threading.Event] = None,
) -> int:
    """Translate project segments in batches of 25 with 2-line context & incremental resume saves."""
    if not project.segments:
        raise ValueError("No segments to translate. Run 'Transcribe' or 'Import SRT' first.")

    pending_indices = [
        i
        for i, seg in enumerate(project.segments)
        if seg.source_text.strip() and (force or not seg.khmer_text.strip())
    ]

    if not pending_indices:
        if progress_cb:
            progress_cb("All segments already have Khmer translations (resume skipped).", 1.0)
        return 0

    provider = (settings.translation_provider or "gemini").lower()
    if provider == "nllb200":
        return _translate_with_nllb200(
            project, settings, pending_indices, progress_cb=progress_cb, cancel_event=cancel_event
        )

    batch_size = max(1, int(settings.translation_batch_size or 25))
    ctx_lines = max(0, int(settings.translation_context_lines or 2))
    source_lang = project.detected_language or settings.source_language or "auto"
    total_pending = len(pending_indices)
    translated_total = 0

    pool = None
    if provider == "gemini_chat":
        from core.gemini_pool import get_pool

        pool = get_pool()
        if force:
            pool.store.reset_batches(str(project.project_id))
        # Absolute batch index: stable across interrupted-job resumes because
        # translated_batches_done persists in project.json.
        job_total_batches = max(1, (project.translated_batches_done + total_pending + batch_size - 1) // batch_size)

    for pos in range(0, total_pending, batch_size):
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Translation cancelled by user.")

        chunk_indices = pending_indices[pos : pos + batch_size]
        batch_segs = [project.segments[i] for i in chunk_indices]
        first_i = chunk_indices[0]
        last_i = chunk_indices[-1]
        before_ctx = project.segments[max(0, first_i - ctx_lines) : first_i]
        after_ctx = project.segments[last_i + 1 : min(len(project.segments), last_i + 1 + ctx_lines)]

        prompt = _build_batch_prompt(batch_segs, before_ctx, after_ctx, source_lang)

        if progress_cb:
            progress_cb(
                f"Translating batch ({pos + 1}-{min(total_pending, pos + len(batch_segs))} / {total_pending}) via {provider}...",
                pos / total_pending,
            )

        if provider == "gemini":
            payload = _translate_batch_gemini(settings, prompt)
        elif provider == "gemini_chat":
            abs_batch_index = project.translated_batches_done
            payload = _translate_batch_gemini_chat(
                project, prompt, abs_batch_index, job_total_batches, progress_cb=progress_cb
            )
        elif provider == "custom_openai":
            payload = _translate_batch_custom_openai(settings, prompt)
        else:
            raise ValueError(f"Unsupported translation provider: {provider!r}")

        translated_total += _apply_translation_response(batch_segs, payload)
        project.translated_batches_done += 1
        save_project(project)

        if pool is not None:
            pool.record_batch_success(str(project.project_id), abs_batch_index)

        # Gentle pacing between batches for Free Tier RPM limits
        if pos + batch_size < total_pending and provider == "gemini":
            time.sleep(0.35)

    if pool is not None:
        pool.complete_job(str(project.project_id))

    if progress_cb:
        progress_cb(f"Translation complete: {translated_total} lines translated to Khmer.", 1.0)
    return translated_total


def list_gemini_models(api_key: str) -> tuple[bool, list[str], str]:
    """Query live Gemini text/translation models available to the provided API key."""
    key = (api_key or "").strip()
    if not key:
        return False, [], "Please enter a Gemini API Key first."
    try:
        from google import genai

        client = genai.Client(api_key=key)
        models: list[str] = []
        for m in client.models.list():
            name = (getattr(m, "name", "") or "").removeprefix("models/")
            actions = getattr(m, "supported_actions", []) or []
            if (
                "gemini" in name
                and "generateContent" in actions
                and "-image" not in name
                and "nano-banana" not in name
            ):
                models.append(name)
        if not models:
            return False, [], "No generateContent Gemini models returned for this key."
        return True, models, f"Loaded {len(models)} Gemini models from Google API."
    except Exception as exc:
        return False, [], f"Failed to list Gemini models: {exc}"


def test_gemini_connection(settings: AppSettings) -> tuple[bool, str]:
    """Verify Gemini API key and model access with a tiny Khmer translation check."""
    if not (settings.gemini_api_key or "").strip():
        return False, "Please enter a Gemini API Key first."
    try:
        from google import genai

        client = genai.Client(api_key=settings.gemini_api_key.strip())
        model_name = settings.effective_gemini_model()
        resp = client.models.generate_content(
            model=model_name,
            contents="Translate 'Hello' to Khmer in 1 word.",
        )
        reply = (resp.text or "").strip()
        return True, f"Connected to {model_name}. Sample reply: {reply}"
    except Exception as exc:
        return False, f"Gemini connection failed: {exc}"


def test_custom_api_connection(settings: AppSettings) -> tuple[bool, str]:
    """Verify OpenAI-compatible endpoint connectivity and model response."""
    base_url = (settings.custom_base_url or "").strip()
    model_name = (settings.custom_model or "").strip()
    api_key = (settings.custom_api_key or "").strip() or "ollama"
    if not base_url or not model_name:
        return False, "Please specify both Base URL and Model Name."
    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key, base_url=base_url)
        resp = client.chat.completions.create(
            model=model_name,
            max_tokens=20,
            messages=[{"role": "user", "content": "Reply with 'OK' only."}],
        )
        reply = (resp.choices[0].message.content or "").strip()
        return True, f"Connected to {model_name} at {base_url}. Reply: {reply}"
    except Exception as exc:
        return False, f"Custom API connection failed: {exc}"
