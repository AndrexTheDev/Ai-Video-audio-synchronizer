"""Pipeline orchestration.

Two phases with a human review step in between:

* **Transcribe phase** — extract audio → transcribe (Whisper) → detect
  speakers → **emotion analysis (mandatory)** → translate with per-slot
  character budgets. Produces an editable JobData (segments + speakers +
  emotions) persisted as job.json.
* **Render phase** — synthesize every line with the matched voice and
  emotion delivery, time-fit each clip into its slot, mix (optionally over
  ducked background or separated music), loudness-normalise, and mux the
  result into the original video (lossless copy) with subtitles.

Engines are loaded one at a time and released between stages, which keeps
peak RAM low on the 8 GB target machine. Everything is cancellable between
segments.
"""

from __future__ import annotations

import re
import threading
import time
from pathlib import Path
from typing import Callable

from . import catalog, config, media
from .emotion import analyze_emotions, delivery_for, read_wav_pcm16, to_float
from .engines import (
    ArgosTranslator,
    FakeAsr,
    FakeTranslator,
    FasterWhisperAsr,
    LlmTranslator,
    SenseVoiceEmotion,
    SherpaDiarizer,
    assign_speakers_to_segments,
    char_budget,
    gender_from_pitch,
    length_warning,
    make_tts_router,
    normalize_lang,
    recommend_voice_for_speaker,
)
from .hardware import PROFILE_INFO, detect_hardware, recommend_for
from .segments import JobConfig, JobData, Segment, SpeakerInfo, write_srt
from .timefit import TimeFitter

ProgressFn = Callable[[str, float, str], None]


class PipelineCancelled(RuntimeError):
    pass


def _safe_stem(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).stem).strip("._") or "video"
    return stem[:60]


def default_output_path(video_path: str, target_lang: str) -> str:
    p = Path(video_path)
    suffix = p.suffix.lower() if p.suffix.lower() in (".mp4", ".mkv", ".mov", ".webm", ".avi") else ".mp4"
    return str(p.with_name(f"{p.stem}_{target_lang}_dubbed{suffix}"))


def aggregate_calibration(rows) -> dict[str, float]:
    """Learn chars/sec per voice from finished renders.

    rows: [(key, chars, synthesized_duration, speed_used), ...] where key is
    "voice-id|lang". Durations are normalised to 1.0x speed
    (natural_duration = synthesized x speed_used). Lines under 20 chars are
    ignored as too noisy; results are clamped to a sane 4-30 cps.
    """
    totals: dict[str, tuple[int, float]] = {}
    for key, chars, synth_dur, speed in rows:
        if chars < 20 or synth_dur <= 0 or speed <= 0:
            continue
        adj_seconds = float(synth_dur) * float(speed)
        c, s = totals.get(key, (0, 0.0))
        totals[key] = (c + int(chars), s + adj_seconds)
    out: dict[str, float] = {}
    for key, (chars, secs) in totals.items():
        if secs > 0:
            out[key] = round(max(4.0, min(30.0, chars / secs)), 2)
    return out


def pick_reference_segment(segments, speaker_id: str):
    """Longest segment of a speaker — the best clone reference clip."""
    candidates = [s for s in segments if s.speaker_id == speaker_id]
    return max(candidates, key=lambda s: s.duration) if candidates else None


class Pipeline:
    def __init__(
        self,
        progress: ProgressFn | None = None,
        log: Callable[[str], None] | None = None,
        cancel: threading.Event | None = None,
        hardware=None,
    ):
        self.progress_cb = progress or (lambda *_a: None)
        self.log_cb = log or (lambda *_a: None)
        self.cancel = cancel or threading.Event()
        self.hardware = hardware or detect_hardware()
        self.recommendation = recommend_for(
            self.hardware.ram_total_mb, self.hardware.cpu_cores_logical
        )
        # Learned speaking rates from the most recent render_phase call
        # ({"voice|lang": chars/sec}); the Api persists them into Settings.
        self.calibrations: dict[str, float] = {}

    # ------------------------------------------------------------------
    def _emit(self, stage: str, frac: float, msg: str) -> None:
        self._check_cancel()
        self.log_cb(msg)
        self.progress_cb(stage, max(0.0, min(1.0, frac)), msg)

    def _check_cancel(self) -> None:
        if self.cancel.is_set():
            raise PipelineCancelled("Cancelled by user.")

    def _threads(self, cfg: JobConfig) -> int:
        if cfg.threads and cfg.threads > 0:
            return int(cfg.threads)
        return int(self.recommendation.threads)

    def _whisper_model(self, cfg: JobConfig) -> tuple[str, int]:
        size = cfg.whisper_model or PROFILE_INFO[cfg.profile]["whisper_model"]
        beam = PROFILE_INFO[cfg.profile]["beam_size"]
        return size, beam

    # ==================================================================
    # Phase 1: transcribe (+ speakers, emotion, translation)
    # ==================================================================
    def transcribe_phase(self, cfg: JobConfig) -> JobData:
        video = Path(cfg.video_path)
        if not video.exists():
            raise RuntimeError(f"Video file not found: {cfg.video_path}")
        if not cfg.output_path:
            cfg.output_path = default_output_path(cfg.video_path, cfg.target_lang)

        stamp = time.strftime("%Y%m%d-%H%M%S")
        workdir = config.jobs_dir() / f"{stamp}_{_safe_stem(cfg.video_path)}"
        workdir.mkdir(parents=True, exist_ok=True)

        self._emit("extract", 0.03, f"Extracting audio from {video.name}…")
        asr_wav = str(workdir / "asr_16k.wav")
        media.extract_audio(cfg.video_path, asr_wav, 16000, 1, cancel=self.cancel)
        self._emit("extract", 0.08, "Audio extracted (16 kHz mono for recognition).")

        # ---- ASR -------------------------------------------------------
        threads = self._threads(cfg)
        if cfg.demo_mode:
            asr = FakeAsr()
            self._emit("asr", 0.12, "Demo mode: fake transcription…")
            asr_segments, detected = asr.transcribe(asr_wav, cancel=self.cancel)
        else:
            model_size, beam = self._whisper_model(cfg)
            asr = FasterWhisperAsr(
                model_size=model_size, beam_size=beam, threads=threads,
                log=lambda m: self._emit("asr", 0.12, m),
            )
            self._emit("asr", 0.12, f"Transcribing with Whisper '{model_size}' (CPU int8)…")
            asr_segments, detected = asr.transcribe(asr_wav, language=_cfg_lang(cfg), cancel=self.cancel)
            del asr
        if not asr_segments:
            raise RuntimeError(
                "No speech found in this video. If the audio is very quiet/noisy, "
                "try the Quality profile; music-only intros are skipped automatically."
            )
        detected_code = normalize_lang(cfg.source_lang) if cfg.source_lang != "auto" else normalize_lang(detected)
        self._emit("asr", 0.32, f"Transcribed {len(asr_segments)} lines ({detected_code}).")

        # Decode once; per-segment slices are taken from this buffer.
        samples16, sr = read_wav_pcm16(asr_wav)

        def slice_samples(start: float, end: float):
            a = max(0, int(start * sr))
            b = min(len(samples16), int(end * sr))
            return samples16[a:b]

        # ---- Speakers ----------------------------------------------------
        speaker_labels: list[str] = ["SPEAKER_00"] * len(asr_segments)
        if cfg.diarization and len(asr_segments) > 1:
            self._emit("speakers", 0.36, "Detecting speakers…")
            if cfg.demo_mode:
                if len(asr_segments) >= 4:
                    speaker_labels = [f"SPEAKER_{i % 2:02d}" for i in range(len(asr_segments))]
                self._emit("speakers", 0.40, "Demo mode: alternating speakers.")
            else:
                diarizer = None
                try:
                    diarizer = SherpaDiarizer(threads=min(2, threads))
                    if diarizer.available():
                        diar = diarizer.diarize(to_float(samples16), sr)
                        if diar:
                            speaker_labels = assign_speakers_to_segments(diar, asr_segments)
                    else:
                        self.log_cb("Speaker pack not installed — treating audio as one speaker (Models tab to enable).")
                except Exception as exc:
                    self.log_cb(f"Speaker detection failed ({exc}) — continuing with one speaker.")
                finally:
                    # Release the optional engine even if construction or
                    # diarization failed before a complete instance existed.
                    del diarizer
                self._emit("speakers", 0.40, f"Speakers: {len(set(speaker_labels))} detected.")
        else:
            self._emit("speakers", 0.40, "Speaker detection skipped.")

        # ---- Emotion analysis (MANDATORY core stage) ---------------------
        self._emit("emotion", 0.44, "Analysing emotion of every line…")
        items: list[dict] = []
        for idx, seg in enumerate(asr_segments):
            pause_before = 0.0 if idx == 0 else max(0.0, seg.start - asr_segments[idx - 1].end)
            pause_after = 0.3 if idx == len(asr_segments) - 1 else max(0.0, asr_segments[idx + 1].start - seg.end)
            items.append({
                "samples": slice_samples(seg.start, seg.end),
                "sample_rate": sr,
                "text": seg.text,
                "speaker_id": speaker_labels[idx],
                "pause_before": pause_before,
                "pause_after": pause_after,
            })

        hd_labels: list[str | None] | None = None
        if cfg.emotion_hd and not cfg.demo_mode:
            try:
                sense = SenseVoiceEmotion(threads=min(2, threads))
                if sense.available():
                    self._emit("emotion", 0.48, "SenseVoice HD emotion pass…")
                    hd_labels = sense.analyze_all(
                        [(to_float(it["samples"]), it["sample_rate"]) for it in items]
                    )
                else:
                    self.log_cb("Emotion HD pack not installed — using prosody engine only (still full emotion analysis).")
                del sense
            except Exception as exc:
                self.log_cb(f"Emotion HD pass failed ({exc}) — prosody labels are used.")
                hd_labels = None

        emotions = analyze_emotions(items, hd_labels=hd_labels)
        label_counts: dict[str, int] = {}
        for em in emotions:
            label_counts[em.label] = label_counts.get(em.label, 0) + 1
        summary = ", ".join(f"{k}×{v}" for k, v in sorted(label_counts.items(), key=lambda kv: -kv[1]))
        self._emit("emotion", 0.55, f"Emotion analysis done: {summary}.")

        # ---- Speakers with matched voices --------------------------------
        speakers: list[SpeakerInfo] = []
        ordered_ids: list[str] = []
        for lbl in speaker_labels:
            if lbl not in ordered_ids:
                ordered_ids.append(lbl)
        for spk_id in ordered_ids:
            pitches = [
                items[i]["features"].f0_median_hz
                for i in range(len(items))
                if speaker_labels[i] == spk_id and items[i]["features"].f0_median_hz > 0
            ]
            pitch = float(sorted(pitches)[len(pitches) // 2]) if pitches else 0.0
            gender = gender_from_pitch(pitch)
            if cfg.demo_mode:
                voice_id = "demo-female" if gender == "female" else "demo-male"
            else:
                voice_id = recommend_voice_for_speaker(pitch, cfg.target_lang)
            speakers.append(SpeakerInfo(
                id=spk_id, voice_id=voice_id, gender_guess=gender, pitch_median_hz=pitch,
            ))

        # ---- Translation ---------------------------------------------------
        self._emit("translate", 0.58, "Translating…")
        translator, translator_name, llm = self._make_translator(cfg, detected_code)
        self.log_cb(f"Translator: {translator_name}")

        segments: list[Segment] = []
        speaker_voice = {s.id: s.voice_id for s in speakers}
        for idx, (seg, em) in enumerate(zip(asr_segments, emotions, strict=True)):
            self._check_cancel()
            delivery = delivery_for(em.label, em.intensity)
            _voice = speaker_voice.get(speaker_labels[idx], "")
            _cal = (cfg.calibrated_cps or {}).get(f"{_voice}|{cfg.target_lang}")
            budget = char_budget(
                seg.end - seg.start, cfg.target_lang, delivery["speed"], base_cps=_cal,
            )
            src = detected_code
            if cfg.translator == "llm" and llm is not None:
                before = [s.text for s in asr_segments[max(0, idx - 2):idx]]
                after = [s.text for s in asr_segments[idx + 1: idx + 3]]
                target_text = llm.translate_segment(
                    seg.text, src, cfg.target_lang, budget_chars=budget,
                    emotion_label=em.label, speaker=speaker_labels[idx],
                    before=before, after=after,
                    target_name=catalog.LANG_NAMES.get(cfg.target_lang, cfg.target_lang),
                )
            else:
                target_text = translator.translate(seg.text, src, cfg.target_lang)
            warnings: list[str] = []
            warn = length_warning(target_text, budget)
            if warn:
                warnings.append(warn)
            segments.append(Segment(
                id=idx + 1,
                start=float(seg.start),
                end=float(seg.end),
                speaker_id=speaker_labels[idx],
                source_text=seg.text,
                target_text=target_text,
                source_lang=src,
                emotion=em,
                features=items[idx]["features"].to_dict(),
                warnings=warnings,
                dirty=True,
            ))
            frac = 0.55 + 0.17 * ((idx + 1) / max(1, len(asr_segments)))
            self.progress_cb("translate", frac, f"Translated line {idx + 1}/{len(asr_segments)}")

        job = JobData(
            config=cfg,
            segments=segments,
            speakers=speakers,
            detected_lang=detected_code,
            workdir=str(workdir),
            created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        )
        job.save(workdir)
        self._emit("review", 0.75, "Ready for review — check lines, emotions and voices, then render.")
        return job

    def _make_translator(self, cfg: JobConfig, detected_code: str):
        if cfg.demo_mode:
            return FakeTranslator(), "Demo translator", None

        if cfg.translator == "llm":
            llm = self._try_make_llm(cfg)
            if llm is not None:
                return ArgosTranslator(), "Qwen LLM (context)", llm
            self.log_cb("LLM translator pack not available — falling back to the offline translator.")

        translator = ArgosTranslator()
        src = detected_code
        dst = cfg.target_lang
        try:
            self._emit("translate", 0.56, f"Preparing offline translator {src} → {dst} (one-time download if needed)…")
            translator.ensure_packages(src, dst)
        except Exception as exc:
            self.log_cb(f"Translator preparation failed ({exc}); translation may fail per line.")
        return translator, "Argos offline (OPUS-MT int8)", None

    def _try_make_llm(self, cfg: JobConfig) -> LlmTranslator | None:
        threads = self._threads(cfg)
        llama_dir = config.components_dir() / "llama"
        cli = None
        for pat in ("**/llama-cli.exe", "**/llama-cli"):
            hits = sorted(llama_dir.glob(pat)) if llama_dir.exists() else []
            if hits:
                cli = str(hits[0])
                break
        models = sorted((config.components_dir() / "llm").glob("*.gguf")) if (config.components_dir() / "llm").exists() else []
        if not cli or not models:
            return None
        llm = LlmTranslator(cli, str(models[0]), threads=threads)
        return llm if llm.available() else None

    # ==================================================================
    # Phase 2: render (TTS + time-fit + mix + mux)
    # ==================================================================
    def render_phase(self, job: JobData) -> str:
        cfg = job.config
        workdir = Path(job.workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        self._check_cancel()

        if not cfg.demo_mode:
            self._ensure_voices(job)

        clone_refs: dict[str, str] = {}
        if not cfg.demo_mode:
            clone_refs = self._prepare_clone_refs(job, workdir)

        threads = self._threads(cfg)
        router = make_tts_router(
            threads=min(4, threads), acceleration=cfg.acceleration,
            hardware=self.hardware, log=self.log_cb,
            vulkan_adapter=getattr(cfg, "vulkan_adapter", 0),
        )
        fitter = TimeFitter()
        tts_dir = workdir / "tts"
        tts_dir.mkdir(parents=True, exist_ok=True)

        calibration_rows: list[tuple[str, int, float, float]] = []
        total = max(1, len(job.segments))
        for idx, seg in enumerate(job.segments):
            self._check_cancel()
            if seg.tts_path and Path(seg.tts_path).exists() and not seg.dirty:
                continue
            if not seg.target_text.strip():
                seg.warnings.append("Empty translation — line skipped in audio.")
                seg.tts_path = None
                seg.dirty = False
                continue
            speaker = job.speaker_by_id(seg.speaker_id)
            voice_id = speaker.voice_id if speaker else ""
            pitch = speaker.pitch_median_hz if speaker else 0.0
            delivery = delivery_for(seg.emotion.label, seg.emotion.intensity)
            pause_after = 0.3
            if idx + 1 < len(job.segments):
                pause_after = max(0.0, job.segments[idx + 1].start - seg.end)

            reference_wav = clone_refs.get(seg.speaker_id)

            def synth_fn(text: str, speed: float, out_path: str,
                         _voice=voice_id, _pitch=pitch, _seg=seg,
                         _delivery=delivery, _ref=reference_wav) -> float:
                dur = router.synth(
                    text, _voice, speed, out_path,
                    pitch_hz=_pitch, emotion_label=_seg.emotion.label,
                    demo=cfg.demo_mode, reference_wav=_ref,
                )
                # Emotion delivery DSP for real voices (gain + gentle pitch).
                if not cfg.demo_mode and media.find_ffmpeg():
                    parts: list[str] = []
                    if abs(_delivery["gain_db"]) >= 0.05:
                        parts.append(f"volume={_delivery['gain_db']:+.2f}dB")
                    if abs(_delivery["pitch_st"]) >= 0.05:
                        sr_wav = media.wav_sample_rate(out_path) or 22050
                        parts.append(media.pitch_shift_filter(_delivery["pitch_st"], sr_wav))
                    parts = [p for p in parts if p]
                    if parts:
                        tmp = out_path + ".dlg.wav"
                        media.apply_audio_filter(out_path, tmp, ",".join(parts), cancel=self.cancel)
                        Path(tmp).replace(out_path)
                        dur = media.wav_duration(out_path) or dur
                return dur

            def stretch_fn(src_path: str, factor: float, out_path: str) -> float:
                media.apply_audio_filter(src_path, out_path, media.atempo_chain(factor), cancel=self.cancel)
                return media.wav_duration(out_path)

            result = fitter.fit(
                slot_duration=seg.duration,
                pause_after=pause_after,
                text=seg.target_text,
                emotion_speed=delivery["speed"],
                synth=synth_fn,
                stretch=stretch_fn,
                prefix=str(tts_dir / f"seg{seg.id:04d}"),
            )
            seg.tts_path = result.path
            seg.tts_duration = result.duration
            seg.fit_speed = result.speed_used
            for note in result.notes:
                if note not in seg.warnings:
                    seg.warnings.append(note)
            seg.dirty = False
            if not cfg.demo_mode and result.synthesized_duration > 0:
                calibration_rows.append((
                    f"{voice_id}|{cfg.target_lang}", len(seg.target_text),
                    result.synthesized_duration, result.speed_used,
                ))
            frac = 0.75 + 0.15 * ((idx + 1) / total)
            self._emit("tts", frac, f"Voices: line {idx + 1}/{total} ({seg.emotion.label})")

        router.clear_caches()
        self.calibrations = aggregate_calibration(calibration_rows)
        if self.calibrations:
            learned = ", ".join(f"{k.split('|')[0]}: {v}/s" for k, v in self.calibrations.items())
            self.log_cb(f"Learned speaking rates for next time: {learned}")

        # ---- Mix ---------------------------------------------------------
        self._emit("mix", 0.92, "Mixing audio…")
        total_duration = media.probe_duration(cfg.video_path)
        if total_duration <= 0 and job.segments:
            total_duration = job.segments[-1].end + 1.0
        clips = [
            {"path": s.tts_path, "start": s.start}
            for s in job.segments if s.tts_path and Path(s.tts_path).exists()
        ]
        voice_timeline = str(workdir / "voice_timeline.wav")
        media.build_voice_timeline(clips, total_duration, voice_timeline, cancel=self.cancel)

        mixed = voice_timeline
        if cfg.background_mode in ("duck", "music"):
            original48 = str(workdir / "original_48k.wav")
            media.extract_audio(cfg.video_path, original48, 48000, 2, cancel=self.cancel)
            background = original48
            if cfg.background_mode == "music":
                background = self._separate_music(original48, workdir, job)
            mixed = str(workdir / "mixed.wav")
            media.mix_ducked_voice_background(
                voice_timeline, background, mixed, total_duration, cancel=self.cancel,
            )

        # ---- Loudness + mux ---------------------------------------------
        self._emit("mix", 0.96, f"Normalising loudness to {cfg.loudness_lufs:.0f} LUFS…")
        final_wav = str(workdir / "final.wav")
        media.apply_loudnorm(mixed, final_wav, target_lufs=cfg.loudness_lufs, cancel=self.cancel)

        out_path = cfg.output_path or default_output_path(cfg.video_path, cfg.target_lang)
        cfg.output_path = out_path
        srt_path = str(Path(out_path).with_suffix(".srt"))
        write_srt(job.segments, srt_path, use_target=True)
        self._emit("mix", 0.98, "Muxing into video (video copied losslessly)…")
        media.mux(
            cfg.video_path, final_wav, out_path,
            srt_path=srt_path, embed_subtitles=cfg.embed_subtitles,
            cancel=self.cancel,
        )
        job.save(workdir)
        self._emit("done", 1.0, f"Done! Your dubbed video: {out_path}")
        return out_path

    def _separate_music(self, original_wav: str, workdir: Path, job: JobData) -> str:
        from .engines import DemucsSeparator

        sep = DemucsSeparator()
        music_wav = str(workdir / "music_separated.wav")
        try:
            if not sep.available():
                raise RuntimeError("Demucs model pack not downloaded")
            self._emit("mix", 0.93, "Separating music & effects from dialogue (this can take a few minutes)…")
            return sep.separate_to_music(original_wav, music_wav, cancel=self.cancel)
        except PipelineCancelled:
            raise
        except Exception as exc:
            msg = (
                f"Music separation unavailable ({exc}). Used lightweight "
                "background ducking instead — download the Demucs pack in the "
                "Models tab for studio separation."
            )
            job.render_warnings.append(msg)
            self.log_cb(msg)
            return original_wav

    def _prepare_clone_refs(self, job: JobData, workdir: Path) -> dict[str, str]:
        """Cut one reference clip per cloned speaker from their longest line."""
        refs: dict[str, str] = {}
        clone_speakers = [s for s in job.speakers if s.voice_id.startswith("clone:")]
        if not clone_speakers:
            return refs
        asr_wav = workdir / "asr_16k.wav"
        if not asr_wav.exists():
            raise RuntimeError(
                "Clone reference audio is missing (asr_16k.wav). "
                "Please re-run Transcribe, then render again."
            )
        refs_dir = workdir / "refs"
        refs_dir.mkdir(parents=True, exist_ok=True)
        for spk in clone_speakers:
            seg = pick_reference_segment(job.segments, spk.id)
            if seg is None:
                continue
            ref = str(refs_dir / f"{spk.id}.wav")
            media.slice_wav(str(asr_wav), seg.start, seg.end, ref, cancel=self.cancel)
            refs[spk.id] = ref
            self.log_cb(f"Clone reference for {spk.label}: line {seg.id} ({seg.duration:.1f}s)")
        return refs

    def _ensure_voices(self, job: JobData) -> None:
        ctx = catalog.DownloadContext(
            target_lang=job.config.target_lang,
            profile=job.config.profile,
            whisper_model=self._whisper_model(job.config)[0],
        )
        manager = catalog.DownloadManager(
            progress=lambda cid, frac, msg: self._emit("voices", 0.76, f"{cid}: {msg}"),
            cancel=self.cancel,
        )
        for speaker in job.speakers:
            voice_id = speaker.voice_id
            if voice_id.startswith("clone:"):
                comp = catalog.component_by_id("chatterbox-pack", ctx)
                status = catalog.component_status(comp, ctx) if comp else {"installed": False}
                if not status["installed"]:
                    raise RuntimeError(
                        f"Speaker {speaker.label} is set to voice cloning, but the "
                        "Studio pack (Chatterbox) isn't installed. Download it in "
                        "the Models tab (needs an NVIDIA GPU with at least 8 GB VRAM) "
                        "— or pick a Piper voice for this speaker."
                    )
                continue
            if not voice_id:
                raise RuntimeError(
                    f"No voice available for {catalog.LANG_NAMES.get(job.config.target_lang, job.config.target_lang)}. "
                    "Open the Models tab and download a voice for this language."
                )
            voice = next((v for v in catalog.ALL_VOICES if v.id == voice_id), None)
            if voice is not None and voice.engine == "kokoro":
                comp = catalog.component_by_id("kokoro-pack", ctx)
            else:
                comp = catalog.component_by_id(f"voice-{voice_id}", ctx)
            if comp is None:
                continue
            status = catalog.component_status(comp, ctx)
            if not status["installed"]:
                self._emit("voices", 0.76, f"Downloading voice '{voice_id}' (one time)…")
                path = manager.install(comp, ctx)
                config.mark_component_installed(comp.id, path)


def _cfg_lang(cfg: JobConfig) -> str | None:
    if cfg.source_lang in (None, "", "auto"):
        return None
    return normalize_lang(cfg.source_lang)
