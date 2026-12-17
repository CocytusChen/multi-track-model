"""Local model adapters. The mock pipeline does not import these dependencies."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import logging
from math import ceil

import numpy as np


LOG = logging.getLogger(__name__)
DEFAULT_TTS_WORKERS = 4


def vocoder_rng(torch, device, phonemes, voice):
    """Supply private RNG state to the eval-time Kokoro excitation draws."""
    digest = sha256(f"{voice}\0{phonemes}".encode()).digest()
    generator = torch.Generator(device=device).manual_seed(int.from_bytes(digest[:8], "big"))

    class ExcitationRNG(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if func is torch.rand:
                return func(*args, **kwargs, generator=generator)
            if func is torch.randn_like:
                return torch.empty_like(*args, **kwargs).normal_(generator=generator)
            return func(*args, **kwargs)

    return ExcitationRNG()


def cuda_error(torch, error):
    return isinstance(error, getattr(torch, "AcceleratorError", ())) or any(
        marker in str(error).lower() for marker in ("cuda error", "cuda runtime", "cudnn", "cublas")
    )


class Kokoro:
    def __init__(self, root, device, workers=DEFAULT_TTS_WORKERS):
        import torch
        import espeakng_loader
        from kokoro import KModel, KPipeline
        from phonemizer.backend.espeak.wrapper import EspeakWrapper

        self.torch, self.device, self.root = torch, device, root / "kokoro"
        self.workers = workers
        EspeakWrapper.set_library(espeakng_loader.get_library_path())
        EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
        self.model = KModel(config=str(self.root / "config.json"),
                            model=str(self.root / "kokoro-v1_0.pth")).to(device).eval()
        self.frontends = {lang: KPipeline(lang_code=lang, model=False, trf=False,
                                          repo_id="hexgrad/Kokoro-82M") for lang in ("a", "b")}
        self.voices = {}

    def batch(self, inputs, *, item_ids=None):
        if not inputs:
            return []
        try:
            return self._batch(inputs, self.workers)
        except RuntimeError as error:
            if self.device == "cpu" or not cuda_error(self.torch, error):
                raise
            # The executor has joined its workers before control reaches here.
            items = item_ids if item_ids is not None else list(range(len(inputs)))
            LOG.warning("Kokoro CUDA batch failed for items %s: %s. Retrying serially.", items, error)
            try:
                self.torch.cuda.synchronize(self.device)
            except RuntimeError as sync_error:
                if not cuda_error(self.torch, sync_error):
                    raise
                LOG.warning("Kokoro CUDA synchronization failed: %s", sync_error)
            return self._batch(inputs, 1)

    def _batch(self, inputs, workers):
        torch = self.torch
        if self.device != "cpu" and workers == 1:
            with torch.cuda.device(self.device), torch.cuda.stream(torch.cuda.default_stream(self.device)):
                return self._synthesize_batch(inputs, workers)
        return self._synthesize_batch(inputs, workers)

    def _synthesize_batch(self, inputs, workers):
        from torchaudio.functional import resample

        torch = self.torch
        prepared = []
        for text, voice in inputs:
            segments = [seg for seg in self.frontends[voice[0]](text) if seg.phonemes]
            if any(len(seg.phonemes) > 510 for seg in segments):
                raise ValueError("Kokoro produced oversized phoneme input")
            if voice not in self.voices:
                self.voices[voice] = torch.load(self.root / "voices" / f"{voice}.pt", map_location="cpu",
                                                weights_only=True).to(self.device)
            prepared.append((segments, self.voices[voice], voice))

        def synthesize(item):
            segments, pack, voice = item
            if not segments:
                return dict(audio=np.empty(0, dtype=np.float32), spoken_form="", phonemes="", graphemes="")
            with torch.inference_mode():
                chunks = []
                for seg in segments:
                    with vocoder_rng(torch, self.device, seg.phonemes, voice):
                        chunks.append(self.model(seg.phonemes, pack[len(seg.phonemes) - 1], speed=1.0))
                audio = resample(torch.cat(chunks), 24_000, 16_000).cpu().numpy().astype(np.float32, copy=False)
            # KPipeline's graphemes are source text. Its phonemes include the G2P
            # expansion, but the public result does not expose expanded words.
            return dict(audio=audio, spoken_form=None, phonemes=" ".join(s.phonemes for s in segments),
                        graphemes=" ".join(s.graphemes for s in segments))

        if self.device == "cpu" or workers == 1:
            return [synthesize(item) for item in prepared]

        def gpu_item(item):
            with torch.cuda.device(self.device), torch.cuda.stream(torch.cuda.Stream(device=self.device)):
                return synthesize(item)

        # KModel's public interface takes one phoneme sequence. Parallel streams
        # submit each host batch without padding or changing Kokoro's duration model.
        torch.cuda.synchronize(self.device)
        with ThreadPoolExecutor(max_workers=min(workers, len(prepared))) as executor:
            return list(executor.map(gpu_item, prepared))


class Nemo:
    CHECKPOINTS = {
        "fastconformer": "stt_en_fastconformer_hybrid_large_streaming_multi.nemo",
        "nemotron": "nemotron-speech-streaming-en-0.6b.nemo",
    }

    def __init__(self, root, device, name):
        import torch
        from nemo.collections.asr.models import ASRModel
        from nemo.collections.asr.parts.utils.streaming_utils import CacheAwareStreamingAudioBuffer
        from omegaconf import open_dict

        self.torch, self.buffer_class = torch, CacheAwareStreamingAudioBuffer
        self.device, self.name = device, name
        self.model = ASRModel.restore_from(str(root / name / self.CHECKPOINTS[name]), map_location=device)
        self.model.to(device).eval()
        if name == "fastconformer":
            self.model.change_decoding_strategy(decoder_type="rnnt")
        cfg = self.model.cfg.decoding
        with open_dict(cfg):
            cfg.strategy = "greedy"
            cfg.fused_batch_size = -1
            cfg.greedy.use_cuda_graph_decoder = False
        self.model.change_decoding_strategy(cfg)
        self.model.preprocessor.featurizer.dither = 0.0
        self.model.preprocessor.featurizer.pad_to = 0

    def decode(self, audio, lookahead, **_):
        featurizer = self.model.preprocessor.featurizer
        normalize = featurizer.normalize
        try:
            return self._decode(audio, lookahead)
        finally:
            featurizer.normalize = normalize

    def _decode(self, audio, lookahead):
        all_words, updates = [], []
        committed, last_words, first_seen = [], [], []
        duration = len(audio) / 16_000
        encoder = self.model.encoder
        context = [70, lookahead // 80]
        encoder.set_default_att_context_size(context)
        with self.torch.inference_mode():
            buffer = self.buffer_class(model=self.model, online_normalization=True,
                                       pad_and_drop_preencoded=False)
            buffer.append_audio(audio)
            channel, time, length = encoder.get_initial_cache_state(batch_size=1)
            previous, predictions = None, None
            chunk_start = 0.0
            for step, (chunk, chunk_lens) in enumerate(buffer):
                final = buffer.is_buffer_empty()
                chunk_end = min(duration, (step + 1) * (lookahead + 80) / 1000)
                predictions, texts, channel, time, length, previous = self.model.conformer_stream_step(
                    processed_signal=chunk.to(self.device), processed_signal_length=chunk_lens.to(self.device),
                    cache_last_channel=channel, cache_last_time=time, cache_last_channel_len=length,
                    keep_all_outputs=final, previous_hypotheses=previous, previous_pred_out=predictions,
                    drop_extra_pre_encoded=encoder.streaming_cfg.drop_extra_pre_encoded if step else 0,
                    return_transcription=True,
                )
                hyp = texts[0]
                words = (hyp.text if hasattr(hyp, "text") else hyp).split()
                # A later BPE token can extend the trailing word. Only commit it
                # on a subsequent word boundary or at end of input.
                stable = words if final else words[:-1]
                if stable[:len(committed)] != committed:
                    raise RuntimeError("NeMo revised words that were already committed")
                for i, word in enumerate(words[len(committed):], len(committed)):
                    if i == len(first_seen):
                        first_seen.append(chunk_start)
                    elif i >= len(last_words) or not word.startswith(last_words[i]):
                        first_seen[i] = chunk_start
                if len(stable) > len(committed):
                    new = stable[len(committed):]
                    all_words.extend(dict(word=w, start_s=first_seen[i], end_s=chunk_end, commit_s=chunk_end)
                                     for i, w in enumerate(new, len(committed)))
                    committed.extend(new)
                    updates.append(dict(time_s=chunk_end, words=new))
                last_words = words
                chunk_start = chunk_end
        return dict(text=" ".join(committed), words=all_words, committed=updates,
                    timestamp_kind="stream_chunk_bounds")


class WhisperLocalAgreement:
    def __init__(self, root, device):
        import sys

        import torch
        from transformers import pipeline

        sys.path.insert(0, str(root / "whisper_streaming"))
        try:
            from whisper_online import HypothesisBuffer
        finally:
            sys.path.pop(0)

        self.buffer_class = HypothesisBuffer
        self.pipeline = pipeline("automatic-speech-recognition", model=str(root / "whisper"),
                                 device=device, torch_dtype=torch.float32 if device == "cpu" else torch.float16)

    def decode(self, audio, **_):
        buffer = self.buffer_class()
        duration = len(audio) / 16_000
        words, updates = [], []
        offset = 0.0

        def record(t, confirmed, tail, final=False):
            words.extend(dict(word=w, start_s=start, end_s=end, commit_s=t) for start, end, w in confirmed)
            updates.append(dict(time_s=t, confirmed_prefix=" ".join(w["word"] for w in words),
                                unconfirmed_tail=" ".join(w for _, _, w in tail),
                                tail_words=[dict(word=w, start_s=start, end_s=end) for start, end, w in tail],
                                final=final))

        for second in range(1, ceil(duration) + 1):
            t = min(second, duration)
            result = self.pipeline(
                {"raw": audio[round(offset * 16_000):round(t * 16_000)], "sampling_rate": 16_000},
                return_timestamps="word", chunk_length_s=25, stride_length_s=(4, 2),
                generate_kwargs={"language": "en", "task": "transcribe"},
            )
            hyp = []
            for part in result["chunks"]:
                start, end = part["timestamp"]
                # HF chunks can lack a final end timestamp. Keep the word and
                # bound its estimated end by the end of audio seen so far.
                start = hyp[-1][1] if start is None and hyp else min(t - offset, max(0.0, start or 0.0))
                end = min(t - offset, max(start, end)) if end is not None else t - offset
                hyp.extend((start, end, w) for w in part["text"].split())
            buffer.insert(hyp, offset)
            record(t, buffer.flush(), buffer.complete())
            # Reuse the reference buffer's segment trimming API. Keep some
            # confirmed context in the next decoding window for continuity.
            if t - offset > 25 and words:
                cutoff = max(w["end_s"] for w in words) - 2
                if cutoff > offset:
                    buffer.pop_commited(cutoff)
                    offset = cutoff
        record(duration, buffer.complete(), [], final=True)
        return dict(text=" ".join(w["word"] for w in words), words=words, partials=updates,
                    timestamp_kind="whisper_word_alignment")
