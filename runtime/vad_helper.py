#!/usr/bin/env python3
"""Silero VAD speech-boundary window packer for Fathom.

Reads a 16 kHz mono WAV file, detects speech timestamps with Silero VAD,
and packs contiguous speech utterances into <= 28 s windows without slicing
mid-sentence. Outputs JSON list of {"start": float, "end": float}.
"""
import json
import sys
import soundfile as sf
import torch
from silero_vad import get_speech_timestamps, load_silero_vad


def pack_speech_windows(wav_path: str, max_window_sec: float = 28.0) -> list[dict]:
    audio, sr = sf.read(wav_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        import librosa
        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        sr = 16000
    duration = len(audio) / float(sr)
    if duration < 0.2:
        return []

    model = load_silero_vad()
    tensor = torch.from_numpy(audio)
    speech = get_speech_timestamps(
        tensor,
        model,
        sampling_rate=sr,
        return_seconds=True,
        min_silence_duration_ms=400,
    )
    if not speech:
        # Pure music / ambient recording without speech: fall back to clean 28 s windows.
        windows = []
        s = 0.0
        while s + 0.5 < duration:
            e = min(s + max_window_sec, duration)
            windows.append({"start": round(s, 3), "end": round(e, 3)})
            if e >= duration:
                break
            s += max_window_sec - 2.0
        return windows

    windows: list[dict] = []
    cur_start = speech[0]["start"]
    cur_end = speech[0]["end"]
    for seg in speech[1:]:
        seg_start = seg["start"]
        seg_end = seg["end"]
        if seg_end - cur_start <= max_window_sec:
            cur_end = seg_end
        else:
            # Flush current window, clamping overly long monologues cleanly.
            s = cur_start
            while cur_end - s > max_window_sec:
                windows.append({"start": round(s, 3), "end": round(s + max_window_sec, 3)})
                s += max_window_sec - 2.0
            windows.append({"start": round(s, 3), "end": round(cur_end, 3)})
            cur_start = seg_start
            cur_end = seg_end

    s = cur_start
    while cur_end - s > max_window_sec:
        windows.append({"start": round(s, 3), "end": round(s + max_window_sec, 3)})
        s += max_window_sec - 2.0
    windows.append({"start": round(s, 3), "end": round(cur_end, 3)})
    return windows


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("[]")
        sys.exit(0)
    print(json.dumps(pack_speech_windows(sys.argv[1])))
