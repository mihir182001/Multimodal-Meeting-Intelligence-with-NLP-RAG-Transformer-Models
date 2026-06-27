# -*- coding: utf-8 -*-
import os
import numpy as np
import soundfile as sf
from scipy.signal import resample
from scipy.fftpack import dct
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize


def extract_audio_chunk(audio_path, start, end):
    data, sample_rate = sf.read(audio_path, always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    start_sample = int(start * sample_rate)
    end_sample = int(end * sample_rate)
    chunk = data[start_sample:end_sample]
    if sample_rate != 16000:
        target_length = int(len(chunk) * 16000 / sample_rate)
        chunk = resample(chunk, target_length)
    return chunk.astype(np.float32)


def extract_mfcc(chunk, sample_rate=16000, n_mfcc=20, n_fft=512, hop_length=160):
    if len(chunk) < n_fft:
        chunk = np.pad(chunk, (0, n_fft - len(chunk)))
    frames = []
    for i in range(0, len(chunk) - n_fft, hop_length):
        frame = chunk[i:i + n_fft]
        windowed = frame * np.hanning(n_fft)
        spectrum = np.abs(np.fft.rfft(windowed))
        log_spectrum = np.log(spectrum + 1e-10)
        mfcc_frame = dct(log_spectrum, type=2, n=n_mfcc, norm='ortho')
        frames.append(mfcc_frame)
    if not frames:
        return np.zeros(n_mfcc * 3)
    frames = np.array(frames)
    mean = frames.mean(axis=0)
    std = frames.std(axis=0)
    delta = np.diff(frames, axis=0, prepend=frames[:1]).mean(axis=0)
    return np.concatenate([mean, std, delta])


def get_embeddings(audio_path, segments):
    embeddings = []
    print(f"Extracting MFCC embeddings for {len(segments)} segments...")
    for i, seg in enumerate(segments):
        start = seg.get("start", 0)
        end = seg.get("end", start + 1)
        if end - start < 0.3:
            end = start + 0.3
        try:
            chunk = extract_audio_chunk(audio_path, start, end)
            embedding = extract_mfcc(chunk)
            embeddings.append(embedding)
            print(f"  Segment {i+1}/{len(segments)} done")
        except Exception as e:
            print(f"  Segment {i} failed: {e}")
            embeddings.append(np.zeros(60))
    return np.array(embeddings)


def cluster_speakers(embeddings, n_speakers=None):
    n = len(embeddings)
    if n < 2:
        return np.zeros(n, dtype=int)
    embeddings_norm = normalize(embeddings)
    if n_speakers is None:
        best_n = 2
        best_score = -1
        max_k = min(5, n - 1)
        for k in range(2, max_k + 1):
            clustering = AgglomerativeClustering(n_clusters=k)
            labels = clustering.fit_predict(embeddings_norm)
            try:
                score = silhouette_score(embeddings_norm, labels)
                if score > best_score:
                    best_score = score
                    best_n = k
            except Exception:
                pass
        n_speakers = best_n
        print(f"Auto-detected {n_speakers} speakers (silhouette: {best_score:.3f})")
    clustering = AgglomerativeClustering(n_clusters=n_speakers)
    return clustering.fit_predict(embeddings_norm)


def diarise(audio_path, segments, n_speakers=None):
    print("Starting speaker diarisation...")
    embeddings = get_embeddings(audio_path, segments)
    labels = cluster_speakers(embeddings, n_speakers)
    labelled = []
    for seg, label in zip(segments, labels):
        new_seg = dict(seg)
        new_seg["speaker"] = f"Speaker {int(label) + 1}"
        labelled.append(new_seg)
    print(f"Diarisation complete - {len(set(labels))} speakers found")
    return labelled


def format_transcript(segments):
    lines = []
    for seg in segments:
        speaker = seg.get("speaker", "Unknown")
        start = seg.get("start", 0)
        text = seg.get("text", "").strip()
        lines.append(f"[{speaker} at {start:.1f}s]: {text}")
    return "\n".join(lines)


if __name__ == "__main__":
    test_segments = [
        {"start": 0,  "end": 5,  "text": "This is my voice on the left."},
        {"start": 5,  "end": 10, "text": "This is my voice on the right."},
        {"start": 10, "end": 15, "text": "This is my voice in the center."},
        {"start": 15, "end": 20, "text": "My voice will be out of phase."},
    ]
    audio_path = "test_audio.mp3"
    if not os.path.exists(audio_path):
        print(f"Audio not found at {audio_path}")
    else:
        labelled = diarise(audio_path, test_segments)
        print("\nLabelled transcript:")
        print(format_transcript(labelled))
