"""
Standalone Evaluation & Interpretability of the Pretrained Content Encoder.

Implements all evaluation sections from implementation_enc.md:
  §3.1 - Content verification via DTW (needs pairs of WAVs)
  §3.2 - Speaker-ID leakage probe (needs multi-speaker WAVs)
  §5   - Temporal structure / segment consistency (energy-based, no MFA needed)
  §6.6 - PPG vs F0 overlay (single WAV)
  §2   - Phoneme discriminability probe (needs MFA TextGrids)
  §6.1 - Phoneme-colored PCA/UMAP scatter (needs MFA TextGrids)
  §6.2 - Phoneme centroid dendrogram (needs MFA TextGrids)
  §6.3 - Confusion matrix from phone probe (needs MFA TextGrids)
  §6.4 - Multi-attribute probing table (needs MFA TextGrids)
  §6.5 - Nearest-neighbor spot-check (needs MFA TextGrids)

Usage:
  # Run everything possible with a single WAV (§5, §6.6):
  python evaluate_content_encoder.py --wav 9.wav

  # Run with a directory of speaker-organized WAVs (adds §3.1, §3.2):
  python evaluate_content_encoder.py --wav_dir eval_data/

  # Run with MFA TextGrids available (adds §2, §6.1-§6.5):
  python evaluate_content_encoder.py --wav_dir eval_data/ --textgrid_dir eval_data/textgrids/

Data directory structure for multi-speaker evaluation:
  eval_data/
    speaker1/
      song_a.wav        # same song name across speakers = same content (§3.1)
      song_b.wav
    speaker2/
      song_a.wav        # paired with speaker1/song_a.wav
      song_c.wav
    textgrids/          # optional: MFA output TextGrids
      speaker1/
        song_a.TextGrid
        ...
"""

import os
import sys
import argparse
import json
import warnings
import numpy as np
import torch
import yaml

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from collections import defaultdict
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                             roc_auc_score, roc_curve)
from scipy.spatial.distance import cosine, pdist, squareform, cdist
from scipy.cluster.hierarchy import dendrogram, linkage

warnings.filterwarnings('ignore', category=FutureWarning)

# ═══════════════════════════════════════════════════════════════════════════
# SHARED UTILITIES (reused from test_content_encoder.py)
# ═══════════════════════════════════════════════════════════════════════════

def load_hparams_from_config(config_path):
    """Load hparams directly from the checkpoint config.yaml file."""
    with open(config_path, 'r') as f:
        hparams_dict = yaml.safe_load(f)
    from utils.hparams import hparams
    hparams.clear()
    hparams.update(hparams_dict)
    return hparams


def wav_to_mel(wav_path, hparams_dict):
    """Convert WAV to mel-spectrogram using the NSVB pipeline."""
    import librosa
    sr = hparams_dict['audio_sample_rate']
    wav, _ = librosa.core.load(wav_path, sr=sr)
    x_stft = librosa.stft(wav, n_fft=hparams_dict['fft_size'],
                           hop_length=hparams_dict['hop_size'],
                           win_length=hparams_dict['win_size'],
                           window='hann', pad_mode='constant')
    spc = np.abs(x_stft)
    fmin = 0 if hparams_dict['fmin'] == -1 else hparams_dict['fmin']
    fmax = sr / 2 if hparams_dict['fmax'] == -1 else hparams_dict['fmax']
    mel_basis = librosa.filters.mel(sr=sr, n_fft=hparams_dict['fft_size'],
                                    n_mels=hparams_dict['audio_num_mel_bins'],
                                    fmin=fmin, fmax=fmax)
    mel = mel_basis @ spc
    eps = float(hparams_dict.get('wav2spec_eps', 1e-10))
    mel = np.log10(np.maximum(eps, mel)).T  # [T, 80]
    return mel, wav, sr


def build_and_load_model(ckpt_path, hparams_dict, device):
    """Build VCASR model and load pretrained weights."""
    from modules.voice_conversion.vc_modules import VCASR
    dict_size = hparams_dict.get('word_size', 1000)
    n_mel_bins = hparams_dict.get('audio_num_mel_bins', 80)
    model = VCASR(dict_size, n_mel_bins)
    model = model.to(device)

    checkpoint = torch.load(ckpt_path, map_location='cpu')
    state_dict = checkpoint['state_dict']
    model_state = {k[len('model.'):]: v for k, v in state_dict.items()
                   if k.startswith('model.')}
    if len(model_state) == 0:
        model_state = state_dict
    model.load_state_dict(model_state, strict=False)
    model.eval()
    print(f"  ✓ Model loaded from {ckpt_path}")
    return model


@torch.no_grad()
def extract_ppg(model, mel, device):
    """Extract PPG [T', 256] from mel [T, 80]."""
    mel_tensor = torch.FloatTensor(mel).unsqueeze(0).to(device)
    result = model(mel_tensor, prev_tokens=None)
    return result['h_content'][0].cpu().numpy()  # [T', 256]


def extract_f0(wav, sr, hop_size):
    """Extract F0 using librosa pyin."""
    import librosa
    f0, voiced_flag, voiced_prob = librosa.pyin(
        wav, fmin=80, fmax=750, sr=sr, hop_length=hop_size)
    f0 = np.nan_to_num(f0, nan=0.0)
    return f0, voiced_flag


def energy_boundaries(mel, threshold_percentile=30, min_gap_frames=5):
    """Detect acoustic boundaries from energy drops in mel-spectrogram.
    Returns boundary frame indices (approximate phone/syllable boundaries)."""
    energy = np.sum(np.power(10, mel), axis=-1)  # undo log, sum mel bins
    energy_smooth = np.convolve(energy, np.ones(5)/5, mode='same')
    # Compute energy delta (derivative)
    delta = np.abs(np.diff(energy_smooth, prepend=energy_smooth[0]))
    threshold = np.percentile(delta, 100 - threshold_percentile)
    peaks = np.where(delta > threshold)[0]
    # Remove boundaries too close together
    if len(peaks) == 0:
        return np.array([0, len(mel)-1])
    filtered = [peaks[0]]
    for p in peaks[1:]:
        if p - filtered[-1] >= min_gap_frames:
            filtered.append(p)
    return np.array(filtered)


def parse_textgrid(tg_path, tier_name='phones'):
    """Parse a Praat TextGrid file for phone intervals.
    Returns list of (start_sec, end_sec, label)."""
    intervals = []
    with open(tg_path, 'r', encoding='utf-8', errors='replace') as f:
        lines = f.readlines()

    in_target_tier = False
    reading_intervals = False
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if 'name =' in line.lower() and tier_name.lower() in line.lower():
            in_target_tier = True
        elif in_target_tier and 'intervals [' in line:
            reading_intervals = True
        elif reading_intervals and 'xmin =' in line.lower():
            xmin = float(line.split('=')[1].strip())
            i += 1
            xmax = float(lines[i].strip().split('=')[1].strip())
            i += 1
            text = lines[i].strip().split('=')[1].strip().strip('"').strip()
            if text and text not in ('', 'sp', 'sil', ''):
                intervals.append((xmin, xmax, text))
        elif in_target_tier and 'item [' in line and reading_intervals:
            break  # next tier
        i += 1
    return intervals


def sec_to_ppg_frame(t_sec, hop_size, sr, stride=2):
    """Convert time in seconds to PPG frame index."""
    mel_frame = int(t_sec * sr / hop_size)
    return mel_frame // stride


# ═══════════════════════════════════════════════════════════════════════════
# §6.6 — PPG vs F0 Overlay (no MFA needed, works with single WAV)
# ═══════════════════════════════════════════════════════════════════════════

def eval_f0_overlay(ppg, wav, sr, hop_size, output_dir, wav_name):
    """§6.6: Overlay PPG trajectory (PC1) against F0 contour to show
    they don't correlate — confirming content/pitch disentanglement."""
    print(f"\n{'='*70}")
    print(f"§6.6 — PPG vs F0 Overlay ({wav_name})")
    print(f"{'='*70}")

    f0, voiced = extract_f0(wav, sr, hop_size)
    # Align time axes
    ppg_frames = ppg.shape[0]
    f0_frames = len(f0)

    # PPG has 2x downsampling → each PPG frame = 2 mel frames
    ppg_time = np.arange(ppg_frames) * (hop_size * 2 / sr)
    f0_time = np.arange(f0_frames) * (hop_size / sr)

    # Compute PPG PC1 and L2 norm as scalar trajectories
    pca = PCA(n_components=1)
    ppg_pc1 = pca.fit_transform(ppg)[:, 0]
    ppg_norm = np.linalg.norm(ppg, axis=-1)

    fig, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True)

    # F0 contour
    ax = axes[0]
    f0_plot = f0.copy()
    f0_plot[f0_plot == 0] = np.nan
    ax.plot(f0_time, f0_plot, color='#E91E63', linewidth=1.5, label='F0 (Hz)')
    ax.set_ylabel('F0 (Hz)', fontsize=11)
    ax.set_title('Pitch (F0) Contour', fontsize=13, fontweight='bold')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)

    # PPG PC1
    ax = axes[1]
    ax.plot(ppg_time, ppg_pc1, color='#2196F3', linewidth=1.5, label='PPG PC1')
    ax.set_ylabel('PPG PC1', fontsize=11)
    ax.set_title('Content Encoder — First Principal Component', fontsize=13, fontweight='bold')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)

    # PPG L2 norm
    ax = axes[2]
    ax.plot(ppg_time, ppg_norm, color='#4CAF50', linewidth=1.5, label='PPG L2 Norm')
    ax.set_ylabel('L2 Norm', fontsize=11)
    ax.set_xlabel('Time (s)', fontsize=11)
    ax.set_title('Content Encoder — Per-Frame Embedding Magnitude', fontsize=13, fontweight='bold')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(output_dir, f'f0_vs_ppg_{wav_name}.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {out_path}")

    # Compute correlation (downsample F0 to PPG rate for comparison)
    f0_downsampled = np.interp(ppg_time, f0_time, f0)
    voiced_mask = f0_downsampled > 0
    if voiced_mask.sum() > 10:
        corr_pc1 = np.corrcoef(f0_downsampled[voiced_mask], ppg_pc1[voiced_mask])[0, 1]
        corr_norm = np.corrcoef(f0_downsampled[voiced_mask], ppg_norm[voiced_mask])[0, 1]
        print(f"  Correlation (voiced frames only):")
        print(f"    F0 vs PPG-PC1:    r = {corr_pc1:.4f}  ({'low ✓' if abs(corr_pc1) < 0.3 else 'moderate ⚠' if abs(corr_pc1) < 0.6 else 'high ✗'})")
        print(f"    F0 vs PPG-Norm:   r = {corr_norm:.4f}  ({'low ✓' if abs(corr_norm) < 0.3 else 'moderate ⚠' if abs(corr_norm) < 0.6 else 'high ✗'})")
        return {'f0_ppg_pc1_corr': corr_pc1, 'f0_ppg_norm_corr': corr_norm}
    else:
        print(f"  ⚠ Not enough voiced frames for correlation analysis")
        return {}


# ═══════════════════════════════════════════════════════════════════════════
# §5 — Temporal Structure / Segment Consistency (energy-based fallback)
# ═══════════════════════════════════════════════════════════════════════════

def eval_temporal_structure(ppg, mel, output_dir, wav_name, phone_labels=None,
                            hop_size=128, sr=22050):
    """§5: Compute within-segment vs cross-boundary cosine similarity.
    Uses energy-based boundaries if phone_labels not available."""
    print(f"\n{'='*70}")
    print(f"§5 — Temporal Structure ({wav_name})")
    print(f"{'='*70}")

    if phone_labels is not None:
        # Use phone labels at PPG frame rate
        labels = phone_labels
        label_type = "MFA phone labels"
    else:
        # Energy-based boundary detection (fallback)
        boundaries = energy_boundaries(mel)
        ppg_boundaries = set(b // 2 for b in boundaries)  # mel→PPG frame
        # Assign segment IDs
        labels = np.zeros(ppg.shape[0], dtype=int)
        seg_id = 0
        for t in range(ppg.shape[0]):
            if t in ppg_boundaries:
                seg_id += 1
            labels[t] = seg_id
        label_type = f"energy-based boundaries ({len(ppg_boundaries)} detected)"

    print(f"  Boundary source: {label_type}")

    # Compute consecutive-frame cosine similarities
    within_sims = []
    boundary_sims = []
    for t in range(len(ppg) - 1):
        sim = 1 - cosine(ppg[t], ppg[t + 1])
        if labels[t] == labels[t + 1]:
            within_sims.append(sim)
        else:
            boundary_sims.append(sim)

    within_mean = np.mean(within_sims) if within_sims else 0
    boundary_mean = np.mean(boundary_sims) if boundary_sims else 0
    gap = within_mean - boundary_mean

    print(f"  Within-segment mean cos-sim:  {within_mean:.4f}  ({len(within_sims)} pairs)")
    print(f"  Cross-boundary mean cos-sim:  {boundary_mean:.4f}  ({len(boundary_sims)} pairs)")
    print(f"  Gap (within - boundary):      {gap:.4f}  ({'good ✓' if gap > 0.01 else 'weak ⚠'})")

    # Visualization: per-frame similarity curve with boundaries marked
    all_sims = []
    for t in range(len(ppg) - 1):
        all_sims.append(1 - cosine(ppg[t], ppg[t + 1]))

    fig, ax = plt.subplots(figsize=(16, 4))
    ax.plot(all_sims, color='#2196F3', linewidth=1, alpha=0.8)
    ax.fill_between(range(len(all_sims)), all_sims, alpha=0.2, color='#2196F3')

    # Mark boundaries
    for t in range(len(labels) - 1):
        if labels[t] != labels[t + 1]:
            ax.axvline(x=t, color='red', alpha=0.4, linewidth=0.8)

    ax.axhline(y=within_mean, color='green', linestyle='--', alpha=0.7,
               label=f'Within-seg mean ({within_mean:.3f})')
    ax.axhline(y=boundary_mean, color='red', linestyle='--', alpha=0.7,
               label=f'Cross-boundary mean ({boundary_mean:.3f})')
    ax.set_xlabel('PPG Frame', fontsize=11)
    ax.set_ylabel('Cosine Similarity', fontsize=11)
    ax.set_title(f'Consecutive-Frame Similarity (red lines = boundaries) — {wav_name}',
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path = os.path.join(output_dir, f'temporal_structure_{wav_name}.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {out_path}")

    return {'within_sim': within_mean, 'boundary_sim': boundary_mean, 'gap': gap}


# ═══════════════════════════════════════════════════════════════════════════
# §3.1 — Content Verification via DTW Distance
# ═══════════════════════════════════════════════════════════════════════════

def ppg_dtw_distance(ppg_a, ppg_b):
    """Normalized DTW cost between two PPG sequences using cosine distance."""
    from fastdtw import fastdtw
    dist, path = fastdtw(ppg_a, ppg_b, dist=cosine, radius=10)
    return dist / len(path)


def eval_content_verification(ppg_dict, speaker_song_map, output_dir):
    """§3.1: Content verification — same-content pairs should have lower DTW
    distance than different-content pairs.
    ppg_dict: {(speaker, song): ppg_array}
    speaker_song_map: {speaker: [song_names]}"""
    print(f"\n{'='*70}")
    print(f"§3.1 — Content Verification via DTW")
    print(f"{'='*70}")

    # Build pairs
    positive_pairs = []  # same song, different speakers
    negative_pairs = []  # different songs

    speakers = list(speaker_song_map.keys())
    for i, spk_a in enumerate(speakers):
        for spk_b in speakers[i+1:]:
            songs_a = set(speaker_song_map[spk_a])
            songs_b = set(speaker_song_map[spk_b])
            common = songs_a & songs_b
            for song in common:
                positive_pairs.append(((spk_a, song), (spk_b, song)))
            # Negative: different songs between these speakers
            for sa in songs_a:
                for sb in songs_b:
                    if sa != sb:
                        negative_pairs.append(((spk_a, sa), (spk_b, sb)))

    print(f"  Positive pairs (same content): {len(positive_pairs)}")
    print(f"  Negative pairs (diff content): {len(negative_pairs)}")

    if len(positive_pairs) == 0 or len(negative_pairs) == 0:
        print("  ⚠ Need at least 1 positive and 1 negative pair. Skipping.")
        print("    Ensure multiple speakers have WAVs with the SAME filename for positive pairs.")
        return {}

    scores, labels = [], []
    print(f"  Computing DTW distances...")
    for (ka, kb) in positive_pairs:
        if ka in ppg_dict and kb in ppg_dict:
            d = ppg_dtw_distance(ppg_dict[ka], ppg_dict[kb])
            scores.append(d)
            labels.append(1)
            print(f"    + {ka[0]}/{ka[1]} ↔ {kb[0]}/{kb[1]}: dist={d:.4f}")

    for (ka, kb) in negative_pairs[:len(positive_pairs) * 3]:  # limit negatives
        if ka in ppg_dict and kb in ppg_dict:
            d = ppg_dtw_distance(ppg_dict[ka], ppg_dict[kb])
            scores.append(d)
            labels.append(0)
            print(f"    - {ka[0]}/{ka[1]} ↔ {kb[0]}/{kb[1]}: dist={d:.4f}")

    scores = np.array(scores)
    labels = np.array(labels)

    if len(set(labels)) < 2:
        print("  ⚠ Need both positive and negative pairs with valid PPGs. Skipping.")
        return {}

    # AUC and EER
    auc = roc_auc_score(labels, -scores)  # negate: lower distance = same content
    fpr, tpr, _ = roc_curve(labels, -scores)
    fnr = 1 - tpr
    eer_idx = np.nanargmin(np.abs(fnr - fpr))
    eer = fpr[eer_idx]

    print(f"\n  Results:")
    print(f"    AUC-ROC: {auc:.3f}  ({'good ✓' if auc > 0.8 else 'moderate ⚠' if auc > 0.6 else 'poor ✗'})")
    print(f"    EER:     {eer:.3f}  ({'good ✓' if eer < 0.2 else 'moderate ⚠' if eer < 0.35 else 'poor ✗'})")

    # Plot score distributions
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    pos_scores = scores[labels == 1]
    neg_scores = scores[labels == 0]
    ax.hist(pos_scores, bins=20, alpha=0.7, color='#4CAF50', label='Same content', density=True)
    ax.hist(neg_scores, bins=20, alpha=0.7, color='#F44336', label='Diff content', density=True)
    ax.set_xlabel('Normalized DTW Distance', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.set_title('Content Verification Score Distribution', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(fpr, tpr, color='#2196F3', linewidth=2)
    ax.plot([0, 1], [0, 1], '--', color='gray', alpha=0.5)
    ax.scatter(fpr[eer_idx], tpr[eer_idx], color='red', s=80, zorder=5,
               label=f'EER = {eer:.3f}')
    ax.set_xlabel('FPR', fontsize=11)
    ax.set_ylabel('TPR', fontsize=11)
    ax.set_title(f'ROC Curve (AUC = {auc:.3f})', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(output_dir, 'content_verification.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {out_path}")

    return {'auc': auc, 'eer': eer}


# ═══════════════════════════════════════════════════════════════════════════
# §3.2 — Speaker-ID Leakage Probe
# ═══════════════════════════════════════════════════════════════════════════

def run_linear_probe(X_train, y_train, X_test, y_test, name=""):
    """Train a linear classifier and return metrics."""
    clf = LogisticRegression(max_iter=3000, multi_class='multinomial',
                             solver='lbfgs', C=1.0)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average='macro', zero_division=0)
    return clf, preds, acc, f1


def eval_speaker_probe(ppg_dict, mel_dict, speaker_song_map, output_dir):
    """§3.2: Speaker-ID leakage probe — try to predict speaker from PPG frames.
    A good content encoder should make this near chance-level."""
    print(f"\n{'='*70}")
    print(f"§3.2 — Speaker-ID Leakage Probe")
    print(f"{'='*70}")

    speakers = sorted(speaker_song_map.keys())
    num_speakers = len(speakers)
    if num_speakers < 2:
        print(f"  ⚠ Need ≥2 speakers, found {num_speakers}. Skipping.")
        return {}

    spk_to_id = {s: i for i, s in enumerate(speakers)}

    # Collect all frames with speaker labels, split by utterance
    all_ppg, all_mel, all_labels, all_utt_ids = [], [], [], []
    utt_id = 0
    for spk in speakers:
        for song in speaker_song_map[spk]:
            key = (spk, song)
            if key in ppg_dict and key in mel_dict:
                ppg = ppg_dict[key]
                mel = mel_dict[key]
                # Downsample mel to match PPG rate (stride 2)
                mel_ds = mel[::2][:ppg.shape[0]]
                n = min(len(ppg), len(mel_ds))
                all_ppg.append(ppg[:n])
                all_mel.append(mel_ds[:n])
                all_labels.append(np.full(n, spk_to_id[spk]))
                all_utt_ids.append(np.full(n, utt_id))
                utt_id += 1

    if utt_id < 4:
        print(f"  ⚠ Need ≥4 utterances for train/test split, found {utt_id}. Skipping.")
        return {}

    X_ppg = np.concatenate(all_ppg)
    X_mel = np.concatenate(all_mel)
    y = np.concatenate(all_labels)
    utt_ids = np.concatenate(all_utt_ids)

    # Split at utterance level (not frame level!)
    unique_utts = np.unique(utt_ids)
    np.random.seed(42)
    np.random.shuffle(unique_utts)
    split = max(1, len(unique_utts) // 4)
    test_utts = set(unique_utts[:split])
    train_mask = np.array([u not in test_utts for u in utt_ids])
    test_mask = ~train_mask

    print(f"  Speakers: {num_speakers} {speakers}")
    print(f"  Total frames: {len(y)} | Train: {train_mask.sum()} | Test: {test_mask.sum()}")
    print(f"  Chance level: {1/num_speakers:.3f}")

    # PPG probe
    _, _, ppg_acc, ppg_f1 = run_linear_probe(
        X_ppg[train_mask], y[train_mask], X_ppg[test_mask], y[test_mask], "PPG")
    # Mel baseline probe
    _, _, mel_acc, mel_f1 = run_linear_probe(
        X_mel[train_mask], y[train_mask], X_mel[test_mask], y[test_mask], "Mel")

    chance = 1 / num_speakers
    print(f"\n  Results (Speaker-ID Probe):")
    print(f"    {'Repr':>10s}  {'Accuracy':>10s}  {'Macro-F1':>10s}")
    print(f"    {'PPG':>10s}  {ppg_acc:>10.3f}  {ppg_f1:>10.3f}  {'(near chance ✓)' if ppg_acc < chance * 2 else '(leaks speaker ⚠)'}")
    print(f"    {'Raw Mel':>10s}  {mel_acc:>10.3f}  {mel_f1:>10.3f}")
    print(f"    {'Chance':>10s}  {chance:>10.3f}")

    # Bar chart
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(2)
    bars = ax.bar(x, [ppg_acc, mel_acc], color=['#2196F3', '#FF9800'], width=0.5)
    ax.axhline(y=chance, color='red', linestyle='--', label=f'Chance = {chance:.3f}')
    ax.set_xticks(x)
    ax.set_xticklabels(['PPG', 'Raw Mel'], fontsize=12)
    ax.set_ylabel('Speaker-ID Accuracy', fontsize=12)
    ax.set_title('Speaker-ID Leakage Probe\n(lower PPG = better disentanglement)',
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    for bar, val in zip(bars, [ppg_acc, mel_acc]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.3f}', ha='center', fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    out_path = os.path.join(output_dir, 'speaker_probe.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {out_path}")

    return {'ppg_spk_acc': ppg_acc, 'mel_spk_acc': mel_acc, 'chance': chance}


# ═══════════════════════════════════════════════════════════════════════════
# §2 — Phoneme Discriminability Probe (needs MFA TextGrids)
# ═══════════════════════════════════════════════════════════════════════════

def get_frame_phone_labels(intervals, num_ppg_frames, hop_size, sr, stride=2):
    """Map MFA phone intervals to per-PPG-frame labels."""
    labels = ['SIL'] * num_ppg_frames
    for (start, end, phone) in intervals:
        f_start = sec_to_ppg_frame(start, hop_size, sr, stride)
        f_end = sec_to_ppg_frame(end, hop_size, sr, stride)
        for f in range(max(0, f_start), min(num_ppg_frames, f_end)):
            labels[f] = phone
    return labels


BROAD_CLASS_MAP = {
    'AA': 'vowel', 'AE': 'vowel', 'AH': 'vowel', 'AO': 'vowel', 'AW': 'vowel',
    'AY': 'vowel', 'EH': 'vowel', 'ER': 'vowel', 'EY': 'vowel', 'IH': 'vowel',
    'IY': 'vowel', 'OW': 'vowel', 'OY': 'vowel', 'UH': 'vowel', 'UW': 'vowel',
    'B': 'stop', 'D': 'stop', 'G': 'stop', 'K': 'stop', 'P': 'stop', 'T': 'stop',
    'CH': 'affricate', 'JH': 'affricate',
    'DH': 'fricative', 'F': 'fricative', 'HH': 'fricative', 'S': 'fricative',
    'SH': 'fricative', 'TH': 'fricative', 'V': 'fricative', 'Z': 'fricative',
    'ZH': 'fricative',
    'L': 'liquid', 'R': 'liquid', 'W': 'liquid', 'Y': 'liquid',
    'M': 'nasal', 'N': 'nasal', 'NG': 'nasal',
    'SIL': 'silence', 'sp': 'silence', 'sil': 'silence', '': 'silence',
}


def eval_phone_probe(all_ppg_frames, all_mel_frames, all_phone_labels,
                     all_utt_ids, output_dir):
    """§2 + §6.3 + §6.4: Phone discriminability probe, confusion matrix,
    and multi-attribute probing table."""
    print(f"\n{'='*70}")
    print(f"§2 — Phoneme Discriminability Probe")
    print(f"{'='*70}")

    X_ppg = np.array(all_ppg_frames)
    X_mel = np.array(all_mel_frames)
    y_phone = np.array(all_phone_labels)
    utt_ids = np.array(all_utt_ids)

    # Filter silence
    mask = np.array([p not in ('SIL', 'sp', 'sil', '') for p in y_phone])
    X_ppg, X_mel, y_phone, utt_ids = X_ppg[mask], X_mel[mask], y_phone[mask], utt_ids[mask]

    # Strip stress markers (e.g. 'AH0' → 'AH')
    y_phone = np.array([p.rstrip('012') for p in y_phone])

    unique_phones = sorted(set(y_phone))
    print(f"  Phones: {len(unique_phones)} classes | Frames: {len(y_phone)}")

    # Utterance-level train/test split
    unique_utts = np.unique(utt_ids)
    np.random.seed(42)
    np.random.shuffle(unique_utts)
    split = max(1, len(unique_utts) // 4)
    test_utts = set(unique_utts[:split])
    train_mask = np.array([u not in test_utts for u in utt_ids])
    test_mask = ~train_mask

    if test_mask.sum() < 10 or train_mask.sum() < 10:
        print("  ⚠ Not enough data for train/test split. Skipping.")
        return {}

    # §2: Phone identity probe
    clf_ppg, preds_ppg, acc_ppg, f1_ppg = run_linear_probe(
        X_ppg[train_mask], y_phone[train_mask], X_ppg[test_mask], y_phone[test_mask])
    _, _, acc_mel, f1_mel = run_linear_probe(
        X_mel[train_mask], y_phone[train_mask], X_mel[test_mask], y_phone[test_mask])

    chance = 1 / len(unique_phones)
    print(f"\n  Phone Identity Probe:")
    print(f"    {'Repr':>10s}  {'Accuracy':>10s}  {'Macro-F1':>10s}")
    print(f"    {'PPG':>10s}  {acc_ppg:>10.3f}  {f1_ppg:>10.3f}")
    print(f"    {'Raw Mel':>10s}  {acc_mel:>10.3f}  {f1_mel:>10.3f}")
    print(f"    {'Chance':>10s}  {chance:>10.3f}")

    results = {
        'phone_acc_ppg': acc_ppg, 'phone_f1_ppg': f1_ppg,
        'phone_acc_mel': acc_mel, 'phone_f1_mel': f1_mel,
    }

    # §6.3: Confusion matrix
    test_phones = y_phone[test_mask]
    # Use only phones present in test set
    test_unique = sorted(set(test_phones))
    cm = confusion_matrix(test_phones, preds_ppg, labels=test_unique, normalize='true')

    try:
        import seaborn as sns
        fig, ax = plt.subplots(figsize=(max(8, len(test_unique)*0.5),
                                        max(6, len(test_unique)*0.4)))
        sns.heatmap(cm, xticklabels=test_unique, yticklabels=test_unique,
                    cmap='viridis', ax=ax, square=True, linewidths=0.5,
                    cbar_kws={'label': 'Proportion'})
        ax.set_xlabel('Predicted Phone', fontsize=11)
        ax.set_ylabel('True Phone', fontsize=11)
        ax.set_title('Phone Probe Confusion Matrix (PPG)', fontsize=13, fontweight='bold')
        plt.tight_layout()
        out_path = os.path.join(output_dir, 'phone_confusion_matrix.png')
        plt.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  ✓ §6.3 Confusion matrix saved: {out_path}")
    except ImportError:
        print("  ⚠ seaborn not installed, skipping confusion matrix plot")

    # §6.4: Multi-attribute probing table
    print(f"\n  §6.4 — Multi-Attribute Probing Table:")
    probe_results = [('Phone identity', acc_ppg, acc_mel, chance)]

    # Broad phonetic class
    y_broad = np.array([BROAD_CLASS_MAP.get(p, 'other') for p in y_phone])
    broad_mask = y_broad != 'silence'
    if broad_mask.sum() > 100:
        _, _, bc_ppg, _ = run_linear_probe(
            X_ppg[train_mask & broad_mask], y_broad[train_mask & broad_mask],
            X_ppg[test_mask & broad_mask], y_broad[test_mask & broad_mask])
        _, _, bc_mel, _ = run_linear_probe(
            X_mel[train_mask & broad_mask], y_broad[train_mask & broad_mask],
            X_mel[test_mask & broad_mask], y_broad[test_mask & broad_mask])
        n_broad = len(set(y_broad[broad_mask]))
        probe_results.append(('Broad phon. class', bc_ppg, bc_mel, 1/n_broad))
        results['broad_class_acc_ppg'] = bc_ppg

    print(f"\n    {'Attribute':>25s}  {'PPG':>8s}  {'Mel':>8s}  {'Chance':>8s}")
    print(f"    {'-'*25}  {'-'*8}  {'-'*8}  {'-'*8}")
    for name, ppg_v, mel_v, ch in probe_results:
        print(f"    {name:>25s}  {ppg_v:>8.3f}  {mel_v:>8.3f}  {ch:>8.3f}")

    return results


# ═══════════════════════════════════════════════════════════════════════════
# §6.1 — Phoneme-Colored PCA/UMAP Scatter (needs MFA)
# ═══════════════════════════════════════════════════════════════════════════

def eval_phoneme_scatter(all_ppg_frames, all_phone_labels, output_dir):
    """§6.1: PCA and optional UMAP scatter colored by phoneme identity."""
    print(f"\n{'='*70}")
    print(f"§6.1 — Phoneme-Colored Embedding Scatter")
    print(f"{'='*70}")

    X = np.array(all_ppg_frames)
    labels = np.array([p.rstrip('012') for p in all_phone_labels])
    mask = np.array([p not in ('SIL', 'sp', 'sil', '') for p in labels])
    X, labels = X[mask], labels[mask]

    # Subsample if too many frames
    if len(X) > 5000:
        idx = np.random.choice(len(X), 5000, replace=False)
        X, labels = X[idx], labels[idx]

    unique = sorted(set(labels))
    cmap = plt.get_cmap('tab20', min(len(unique), 20))

    # PCA
    pca = PCA(n_components=2)
    X_2d = pca.fit_transform(X)

    fig, ax = plt.subplots(figsize=(12, 9))
    for i, ph in enumerate(unique):
        m = labels == ph
        ax.scatter(X_2d[m, 0], X_2d[m, 1], label=ph, s=15, alpha=0.6,
                   color=cmap(i % 20), edgecolors='none')
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)', fontsize=11)
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)', fontsize=11)
    ax.set_title('PPG Frames Colored by Phoneme Identity (PCA)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=7, ncol=3, bbox_to_anchor=(1.02, 1), loc='upper left',
              markerscale=2)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path = os.path.join(output_dir, 'phoneme_scatter_pca.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ PCA scatter saved: {out_path}")

    # Try UMAP
    try:
        import umap
        reducer = umap.UMAP(n_components=2, n_neighbors=30, min_dist=0.3, random_state=42)
        X_umap = reducer.fit_transform(X)

        fig, ax = plt.subplots(figsize=(12, 9))
        for i, ph in enumerate(unique):
            m = labels == ph
            ax.scatter(X_umap[m, 0], X_umap[m, 1], label=ph, s=15, alpha=0.6,
                       color=cmap(i % 20), edgecolors='none')
        ax.set_xlabel('UMAP-1', fontsize=11)
        ax.set_ylabel('UMAP-2', fontsize=11)
        ax.set_title('PPG Frames Colored by Phoneme Identity (UMAP)', fontsize=14, fontweight='bold')
        ax.legend(fontsize=7, ncol=3, bbox_to_anchor=(1.02, 1), loc='upper left',
                  markerscale=2)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        out_path = os.path.join(output_dir, 'phoneme_scatter_umap.png')
        plt.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  ✓ UMAP scatter saved: {out_path}")
    except ImportError:
        print("  ⚠ umap-learn not installed, skipping UMAP scatter. Install with: pip install umap-learn")


# ═══════════════════════════════════════════════════════════════════════════
# §6.2 — Phoneme Centroid Dendrogram
# ═══════════════════════════════════════════════════════════════════════════

def eval_centroid_dendrogram(all_ppg_frames, all_phone_labels, output_dir):
    """§6.2: Hierarchical clustering of per-phoneme centroid PPG vectors."""
    print(f"\n{'='*70}")
    print(f"§6.2 — Phoneme Centroid Dendrogram")
    print(f"{'='*70}")

    X = np.array(all_ppg_frames)
    labels = np.array([p.rstrip('012') for p in all_phone_labels])
    mask = np.array([p not in ('SIL', 'sp', 'sil', '') for p in labels])
    X, labels = X[mask], labels[mask]

    unique = sorted(set(labels))
    if len(unique) < 3:
        print("  ⚠ Need ≥3 phone classes for dendrogram. Skipping.")
        return

    # Compute centroids
    centroids = {}
    for ph in unique:
        centroids[ph] = X[labels == ph].mean(axis=0)

    phones = list(centroids.keys())
    C = np.stack([centroids[p] for p in phones])

    # Color labels by broad class
    colors = {'vowel': '#E91E63', 'stop': '#2196F3', 'fricative': '#4CAF50',
              'nasal': '#FF9800', 'liquid': '#9C27B0', 'affricate': '#00BCD4',
              'other': '#607D8B', 'silence': '#9E9E9E'}

    phone_colors = [colors.get(BROAD_CLASS_MAP.get(p, 'other'), '#607D8B') for p in phones]

    Z = linkage(C, method='average', metric='cosine')

    fig, ax = plt.subplots(figsize=(max(14, len(phones)*0.6), 6))
    dn = dendrogram(Z, labels=phones, ax=ax, leaf_rotation=90, leaf_font_size=9)
    ax.set_title('Hierarchical Clustering of Phoneme-Centroid PPG Vectors',
                 fontsize=14, fontweight='bold')
    ax.set_ylabel('Cosine Distance', fontsize=11)

    # Color leaf labels by broad class
    xlbls = ax.get_xmajorticklabels()
    for lbl in xlbls:
        ph = lbl.get_text()
        lbl.set_color(colors.get(BROAD_CLASS_MAP.get(ph, 'other'), '#607D8B'))
        lbl.set_fontweight('bold')

    # Add legend
    from matplotlib.patches import Patch
    legend_items = [Patch(facecolor=c, label=k) for k, c in colors.items()
                    if k != 'silence']
    ax.legend(handles=legend_items, loc='upper right', fontsize=9)
    plt.tight_layout()
    out_path = os.path.join(output_dir, 'phoneme_dendrogram.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Dendrogram saved: {out_path}")

    # Similarity matrix
    sim_matrix = 1 - squareform(pdist(C, metric='cosine'))
    fig, ax = plt.subplots(figsize=(max(8, len(phones)*0.4), max(6, len(phones)*0.35)))
    im = ax.imshow(sim_matrix, cmap='viridis', aspect='auto')
    ax.set_xticks(range(len(phones)))
    ax.set_yticks(range(len(phones)))
    ax.set_xticklabels(phones, rotation=90, fontsize=8)
    ax.set_yticklabels(phones, fontsize=8)
    ax.set_title('Phoneme Centroid Cosine Similarity Matrix', fontsize=13, fontweight='bold')
    plt.colorbar(im, ax=ax, label='Cosine Similarity')
    plt.tight_layout()
    out_path = os.path.join(output_dir, 'phoneme_similarity_matrix.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Similarity matrix saved: {out_path}")


# ═══════════════════════════════════════════════════════════════════════════
# §6.5 — Nearest-Neighbor Spot-Check
# ═══════════════════════════════════════════════════════════════════════════

def eval_nearest_neighbors(all_ppg_frames, all_phone_labels, output_dir, n_queries=10, k=5):
    """§6.5: For selected frames, find nearest neighbors and check if they
    share the same phoneme label."""
    print(f"\n{'='*70}")
    print(f"§6.5 — Nearest-Neighbor Spot-Check")
    print(f"{'='*70}")

    X = np.array(all_ppg_frames)
    labels = np.array([p.rstrip('012') for p in all_phone_labels])
    mask = np.array([p not in ('SIL', 'sp', 'sil', '') for p in labels])
    X, labels = X[mask], labels[mask]

    np.random.seed(42)
    queries = np.random.choice(len(X), min(n_queries, len(X)), replace=False)

    print(f"\n  {'Query':>8s}  {'Phone':>8s}  │  {'NN1':>8s}  {'NN2':>8s}  {'NN3':>8s}  {'NN4':>8s}  {'NN5':>8s}  │ Match%")
    print(f"  {'─'*8}  {'─'*8}  │  {'─'*8}  {'─'*8}  {'─'*8}  {'─'*8}  {'─'*8}  │ {'─'*6}")

    total_match = 0
    total_nn = 0
    for q in queries:
        dists = cdist(X[q:q+1], X, metric='cosine')[0]
        nearest = np.argsort(dists)[1:k+1]
        nn_labels = labels[nearest]
        match_pct = (nn_labels == labels[q]).mean() * 100
        total_match += (nn_labels == labels[q]).sum()
        total_nn += len(nn_labels)
        nn_str = '  '.join([f'{l:>8s}' for l in nn_labels])
        print(f"  {q:>8d}  {labels[q]:>8s}  │  {nn_str}  │ {match_pct:>5.0f}%")

    overall = total_match / total_nn * 100 if total_nn > 0 else 0
    print(f"\n  Overall NN phone-match rate: {overall:.1f}%")
    return {'nn_match_rate': overall}


# ═══════════════════════════════════════════════════════════════════════════
# MAIN — Orchestrate everything
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description='Evaluate the NeuralSVB Content Encoder (PPG Extractor)')
    parser.add_argument('--wav', type=str, default=None,
                        help='Single WAV file (runs §5 and §6.6)')
    parser.add_argument('--wav_dir', type=str, default=None,
                        help='Directory of WAVs organized by speaker subdirs (adds §3)')
    parser.add_argument('--textgrid_dir', type=str, default=None,
                        help='Directory of MFA TextGrid files (adds §2, §6.1-§6.5)')
    parser.add_argument('--ckpt', type=str,
                        default='checkpoints/1009_pretrain_asr_english/model_ckpt_steps_136000.ckpt')
    parser.add_argument('--config', type=str,
                        default='checkpoints/1009_pretrain_asr_english/config.yaml')
    parser.add_argument('--output_dir', type=str, default='eval_outputs')
    parser.add_argument('--cuda', action='store_true')
    args = parser.parse_args()

    project_root = os.path.dirname(os.path.abspath(__file__))
    ckpt_path = os.path.join(project_root, args.ckpt) if not os.path.isabs(args.ckpt) else args.ckpt
    config_path = os.path.join(project_root, args.config) if not os.path.isabs(args.config) else args.config
    output_dir = os.path.join(project_root, args.output_dir) if not os.path.isabs(args.output_dir) else args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    device = torch.device('cuda' if args.cuda and torch.cuda.is_available() else 'cpu')

    print(f"\n{'#'*70}")
    print(f"#  Content Encoder Evaluation Suite")
    print(f"#  Device: {device}")
    print(f"{'#'*70}")

    # ── Load config & model ──
    hparams_dict = load_hparams_from_config(config_path)
    model = build_and_load_model(ckpt_path, hparams_dict, device)
    hop_size = hparams_dict['hop_size']
    sr = hparams_dict['audio_sample_rate']

    all_results = {}

    # ══════════════════════════════════════════════════════════════════════
    # MODE 1: Single WAV → §5 (temporal) + §6.6 (F0 overlay)
    # ══════════════════════════════════════════════════════════════════════
    if args.wav:
        wav_path = args.wav if os.path.isabs(args.wav) else os.path.join(project_root, args.wav)
        wav_name = os.path.splitext(os.path.basename(wav_path))[0]
        print(f"\n  Processing single WAV: {wav_path}")

        mel, wav, _ = wav_to_mel(wav_path, hparams_dict)
        ppg = extract_ppg(model, mel, device)
        print(f"  Mel: {mel.shape} | PPG: {ppg.shape}")

        r = eval_f0_overlay(ppg, wav, sr, hop_size, output_dir, wav_name)
        all_results.update(r)

        r = eval_temporal_structure(ppg, mel, output_dir, wav_name,
                                    hop_size=hop_size, sr=sr)
        all_results.update(r)

    # ══════════════════════════════════════════════════════════════════════
    # MODE 2: WAV directory → §3.1 (content verify) + §3.2 (speaker probe)
    #         + §5 + §6.6 for each WAV
    # ══════════════════════════════════════════════════════════════════════
    if args.wav_dir:
        wav_dir = args.wav_dir if os.path.isabs(args.wav_dir) else os.path.join(project_root, args.wav_dir)
        print(f"\n  Scanning WAV directory: {wav_dir}")

        ppg_dict = {}    # (speaker, song) → ppg array
        mel_dict = {}    # (speaker, song) → mel array
        wav_dict = {}    # (speaker, song) → (wav, sr)
        speaker_song_map = defaultdict(list)

        # Expect: wav_dir/speaker_name/song_name.wav
        for speaker in sorted(os.listdir(wav_dir)):
            spk_dir = os.path.join(wav_dir, speaker)
            if not os.path.isdir(spk_dir):
                continue
            for fname in sorted(os.listdir(spk_dir)):
                if not fname.lower().endswith('.wav'):
                    continue
                song = os.path.splitext(fname)[0]
                wav_path = os.path.join(spk_dir, fname)
                print(f"    Extracting: {speaker}/{fname} ... ", end='', flush=True)
                mel, wav_data, _ = wav_to_mel(wav_path, hparams_dict)
                ppg = extract_ppg(model, mel, device)
                ppg_dict[(speaker, song)] = ppg
                mel_dict[(speaker, song)] = mel
                wav_dict[(speaker, song)] = (wav_data, sr)
                speaker_song_map[speaker].append(song)
                print(f"mel={mel.shape} ppg={ppg.shape}")

        print(f"\n  Loaded {len(ppg_dict)} utterances from {len(speaker_song_map)} speakers")

        # §5 + §6.6 for each utterance
        for (spk, song), ppg in ppg_dict.items():
            wav_name = f"{spk}_{song}"
            wav_data, _ = wav_dict[(spk, song)]
            mel = mel_dict[(spk, song)]
            eval_f0_overlay(ppg, wav_data, sr, hop_size, output_dir, wav_name)
            eval_temporal_structure(ppg, mel, output_dir, wav_name,
                                    hop_size=hop_size, sr=sr)

        # §3.1: Content verification
        if len(speaker_song_map) >= 2:
            r = eval_content_verification(ppg_dict, speaker_song_map, output_dir)
            all_results.update(r)
        else:
            print("\n  ⚠ §3.1 skipped: need ≥2 speaker directories")

        # §3.2: Speaker-ID probe
        if len(speaker_song_map) >= 2:
            r = eval_speaker_probe(ppg_dict, mel_dict, speaker_song_map, output_dir)
            all_results.update(r)
        else:
            print("  ⚠ §3.2 skipped: need ≥2 speaker directories")

        # ══════════════════════════════════════════════════════════════════
        # MODE 3: + TextGrids → §2, §6.1-§6.5 (phone-level analysis)
        # ══════════════════════════════════════════════════════════════════
        if args.textgrid_dir:
            tg_dir = args.textgrid_dir if os.path.isabs(args.textgrid_dir) else os.path.join(project_root, args.textgrid_dir)
            print(f"\n  Scanning TextGrid directory: {tg_dir}")

            all_ppg_frames = []
            all_mel_frames = []
            all_phone_labels = []
            all_utt_ids = []
            utt_id = 0

            for (spk, song), ppg in ppg_dict.items():
                # Try to find matching TextGrid
                tg_candidates = [
                    os.path.join(tg_dir, spk, f'{song}.TextGrid'),
                    os.path.join(tg_dir, f'{spk}_{song}.TextGrid'),
                    os.path.join(tg_dir, f'{song}.TextGrid'),
                ]
                tg_path = None
                for c in tg_candidates:
                    if os.path.exists(c):
                        tg_path = c
                        break

                if tg_path is None:
                    print(f"    ⚠ No TextGrid for {spk}/{song}, skipping")
                    continue

                intervals = parse_textgrid(tg_path)
                if not intervals:
                    print(f"    ⚠ Empty TextGrid for {spk}/{song}, skipping")
                    continue

                labels = get_frame_phone_labels(intervals, ppg.shape[0],
                                                hop_size, sr)
                mel = mel_dict[(spk, song)]
                mel_ds = mel[::2][:ppg.shape[0]]
                n = min(len(ppg), len(mel_ds), len(labels))

                all_ppg_frames.extend(ppg[:n].tolist())
                all_mel_frames.extend(mel_ds[:n].tolist())
                all_phone_labels.extend(labels[:n])
                all_utt_ids.extend([utt_id] * n)
                utt_id += 1
                print(f"    ✓ {spk}/{song}: {len(intervals)} intervals, {n} frames")

            if len(all_ppg_frames) > 100:
                # §2 + §6.3 + §6.4
                r = eval_phone_probe(all_ppg_frames, all_mel_frames,
                                     all_phone_labels, all_utt_ids, output_dir)
                all_results.update(r)

                # §6.1
                eval_phoneme_scatter(all_ppg_frames, all_phone_labels, output_dir)

                # §6.2
                eval_centroid_dendrogram(all_ppg_frames, all_phone_labels, output_dir)

                # §6.5
                r = eval_nearest_neighbors(all_ppg_frames, all_phone_labels, output_dir)
                all_results.update(r)
            else:
                print(f"  ⚠ Only {len(all_ppg_frames)} labeled frames — too few for MFA-based evaluations")
        else:
            print(f"\n  ℹ No --textgrid_dir provided. Skipping §2, §6.1-§6.5 (need MFA alignments).")

    # ══════════════════════════════════════════════════════════════════════
    # Final summary
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print(f"FINAL RESULTS SUMMARY")
    print(f"{'='*70}")

    if all_results:
        for k, v in sorted(all_results.items()):
            print(f"  {k:>30s}: {v:.4f}" if isinstance(v, float) else f"  {k:>30s}: {v}")
    else:
        print("  No quantitative results produced — provide --wav or --wav_dir")

    # Save results as JSON
    results_path = os.path.join(output_dir, 'results.json')
    serializable = {k: float(v) if isinstance(v, (float, np.floating)) else v
                    for k, v in all_results.items()}
    with open(results_path, 'w') as f:
        json.dump(serializable, f, indent=2)
    print(f"\n  Results saved to: {results_path}")

    # Print what's missing
    print(f"\n{'='*70}")
    print(f"WHAT TO RUN NEXT")
    print(f"{'='*70}")
    if not args.wav and not args.wav_dir:
        print("  → Run with --wav <file.wav> for basic evaluation (§5, §6.6)")
    if not args.wav_dir:
        print("  → Run with --wav_dir <dir/> for multi-speaker evaluation (§3.1, §3.2)")
        print("    Directory structure: wav_dir/speaker_name/song_name.wav")
    if not args.textgrid_dir:
        print("  → Run with --textgrid_dir <dir/> for phone-level analysis (§2, §6.1-§6.5)")
        print("    Requires: Montreal Forced Aligner (MFA) TextGrid outputs")

    print(f"\n  All outputs saved to: {output_dir}/")
    print(f"  Done! ✓")


if __name__ == '__main__':
    main()
