"""
test_asr_and_cosine.py
======================
Focused evaluation script implementing only two tests from the
implementation plan (implementation (1).md):

  §3  — Direct text prediction via the encoder's own ASR decoder (WER / CER)
  §4  — Cosine-similarity content-matching tests (global mean-pooled)

Usage examples
--------------
# --- §3: WER/CER on LibriSpeech dev-clean (auto-discover .trans.txt) ---
python test_asr_and_cosine.py --test asr ^
    --wav_dir data/eval/librispeech_dev_clean ^
    --word_set data/eval/word_set.json

# --- §3: WER/CER with explicit transcripts.txt ---
python test_asr_and_cosine.py --test asr ^
    --wav_dir data/eval/nus48e/read ^
    --transcripts data/eval/nus48e/transcripts_read.txt ^
    --word_set data/eval/word_set.json

# --- §4.1: Cosine content-matching on VCTK ---
python test_asr_and_cosine.py --test cosine ^
    --cosine_dataset vctk ^
    --cosine_dir data/eval/vctk

# --- §4.1: Cosine content-matching on NUS-48E (sung vs. spoken) ---
python test_asr_and_cosine.py --test cosine ^
    --cosine_dataset nus48e ^
    --cosine_dir data/eval/nus48e

# --- Run both §3 and §4 ---
python test_asr_and_cosine.py --test both ^
    --wav_dir data/eval/librispeech_dev_clean ^
    --word_set data/eval/word_set.json ^
    --cosine_dataset vctk ^
    --cosine_dir data/eval/vctk

==============================================================================
EXPECTED DIRECTORY LAYOUTS
==============================================================================

§3 (ASR/WER) — LibriSpeech dev-clean (auto-discovery of .trans.txt):
    data/eval/librispeech_dev_clean/
        84/          <- speaker ID
            121123/  <- chapter ID
                84-121123-0000.flac
                84-121123-0001.flac
                84-121123.trans.txt   <- standard LibriSpeech transcript file
        ...

§3 (ASR/WER) — manual transcripts.txt:
    Provide any directory of .wav/.flac files + a text file:
        <filename_stem> <TRANSCRIPT TEXT IN UPPER CASE>
    Example line:  84-121123-0000 MISTER QUILTER IS THE APOSTLE OF THE MIDDLE CLASSES
    The script lowercases everything before scoring.

§4.1 (Cosine) — VCTK:
    data/eval/vctk/
        p225/
            p225_001.wav
            p225_002.wav
            ...
        p226/
            p226_001.wav
            ...
    (No transcript file needed — shared utterance numbers act as the label.)

§4.1 (Cosine) — NUS-48E:
    data/eval/nus48e/
        read/
            <singer>_<song>_read.wav   (or any stem; must match sing/ stems)
        sing/
            <singer>_<song>_sing.wav

==============================================================================
VOCAB / WORD_SET INSTRUCTIONS  (required for §3 only)
==============================================================================
The pretrained checkpoint uses a 1000-word vocabulary (word_size=1000 in
config.yaml).  The exact word_set.json was produced when training data was
binarised and is NOT shipped with the checkpoint.

Option A — copy from binary data directory (best):
  If you have the binary training data, the file is at:
      data/binary/total_mix_english/word_set.json
  Copy it to:  data/eval/word_set.json

Option B — build a proxy vocabulary from LibriSpeech text (good approx.):
  Run the helper script:
      python create_word_set.py ^
          --librispeech_dir data/raw/LibriSpeech ^
          --output data/eval/word_set.json ^
          --vocab_size 1000

  (create_word_set.py is included alongside this script.)

Token-ID mapping (mirrors TokenTextEncoder from utils/text_encoder.py):
    0  →  <pad>
    1  →  <EOS>
    2  →  <UNK>
    3  →  word_set[0]   (most frequent word)
    4  →  word_set[1]
    ...
"""

import os
import sys
import glob
import json
import argparse
import warnings
import numpy as np
import torch
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# ---------------------------------------------------------------------------
# PATH SETUP
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

DEFAULT_CKPT   = 'checkpoints/1009_pretrain_asr_english/model_ckpt_steps_136000.ckpt'
DEFAULT_CONFIG = 'checkpoints/1009_pretrain_asr_english/config.yaml'
DEFAULT_OUTPUT = 'eval_outputs/asr_cosine'

# Special token IDs (matches utils/text_encoder.py RESERVED_TOKENS order)
PAD_ID = 0   # <pad>
EOS_ID = 1   # <EOS>
UNK_ID = 2   # <UNK>


# ===========================================================================
# SHARED UTILITIES
# ===========================================================================

def load_hparams(config_path):
    """Load hparams from checkpoint config.yaml into the global hparams dict."""
    with open(config_path, 'r') as f:
        hparams_dict = yaml.safe_load(f)
    from utils.hparams import hparams
    hparams.clear()
    hparams.update(hparams_dict)
    return hparams_dict


def wav_to_mel(wav_path, hparams_dict):
    """
    Convert a WAV/FLAC file to a log10 mel-spectrogram matching the NSVB pipeline.
    Returns (mel [T, 80], wav np.array, sr int).
    """
    import librosa
    sr       = hparams_dict['audio_sample_rate']
    fft_size = hparams_dict['fft_size']
    hop_size = hparams_dict['hop_size']
    win_size = hparams_dict['win_size']
    n_mels   = hparams_dict['audio_num_mel_bins']
    fmin     = 0      if hparams_dict['fmin'] == -1 else hparams_dict['fmin']
    fmax     = sr / 2 if hparams_dict['fmax'] == -1 else hparams_dict['fmax']

    wav, _ = librosa.core.load(wav_path, sr=sr)
    x_stft = librosa.stft(wav, n_fft=fft_size, hop_length=hop_size,
                           win_length=win_size, window='hann', pad_mode='constant')
    spc = np.abs(x_stft)
    mel_basis = librosa.filters.mel(sr=sr, n_fft=fft_size, n_mels=n_mels,
                                    fmin=fmin, fmax=fmax)
    mel = mel_basis @ spc
    eps = float(hparams_dict.get('wav2spec_eps', 1e-10))
    mel = np.log10(np.maximum(eps, mel)).T   # [T, 80]
    return mel, wav, sr


def build_model(ckpt_path, hparams_dict, device):
    """Build VCASR and load checkpoint weights."""
    from modules.voice_conversion.vc_modules import VCASR
    dict_size  = hparams_dict.get('word_size', 1000)
    n_mel_bins = hparams_dict.get('audio_num_mel_bins', 80)
    model = VCASR(dict_size, n_mel_bins).to(device)

    checkpoint  = torch.load(ckpt_path, map_location='cpu')
    state_dict  = checkpoint['state_dict']
    model_state = {k[len('model.'):]: v for k, v in state_dict.items()
                   if k.startswith('model.')}
    if not model_state:
        model_state = state_dict
    model.load_state_dict(model_state, strict=False)
    model.eval()
    step = checkpoint.get('global_step', '?')
    print(f"  Model loaded (step {step}), dict_size={dict_size}")
    return model


@torch.no_grad()
def extract_ppg(model, wav_path, hparams_dict, device):
    """
    Extract PPG embedding from a WAV/FLAC file.
    Returns (ppg [T', 256], mel [T, 80], wav np.array, sr int).
    """
    mel, wav, sr = wav_to_mel(wav_path, hparams_dict)
    mel_t  = torch.FloatTensor(mel).unsqueeze(0).to(device)
    result = model(mel_t, prev_tokens=None)
    ppg    = result['h_content'][0].cpu().numpy()   # [T', 256]
    return ppg, mel, wav, sr


# ===========================================================================
# §3 — VOCABULARY HELPERS
# ===========================================================================

def load_word_set(word_set_path):
    """
    Load word_set.json.
    Returns (full_list, token_to_id, id_to_token).

    Layout mirrors TokenTextEncoder with 3 reserved tokens:
        0  <pad>
        1  <EOS>
        2  <UNK>
        3  word_set[0]   ...
    """
    with open(word_set_path, 'r') as f:
        word_set = json.load(f)

    RESERVED  = ['<pad>', '<EOS>', '<UNK>']
    full_list = RESERVED + word_set
    token_to_id = {tok: i for i, tok in enumerate(full_list)}
    id_to_token = {i: tok for i, tok in enumerate(full_list)}
    print(f"  Vocabulary: {len(full_list)} tokens  "
          f"({len(RESERVED)} reserved + {len(word_set)} words)")
    return full_list, token_to_id, id_to_token


# ===========================================================================
# §3 — GREEDY AUTOREGRESSIVE DECODING
# ===========================================================================

@torch.no_grad()
def greedy_decode(model, wav_path, hparams_dict, id_to_token, device,
                  max_len=120, return_attn=False):
    """
    Run the full encoder→decoder pipeline autoregressively.

    VCASR.forward() passes token embeddings to the decoder:
        ret['tokens'], ret['asr_attn'] = self.asr_decoder(
            self.token_embed(prev_tokens), h_content)

    We replicate this step-by-step. The TransformerASRDecoder applies a
    causal (future) mask, so we feed the full growing prefix each step.

    Start token: PAD (0). Stop on EOS (1) or max_len.

    Returns (hypothesis str, token_ids list, [attn_weights if return_attn]).
    """
    # Encode
    mel, wav, sr = wav_to_mel(wav_path, hparams_dict)
    mel_t     = torch.FloatTensor(mel).unsqueeze(0).to(device)
    result    = model(mel_t, prev_tokens=None)
    h_content = result['h_content']   # [1, T', 256]

    # Greedy decode
    generated = [PAD_ID]    # seed token
    last_attn = None

    for _ in range(max_len):
        prev_t    = torch.tensor([generated], dtype=torch.long, device=device)
        token_emb = model.token_embed(prev_t)                         # [1, step, H]
        logits, attn = model.asr_decoder(token_emb, h_content)       # [1, step, vocab]
        next_id = int(logits[0, -1].argmax(-1).item())
        last_attn = attn
        if next_id == EOS_ID:
            break
        generated.append(next_id)

    # Decode tokens (skip seed PAD and any EOS)
    token_ids = generated[1:]
    words = [id_to_token.get(t, '<UNK>') for t in token_ids
             if t not in (PAD_ID, EOS_ID)]
    hypothesis = ' '.join(words).lower()

    if return_attn:
        return hypothesis, token_ids, last_attn
    return hypothesis, token_ids


# ===========================================================================
# §3 — WER / CER EVALUATION
# ===========================================================================

def compute_wer_cer(model, hparams_dict, id_to_token, test_pairs, device,
                    output_dir, split_name='test', max_samples=None,
                    max_len=120):
    """
    Decode all utterances in test_pairs and compute WER / CER.
    test_pairs: list of (wav_path, reference_transcript_str)
    """
    try:
        import jiwer
    except ImportError:
        raise ImportError("Install jiwer:  pip install jiwer")

    print(f"\n{'='*70}")
    print(f"§3  WER / CER EVALUATION  [{split_name}]  ({len(test_pairs)} utterances)")
    print(f"{'='*70}")

    if max_samples and max_samples < len(test_pairs):
        import random
        random.seed(42)
        test_pairs = random.sample(test_pairs, max_samples)
        print(f"  Subsampled to {max_samples} utterances")

    results = []
    refs, hyps = [], []

    for i, (wav_path, ref) in enumerate(test_pairs):
        try:
            hyp, tokens = greedy_decode(model, wav_path, hparams_dict,
                                        id_to_token, device, max_len=max_len)
            ref_clean = ref.strip().lower()
            wer = jiwer.wer(ref_clean, hyp)
            cer = jiwer.cer(ref_clean, hyp)
            results.append({
                'utt':      os.path.basename(wav_path),
                'ref':      ref_clean,
                'hyp':      hyp,
                'wer':      round(wer, 4),
                'cer':      round(cer, 4),
                'n_tokens': len(tokens),
            })
            refs.append(ref_clean)
            hyps.append(hyp)

            if (i + 1) % 10 == 0 or i == 0:
                print(f"  [{i+1:>3}/{len(test_pairs)}] WER={wer:.3f} CER={cer:.3f}"
                      f"  REF: {ref_clean[:45]!r}  HYP: {hyp[:45]!r}")

        except Exception as e:
            print(f"  Warning: skipping {wav_path}: {e}")
            continue

    if not results:
        print("  No utterances decoded successfully.")
        return {}

    mean_wer = float(np.mean([r['wer'] for r in results]))
    mean_cer = float(np.mean([r['cer'] for r in results]))
    try:
        corpus_wer = jiwer.wer(' '.join(refs), ' '.join(hyps))
        corpus_cer = jiwer.cer(' '.join(refs), ' '.join(hyps))
    except Exception:
        corpus_wer = corpus_cer = float('nan')

    print(f"\n  {'─'*50}")
    print(f"  Mean utterance WER :  {mean_wer*100:6.1f}%")
    print(f"  Mean utterance CER :  {mean_cer*100:6.1f}%")
    print(f"  Corpus-level WER   :  {corpus_wer*100:6.1f}%")
    print(f"  Corpus-level CER   :  {corpus_cer*100:6.1f}%")
    print(f"  # utterances       :  {len(results)}")

    os.makedirs(output_dir, exist_ok=True)

    # Save JSON
    out_json = os.path.join(output_dir, f'wer_results_{split_name}.json')
    summary = {
        'split': split_name,
        'n_utterances': len(results),
        'mean_wer':   mean_wer,
        'mean_cer':   mean_cer,
        'corpus_wer': corpus_wer,
        'corpus_cer': corpus_cer,
        'utterances': results,
    }
    with open(out_json, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"  Saved: {out_json}")

    # Transcript diff panel (§9.8)
    _save_transcript_diff_panel(results, output_dir, split_name)

    # WER histogram
    _save_wer_histogram(results, output_dir, split_name)

    return summary


def _save_transcript_diff_panel(results, output_dir, split_name, n=5):
    """§9.8: Side-by-side ground-truth vs predicted transcript panel."""
    import difflib
    if not results:
        return

    sorted_r = sorted(results, key=lambda x: x['wer'])
    total = len(sorted_r)
    if total >= n:
        indices = [0, total // 4, total // 2, 3 * total // 4, total - 1]
        picks = [sorted_r[i] for i in indices]
    else:
        picks = sorted_r

    fig, axes = plt.subplots(len(picks), 1, figsize=(14, 2.8 * len(picks)))
    if len(picks) == 1:
        axes = [axes]
    fig.suptitle(f'§9.8 Transcript Diff Panel — {split_name}',
                 fontsize=14, fontweight='bold', y=1.01)

    for ax, r in zip(axes, picks):
        text = (
            f"FILE : {r['utt']}\n"
            f"REF  : {r['ref'][:110]}\n"
            f"HYP  : {r['hyp'][:110]}\n"
            f"WER  = {r['wer']:.3f}   CER = {r['cer']:.3f}   #tokens = {r['n_tokens']}"
        )
        color = '#d4edda' if r['wer'] < 0.3 else ('#fff3cd' if r['wer'] < 0.7 else '#f8d7da')
        ax.text(0.01, 0.5, text, transform=ax.transAxes,
                fontsize=8.5, verticalalignment='center', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor=color, alpha=0.9))
        ax.axis('off')

    plt.tight_layout()
    path = os.path.join(output_dir, f'transcript_diff_{split_name}.png')
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  Saved transcript diff panel: {path}")


def _save_wer_histogram(results, output_dir, split_name):
    """Save WER and CER distribution histograms."""
    wers = [r['wer'] for r in results]
    cers = [r['cer'] for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, vals, metric in zip(axes, [wers, cers], ['WER', 'CER']):
        ax.hist(vals, bins=20, color='#5C6BC0', alpha=0.85, edgecolor='white')
        ax.axvline(np.mean(vals), color='#EF5350', linestyle='--',
                   label=f'Mean = {np.mean(vals):.3f}')
        ax.set_xlabel(metric, fontsize=12)
        ax.set_ylabel('# Utterances', fontsize=12)
        ax.set_title(f'{metric} Distribution — {split_name}', fontsize=13, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(output_dir, f'wer_histogram_{split_name}.png')
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  Saved WER histogram: {path}")


# ===========================================================================
# §3 — TRANSCRIPT FILE PARSERS
# ===========================================================================

def load_transcripts_txt(transcripts_path, wav_dir):
    """
    Parse a transcripts.txt file.
    Format: "<filename_stem> <TRANSCRIPT TEXT>"
    Returns list of (wav_path, transcript).
    """
    pairs = []
    with open(transcripts_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) < 2:
                continue
            stem, transcript = parts

            wav_path = None
            for ext in ('.wav', '.flac', '.mp3'):
                # Direct
                candidate = os.path.join(wav_dir, stem + ext)
                if os.path.exists(candidate):
                    wav_path = candidate
                    break
                # Nested (e.g. LibriSpeech)
                found = glob.glob(os.path.join(wav_dir, '**', stem + ext), recursive=True)
                if found:
                    wav_path = found[0]
                    break

            if wav_path:
                pairs.append((wav_path, transcript))
            else:
                print(f"  Warning: audio not found for stem '{stem}'")

    print(f"  Loaded {len(pairs)} utterances from {transcripts_path}")
    return pairs


def load_transcripts_librispeech(librispeech_dir):
    """
    Auto-discover all *.trans.txt files in a LibriSpeech directory tree.
    Returns list of (wav_path, transcript).
    """
    pairs = []
    for trans_file in glob.glob(
            os.path.join(librispeech_dir, '**', '*.trans.txt'), recursive=True):
        chapter_dir = os.path.dirname(trans_file)
        with open(trans_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(None, 1)
                if len(parts) < 2:
                    continue
                utt_id, transcript = parts
                for ext in ('.flac', '.wav'):
                    audio = os.path.join(chapter_dir, utt_id + ext)
                    if os.path.exists(audio):
                        pairs.append((audio, transcript))
                        break

    print(f"  Auto-discovered {len(pairs)} LibriSpeech utterances in {librispeech_dir}")
    return pairs


# ===========================================================================
# §4 — COSINE SIMILARITY HELPERS
# ===========================================================================

def mean_pool(ppg):
    """Collapse [T', 256] → [256] by mean-pooling over time."""
    return ppg.mean(axis=0)


def cosine_sim(a, b):
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denom) if denom > 1e-10 else 0.0


# ===========================================================================
# §4.1 — VCTK CONTENT-MATCHING
# ===========================================================================

def cosine_content_match_vctk(model, hparams_dict, vctk_dir, device, output_dir,
                               max_speakers=20, max_prompts=20):
    """
    §4.1 Cosine content-matching on VCTK.
    Positive pairs: same utterance number across different speakers.
    Negative pairs: different utterance numbers.
    Reports AUC-ROC and EER.
    """
    from sklearn.metrics import roc_auc_score, roc_curve

    print(f"\n{'='*70}")
    print(f"§4.1  COSINE CONTENT-MATCHING  [VCTK]")
    print(f"{'='*70}")

    # Discover speaker subdirectories
    speaker_dirs = sorted([
        d for d in glob.glob(os.path.join(vctk_dir, '*'))
        if os.path.isdir(d)
    ])[:max_speakers]

    if not speaker_dirs:
        print(f"  No speaker directories found in {vctk_dir}")
        return {}
    print(f"  Found {len(speaker_dirs)} speakers")

    # Build utt_number → {speaker: wav_path}
    utt_map = {}
    for spk_dir in speaker_dirs:
        spk_id = os.path.basename(spk_dir)
        for wav in sorted(glob.glob(os.path.join(spk_dir, '*.wav')) +
                          glob.glob(os.path.join(spk_dir, '*.flac'))):
            stem    = os.path.splitext(os.path.basename(wav))[0]
            utt_num = stem.split('_')[-1] if '_' in stem else stem
            utt_map.setdefault(utt_num, {})[spk_id] = wav

    # Keep shared utterances (≥2 speakers)
    shared = {u: d for u, d in utt_map.items() if len(d) >= 2}
    shared_keys = sorted(shared.keys())[:max_prompts]
    print(f"  Shared prompts (in ≥2 speakers): {len(shared)} → using {len(shared_keys)}")

    if not shared_keys:
        print("  No shared utterances found. Check directory layout.")
        return {}

    # Extract PPGs
    print(f"  Extracting PPGs...")
    ppg_cache = {}
    for utt_num in shared_keys:
        for spk_id, wav_path in shared[utt_num].items():
            try:
                ppg, _, _, _ = extract_ppg(model, wav_path, hparams_dict, device)
                ppg_cache[(utt_num, spk_id)] = mean_pool(ppg)
            except Exception as e:
                print(f"    Warning: {wav_path}: {e}")
    print(f"  Extracted {len(ppg_cache)} mean-pooled PPGs")

    # Build all pairs
    keys = list(ppg_cache.keys())
    scores, labels = [], []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            (u1, s1), (u2, s2) = keys[i], keys[j]
            scores.append(cosine_sim(ppg_cache[(u1, s1)], ppg_cache[(u2, s2)]))
            labels.append(1 if u1 == u2 else 0)

    scores, labels = np.array(scores), np.array(labels)
    n_pos, n_neg = labels.sum(), (labels == 0).sum()
    print(f"  Pairs: {len(labels)} total  ({n_pos} same-text, {n_neg} diff-text)")

    auc = roc_auc_score(labels, scores)
    fpr, tpr, thresholds = roc_curve(labels, scores)
    fnr     = 1 - tpr
    eer_idx = np.nanargmin(np.abs(fnr - fpr))
    eer     = float(fpr[eer_idx])
    eer_thr = float(thresholds[eer_idx])

    print(f"\n  AUC-ROC : {auc:.4f}   (1.0 = perfect, 0.5 = chance)")
    print(f"  EER     : {eer:.4f}   (0.0 = perfect, 0.5 = chance)")

    os.makedirs(output_dir, exist_ok=True)
    _save_cosine_plots(scores, labels, fpr, tpr, auc, eer, output_dir, 'vctk')

    summary = {
        'dataset': 'vctk', 'n_pairs': int(len(labels)),
        'n_positive': int(n_pos), 'n_negative': int(n_neg),
        'auc': round(auc, 4), 'eer': round(eer, 4), 'eer_threshold': round(eer_thr, 4),
    }
    out_json = os.path.join(output_dir, 'cosine_results_vctk.json')
    with open(out_json, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"  Saved: {out_json}")
    return summary


# ===========================================================================
# §4.1 — NUS-48E CONTENT-MATCHING (sung vs. spoken)
# ===========================================================================

def cosine_content_match_nus48e(model, hparams_dict, nus48e_dir, device, output_dir):
    """
    §4.1 Cosine content-matching on NUS-48E.
    Positive pairs: (sing, read) of the SAME song/singer.
    Negative pairs: (sing, read) of DIFFERENT songs/singers.
    Reports AUC-ROC and EER.
    """
    from sklearn.metrics import roc_auc_score, roc_curve

    print(f"\n{'='*70}")
    print(f"§4.1  COSINE CONTENT-MATCHING  [NUS-48E  sung vs. spoken]")
    print(f"{'='*70}")

    read_dir = os.path.join(nus48e_dir, 'read')
    sing_dir = os.path.join(nus48e_dir, 'sing')

    if not os.path.isdir(read_dir) or not os.path.isdir(sing_dir):
        print(f"  Expected subdirectories 'read/' and 'sing/' under {nus48e_dir}")
        return {}

    def get_stems(d):
        stems = {}
        for p in sorted(glob.glob(os.path.join(d, '*.wav')) +
                        glob.glob(os.path.join(d, '*.flac'))):
            stem = os.path.splitext(os.path.basename(p))[0]
            key  = stem.replace('_read', '').replace('_sing', '')
            stems[key] = p
        return stems

    read_stems = get_stems(read_dir)
    sing_stems = get_stems(sing_dir)
    matched    = sorted(set(read_stems) & set(sing_stems))

    if not matched:
        print("  No matching stems between read/ and sing/")
        print(f"  Read (first 5): {list(read_stems.keys())[:5]}")
        print(f"  Sing (first 5): {list(sing_stems.keys())[:5]}")
        return {}
    print(f"  Matched {len(matched)} sung/spoken pairs")

    # Extract PPGs
    read_ppgs, sing_ppgs = {}, {}
    for key in matched:
        try:
            ppg_r, _, _, _ = extract_ppg(model, read_stems[key], hparams_dict, device)
            read_ppgs[key] = mean_pool(ppg_r)
        except Exception as e:
            print(f"  Warning read PPG {key}: {e}")
        try:
            ppg_s, _, _, _ = extract_ppg(model, sing_stems[key], hparams_dict, device)
            sing_ppgs[key] = mean_pool(ppg_s)
        except Exception as e:
            print(f"  Warning sing PPG {key}: {e}")

    valid = sorted(set(read_ppgs) & set(sing_ppgs))
    print(f"  Valid pairs (both read+sing extracted): {len(valid)}")
    if len(valid) < 2:
        print("  Need at least 2 pairs to compute AUC.")
        return {}

    # All (sing_i, read_j) pairs
    scores, labels = [], []
    for k1 in valid:
        for k2 in valid:
            scores.append(cosine_sim(sing_ppgs[k1], read_ppgs[k2]))
            labels.append(1 if k1 == k2 else 0)

    scores, labels = np.array(scores), np.array(labels)
    n_pos, n_neg = labels.sum(), (labels == 0).sum()
    print(f"  Pairs: {len(labels)} total  ({n_pos} same-song, {n_neg} diff-song)")

    auc = roc_auc_score(labels, scores)
    fpr, tpr, thresholds = roc_curve(labels, scores)
    fnr     = 1 - tpr
    eer_idx = np.nanargmin(np.abs(fnr - fpr))
    eer     = float(fpr[eer_idx])
    eer_thr = float(thresholds[eer_idx])

    print(f"\n  AUC-ROC : {auc:.4f}   (1.0 = perfect, 0.5 = chance)")
    print(f"  EER     : {eer:.4f}   (0.0 = perfect, 0.5 = chance)")

    os.makedirs(output_dir, exist_ok=True)
    _save_cosine_plots(scores, labels, fpr, tpr, auc, eer,
                       output_dir, 'nus48e_sung_spoken')
    _save_nus48e_pair_bars(valid, sing_ppgs, read_ppgs, output_dir)

    summary = {
        'dataset': 'nus48e_sung_spoken', 'n_pairs': int(len(labels)),
        'n_positive': int(n_pos), 'n_negative': int(n_neg),
        'auc': round(auc, 4), 'eer': round(eer, 4), 'eer_threshold': round(eer_thr, 4),
    }
    out_json = os.path.join(output_dir, 'cosine_results_nus48e.json')
    with open(out_json, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"  Saved: {out_json}")
    return summary


def _save_cosine_plots(scores, labels, fpr, tpr, auc, eer,
                       output_dir, dataset_name):
    """Score-distribution histogram + ROC curve side by side."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Distribution
    pos_s = scores[labels == 1]
    neg_s = scores[labels == 0]
    bins = np.linspace(min(scores.min() - 0.05, -0.1),
                       max(scores.max() + 0.05, 1.0), 40)
    ax1.hist(neg_s, bins=bins, alpha=0.65, color='#EF5350', label='Different text (neg)')
    ax1.hist(pos_s, bins=bins, alpha=0.65, color='#42A5F5', label='Same text (pos)')
    if len(pos_s):
        ax1.axvline(pos_s.mean(), color='#1565C0', linestyle='--', lw=1.5,
                    label=f'Pos mean={pos_s.mean():.3f}')
    if len(neg_s):
        ax1.axvline(neg_s.mean(), color='#C62828', linestyle='--', lw=1.5,
                    label=f'Neg mean={neg_s.mean():.3f}')
    ax1.set_xlabel('Mean-pooled Cosine Similarity', fontsize=12)
    ax1.set_ylabel('Count', fontsize=12)
    ax1.set_title(f'PPG Cosine Similarity Distribution\n{dataset_name}',
                  fontsize=13, fontweight='bold')
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    # ROC
    ax2.plot(fpr, tpr, color='#7E57C2', lw=2, label=f'ROC  AUC={auc:.3f}')
    ax2.plot([0, 1], [0, 1], 'k--', alpha=0.4, label='Chance')
    ax2.scatter([eer], [1 - eer], color='red', s=80, zorder=5,
                label=f'EER={eer:.3f}')
    ax2.set_xlabel('False Positive Rate', fontsize=12)
    ax2.set_ylabel('True Positive Rate', fontsize=12)
    ax2.set_title(f'ROC Curve — Content Matching\n{dataset_name}',
                  fontsize=13, fontweight='bold')
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, f'cosine_plot_{dataset_name}.png')
    plt.savefig(path, dpi=130, bbox_inches='tight')
    plt.close()
    print(f"  Saved cosine plot: {path}")


def _save_nus48e_pair_bars(valid_keys, sing_ppgs, read_ppgs, output_dir):
    """Per-song diagonal similarity vs. mean off-diagonal bar chart."""
    diag = [cosine_sim(sing_ppgs[k], read_ppgs[k]) for k in valid_keys]
    off  = [cosine_sim(sing_ppgs[k1], read_ppgs[k2])
            for i, k1 in enumerate(valid_keys)
            for j, k2 in enumerate(valid_keys) if i != j]
    off_mean = np.mean(off) if off else 0.0

    fig, ax = plt.subplots(figsize=(max(8, len(valid_keys) * 0.55 + 2), 5))
    x = np.arange(len(valid_keys))
    ax.bar(x, diag, color='#42A5F5', alpha=0.85, label='Sung ↔ Spoken (same song)')
    ax.axhline(off_mean, color='#EF5350', linestyle='--', lw=1.8,
               label=f'Mean cross-song cosine = {off_mean:.3f}')
    ax.set_xticks(x)
    ax.set_xticklabels([k[:20] for k in valid_keys], rotation=45, ha='right', fontsize=7)
    ax.set_ylabel('Cosine Similarity (mean-pooled PPG)', fontsize=11)
    ax.set_title(
        'NUS-48E: Per-Song Sung ↔ Spoken PPG Similarity\n'
        'Bars above red dashed line = encoder recognises same content across sung/spoken',
        fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    path = os.path.join(output_dir, 'nus48e_per_pair_similarity.png')
    plt.savefig(path, dpi=130, bbox_inches='tight')
    plt.close()
    print(f"  Saved per-pair similarity chart: {path}")


# ===========================================================================
# SUMMARY TABLE
# ===========================================================================

def print_summary_table(all_results):
    print(f"\n{'#'*70}")
    print(f"# SUMMARY TABLE")
    print(f"{'#'*70}")
    print(f"{'Test':<50} {'Metric':<10} {'Value':>10}")
    print(f"{'─'*70}")
    for r in all_results:
        if 'mean_wer' in r:
            name = f"§3 WER/CER — {r.get('split','?')}"
            print(f"{name:<50} {'WER':>10} {r['mean_wer']*100:>9.1f}%")
            print(f"{'':<50} {'CER':>10} {r['mean_cer']*100:>9.1f}%")
        if 'auc' in r:
            name = f"§4.1 Cosine — {r.get('dataset','?')}"
            print(f"{name:<50} {'AUC':>10} {r['auc']:>10.4f}")
            print(f"{'':<50} {'EER':>10} {r['eer']:>10.4f}")
    print(f"{'='*70}")


# ===========================================================================
# ARGUMENT PARSING & MAIN
# ===========================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description='NeuralSVB: §3 ASR-decoding (WER/CER) + §4 Cosine content-matching',
        formatter_class=argparse.RawDescriptionHelpFormatter)

    p.add_argument('--test', choices=['asr', 'cosine', 'both'], default='both',
                   help='Which test(s) to run. Default: both')

    # Model
    p.add_argument('--ckpt',       default=DEFAULT_CKPT)
    p.add_argument('--config',     default=DEFAULT_CONFIG)
    p.add_argument('--output_dir', default=DEFAULT_OUTPUT)
    p.add_argument('--cuda', action='store_true')

    # §3
    g3 = p.add_argument_group('§3 ASR decoding (WER/CER)')
    g3.add_argument('--word_set',
                    help='Path to word_set.json vocabulary file')
    g3.add_argument('--wav_dir',
                    help='Directory with audio files for ASR test')
    g3.add_argument('--transcripts',
                    help='Path to transcripts.txt  (<stem> <TEXT> per line). '
                         'If omitted, auto-discovers LibriSpeech *.trans.txt.')
    g3.add_argument('--split_name', default=None,
                    help='Label for this split (defaults to basename of --wav_dir)')
    g3.add_argument('--max_samples', type=int, default=None,
                    help='Max utterances to decode (random subset)')
    g3.add_argument('--max_len', type=int, default=120,
                    help='Max tokens to generate per utterance (default 120)')

    # §4
    g4 = p.add_argument_group('§4 Cosine content-matching')
    g4.add_argument('--cosine_dataset', choices=['vctk', 'nus48e', 'both'],
                    default='vctk',
                    help='Dataset for cosine test. Default: vctk')
    g4.add_argument('--cosine_dir',
                    help='Root directory for cosine dataset '
                         '(falls back to --wav_dir if not set)')
    g4.add_argument('--max_speakers', type=int, default=20,
                    help='Max VCTK speakers to use (default 20)')
    g4.add_argument('--max_prompts', type=int, default=20,
                    help='Max shared VCTK prompts to use (default 20)')

    return p.parse_args()


def main():
    args = parse_args()

    def abs_path(p):
        return p if os.path.isabs(p) else os.path.join(PROJECT_ROOT, p)

    ckpt_path  = abs_path(args.ckpt)
    cfg_path   = abs_path(args.config)
    output_dir = abs_path(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    device = torch.device('cuda' if args.cuda and torch.cuda.is_available() else 'cpu')

    print(f"\n{'#'*70}")
    print(f"#  NeuralSVB — §3 ASR Decoding  +  §4 Cosine Content-Matching")
    print(f"#  Device     : {device}")
    print(f"#  Output dir : {output_dir}")
    print(f"{'#'*70}")

    # Load config and model
    assert os.path.exists(cfg_path),  f"Config not found: {cfg_path}"
    assert os.path.exists(ckpt_path), f"Checkpoint not found: {ckpt_path}"
    hparams_dict = load_hparams(cfg_path)
    model        = build_model(ckpt_path, hparams_dict, device)

    all_results = []

    # ------------------------------------------------------------------
    # §3 — ASR / WER / CER
    # ------------------------------------------------------------------
    if args.test in ('asr', 'both'):
        if not args.word_set:
            print("\n  [§3 SKIPPED] --word_set not provided.")
            print("  See VOCAB / WORD_SET INSTRUCTIONS in this script's docstring.")
        else:
            ws_path = abs_path(args.word_set)
            if not os.path.exists(ws_path):
                print(f"\n  [§3 SKIPPED] word_set.json not found: {ws_path}")
            else:
                _, _, id_to_token = load_word_set(ws_path)

                wav_dir = abs_path(args.wav_dir) if args.wav_dir else None
                if not wav_dir:
                    print("\n  [§3 SKIPPED] --wav_dir not provided.")
                else:
                    split_name = args.split_name or os.path.basename(wav_dir.rstrip('/\\'))

                    if args.transcripts:
                        test_pairs = load_transcripts_txt(abs_path(args.transcripts), wav_dir)
                    else:
                        test_pairs = load_transcripts_librispeech(wav_dir)
                        if not test_pairs:
                            print("  [§3 SKIPPED] No transcripts found. "
                                  "Provide --transcripts or use a LibriSpeech directory.")
                            test_pairs = []

                    if test_pairs:
                        result = compute_wer_cer(
                            model, hparams_dict, id_to_token, test_pairs,
                            device, output_dir, split_name=split_name,
                            max_samples=args.max_samples, max_len=args.max_len)
                        if result:
                            all_results.append(result)

    # ------------------------------------------------------------------
    # §4 — Cosine Content-Matching
    # ------------------------------------------------------------------
    if args.test in ('cosine', 'both'):
        cosine_root_arg = args.cosine_dir or args.wav_dir
        if not cosine_root_arg:
            print("\n  [§4 SKIPPED] Provide --cosine_dir (or --wav_dir) for cosine test.")
        else:
            cosine_root = abs_path(cosine_root_arg)

            if args.cosine_dataset in ('vctk', 'both'):
                r = cosine_content_match_vctk(
                    model, hparams_dict, cosine_root, device, output_dir,
                    max_speakers=args.max_speakers, max_prompts=args.max_prompts)
                if r:
                    all_results.append(r)

            if args.cosine_dataset in ('nus48e', 'both'):
                r = cosine_content_match_nus48e(
                    model, hparams_dict, cosine_root, device, output_dir)
                if r:
                    all_results.append(r)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    if all_results:
        print_summary_table(all_results)
        with open(os.path.join(output_dir, 'summary.json'), 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f"\n  Full summary saved: {os.path.join(output_dir, 'summary.json')}")

    print(f"\n  All outputs in: {output_dir}")
    print("  Done ✓\n")


if __name__ == '__main__':
    main()
