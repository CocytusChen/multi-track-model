#!/usr/bin/env bash
# Optional: re-measure the AMI pause pmfs (Stage B aligned-word pmf, Stage C vad2 headset-VAD pmf). The released
# pmfs are in data/ami_pauses/; this step needs the AMI annotations (scripts/data/download.sh) and, for vad2, the
# individual-headset audio of the 40 sampled meetings (161 WAV files, about 11 GB; data/ami_pauses/audio_SHA256SUMS.txt).
# The AMI data are untrusted inputs: every script that reads them runs with python -I.
# Usage: scripts/data/ami_pmf.sh [aligned|audio|vad2|all]   (default all)
#   -> $TURNSTREAM_ROOT/data/stage_b/{ami_pauses.json, ami_vad2_boundaries.jsonl, ami_vad2_silero.jsonl, ami_pauses_vad2.json}
#   Use a re-measured pmf with TURNSTREAM_PAUSE_PMF=$TURNSTREAM_ROOT/data/stage_b/ami_pauses_vad2.json.
set -euo pipefail
source "$(dirname "$0")/../lib.sh"
WHAT=${1:-all}
AMI=$TURNSTREAM_ROOT/raw/ami/x; AUDIO=$TURNSTREAM_ROOT/raw/ami_audio; SB=$DATA/stage_b
mkdir -p "$SB" "$AUDIO"
if [[ $WHAT == aligned || $WHAT == all ]]; then  # A1: aligned-word pmf
  "$TRAIN_PYTHON" -I -m turnstream.data.ami.pauses "$AMI" "$SB/ami_pauses.json"
fi
if [[ $WHAT == audio || $WHAT == all ]]; then  # A2: the headset WAVs listed in data/ami_pauses/audio_SHA256SUMS.txt
  while read -r h f; do
    m=${f%%.*}
    [ -s "$AUDIO/$f" ] || curl -fL -o "$AUDIO/$f" "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/$m/audio/$f"
  done < data/ami_pauses/audio_SHA256SUMS.txt
  (cd "$AUDIO" && sha256sum -c "$E_DIR/data/ami_pauses/audio_SHA256SUMS.txt")
fi
if [[ $WHAT == vad2 || $WHAT == all ]]; then  # A3-A5: energy VAD, Silero cross-check, vad2 pmf and its validation
  "$VLLM_PYTHON" -I -m turnstream.data.ami.vad "$AMI" "$AUDIO" "$SB/ami_vad2_boundaries.jsonl"
  "$SILERO_PYTHON" -I -m turnstream.data.ami.vad_silero "$AUDIO" "$SB/ami_vad2_boundaries.jsonl" "$SB/ami_vad2_silero.jsonl"
  "$VLLM_PYTHON" -m turnstream.data.ami.vad2_report "$SB/ami_vad2_silero.jsonl" "$SB/ami_pauses_vad2.json"
fi
