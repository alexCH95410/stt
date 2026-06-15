# Local speech-to-text

CLI locale pour transcrire de longues conversations avec `faster-whisper` sur GPU NVIDIA, avec diarisation optionnelle via `pyannote.audio`.

## Installation

Python 3.10 à 3.12 est recommandé pour PyTorch/pyannote. La transcription simple peut fonctionner avec ton environnement actuel si `faster-whisper` est déjà installé.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
```

Vérifie aussi que le driver GPU est visible :

```bash
nvidia-smi
```

## Transcription

```bash
.venv/bin/python transcribe.py conversation.mp3 \
  --model large-v3-turbo \
  --language fr
```

Les fichiers sont écrits dans `outputs/` : `txt` avec timestamps, `plain.txt` sans timestamps, `json`, `srt`, `vtt`.

La fin de commande affiche aussi des statistiques de performance :

```text
Stats: audio=5.90s, elapsed=1.23s, speed=4.80s audio/s (0.080min audio/s), realtime_factor=0.208x
```

Ces mêmes valeurs sont écrites dans le champ `metadata.performance` du JSON.

## Diarisation

La diarisation ajoute les labels `SPEAKER_00`, `SPEAKER_01`, etc. Elle nécessite un token Hugging Face ayant accès au modèle `pyannote/speaker-diarization-3.1`.

```bash
export HF_TOKEN=hf_xxx
.venv/bin/python transcribe.py conversation.mp3 \
  --model large-v3-turbo \
  --language fr \
  --diarize \
  --min-speakers 2 \
  --max-speakers 4
```

## Modèles utiles

- `large-v3-turbo` : bon défaut, rapide sur RTX 3090.
- `large-v3` : plus lourd, utile si l'audio est difficile.
- `medium` : rapide si tu as beaucoup de volume.
