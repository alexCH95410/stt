# Local speech-to-text

CLI locale pour transcrire de longues conversations avec `faster-whisper`, en CPU ou GPU NVIDIA, avec VAD, exports multiples, statistiques de performance et diarisation optionnelle via `pyannote.audio`.

## Installation

Python 3.10 à 3.12 est recommandé pour PyTorch/pyannote. La transcription simple peut fonctionner avec un Python plus récent si `faster-whisper` et `ctranslate2` sont compatibles.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
```

`ffmpeg` doit aussi être installé sur le système :

```bash
ffmpeg -version
```

Pour le GPU, vérifie que le driver NVIDIA est visible :

```bash
nvidia-smi
```

## Utilisation Rapide

Transcription automatique, GPU si disponible sinon CPU :

```bash
.venv/bin/python transcribe.py conversation.mp3 --model large-v3-turbo --language fr
```

Forcer le GPU NVIDIA :

```bash
.venv/bin/python transcribe.py conversation.mp3 \
  --model large-v3-turbo \
  --language fr \
  --device cuda \
  --compute-type float16
```

Forcer le CPU :

```bash
.venv/bin/python transcribe.py conversation.mp3 \
  --model large-v3-turbo \
  --language fr \
  --device cpu \
  --compute-type int8 \
  --batch-size 1
```

## Sorties

Par défaut, les fichiers sont écrits dans `outputs/` :

- `<nom>.txt` : texte avec timestamps.
- `<nom>.plain.txt` : texte brut sans timestamps.
- `<nom>.json` : segments, mots, métadonnées et statistiques.
- `<nom>.srt` : sous-titres SRT.
- `<nom>.vtt` : sous-titres WebVTT.

Limiter les exports :

```bash
.venv/bin/python transcribe.py conversation.mp3 --formats plain,json
```

Changer le dossier de sortie :

```bash
.venv/bin/python transcribe.py conversation.mp3 -o transcriptions
```

## Paramètres

| Paramètre | Défaut | Description |
| --- | --- | --- |
| `input` | requis | Fichier audio ou vidéo à transcrire. |
| `-o`, `--output-dir` | `outputs` | Dossier de sortie. |
| `--model` | `large-v3-turbo` | Modèle Whisper ou chemin local vers un modèle CTranslate2. |
| `--language` | `fr` | Langue source, ou `auto` pour détection automatique. |
| `--device` | `auto` | `auto`, `cuda` ou `cpu`. |
| `--compute-type` | `auto` | `float16` recommandé GPU, `int8` recommandé CPU. |
| `--batch-size` | `16` | Taille de batch. Utile sur GPU; mettre `1` sur CPU si besoin. |
| `--beam-size` | `5` | Recherche plus large, souvent plus lent mais parfois plus précis. |
| `--vad`, `--no-vad` | `--vad` | Active/désactive le Voice Activity Detection. |
| `--word-timestamps`, `--no-word-timestamps` | activé | Inclut les timestamps par mot dans le JSON. |
| `--formats` | `txt,plain,json,srt,vtt` | Exports séparés par des virgules. |
| `--keep-wav` | désactivé | Garde le WAV mono 16 kHz normalisé. |
| `--diarize` | désactivé | Ajoute les labels speakers avec pyannote. |
| `--hf-token` | `$HF_TOKEN` | Token Hugging Face pour pyannote. |
| `--min-speakers` | vide | Nombre minimum de speakers pour la diarisation. |
| `--max-speakers` | vide | Nombre maximum de speakers pour la diarisation. |

## Statistiques

La fin de commande affiche les performances :

```text
Stats: audio=5.90s, elapsed=1.23s, speed=4.80s audio/s (0.080min audio/s), realtime_factor=0.208x
```

Interprétation :

- `audio` : durée totale d'audio traité.
- `elapsed` : temps réel pris par le script.
- `speed` : quantité d'audio traitée par seconde réelle.
- `realtime_factor` : temps réel / durée audio. Plus c'est bas, plus c'est rapide.

Ces valeurs sont aussi écrites dans `metadata.performance` du JSON.

## Diarisation

La diarisation ajoute les labels `SPEAKER_00`, `SPEAKER_01`, etc. Elle nécessite un token Hugging Face ayant accès au modèle `pyannote/speaker-diarization-3.1`.

```bash
export HF_TOKEN=hf_xxx

.venv/bin/python transcribe.py conversation.mp3 \
  --model large-v3-turbo \
  --language fr \
  --device cuda \
  --compute-type float16 \
  --diarize \
  --min-speakers 2 \
  --max-speakers 4
```

## Exemples

Test rapide CPU avec petit modèle :

```bash
.venv/bin/python transcribe.py voix.m4a \
  --model tiny \
  --language fr \
  --device cpu \
  --compute-type int8 \
  --batch-size 1
```

Transcription GPU qualitative :

```bash
.venv/bin/python transcribe.py cfm01.m4a \
  --model large-v3-turbo \
  --language fr \
  --device cuda \
  --compute-type float16
```

Transcription CPU d'un long fichier :

```bash
.venv/bin/python transcribe.py cfm01.m4a \
  --model medium \
  --language fr \
  --device cpu \
  --compute-type int8 \
  --batch-size 1 \
  --formats plain,json
```

Détection automatique de la langue :

```bash
.venv/bin/python transcribe.py interview.mp3 \
  --model large-v3-turbo \
  --language auto
```

Conserver le WAV normalisé :

```bash
.venv/bin/python transcribe.py conversation.mp3 \
  --keep-wav
```

## Modèles Utiles

- `large-v3-turbo` : bon défaut, rapide et précis sur RTX 3090.
- `large-v3` : plus lourd, utile si l'audio est difficile.
- `medium` : bon compromis si tu traites beaucoup de volume.
- `small` ou `tiny` : tests rapides, qualité plus faible.

## Notes

- Le script convertit automatiquement l'entrée en WAV mono 16 kHz avec `ffmpeg`.
- Sur GPU, les wheels `nvidia-cublas-cu12` et `nvidia-cudnn-cu12` fournissent les bibliothèques CUDA nécessaires à `ctranslate2`.
- Les fichiers audio, les sorties et la `.venv` sont ignorés par Git via `.gitignore`.
