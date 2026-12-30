# Shorts Maker

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/wilberzoza/shorts-maker/blob/main/shorts_maker.ipynb)

A Google Colab notebook that turns a long video with lots of speech (podcast, interview, lecture, film) into short vertical clips with captions.

## How it works

1. Gets the video (archive.org search or ID, your own upload, or a YouTube link).
2. Transcribes it with Whisper (word-level timestamps).
3. Sends the transcript to Gemini, which picks the best moments. It reads text only; it does not watch the video.
4. Cuts each moment at word boundaries and removes long pauses.
5. Cleans the voice (Demucs or light denoise), then builds a 9:16 clip with captions and an on-screen hook.
6. Optional: background music under the voice, a "story" mode (numbered parts), and merging clips into one video.

## Requirements

- Google Colab with a **T4 GPU** runtime
- A Gemini API key, saved as a Colab secret named `GEMINI_KEY` (with notebook access on)

## Use

1. Open `shorts_maker.ipynb` in Colab.
2. Run the cells in order: install, script, settings, run, download.
3. In the settings cell, choose the source and options, run it until it says "Saved", then run the next cell.

## Notes

- Use only video you own or have permission to use. You are responsible for the rights to anything you download, clip or post.
- YouTube downloads often fail from Colab; uploading the file yourself is the reliable route.
- Whisper is much weaker on Swahili and Sheng than on English; check captions before posting.
- Gemini model names change. If a run fails with "model not found", edit `GEMINI_MODELS` in `shorts.py`.
- `shorts.py` is also embedded in the notebook, so the notebook works on its own.
