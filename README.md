# LinguaSub

LinguaSub is a local Windows desktop tool for extracting subtitles from videos and exporting `.srt` / `.txt` files.

The app supports three subtitle workflows:

- `Whisper + OCR`: OCR builds the subtitle timeline first, then Whisper is used as a light verification pass.
- `Chỉ OCR`: Extract hardsub text directly from the selected subtitle region.
- `Chỉ Whisper`: Extract subtitles from the audio track only.

## Features

- Local processing with no cloud API required.
- Faster-Whisper speech recognition.
- PaddleOCR hardsub extraction with GPU support when available.
- Video preview with scrubber and OCR region selection.
- SRT/TXT export.
- CUDA fallback handling for machines without a working GPU runtime.

## Requirements

- Windows 10/11 64-bit.
- Python 3.10 or newer.
- FFmpeg available in `PATH`.
- NVIDIA GPU is optional but recommended.

## Install

```powershell
git clone https://github.com/duchuy1133/linguasub.git
cd linguasub
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

For NVIDIA GPU acceleration with Faster-Whisper, install the matching CUDA runtime packages if your machine does not already provide them:

```powershell
pip install nvidia-cublas-cu11 nvidia-cudnn-cu11
```

## Run

```powershell
python main.py
```

## Notes

- The first Whisper or PaddleOCR run may download model files automatically.
- Local model caches and virtual environments are intentionally ignored by git.
- `zlibwapi.dll` is included because it helps CUDA runtime discovery on Windows.

## Project Files

- `main.py`: Main CustomTkinter UI and processing workflow.
- `paddle_ocr_worker.py`: PaddleOCR subprocess worker.
- `requirements.txt`: Python dependencies.
- `01_PRD.md` to `06_TEST_CASES.md`: Planning and product documentation.

## License

This project is shared for the community. Add a formal license file before distributing commercially.
