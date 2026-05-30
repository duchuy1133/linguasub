import argparse
import json
import os
import subprocess
import sys
import warnings

os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("PADDLE_PDX_MODEL_SOURCE", "BOS")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT", "0")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")


def preferred_mobile_ocr_models(lang: str):
    if lang == "ch":
        return "PP-OCRv4_mobile_det", "PP-OCRv4_mobile_rec"
    if lang == "en":
        return "PP-OCRv4_mobile_det", "en_PP-OCRv4_mobile_rec"
    if lang in {"chinese_cht", "japan", "korean"}:
        return "PP-OCRv3_mobile_det", f"{lang}_PP-OCRv3_mobile_rec"
    if lang == "vi":
        return "PP-OCRv3_mobile_det", "latin_PP-OCRv3_mobile_rec"
    return None, None


def quiet_paddle_startup_noise():
    warnings.filterwarnings(
        "ignore",
        message=r"No ccache found\..*",
        category=UserWarning,
    )

    original_check_output = subprocess.check_output

    def patched_check_output(cmd, *args, **kwargs):
        normalized_cmd = []
        if isinstance(cmd, (list, tuple)):
            normalized_cmd = [str(part).strip().strip('"').casefold() for part in cmd]

        if len(normalized_cmd) >= 2 and normalized_cmd[0] in {"where", "which"} and normalized_cmd[1] == "ccache":
            kwargs.setdefault("stderr", subprocess.DEVNULL)

        return original_check_output(cmd, *args, **kwargs)

    subprocess.check_output = patched_check_output


def build_ocr(lang: str, device: str):
    from paddleocr import PaddleOCR

    det_model, rec_model = preferred_mobile_ocr_models(lang)
    kwargs = {
        "lang": None if det_model or rec_model else lang,
        "use_doc_orientation_classify": False,
        "use_doc_unwarping": False,
        "use_textline_orientation": False,
        "text_rec_score_thresh": 0,
        "text_recognition_batch_size": 4,
        "text_det_limit_side_len": 960,
        "text_det_limit_type": "max",
        "device": device,
    }
    if det_model:
        kwargs["text_detection_model_name"] = det_model
    if rec_model:
        kwargs["text_recognition_model_name"] = rec_model

    try:
        return PaddleOCR(**kwargs)
    except Exception:
        return PaddleOCR(
            lang=lang,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            text_rec_score_thresh=0,
            text_det_limit_side_len=960,
            text_det_limit_type="max",
            device=device,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", default="en")
    parser.add_argument("--device", default="gpu")
    args = parser.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
        sys.stderr.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass

    quiet_paddle_startup_noise()
    ocr = build_ocr(args.lang, args.device)
    print("__READY__", flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        try:
            payload = json.loads(line)
        except Exception as exc:
            print("JSON:" + json.dumps({"ok": False, "error": f"invalid_json:{exc}"}), flush=True)
            continue

        command = payload.get("cmd")
        if command == "shutdown":
            break

        if command != "ocr":
            print(
                "JSON:" + json.dumps({"id": payload.get("id"), "ok": False, "error": "unknown_command"}),
                flush=True,
            )
            continue

        image_path = payload.get("image_path")
        try:
            output = ocr.predict(image_path)
            texts = []
            scores = []
            for result in output:
                texts.extend([text for text in result.get("rec_texts", []) if text])
                scores.extend([float(score) for score in result.get("rec_scores", [])])

            response = {
                "id": payload.get("id"),
                "ok": True,
                "texts": texts,
                "scores": scores,
            }
        except Exception as exc:
            response = {
                "id": payload.get("id"),
                "ok": False,
                "error": str(exc),
            }

        print("JSON:" + json.dumps(response, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
