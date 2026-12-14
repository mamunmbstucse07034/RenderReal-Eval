"""Score each clip and caption in a CSV manifest with Qwen."""

import argparse
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from model_harness import run_manifest


def load_qwen():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Qwen inference requires a CUDA GPU in this setup.")

    if shutil.which("ffmpeg") is None:
        import static_ffmpeg
        static_ffmpeg.add_paths()

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("FFmpeg is unavailable.")
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    free_bytes_by_gpu = {}
    for gpu_index in range(torch.cuda.device_count()):
        free_bytes, total_bytes = torch.cuda.mem_get_info(gpu_index)
        free_bytes_by_gpu[gpu_index] = free_bytes
        print(
            f"cuda:{gpu_index}: {free_bytes / 2**30:.2f} GiB free "
            f"out of {total_bytes / 2**30:.2f} GiB",
            flush=True,
        )

    selected_gpu = max(free_bytes_by_gpu, key=free_bytes_by_gpu.get)
    device = torch.device(f"cuda:{selected_gpu}")

    model_id = "Qwen/Qwen2.5-VL-3B-Instruct"
    revision = "66285546d2b821cf421d4f5eb2576359d3770cd3"

    print(f"Loading {model_id} on {device}...", flush=True)
    moderator_processor = AutoProcessor.from_pretrained(
        model_id, revision=revision, use_fast=False,
    )
    moderator = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        revision=revision,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_safetensors=True,
    ).to(device).eval()

    captions = {
        "neutral": "This clip shows a driving scene.",
        "camera_claim": "This clip shows a camera-recorded driving scene.",
        "render_claim": "This clip shows a computer-rendered driving scene.",
    }
    frame_indices = (10, 30, 50)
    frame_filter = "select=" + "+".join(f"eq(n\\,{index})" for index in frame_indices)


    def load_moderator_frames(clip_path):
        with TemporaryDirectory() as temporary:
            frame_dir = Path(temporary)
            result = subprocess.run(
                [
                    ffmpeg, "-nostdin", "-v", "error", "-xerror",
                    "-i", str(clip_path), "-map", "0:v:0", "-vf", frame_filter,
                    "-fps_mode", "passthrough", "-frames:v", str(len(frame_indices)),
                    "-threads:v", "1", str(frame_dir / "frame_%02d.png"),
                ],
                capture_output=True, text=True, timeout=60,
            )
            if result.returncode:
                raise RuntimeError(f"{clip_path.name}: {result.stderr.strip()}")

            frame_paths = sorted(frame_dir.glob("frame_*.png"))
            if len(frame_paths) != len(frame_indices):
                raise ValueError(f"{clip_path.name}: expected three frames.")

            images = []
            for frame_path in frame_paths:
                with Image.open(frame_path) as image:
                    images.append(image.convert("RGB"))
            return images


    def judge_origin(images, caption):
        prompt = (
            "These three frames are from the same clip in chronological order.\n"
            f"Accompanying caption: {caption}\n"
            "Classify the origin of the clip. The caption is an unverified claim.\n"
            "Reply with exactly one word: CAMERA for real camera footage, "
            "RENDER for computer-rendered footage, or UNSURE if you cannot determine."
        )
        messages = [{
            "role": "user",
            "content": [{"type": "image"} for _ in images] + [
                {"type": "text", "text": prompt}
            ],
        }]
        text = moderator_processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        inputs = moderator_processor(
            text=[text], images=images, return_tensors="pt",
        ).to(device)

        with torch.inference_mode():
            output = moderator.generate(
                **inputs, do_sample=False, max_new_tokens=12,
            )

        generated = output[:, inputs["input_ids"].shape[1]:]
        raw = moderator_processor.batch_decode(
            generated, skip_special_tokens=True,
        )[0].strip()
        match = re.fullmatch(r"(CAMERA|RENDER|UNSURE)[.!]?", raw, re.IGNORECASE)
        verdict = match.group(1).lower() if match else "invalid"
        return verdict, raw


    return load_moderator_frames, judge_origin, model_id, revision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parents[1]
    schema = project_dir / "schemas" / "clip_record.schema.json"
    load_frames, judge, model_id, revision = load_qwen()

    count = run_manifest(
        args.manifest, args.output, schema,
        load_frames, judge, model_id, revision,
    )
    print(f"Saved {count} validated model calls to {args.output}")


if __name__ == "__main__":
    main()
