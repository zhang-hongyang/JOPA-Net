import argparse
import os
import shutil
import struct
import tempfile
import urllib.request
import zlib
from pathlib import Path

import cv2
import numpy as np


BASE_URL = "http://kaldir.vc.in.tum.de/scannet/v2/scans"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare the exact ScanNet test frames used by scannet_test_1500."
    )
    parser.add_argument(
        "--test-npz",
        default="assets/scannet_test_1500/test.npz",
        help="Path to scannet_test_1500 test.npz",
    )
    parser.add_argument(
        "--output-root",
        default="data/scannet/test",
        help="Directory where extracted scene folders will be written",
    )
    parser.add_argument(
        "--download-root",
        default="data/scannet/downloads",
        help="Directory used to cache downloaded .sens files",
    )
    parser.add_argument(
        "--scene-id",
        default="",
        help="Optional comma-separated scene names, e.g. scene0707_00,scene0712_00",
    )
    parser.add_argument(
        "--max-scenes",
        type=int,
        default=0,
        help="Only process the first N scenes after filtering. 0 means all.",
    )
    parser.add_argument(
        "--keep-sens",
        action="store_true",
        help="Keep downloaded .sens files after extraction",
    )
    parser.add_argument(
        "--normalize-only",
        action="store_true",
        help="Only normalize zero-padded filenames to plain integer names",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only report missing frames after normalization without downloading",
    )
    return parser.parse_args()


def load_required_frames(npz_path):
    data = np.load(npz_path)
    scene_to_frames = {}
    for scene_id, subscene_id, frame0, frame1 in data["name"]:
        scene_name = f"scene{int(scene_id):04d}_{int(subscene_id):02d}"
        scene_to_frames.setdefault(scene_name, set()).update((int(frame0), int(frame1)))
    return dict(sorted(scene_to_frames.items()))


def write_matrix(path, matrix):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(str(path), matrix, fmt="%.8f")


def link_or_copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def recover_from_zero_padded_exports(scene_dir, frame_ids):
    for frame_id in frame_ids:
        plain = str(frame_id)
        padded = f"{frame_id:06d}"
        for subdir, suffix in (("color", ".jpg"), ("depth", ".png"), ("pose", ".txt")):
            src = scene_dir / subdir / f"{padded}{suffix}"
            dst = scene_dir / subdir / f"{plain}{suffix}"
            if src.exists() and not dst.exists():
                link_or_copy(src, dst)


def list_missing_frames(scene_dir, frame_ids):
    missing = []
    for frame_id in sorted(frame_ids):
        stem = str(frame_id)
        required = [
            scene_dir / "color" / f"{stem}.jpg",
            scene_dir / "depth" / f"{stem}.png",
            scene_dir / "pose" / f"{stem}.txt",
        ]
        if not all(path.exists() for path in required):
            missing.append(frame_id)
    return missing


def download_file(url, out_path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        return out_path
    print(f"[download] {url}")
    fd, tmp_path = tempfile.mkstemp(dir=str(out_path.parent), prefix=".tmp_", suffix=out_path.suffix)
    os.close(fd)
    try:
        urllib.request.urlretrieve(url, tmp_path)
        os.replace(tmp_path, out_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
    return out_path


def download_scene_sens(scene_name, download_root):
    sens_path = download_root / "scans_test" / scene_name / f"{scene_name}.sens"
    url = f"{BASE_URL}/{scene_name}/{scene_name}.sens"
    return download_file(url, sens_path)


def read_bytes(handle, num_bytes):
    data = handle.read(num_bytes)
    if len(data) != num_bytes:
        raise EOFError(f"Expected {num_bytes} bytes, got {len(data)}")
    return data


def unpack(fmt, handle):
    size = struct.calcsize(fmt)
    return struct.unpack(fmt, read_bytes(handle, size))


def decode_color(color_bytes):
    color = cv2.imdecode(np.frombuffer(color_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if color is None:
        raise ValueError("Failed to decode JPEG color frame from .sens")
    return color


def decode_depth(depth_bytes, depth_height, depth_width):
    raw = zlib.decompress(depth_bytes)
    depth = np.frombuffer(raw, dtype=np.uint16).reshape(depth_height, depth_width)
    return depth


def extract_required_frames(sens_path, scene_dir, frame_ids):
    required = set(frame_ids)
    if not required:
        return 0

    scene_dir.mkdir(parents=True, exist_ok=True)
    (scene_dir / "color").mkdir(exist_ok=True)
    (scene_dir / "depth").mkdir(exist_ok=True)
    (scene_dir / "pose").mkdir(exist_ok=True)

    with sens_path.open("rb") as handle:
        version = unpack("<I", handle)[0]
        if version != 4:
            raise ValueError(f"Unsupported .sens version: {version}")

        sensor_name_len = unpack("<Q", handle)[0]
        _ = read_bytes(handle, sensor_name_len)
        intrinsic_color = np.asarray(unpack("<16f", handle), dtype=np.float32).reshape(4, 4)
        _ = np.asarray(unpack("<16f", handle), dtype=np.float32).reshape(4, 4)
        intrinsic_depth = np.asarray(unpack("<16f", handle), dtype=np.float32).reshape(4, 4)
        _ = np.asarray(unpack("<16f", handle), dtype=np.float32).reshape(4, 4)
        color_type = unpack("<i", handle)[0]
        depth_type = unpack("<i", handle)[0]
        color_width = unpack("<I", handle)[0]
        color_height = unpack("<I", handle)[0]
        depth_width = unpack("<I", handle)[0]
        depth_height = unpack("<I", handle)[0]
        _ = unpack("<f", handle)[0]
        num_frames = unpack("<Q", handle)[0]

        if color_type != 2 or depth_type != 1:
            raise ValueError(
                f"Unsupported ScanNet compression types: color={color_type}, depth={depth_type}"
            )

        write_matrix(scene_dir / "intrinsics_color.txt", intrinsic_color)
        write_matrix(scene_dir / "intrinsics_depth.txt", intrinsic_depth)

        extracted = 0
        for frame_idx in range(num_frames):
            camera_to_world = np.asarray(unpack("<16f", handle), dtype=np.float32).reshape(4, 4)
            _ = unpack("<Q", handle)[0]
            _ = unpack("<Q", handle)[0]
            color_size = unpack("<Q", handle)[0]
            depth_size = unpack("<Q", handle)[0]

            if frame_idx not in required:
                handle.seek(color_size + depth_size, os.SEEK_CUR)
                continue

            color_bytes = read_bytes(handle, color_size)
            depth_bytes = read_bytes(handle, depth_size)

            color = decode_color(color_bytes)
            depth = decode_depth(depth_bytes, depth_height, depth_width)
            stem = str(frame_idx)

            cv2.imwrite(str(scene_dir / "color" / f"{stem}.jpg"), color)
            cv2.imwrite(str(scene_dir / "depth" / f"{stem}.png"), depth)
            write_matrix(scene_dir / "pose" / f"{stem}.txt", camera_to_world)
            extracted += 1

            if extracted == len(required):
                break

    return extracted


def main():
    args = parse_args()
    test_npz = Path(args.test_npz)
    output_root = Path(args.output_root)
    download_root = Path(args.download_root)

    scene_to_frames = load_required_frames(test_npz)
    if args.scene_id:
        wanted = {scene.strip() for scene in args.scene_id.split(",") if scene.strip()}
        scene_to_frames = {k: v for k, v in scene_to_frames.items() if k in wanted}
    if args.max_scenes > 0:
        scene_to_frames = dict(list(scene_to_frames.items())[: args.max_scenes])

    print(f"[info] scenes={len(scene_to_frames)}")
    total_missing_before = 0
    total_extracted = 0
    scenes_with_missing = []

    for idx, (scene_name, frame_ids) in enumerate(scene_to_frames.items(), start=1):
        scene_dir = output_root / scene_name
        recover_from_zero_padded_exports(scene_dir, frame_ids)
        missing = list_missing_frames(scene_dir, frame_ids)
        total_missing_before += len(missing)
        print(
            f"[scene {idx}/{len(scene_to_frames)}] {scene_name}: "
            f"required={len(frame_ids)} missing={len(missing)}"
        )
        if not missing or args.normalize_only:
            continue
        if args.check_only:
            scenes_with_missing.append((scene_name, missing))
            continue

        sens_path = download_scene_sens(scene_name, download_root)
        extracted = extract_required_frames(sens_path, scene_dir, missing)
        total_extracted += extracted

        still_missing = list_missing_frames(scene_dir, frame_ids)
        if still_missing:
            raise RuntimeError(
                f"{scene_name} still misses frames after extraction: {still_missing[:10]}"
            )
        if not args.keep_sens and sens_path.exists():
            sens_path.unlink()

    if args.check_only and scenes_with_missing:
        for scene_name, missing in scenes_with_missing[:20]:
            print(f"[missing] {scene_name}: {missing[:10]}")

    print(
        f"[done] missing_before={total_missing_before} "
        f"newly_extracted={total_extracted} "
        f"normalize_only={int(args.normalize_only)} "
        f"check_only={int(args.check_only)}"
    )
    print(
        f"[done] missing_before={total_missing_before} "
        f"newly_extracted={total_extracted}"
    )


if __name__ == "__main__":
    main()
