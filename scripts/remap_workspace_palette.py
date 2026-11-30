#!/usr/bin/env python3
"""Remap workspace masks from the legacy 19-class palette to the new palette.

This updates hard masks only:
- ``workspace/<name>/masks``
- ``workspace/<name>/masks_*``

Soft masks are intentionally ignored.

Example:
    python3 scripts/remap_workspace_palette.py episode_000004.mp4
    python3 scripts/remap_workspace_palette.py workspace/test_cutie.mp4 --no-backup
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gui.cutie.utils.palette import custom_palette  # noqa: E402


# Legacy 19-class palette -> new palette IDs.
# Ambiguous legacy classes are mapped to the closest generic bucket:
# - old 8  (Gallbladder)              -> new 12 (Gallbladder Body)
# - old 16 (Other instrument / Clip)  -> new 20 (Other instrument)
# - old 17 (Other structure)          -> new 10 (Other tissue A)
LEGACY_TO_NEW_ID = {
    0: 0,
    1: 2,    # Liver
    2: 1,    # Abdominal wall
    3: 4,    # GI Tract
    4: 9,    # Fat
    5: 6,    # Connective tissue
    6: 7,    # Blood
    7: 8,    # Coagulated tissue
    8: 12,   # Gallbladder -> Gallbladder Body
    9: 14,   # Gallbladder Resection Bed / Cystic plate
    10: 15,  # Cystic duct
    11: 16,  # Cystic artery
    12: 21,  # Monopolar hook
    13: 22,  # Grasper
    14: 23,  # Curved scissors
    15: 3,   # Liver ligament
    16: 20,  # Other instrument / Clip
    17: 10,  # Other structure
    18: 29,  # HUD Overlay
    19: 30,  # Explicit background label
}

KNOWN_LEGACY_IDS = set(LEGACY_TO_NEW_ID)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Remap workspace hard masks from the legacy 19-class palette to the new palette.'
    )
    parser.add_argument(
        'workspace',
        help='Workspace folder path, or just the workspace folder name under ./workspace.',
    )
    parser.add_argument(
        '--workspace-root',
        default='workspace',
        help='Base directory used when the workspace argument is only a folder name.',
    )
    parser.add_argument(
        '--no-backup',
        action='store_true',
        help='Edit mask folders in-place without creating backup copies first.',
    )
    parser.add_argument(
        '--backup-suffix',
        default='_legacy19_backup',
        help='Suffix used for backup copies when backups are enabled.',
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Report what would change without writing files.',
    )
    return parser.parse_args()


def resolve_workspace(workspace_arg: str, workspace_root: str) -> Path:
    candidate = Path(workspace_arg)
    if candidate.exists():
        return candidate.resolve()

    rooted = Path(workspace_root) / workspace_arg
    if rooted.exists():
        return rooted.resolve()

    raise FileNotFoundError(
        f'Workspace "{workspace_arg}" not found directly or under "{workspace_root}".'
    )


def iter_mask_dirs(workspace: Path) -> list[Path]:
    mask_dirs: list[Path] = []
    primary = workspace / 'masks'
    if primary.is_dir():
        mask_dirs.append(primary)
    for entry in sorted(workspace.iterdir()):
        if entry.is_dir() and entry.name.startswith('masks_'):
            mask_dirs.append(entry)
    return mask_dirs


def build_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.uint8)
    for src, dst in LEGACY_TO_NEW_ID.items():
        lut[src] = dst
    return lut


def backup_dir(src: Path, backup_suffix: str, dry_run: bool) -> None:
    dst = src.with_name(src.name + backup_suffix)
    if dst.exists():
        raise FileExistsError(f'Backup destination already exists: {dst}')
    print(f'Backing up {src} -> {dst}')
    if not dry_run:
        shutil.copytree(src, dst)


def remap_mask_file(mask_path: Path, lut: np.ndarray, dry_run: bool) -> tuple[bool, set[int], set[int]]:
    image = Image.open(mask_path)
    mask = np.array(image, dtype=np.uint8)
    src_ids = set(np.unique(mask).tolist())
    unknown_ids = src_ids - KNOWN_LEGACY_IDS
    if unknown_ids:
        raise ValueError(
            f'{mask_path} contains unsupported class IDs: {sorted(unknown_ids)}. '
            'This script only supports the legacy 19-class palette.'
        )

    remapped = lut[mask]
    changed = not np.array_equal(mask, remapped)
    dst_ids = set(np.unique(remapped).tolist())

    if changed and not dry_run:
        out = Image.fromarray(remapped, mode='P')
        out.putpalette(custom_palette)
        out.save(mask_path)

    return changed, src_ids, dst_ids


def main() -> int:
    args = parse_args()
    workspace = resolve_workspace(args.workspace, args.workspace_root)
    mask_dirs = iter_mask_dirs(workspace)
    if not mask_dirs:
        raise FileNotFoundError(f'No masks or masks_* directories found in {workspace}')

    print(f'Workspace: {workspace}')
    print('Mask directories:')
    for mask_dir in mask_dirs:
        print(f'  - {mask_dir.name}')

    if not args.no_backup:
        for mask_dir in mask_dirs:
            backup_dir(mask_dir, args.backup_suffix, args.dry_run)

    lut = build_lut()
    total_files = 0
    changed_files = 0
    all_src_ids: set[int] = set()
    all_dst_ids: set[int] = set()

    for mask_dir in mask_dirs:
        png_files = sorted(mask_dir.glob('*.png'))
        print(f'Remapping {mask_dir.name}: {len(png_files)} file(s)')
        for mask_path in png_files:
            changed, src_ids, dst_ids = remap_mask_file(mask_path, lut, args.dry_run)
            total_files += 1
            changed_files += int(changed)
            all_src_ids.update(src_ids)
            all_dst_ids.update(dst_ids)

    print(f'Processed {total_files} mask file(s); changed {changed_files}.')
    print(f'Source IDs seen: {sorted(all_src_ids)}')
    print(f'New IDs seen: {sorted(all_dst_ids)}')
    if args.dry_run:
        print('Dry run only; no files were modified.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
