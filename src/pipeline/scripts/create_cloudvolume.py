from concurrent.futures import ProcessPoolExecutor, as_completed
import glob
import multiprocessing as mp
import os
import re
from cloudvolume import CloudVolume
import numpy as np
import tifffile

# --- CONFIGURATION ---
DOWNSAMPLE_FACTOR = 1  # 1 = no downsampling, 2 = 2x downsampling, etc.
TIFF_DIR = "/net/birdstore/Active_Atlas_Data/data_root/pipeline_data/DK37/preps/C1/full_aligned"
OUTPUT_PATH = "file:///data/pipeline_tmp/DK37/C1_rechunkme_aligned"
RESOLUTION_NM = [325, 325, 20000]  # [X, Y, Z] resolution in nm
CHUNK_SIZE = (256, 256, 16)
WRITE_TILE_XY = 4096  # 4096x4096x16 block = 256 chunks per task
NUM_WORKERS = 10  # Leaves 2 cores free for OS/filesystem I/O
ENCODING = "gzip"
_SLAB_BUFFER = None
_Z_START = 0
_Z_END = 0

def _natural_sort_key(path: str):
    """Sort slice_2.tif before slice_10.tif."""
    return [
        int(tok) if tok.isdigit() else tok.lower()
        for tok in re.split(r"(\d+)", os.path.basename(path))
    ]


def _read_single_tiff(path: str) -> np.ndarray:
    """Decode one 2D TIFF plane in a worker process."""
    return tifffile.imread(path)


def _write_xy_tile(args: tuple[int, int, int, int]) -> int:
    """Write one chunk-aligned 4096x4096x16 sub-block to CloudVolume."""
    x0, x1, y0, y1 = args
    vol = CloudVolume(OUTPUT_PATH, parallel=False, progress=False)

    # _SLAB_BUFFER is (Z, Y, X); CloudVolume expects (X, Y, Z)
    sub_xyz = np.transpose(_SLAB_BUFFER[:, y0:y1, x0:x1], (2, 1, 0))
    vol[x0:x1, y0:y1, _Z_START:_Z_END] = sub_xyz
    return 1

def main():
    global _SLAB_BUFFER, _Z_START, _Z_END

    # Ensure Linux 'fork' context so workers share _SLAB_BUFFER without copying
    ctx = mp.get_context("fork")

    tiff_files = sorted(
        glob.glob(os.path.join(TIFF_DIR, "*.tif"))
        + glob.glob(os.path.join(TIFF_DIR, "*.tiff")),
        key=_natural_sort_key,
    )
    if not tiff_files:
        raise FileNotFoundError(f"No TIFF files found in {TIFF_DIR}")

    # Verify ordering on first/last files
    print(f"First slice: {os.path.basename(tiff_files[0])}")
    print(f"Last slice:  {os.path.basename(tiff_files[-1])}")

    with tifffile.TiffFile(tiff_files[0]) as tf:
        height, width = tf.pages[0].shape  # (Y, X)
        dtype = tf.pages[0].dtype

    num_slices = len(tiff_files)
    volume_size = (width, height, num_slices)
    print(
        f"Volume: X={width}, Y={height}, Z={num_slices}, dtype={dtype}"
        f" ({num_slices} files)"
    )

    # Initialize CloudVolume Mip 0
    info = CloudVolume.create_new_info(
        num_channels=1,
        layer_type="image",
        data_type=np.dtype(dtype).name,
        encoding=ENCODING,
        resolution=RESOLUTION_NM,
        voxel_offset=[0, 0, 0],
        chunk_size=list(CHUNK_SIZE),
        volume_size=list(volume_size),
    )
    vol = CloudVolume(OUTPUT_PATH, info=info)
    vol.commit_info()

    # Precompute 4096x4096 chunk-aligned XY tiles
    xy_tiles = [
        (x0, min(x0 + WRITE_TILE_XY, width), y0, min(y0 + WRITE_TILE_XY, height))
        for y0 in range(0, height, WRITE_TILE_XY)
        for x0 in range(0, width, WRITE_TILE_XY)
    ]

    z_step = CHUNK_SIZE[2]  # 16 slices per slab

    for z0 in range(0, num_slices, z_step):
        z1 = min(z0 + z_step, num_slices)
        slab_paths = tiff_files[z0:z1]
        slab_depth = len(slab_paths)
        _Z_START, _Z_END = z0, z1

        print(f"\n[Z {z0}:{z1} / {num_slices}] Parallel-reading {slab_depth} TIFFs...")
        _SLAB_BUFFER = np.empty((slab_depth, height, width), dtype=dtype)

        # Read up to 8 TIFFs concurrently (8 * 4.55 GB = ~36.4 GB transient + 72.8 GB buffer = ~109 GB peak)
        with ProcessPoolExecutor(max_workers=8, mp_context=ctx) as reader_pool:
            future_to_idx = {
                reader_pool.submit(_read_single_tiff, path): idx
                for idx, path in enumerate(slab_paths)
            }
            for fut in as_completed(future_to_idx):
                print(f'do we get here? {type(fut)}')
                idx = future_to_idx[fut]
                _SLAB_BUFFER[idx] = fut.result()

        print(
            f"[Z {z0}:{z1}] Compressing & writing {len(xy_tiles)} tiles across"
            f" {NUM_WORKERS} workers..."
        )
        with ProcessPoolExecutor(
            max_workers=NUM_WORKERS, mp_context=ctx
        ) as writer_pool:
            futures = [
                writer_pool.submit(_write_xy_tile, tile) for tile in xy_tiles
            ]
            for fut in as_completed(futures):
                print(type(fut))

        # Free slab memory before next iteration
        _SLAB_BUFFER = None

    print("\nMip 0 ingestion complete!")




if __name__ == "__main__":
    main()