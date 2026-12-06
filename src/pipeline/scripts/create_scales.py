import argparse
import math
import os
from pathlib import Path
import sys
from typing import List, Tuple
from PIL import Image
Image.MAX_IMAGE_PIXELS = None

PIPELINE_ROOT = Path("./src").absolute()
sys.path.append(PIPELINE_ROOT.as_posix())

from library.image_manipulation.precomputed_manager import NgPrecomputedMaker

def _compute_chunk_size(res: List[float], size: List[int]) -> Tuple[int, int, int]:
    """Finds a power-of-two chunk shape balanced in physical space."""
    chunk = [1, 1, 1]
    target_chunk_voxels: int = 64
    while math.prod(chunk) < target_chunk_voxels:
        # Only expand axes that haven't exceeded the volume's current dimension
        candidates = [i for i in range(3) if chunk[i] < size[i]]
        if not candidates:
            break

        # Expand the axis with the smallest physical span (chunk_dim * voxel_res)
        smallest_phys_axis = min(candidates, key=lambda i: chunk[i] * res[i])
        chunk[smallest_phys_axis] *= 2

    return tuple(chunk)


def print_pyramid(factors, resolutions, chunks):
    print(f"{'Mip':<10} {'Factor':<30} {'Resolution (µm)':<30} {'Chunk'}")
    print("-" * 90)
    for i, (r, s, c) in enumerate(zip(factors, resolutions, chunks)):
        print(f"{i:<10} {str(r):<30} {str(s):<30} {c}")


def calculate_mip_pyramid(
    res_um: tuple[float, float, float],
    size_xyz: tuple[int, int, int],
    dtype_bytes: int = 2,
    target_chunk_bytes: int = 512 * 1024,
    min_dim_stop: int = 256) -> list[dict]:
    """Calculate Neuroglancer Precomputed mip levels for a 3D image stack.

    Args:
        res_um: (x, y, z) voxel resolution in micrometers (e.g., (0.005, 0.005,
          0.040)).
        size_xyz: (x, y, z) volume dimensions in pixels/slices (e.g., (17321,
          15481, 2942)).
        dtype_bytes: Bytes per voxel (default 2 for uint16, 1 for uint8).
        target_chunk_bytes: Target raw uncompressed chunk size in bytes
          (default 512 KiB).
        min_dim_stop: Stop generating mips once the largest dimension drops at
          or below this value.

    Returns:
        List of dictionaries describing each mip level (resolution in nm,
        cumulative scale_factor, step_factor, chunk_size, volume_size, and
        total_chunks).
    """
    # Convert micrometers to nanometers (standard Neuroglancer unit)
    res_nm = [round(r * 1000.0, 6) for r in res_um]
    # Clean floats to ints when exact (e.g., 5.0 -> 5)
    res_nm = [int(r) if r.is_integer() else r for r in res_nm]

    vol_size = list(size_xyz)
    scale_factor = [1, 1, 1]
    step_factor = [1, 1, 1]

    def get_chunk_size(current_res: list[float]) -> tuple[int, int, int]:
            """Allocate chunk dimensions inversely proportional to voxel spacing

            so physical chunk extents stay roughly cubic while hitting
            target_chunk_bytes.
            """
            max_r = max(current_res)
            # Finer resolution (smaller nm) gets a larger weight (e.g., 40/5 = 8.0)
            weights = [max_r / r for r in current_res]

            total_voxels = target_chunk_bytes // dtype_bytes
            base = (total_voxels / math.prod(weights)) ** (1 / 3)

            chunks = []
            for w in weights:
                raw_dim = base * w
                # Snap to nearest power of 2 (clamped between 16 and 256)
                pow2 = 2 ** round(math.log2(max(16, min(256, raw_dim))))
                chunks.append(int(pow2))
            return tuple(chunks)
    
    mips = []
    mip_idx = 0

    while True:
        chunk_size = get_chunk_size(res_nm)
        chunks_per_axis = [
            math.ceil(v / c) for v, c in zip(vol_size, chunk_size)
        ]
        total_chunks = math.prod(chunks_per_axis)

        mips.append({
            "mip": mip_idx,
            "resolution_nm": tuple(res_nm),
            "scale_factor": tuple(scale_factor),
            "step_factor": tuple(step_factor),
            "chunk_size": chunk_size,
            "volume_size": tuple(vol_size),
            "total_chunks": total_chunks,
        })

        # Stop when the largest dimension is small enough for a single overview load
        if max(vol_size) <= min_dim_stop:
            break

        # Determine which axes to downsample by 2:
        # Downsample axes whose current resolution is <= 1.5x the finest axis
        # (so fine XY axes catch up to coarse Z before Z is downsampled).
        finest_res = min(res_nm)
        next_step = [
            2 if (r <= finest_res * 1.5 and v > 1) else 1
            for r, v in zip(res_nm, vol_size)
        ]

        # Safety fallback if no axis qualified
        #if next_step ==:
        #    break

        step_factor = next_step
        res_nm = [
            int(r * s) if (r * s).is_integer() else round(r * s, 6)
            for r, s in zip(res_nm, step_factor)
        ]
        scale_factor = [sc * st for sc, st in zip(scale_factor, step_factor)]
        vol_size = [math.ceil(v / s) for v, s in zip(vol_size, step_factor)]
        mip_idx += 1

    return mips




############################################
if __name__ == "__main__":
    # Example usage:
    parser = argparse.ArgumentParser(description="Work on Animal")
    parser.add_argument("--animal", help="Enter the animal", required=True, type=str)
    parser.add_argument("--xy", help="xy resolution", required=True, type=float)
    parser.add_argument("--z", help="z resolution", required=True, type=float)
    parser.add_argument("--scaling_factor", help="Scaling for the downsample", required=False, type=int, default=1)
    parser.add_argument(
        "--downsample",
        choices=["thumbnail", "full"],
        default="thumbnail",
        required=True,
        type=str,
        help="Select the output image size: 'thumbnail' or 'full' (default: thumbnail)"
    )

    args = parser.parse_args()
    animal = args.animal
    downsample = args.downsample
    scaling_factor = args.scaling_factor
    x = args.xy * scaling_factor
    y = args.xy * scaling_factor
    z = args.z

    resolution = [x, y, z]  # microns
    # 5 nm x 5 nm x 40 nm = (0.005, 0.005, 0.040) micrometers
    base_path = "/net/birdstore/Active_Atlas_Data/data_root/pipeline_data"
    image_path = os.path.join(base_path, animal, "preps", "C1", f"{downsample}_aligned")
    if not os.path.exists(image_path):
        print(f"Image path does not exist: {image_path}")
        exit(1)
    files = sorted([f for f in os.listdir(image_path) if f.endswith(".tif")])
    if len(files) == 0:
        print(f"No TIFF files found in {image_path}")
        exit(1)

    test_image_path = os.path.join(image_path, files[0])
    with Image.open(test_image_path) as test_image:
        nx, ny = test_image.size          #
    z_dim = len(files)
    if z_dim < 5:
        z_dim = 450
    del test_image  # Free memory
    print(f"Loaded test image: {files[0]} with shape ({nx}, {ny}) and z dimension {z_dim}")
    pyramid = calculate_mip_pyramid(res_um=(x, y, z), 
                                    size_xyz=(nx, ny, z_dim), 
                                    dtype_bytes=2, 
                                    target_chunk_bytes=512 * 1024, 
                                    min_dim_stop=256) 

    header = f"{'Mip':<4} | {'Resolution (nm)':<22} | {'Scale':<14} | {'Factor':<10} | {'Chunk Size':<16} | {'Volume Size':<22} | {'Total Chunks':>12}"
    print(header)
    print("-" * len(header))
    for m in pyramid:
        print(
            f"{m['mip']:<4} | "
            f"{str(m['resolution_nm']):<22} | "
            f"{str(m['scale_factor']):<14} | "
            f"{str(m['step_factor']):<10} | "
            f"{str(m['chunk_size']):<16} | "
            f"{str(m['volume_size']):<22} | "
            f"{m['total_chunks']:>12,}"
        )

    exit(1)




    #scales, resolutions, chunks = compute_mipmaps(resolution)
    #print(f'resolution: {resolutions}')
    #print(f'scales: {scales}')
    #print(f'chunks: {chunks}')

    #for mip, (scale, resolution, chunk) in enumerate(zip(scales, resolutions, chunks)):
    #    print(f'{mip=} Scale factor: {scale} Resolution: {resolution} Chunk: {chunk}')
    base_chunk_size = (64,64,64)

    
    resolutions, scales, chunks = NgPrecomputedMaker.compute_mipmaps(base_resolution=resolution, base_chunk_size=base_chunk_size)
    print_pyramid(resolutions, scales, chunks)
    chunk_size = _compute_chunk_size(resolution, [17321, 15481,2942])
    print(f"Computed chunk size for volume [17321, 15481, 2942] with resolution {resolution}: {chunk_size}")


 