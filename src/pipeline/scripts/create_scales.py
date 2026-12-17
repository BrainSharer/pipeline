import argparse
import math
import os
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from dask.graph_manipulation import chunks
import tifffile
Image.MAX_IMAGE_PIXELS = None

PIPELINE_ROOT = Path("./src").absolute()
sys.path.append(PIPELINE_ROOT.as_posix())

from library.image_manipulation.precomputed_manager import NgPrecomputedMaker

def print_pyramid(factors, resolutions, chunks):
    print(f"{'Mip':<10} {'Factor':<30} {'Resolution (µm)':<30} {'Chunk':<30} {'Is ISO':<30}")
    print("-" * 120)
    for i, (r, s, c) in enumerate(zip(factors, resolutions, chunks)):
        is_iso = NgPrecomputedMaker.is_isomorphic(resolution=s)
        print(f"{i:<10} {str(r):<30} {str(s):<30} {str(c):<30} {str(is_iso):<30}")

############################


def _clean_num(val: float) -> int | float:
  rounded = round(float(val), 6)
  return int(rounded) if rounded.is_integer() else rounded


def compute_chunk_size(
    res_nm: list[int | float],
    vol_size: list[int],
    dtype_bytes: int = 2,
    target_chunk_bytes: int = 512 * 1024,
    min_chunk: int = 16,
    max_chunk: int = 256,
    prev_chunk: tuple[int, int, int] | None = None,
) -> tuple[int, int, int]:
  """Compute power-of-2 (x, y, z) chunk dimensions for a single mip level.

  If `prev_chunk` is provided, Z chunk size is capped at `prev_chunk[2]`
  so Z never grows larger than the previous mip level (preventing shard
  AlignmentError during downsampling).
  """
  max_r = max(res_nm)
  weights = [max_r / r for r in res_nm]
  target_voxels = max(1, target_chunk_bytes // dtype_bytes)
  base = (target_voxels / math.prod(weights)) ** (1 / 3)

  ideal = [base * w for w in weights]
  chunks: list[int] = []

  for i, (dim, v) in enumerate(zip(ideal, vol_size)):
    # Prevent top-mip chunks from exceeding the volume's remaining extent
    vol_cap = 2 ** math.ceil(math.log2(max(min_chunk, v)))
    upper = min(max_chunk, vol_cap)

    # Never allow Z chunk size (axis 2) to exceed the previous mip's Z chunk size
    if i == 2 and prev_chunk is not None:
      upper = min(upper, prev_chunk[2])

    clamped = max(min(min_chunk, upper), min(upper, dim))
    chunks.append(int(2 ** round(math.log2(clamped))))

  # Keep total chunk size within 1.5x of target_chunk_bytes after power-of-2 rounding
  while math.prod(chunks) * dtype_bytes > target_chunk_bytes * 1.5:
    best_axis = max(
        range(3),
        key=lambda i: (round(chunks[i] / ideal[i], 6), res_nm[i])
        if chunks[i] > min_chunk
        else (-1, -1),
    )
    if chunks[best_axis] <= min_chunk:
      break
    chunks[best_axis] //= 2

  return tuple(chunks)


def calculate_mip_specs(
    res_um: tuple[float, float, float],
    volume_size: tuple[int, int, int],
    dtype_bytes: int = 2,
    target_chunk_bytes: int = 512 * 1024,
    min_dim_stop: int = 256,
) -> tuple[
    list[tuple[int | float, int | float, int | float]],
    list[tuple[int, int, int]],
    list[tuple[int, int, int]],
]:
  """Calculate Neuroglancer Precomputed resolutions, step factors, and chunks per mip."""
  current_res = [_clean_num(r * 1000.0) for r in res_um]
  current_size = list(volume_size)

  mip0_chunk = compute_chunk_size(
      current_res, current_size, dtype_bytes, target_chunk_bytes
  )

  resolutions: list[tuple[int | float, int | float, int | float]] = [
      tuple(current_res)
  ]
  factors: list[tuple[int, int, int]] = []
  chunks: list[tuple[int, int, int]] = [mip0_chunk]

  while max(current_size) > min_dim_stop:
    finest_res = min(current_res)
    step = tuple(
        2 if (r <= finest_res * 1.5 and v > 1) else 1
        for r, v in zip(current_res, current_size)
    )
    if all(s == 1 for s in step):
      break

    factors.append(step)
    current_res = [_clean_num(r * s) for r, s in zip(current_res, step)]
    current_size = [math.ceil(v / s) for v, s in zip(current_size, step)]

    resolutions.append(tuple(current_res))
    chunks.append(
        compute_chunk_size(
            current_res,
            current_size,
            dtype_bytes,
            target_chunk_bytes,
            prev_chunk=chunks[-1],
        )
    )

  return resolutions, factors, chunks


############################################
if __name__ == "__main__":
    # Example usage:
    parser = argparse.ArgumentParser(description="Work on Animal")
    parser.add_argument("--animal", help="Enter the animal", required=True, type=str)
    parser.add_argument("--xy", help="xy resolution", required=True, type=float)
    parser.add_argument("--z", help="z resolution", required=True, type=float)
    parser.add_argument("--bytes", help="bytes", required=False, type=int, default=512)
    parser.add_argument("--stop", help="stop", required=False, type=int, default=512)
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
    bytes = args.bytes
    stop = args.stop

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
    test_image = tifffile.imread(test_image_path)
    ny,nx = test_image.shape
    z_dim = len(files)
    if z_dim < 5:
        z_dim = 450
    dtype_name = np.dtype(test_image.dtype).name

    if dtype_name == "uint8":
        dtype_bytes = 1
    elif dtype_name == "uint16":
        dtype_bytes = 2
    else:
        raise ValueError(f"Unsupported dtype: {dtype_name}")
    del test_image  # Free memory
    volume_size_xyz = (nx,ny,z_dim)

    resolutions, factors, chunks = calculate_mip_specs(
      res_um=resolution,
      volume_size=volume_size_xyz,
      dtype_bytes=dtype_bytes,
  )

    for mip, (res, chk) in enumerate(zip(resolutions, chunks)):
        fac = factors[mip] if mip < len(factors) else "None (top mip)"
        kib = (math.prod(chk) * 2) // 1024
        print(
            f"Mip {mip}: res={res} nm | chunk={chk} ({kib} KiB) | next_factor={fac}"
        )






    #volume_size_xyz = (17321, 15481, 2942)
    print(f"Loaded test image: {files[0]} with shape ({nx}, {ny}) and z dimension {z_dim} size_xyz={volume_size_xyz}")
    resolutions, factors, chunks = calculate_mip_specs(
        res_um=resolution,
        volume_size=volume_size_xyz,
        dtype_bytes=dtype_bytes,
    )

    print(f'{resolutions=}')
    print(f'{factors=}')
    print(f'{chunks=}')
    print(f'{dtype_bytes=}')
    

    for mip, (res, chk) in enumerate(zip(resolutions, chunks)):
        fac = factors[mip] if mip < len(factors) else "None (top mip)"
        kib = (math.prod(chk) * 2) // 1024
        print(f"Mip {mip}: res={res} nm | chunk={chk} ({kib} KiB) | next_factor={fac}")


    print('\n##################### Using compute mipmaps ###############################\n')
    volume_size_xyz = (nx, ny, z_dim)

    resolutions, scales, chunks = NgPrecomputedMaker.compute_mipmaps(resolution, volume_size_xyz, dtype_bytes=dtype_bytes )
    print_pyramid(resolutions, scales, chunks)


 