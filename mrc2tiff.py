import argparse
import os
import mrcfile
import tifffile as tiff

def convert_mrc_to_nifti_and_tiff(input_mrc, tiff_dir, debug=False):
    # Create output directory if it doesn't exist
    os.makedirs(tiff_dir, exist_ok=True)

    # Load MRC file
    print(f'Opening MRC: {input_mrc}')
    mrc = mrcfile.mmap(input_mrc, mode='r')
    nx, ny, nz = mrc.header.nx, mrc.header.ny, mrc.header.nz
    print(f"Dimensions: nx={nx}, ny={ny}, nz={nz}")
    dtype = mrc.data.dtype
    print("MRC dtype:", dtype)
    print("MRC voxels size:", mrc.voxel_size)

    if debug:
        nz = 10

    print(f'Working on {nz} slices, saving to {tiff_dir}')

    for z in range(nz):
        slice = mrc.data[z, :, :]
        slice_path = os.path.join(tiff_dir, str(z).zfill(4) + '.tif')
        print(f'Saving slice {z}: {slice.shape=}, {slice.dtype=}, {slice.ndim=} to {slice_path}')
        if os.path.exists(slice_path):
            print(f"Slice {z} already exists at {slice_path}, skipping.")
        else:
            tiff.imwrite(slice_path, slice, compression='lzw')
        
    print(f"Saved TIFF slices to {tiff_dir}")

# Example usage:
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Work on Animal")
    parser.add_argument("--debug", help="Enter true or false", required=False, default="false", type=str)
    args = parser.parse_args()
    debug = bool({"true": True, "false": False}[str(args.debug).lower()])


    input_mrc = "/data/Edward/Mosqt-Trim-P2-3view-stack-final-bin1-fl2.mrc"
    tiff_dir = "/net/birdstore/Active_Atlas_Data/data_root/pipeline_data/MOSQ/preps/C1/full_aligned"
    if os.path.exists(input_mrc):
        convert_mrc_to_nifti_and_tiff(input_mrc, tiff_dir, debug=debug)
    else:
        print(f"No mrc file found at {input_mrc}")
