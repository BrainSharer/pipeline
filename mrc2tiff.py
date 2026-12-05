import os
import mrcfile
import tifffile as tiff
from tqdm import tqdm

def convert_mrc_to_nifti_and_tiff(input_mrc, tiff_dir):
    # Create output directory if it doesn't exist
    os.makedirs(tiff_dir, exist_ok=True)

    # Load MRC file
    print(f'Opening MRC: {input_mrc}')
    mrc = mrcfile.mmap(input_mrc, mode='r')
    nx, ny, nz = mrc.header.nx, mrc.header.ny, mrc.header.nz
    print(f"Dimensions: nx={nx}, ny={ny}, nz={nz}")
    dtype = mrc.data.dtype
    print("MRC dtype:", dtype)

    for z in tqdm(range(mrc.data.shape[0])):
        slice_path = os.path.join(tiff_dir, str(z).zfill(4) + '.tif')
        print(f'Saving slice {z} to {slice_path}')
        tiff.imwrite(slice_path, mrc.data[z, :, :], compression='lzw')
        
    print(f"Saved TIFF slices to {tiff_dir}")

# Example usage:
if __name__ == "__main__":
    input_mrc = "/data/Edward/Mosqt-Trim-P2-3view-stack-final-bin1-fl2.mrc"
    tiff_dir = "/net/birdstore/Active_Atlas_Data/data_root/pipeline_data/MOSQ/preps/C1/full_aligned"
    if os.path.exists(input_mrc):
        convert_mrc_to_nifti_and_tiff(input_mrc, tiff_dir)
    else:
        print(f"No mrc file found at {input_mrc}")
