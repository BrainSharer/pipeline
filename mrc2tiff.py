import os
import mrcfile
import tifffile as tiff
from tqdm import tqdm

def convert_mrc_to_nifti_and_tiff(input_mrc, output_dir):
    # Create output directory if it doesn't exist
    #os.makedirs(output_dir, exist_ok=True)

    # Load MRC file
    print(f'Opening MRC: {input_mrc}')
    mrc = mrcfile.mmap(input_mrc, mode='r')
    nx, ny, nz = mrc.header.nx, mrc.header.ny, mrc.header.nz
    print(f"Dimensions: nx={nx}, ny={ny}, nz={nz}")
    dtype = mrc.data.dtype
    print("MRC dtype:", dtype)
    # Use tifffile.TiffWriter and append pages to avoid loading volume
    tiff_dir = "/data/Edward/full_aligned"
    os.makedirs(tiff_dir, exist_ok=True)

    for z in tqdm(range(mrc.data.shape[0])):
        slice_path = os.path.join(tiff_dir, str(z).zfill(4) + '.tif')
        print(f'Saving slice {z} to {slice_path}')
        tiff.imwrite(slice_path, mrc.data[z, :, :], compression='lzw')
        
    print(f"Saved TIFF slices to {tiff_dir}")

# Example usage:
if __name__ == "__main__":
    input_mrc = "/data/Edward/Mosqt-Trim-P2-3view-stack-final-bin1-fl2.mrc"
    if os.path.exists(input_mrc):
        output_dir = "converted_outputs"
        convert_mrc_to_nifti_and_tiff(input_mrc, output_dir)
    else:
        print(f"No mrc file found at {input_mrc}")
