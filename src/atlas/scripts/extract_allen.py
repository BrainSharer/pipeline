import argparse
import os
import tifffile
import numpy as np
import pandas as pd
from scipy.ndimage import center_of_mass

from allensdk.core.mouse_connectivity_cache import MouseConnectivityCache


allen_structures = {
    'SC': [302,294],
    'IC': [811,820,828],
    'AP': 207,
    'RtTg': 146,
    'SNR_L': 381,
    'SNR_R': 381,
    'PBG_L': 874,
    'PBG_R': 874,
    '3N_L': 35,
    '3N_R': 35,
    '4N_L': 115,
    '4N_R': 115,
    'SNC_L': 374,
    'SNC_R': 374,
    'VLL_L': 612,
    'VLL_R': 612,
    '5N_L': 621,
    '5N_R': 621,
    'LC_L': 147,
    'LC_R': 147,
    'DC_L': 96,
    'DC_R': 96,
    'Sp5C_L': 429,
    'Sp5C_R': 429,
    'Sp5I_L': 437,
    'Sp5I_R': 437,
    'Sp5O_L': 445,
    'Sp5O_R': 445,
    '6N_L': 653,
    '6N_R': 653,
    '7N_L': 661,
    '7N_R': 661,
    '7n_L': 798,
    '7n_R': 798,
    'Amb_L': 135,
    'Amb_R': 135,
    'LRt_L': 235,
    'LRt_R': 235,
    '10N_L': 1000,
    '10N_R': 1001,
    '12N': 1002,
    'Pn_L': 1003,
    'Pn_R': 1004,
    'RMC_L': 1005,
    'RMC_R': 1006,
    'Tz_L': 1007,
    'Tz_R': 1008,
    'VCA_L': 1009,
    'VCA_R': 1010,
    'VCP_L': 1011,
    'VCP_R': 1012,
}


class AllenMouseConnectivity:

    def __init__(self, orientation, resolution=10):
        self.orientation = orientation
        self.resolution = resolution

    def list_allen_structures(self):
        print("Allen Structures:")
        for acronym, ids in allen_structures.items():
            print(f" - {acronym}: {ids}")

    def load_allen(self):
        self.mcc = MouseConnectivityCache(resolution=self.resolution)
        self.volume, self.meta = self.mcc.get_annotation_volume()
        self.rsp = self.mcc.get_reference_space()

        print("Native array shape:", self.volume.shape) 
        print('Type of rsp', type(self.rsp))
        print('Type of annotation volume:', type(self.rsp.annotation))
        print('Shape of annotated volume:',self.rsp.annotation.shape)
        print('Annotated volume data type:',self.rsp.annotation.dtype)

    def query_structure(self, acronym):
        structure_id = allen_structures.get(acronym)
        if structure_id is None:
            print(f"Structure '{acronym}' not found in Allen structures.")
            return

        self.load_allen()
        sg = self.rsp.remove_unassigned()
        sg = pd.DataFrame(sg)
        structure = sg[sg['id'] == structure_id]
        if not structure.empty:
            print(f"Structure '{acronym}' found:")
            print(structure)
        else:
            print(f"Structure '{acronym}' not found.")
        structure_mask = self.rsp.make_structure_mask([structure_id], direct_only=False)
        structure_mask = structure_mask * 255
        ids, counts = np.unique(structure_mask, return_counts=True)
        print(structure_mask.dtype, structure_mask.shape, ids, counts)
        if self.orientation == 'sagittal':
            structure_mask = np.transpose(structure_mask, (2, 1, 0))
            x,y,z = center_of_mass(structure_mask)
        else:
            z,y,x = center_of_mass(structure_mask)

        print('structure mask shape',structure_mask.shape)
        rmin, rmax, cmin, cmax, zmin, zmax = self.bbox(structure_mask)
        print(f'rows:{rmin}:{rmax}, cols={cmin}:{cmax}, z={zmin}:{zmax}')
        print(f'Center of mass for {structure_id}: {x} {y} {z}')
        midx = structure_mask.shape[2] // 2
        left_side = structure_mask[:,:,0:midx]
        right_side = structure_mask[:,:,midx:]
        print('Shape full', structure_mask.shape)
        print('Shape left', left_side.shape)
        print('Shape right', right_side.shape)

        zl,yl,xl = center_of_mass(left_side)
        print('COM left', xl,yl,zl)

        zr,yr,xr = center_of_mass(right_side)
        xr += midx
        print('COM right', xr,yr,zr)                    

    def create_sagittal_slices(self, resolution):
        base_dir = "/net/birdstore/Active_Atlas_Data/data_root"
        output_dir = os.path.join(base_dir, 'pipeline_data/Allen/preps/C1', f'source_aligned.{resolution}')
        os.makedirs(output_dir, exist_ok=True)
        # Instantiate with 10um resolution
        mcc = MouseConnectivityCache(resolution=resolution)
        annotation_volume, meta = mcc.get_annotation_volume()
        print(annotation_volume.shape, annotation_volume.dtype)
        print(meta)

        # To slice sagittally, change your array index axis:
        # The native array orientation is typically (Saggital/AP, Superior/DV, Left-Right/ML)
        # depending on your CCF version, allowing direct index slicing:
        
        for i in range(annotation_volume.shape[2]):
            img_int32 = annotation_volume[:, :, i]
            img_clipped = np.clip(img_int32, 0, 65535)
            img_uint16 = img_clipped.astype(np.uint16)        
            outfile = str(i).zfill(3)+ ".tif"
            outpath = os.path.join(output_dir, outfile)
            tifffile.imwrite(outpath, img_uint16)
            print(f'Wrote TIF to: {outpath}')

    @staticmethod
    def bbox(img):
        r = np.any(img, axis=(1, 2))
        c = np.any(img, axis=(0, 2))
        z = np.any(img, axis=(0, 1))

        rmin, rmax = np.where(r)[0][[0, -1]]
        cmin, cmax = np.where(c)[0][[0, -1]]
        zmin, zmax = np.where(z)[0][[0, -1]]
        return rmin, rmax, cmin, cmax, zmin, zmax


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Work on Atlas')
    parser.add_argument('--orientation', required=False, default='coronal', type=str)
    parser.add_argument('--structure', required=False, type=str)
    parser.add_argument('--debug', required=False, default='false', type=str)
    parser.add_argument('--um', required=False, default=10, type=int)

    args = parser.parse_args()
    orientation = args.orientation
    structure = args.structure
    um = args.um
    debug = bool({'true': True, 'false': False}[args.debug.lower()])    
    
    allen = AllenMouseConnectivity(orientation, resolution=um)
    #allen.list_allen_structures()
    allen.query_structure(structure)
    