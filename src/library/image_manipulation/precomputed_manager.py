import json
import math
import os
import sys
from itertools import groupby
from cloudvolume import CloudVolume
from taskqueue.taskqueue import LocalTaskQueue
import igneous.task_creation as tc
import numpy as np

from library.image_manipulation.neuroglancer_manager import NumpyToNeuroglancer
from library.image_manipulation.image_manager import ImageManager
XY_CHUNK = 64
Z_CHUNK = 16


class NgPrecomputedMaker:
    """Class to convert a tiff image stack to the precomputed
    neuroglancer format code from Seung lab
    """

    def __init__(self, sqlController, *args, **kwargs):
        self.sqlController = sqlController
        # Initialize other attributes as needed
        self.input = kwargs.get('input', None)
        self.output = kwargs.get('output', None)
        self.animal = kwargs.get('animal', None)
        self.section_count = kwargs.get('section_count', None)
        self.downsample = kwargs.get('downsample', False)
        self.scaling_factor = kwargs.get('scaling_factor', 1.0)
        self.rechunkme_path = kwargs.get('rechunkme_path', None)
        self.progress_dir = kwargs.get('progress_dir', None)
        self.fileLogger = kwargs.get('fileLogger', None)
        self.debug = kwargs.get('debug', False)

    def get_scales(self):
        """returns the scanning resolution for a given animal.  
        The scan resolution and sectioning thickness are retrived from the database.
        The resolution in the database is stored as micrometers (microns -um). 

        :returns: list of converstion factors from pixel to micron for x,y and z
        """
        db_resolution = self.sqlController.scan_run.resolution
        zresolution = self.sqlController.scan_run.zresolution
        resolution = db_resolution
        if self.downsample:
            if zresolution < 20:
                zresolution *=  self.scaling_factor

            resolution *=  self.scaling_factor         

        resolution = resolution
        zresolution = zresolution
        scales = (resolution, resolution, zresolution)
        return scales

    def create_neuroglancer(self):
        """create the Seung lab cloud volume format from the image stack
        For a large isotropic data set, Allen uses chunks = [128,128,128]
        self.input and self.output are defined in the pipeline_process
        """
        image_manager = ImageManager(self.input)

        if self.downsample:
            chunks = [image_manager.height, image_manager.width, 1]
        else:
            chunks = [image_manager.height//16, image_manager.width//16, 1] # 1796x984

        scales = self.get_scales()
        scales = tuple(int(s*1000) for s in scales) # convert from microns to nanometers for neuroglancer
        print(f'scales={scales} scaling_factor={self.scaling_factor} downsample={self.downsample}')
        num_channels = image_manager.num_channels
        # neuroglancer does not support boolean dtype
        dtype = image_manager.dtype
        if dtype == 'bool':
            dtype = 'uint8'
        print(f'volume_size={image_manager.volume_size} ndim={image_manager.ndim} dtype={dtype} num_channels={num_channels}')
        print(f'Creating initial pretransfer data with chunks={chunks}')

        ng = NumpyToNeuroglancer(
            self.animal,
            None,
            scales,
            "image",
            dtype,
            num_channels=num_channels,
            chunk_size=chunks,
        )

        ng.init_precomputed(self.rechunkme_path, image_manager.volume_size)
        # Test if we need to process images
        progress_files = len(os.listdir(self.progress_dir))
        input_files = len(os.listdir(self.input))
        if progress_files != input_files:
            file_keys = []
            for i, f in enumerate(image_manager.files):
                filepath = os.path.join(self.input, f)
                file_keys.append([i, filepath, self.progress_dir, False, 0, 0]) #added is_blank, height, width

            workers = self.get_nworkers()
            if self.debug:
                for file_key in file_keys:
                    ng.process_image(file_key=file_key)
            else:
                self.run_commands_concurrently(ng.process_image, file_keys, workers)
        ng.precomputed_vol.cache.flush()

    def create_downsamples(self):
        """Downsamples the neuroglancer cloudvolume this step is needed to make the files viewable in neuroglancer
        """

        image_manager = ImageManager(self.input)

        factors, resolutions, chunks  = self.compute_mipmaps(self.get_scales(), size_xyz=image_manager.volume_size)
        base_resolution = resolutions[0]
        print(f'len factors={len(factors)} len resolutions={len(resolutions)} len chunks={len(chunks)}')
        factors.pop(0)  # remove the first factor since it corresponds to the original resolution
        resolutions.pop(0)  # remove the first resolution since it corresponds to the original resolution
        chunks.pop(0)  # remove the first chunk size since it corresponds to the original resolution
        mips = len(factors)  # number of downsampled levels to create (excluding the original)
        outpath = f"file://{self.output}"
        if not os.path.exists(self.rechunkme_path):
            print(f"DIR {self.rechunkme_path} does not exist, exiting.")
            sys.exit()

        if self.debug or len(chunks) == 0:
            np.set_printoptions(legacy="1.25")
            print(f'Resolution: {self.get_scales()}')
            print(f"factors={factors}")
            print(f"resolutions={resolutions}")
            print(f"chunks={chunks}")
            print(f'Number of channels {image_manager.num_channels}')
        cloudpath = f"file://{self.rechunkme_path}"
        self.fileLogger.logevent(f"Input DIR: {self.rechunkme_path}")
        self.fileLogger.logevent(f"Output DIR: {self.output}")
        workers =self.get_nworkers()
        tq = LocalTaskQueue(parallel=workers)
        # Test for existing path of already transferred data
        """
        base_resolution_path = os.path.join(self.output, f"{base_resolution[0]}_{base_resolution[1]}_{base_resolution[2]}")
        if os.path.exists(base_resolution_path):
            print(f' Skipping transfer task: {base_resolution_path} already exists.')
        else:
            print(f'Writing transfer task with {workers} workers')

            if self.shard:
                task = tc.create_image_shard_transfer_tasks(cloudpath, outpath,  chunk_size=chunks[0], mip=0)
            else:
                task = tc.create_transfer_tasks(cloudpath, 
                                                dest_layer_path=outpath, 
                                                max_mips=mips, 
                                                chunk_size=chunks[0], 
                                                mip=0, 
                                                skip_downsamples=True)

            tq.insert(task)
            tq.execute()
            print(f'Created transfer task with chunks={chunks[0]} to layer {outpath} sharded={self.shard}')
            print('Finished transfer task')


        for mip in range(0, mips):
            factor = factors[mip]
            resolution = resolutions[mip]
            chunk_mip = chunks[mip]
            mip_path = os.path.join(self.output, f"{resolution[0]}_{resolution[1]}_{resolution[2]}")
            if os.path.exists(mip_path):
                print(f'Output path {mip_path} already exists. Skipping downsample task.')
                continue
            try:
                cv = CloudVolume(outpath, mip=mip)
            except Exception as e:
                print(f"Error creating CloudVolume for mip {mip}: {e}")
                continue
            if self.shard:
                task = tc.create_image_shard_downsample_tasks(cv.layer_cloudpath, mip=mip, num_mips=1, factor=factor, chunk_size=chunk_mip)
            else:
                task = tc.create_downsampling_tasks(cv.layer_cloudpath, mip=mip, num_mips=1, compress=True, factor=factor, chunk_size=chunk_mip)

            tq.insert(task)            
            tq.execute()
            print(f'Created downsample task at mip={mip} factor={factor} with chunks={chunk_mip} resolution = {resolution} sharded={self.shard}')
            print(f'\tOutput: {mip_path}')

        print(f"\nComplete! Sharded pyramid built through Mip {mips} at {outpath}")
        exit(1)
        """
        def calculate_downsample_factors(
            res_um: tuple[float, float, float],
            size_xyz: tuple[int, int, int],
            min_dim_stop: int = 256,
        ) -> list[tuple[int, int, int]]:
            """Compute per-mip step factors ((2,2,1) until isotropic, then (2,2,2))."""
            res_nm = [round(r * 1000.0, 6) for r in res_um]
            vol_size = list(size_xyz)
            factors: list[tuple[int, int, int]] = []

            while max(vol_size) > min_dim_stop:
                finest_res = min(res_nm)
                step = tuple(
                    2 if (r <= finest_res * 1.5 and v > 1) else 1
                    for r, v in zip(res_nm, vol_size)
                )
                if all(s == 1 for s in step):
                    break

                factors.append(step)
                res_nm = [round(r * s, 6) for r, s in zip(res_nm, step)]
                vol_size = [math.ceil(v / s) for v, s in zip(vol_size, step)]

            return factors

        def _split_runs_safe(
            factors: list[tuple[int, int, int]],
            initial_size: tuple[int, int, int],
            chunk_size: tuple[int, int, int] = (64, 64, 64),
            max_mips_per_batch: int = 4,
        ) -> list[tuple[tuple[int, int, int], int]]:
            """Group consecutive identical factors while shrinking batch size on small mips

            so edge bounding boxes never trigger CloudVolume AlignmentError.
            """
            batches = []
            vol_size = list(initial_size)

            for factor, group in groupby(factors, key=tuple):
                run_len = sum(1 for _ in group)
                while run_len > 0:
                    chosen_len = 1
                    for candidate in range(min(run_len, max_mips_per_batch), 0, -1):
                        req_align = [
                            c * (f**candidate) for c, f in zip(chunk_size, factor)
                        ]
                        if all(v >= req * 2 for v, req in zip(vol_size, req_align)):
                            chosen_len = candidate
                            break

                    batches.append((factor, chosen_len))
                    for _ in range(chosen_len):
                        vol_size = [math.ceil(v / f) for v, f in zip(vol_size, factor)]
                    run_len -= chosen_len

            return batches

        def _snapshot_sharding(info_path: str) -> dict[int, dict]:
            """Read current per-mip sharding dicts from info JSON."""
            if not os.path.exists(info_path):
                return {}
            with open(info_path, "r") as f:
                info = json.load(f)
            return {
                i: scale["sharding"]
                for i, scale in enumerate(info.get("scales", []))
                if "sharding" in scale
            }

        def _restore_existing_sharding(info_path: str, saved_sharding: dict[int, dict]):
            """Ensure previously created mips keep the exact sharding metadata their .shard files were written with."""
            if not saved_sharding or not os.path.exists(info_path):
                return
            with open(info_path, "r") as f:
                info = json.load(f)

            changed = False
            for mip_idx, shard_cfg in saved_sharding.items():
                if mip_idx < len(info["scales"]):
                    if info["scales"][mip_idx].get("sharding") != shard_cfg:
                        info["scales"][mip_idx]["sharding"] = shard_cfg
                        changed = True

            if changed:
                with open(info_path, "w") as f:
                    json.dump(info, f, indent=2)
        """Done with inline functions"""
        src_cv = CloudVolume(cloudpath, mip=0)
        chunk_size = (64, 64, 64)
        res_um = self.get_scales()
        min_dim_stop = 256
        max_mips_per_batch = 4        
        size_xyz = tuple(int(d) for d in src_cv.volume_size)
        factors = calculate_downsample_factors(res_um, size_xyz, min_dim_stop)
        batches = _split_runs_safe(
            factors, size_xyz, chunk_size, max_mips_per_batch
        )

        local_out = outpath.replace("file://", "")
        info_path = os.path.join(local_out, "info")

        # 1. Transfer Mip 0 (Igneous computes optimal shard_bits automatically)
        print("Step 1: Transferring Mip 0 to sharded Precomputed...")
        xfer_tasks = tc.create_image_shard_transfer_tasks(
            cloudpath,
            outpath,
            chunk_size=chunk_size,
            mip=0,
        )
        tq.insert(xfer_tasks)
        tq.execute()

        # Lock in Mip 0's sharding config immediately after shards are written
        saved_sharding = _snapshot_sharding(info_path)

        # 2. Downsample in aligned batches
        current_mip = 0
        for idx, (factor, num_mips) in enumerate(batches, start=1):
            print(
                f"Step 2.{idx}: Downsampling Mip {current_mip} -> "
                f"Mip {current_mip + num_mips} (factor={factor}, num_mips={num_mips})..."
            )
            cv = CloudVolume(outpath, mip=current_mip)
            ds_tasks = tc.create_image_shard_downsample_tasks(
                cv.layer_cloudpath,
                mip=current_mip,
                num_mips=num_mips,
                factor=factor,
                chunk_size=chunk_size,
            )
            tq.insert(ds_tasks)
            tq.execute()

            # Protect all previously written mips from having their sharding metadata altered,
            # then snapshot the newly created mips as well
            _restore_existing_sharding(info_path, saved_sharding)
            saved_sharding = _snapshot_sharding(info_path)

            current_mip += num_mips

        print(f"\nDone! Built sharded pyramid through Mip {current_mip}.")        


    @staticmethod
    def is_isomorphic(resolution, tolerance=1.5):
        """
        Determines if the x, y, and z resolutions are close to isomorphic.
        
        Parameters:
        -----------
        resolution : tuple or list
            The spatial resolution or voxel size as (x, y, z), e.g., (10, 10, 10) in microns.
        tolerance : float, optional
            The maximum allowed percentage difference between the dimensions (default is 0.05 or 5%).
            
        Returns:
        --------
        bool
            True if the resolutions are within the allowed tolerance of each other, False otherwise.
        """
        if len(resolution) != 3:
            raise ValueError("Resolution must contain exactly three dimensions (x, y, z).")

        # Find the maximum and minimum spacing among the three dimensions
        max_res = max(resolution)
        min_res = min(resolution)

        # Calculate the relative difference based on the largest dimension
        relative_diff = (max_res - min_res) / max_res

        return relative_diff <= tolerance

    @staticmethod
    def compute_mipmaps(res_um: tuple, size_xyz: tuple) -> tuple[
        list[tuple[int, int, int]],
        list[tuple[float, float, float]],
        list[tuple[int, int, int]],
    ]:
        dtype_bytes = 2
        target_chunk_bytes = 512 * 1024
        min_dim_stop = 256
        # Convert micrometers to nanometers (standard Neuroglancer unit)
        res_nm = [round(r * 1000.0, 6) for r in res_um]
        # Clean floats to ints when exact (e.g., 5.0 -> 5)
        res_nm = [int(r) if r.is_integer() else r for r in res_nm]

        vol_size = list(size_xyz)
        scale_factor = [1, 1, 1]
        step_factor = [1, 1, 1]
        factors = [] 
        resolutions = []
        chunks = []
        mip_idx = 0
        chunk_size = (64,64,64)
        if size_xyz[2] < chunk_size[2]:
            chunk_size = (chunk_size[0], chunk_size[1], size_xyz[2])

        while True:
            factors.append(tuple(step_factor))
            resolutions.append(tuple(res_nm))
            chunks.append(chunk_size)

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
            # if next_step ==:
            #    break

            step_factor = next_step
            res_nm = [
                int(r * s) if (r * s).is_integer() else round(r * s, 6)
                for r, s in zip(res_nm, step_factor)
            ]
            scale_factor = [sc * st for sc, st in zip(scale_factor, step_factor)]
            vol_size = [math.ceil(v / s) for v, s in zip(vol_size, step_factor)]
            mip_idx += 1

        return factors, resolutions, chunks

    @staticmethod
    def compute_mipmapsXXX(base_resolution, base_chunk_size):

        num_mips=100
        base_resolution = np.array(base_resolution, dtype=float)
        max_voxel_size=512.0
        isomorphic = NgPrecomputedMaker.is_isomorphic(base_resolution)
        if isomorphic:
            factors = [(2,2,2)]
        else:
            factors = [(2,2,1)]

        chunks = []

        current_res = base_resolution.copy()

        for mip in range(1, num_mips):
            # --- Continuous anisotropy correction ---
            # Normalize by smallest voxel dimension
            if np.max(current_res) > max_voxel_size:
                break            
            min_res = np.min(current_res)
            ratios = current_res / min_res

            # Smooth scaling: more aggressive for finer axes
            # Use inverse ratio to bias scaling
            inv_ratios = 1.0 / ratios

            # Normalize to [1, 2] range
            factor = 1.0 + inv_ratios
            factor = np.clip(factor, 1.0, 2.0)

            # Round to nearest integer (Neuroglancer prefers ints)
            factor = np.round(factor).astype(int)

            # Ensure at least 1x scaling
            factor = np.maximum(factor, 1)

            # --- Apply scaling ---
            new_res = current_res * factor

            # --- Stop if exceeding max voxel size ---
            if np.any(new_res > max_voxel_size):
                print(f"Stopping at mip {mip}: exceeded max voxel size")
                break

            # --- Compute chunk size (world-space balanced) ---
            # Keep chunk size ~constant in microns
            # world_chunk = np.array(base_chunk_size) * base_resolution
            # chunk = np.round(world_chunk / new_res).astype(int)
            # Clamp chunk sizes to reasonable bounds
            # chunk = np.clip(chunk, 16, 256)
            chunks.append(base_chunk_size)

            # Store results
            factors.append(factor)
            current_res = new_res
        factors = [tuple(int(x) for x in s) for s in factors]
        resolutions = []
        x,y,z = base_resolution
        for mip, factor in enumerate(zip(factors)):
            if mip == 0:
                x = x * factors[mip][0]
                y = y * factors[mip][1]
                z = z * factors[mip][2]
                resolution = [x, y, z]
            else:
                x = resolutions[mip-1][0] * factors[mip][0]
                y = resolutions[mip-1][1] * factors[mip][1]
                z = resolutions[mip-1][2] * factors[mip][2]

            resolution = [float(x), float(y), float(z)]
            resolutions.append(resolution)

        return factors, resolutions, chunks
