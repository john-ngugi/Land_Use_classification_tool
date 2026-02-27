import os
import rasterio
from GUI.utils_visual import log
import numpy as np

def read_raster(input_image_path, logger = None):
      # Read the raster image
    base_image = rasterio.open(input_image_path)
    log(f"[OK] Image read", logger)
    base_image_array = base_image.read().astype(np.float32)
    return base_image_array, base_image.meta


def write_raster(classified_image, output_path, reference_image_path=None, 
                    transform=None, crs=None, nodata=None):
    """
    Save classified image as GeoTIFF
    
    Args:
        classified_image: 2D numpy array of classifications
        output_path: Path to save GeoTIFF
        reference_image_path: Path to reference image to copy geo info from
        transform: Rasterio transform (used if reference_image_path is None)
        crs: Coordinate reference system (used if reference_image_path is None)
        nodata: NoData value
    """
    # Ensure the output directory exists
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    if reference_image_path and os.path.exists(reference_image_path):
        # Copy geospatial info from reference image
        with rasterio.open(reference_image_path) as src:
            transform = src.transform
            crs = src.crs
            if nodata is None:
                nodata = src.nodata
    
    # Create GeoTIFF
    with rasterio.open(
        output_path,
        'w',
        driver='GTiff',
        height=classified_image.shape[0],
        width=classified_image.shape[1],
        count=1,
        dtype=classified_image.dtype,
        crs=crs,
        transform=transform,
        nodata=nodata,
        compress='lzw'
    ) as dst:
        dst.write(classified_image, 1)