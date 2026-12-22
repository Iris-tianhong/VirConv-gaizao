import numpy as np


PIXEL_STRIDE = 4
PIXEL_CHANNELS = 6  # count, summed road/car probabilities, summed RGB


def image_projection(calib):
    """Match KITTI Calibration.rect_to_img, which divides by rectified camera Z."""
    rect = calib.R0 @ calib.V2C
    camera = np.vstack((rect, [0, 0, 0, 1]))
    projection = calib.P2 @ camera
    projection[2] = rect[2]
    return projection.astype(np.float32)


def exclude_image_regions(data_dict, vertices):
    """Mark image pixels affected by synthetic or relocated training geometry."""
    grid = data_dict.get('semantic_pixels', None)
    invalid_grid = data_dict.get('image_invalid_grid', None)
    if grid is None and invalid_grid is None:
        return
    image_h, image_w = data_dict.get('semantic_image_shape', data_dict.get('ori_image_shape'))
    projection = data_dict.get('semantic_projection', data_dict.get('calib_P'))
    projected = vertices @ projection[:, :3].T + projection[:, 3]
    for region in projected:
        if not np.any(region[:, 2] > 0.1):
            continue
        uv = region[:, :2] / np.maximum(region[:, 2:3], 0.1)
        lower = np.maximum(np.floor(uv.min(axis=0)), 0)
        upper = np.minimum(np.ceil(uv.max(axis=0)), [image_w - 1, image_h - 1])
        if np.all(upper >= lower):
            x0, y0 = lower.astype(int) // PIXEL_STRIDE
            x1, y1 = upper.astype(int) // PIXEL_STRIDE
            if grid is not None:
                grid[y0:y1 + 1, x0:x1 + 1, -1] = 1
            if invalid_grid is not None:
                invalid_grid[y0:y1 + 1, x0:x1 + 1] = 1
