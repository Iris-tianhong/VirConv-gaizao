"""Export full-resolution probabilities using the local PointPainting BiSeNetV2."""
import argparse
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    for name in ['reference', 'weights', 'images', 'output']:
        p.add_argument('--' + name, required=True, type=Path)
    args = p.parse_args()
    sys.path.insert(0, str(args.reference.resolve()))
    import cv2
    import torch
    import numpy as np
    from BiSeNetv2.model.BiseNetv2 import BiSeNetV2
    from BiSeNetv2.utils.utils import preprocessing_kitti
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = BiSeNetV2().to(device)
    state = torch.load(str(args.weights), map_location=device)['bisenetv2']
    # Training checkpoints include auxiliary heads absent from the inference model.
    aux_prefixes = ('aux2.', 'aux3.', 'aux4.', 'aux5_4.')
    state = {key: value for key, value in state.items()
             if not key.startswith(aux_prefixes)}
    model.load_state_dict(state, strict=True)
    model.eval()
    args.output.mkdir(parents=True, exist_ok=True)
    files = sorted(args.images.glob('*.png'))
    if not files:
        raise ValueError('No images')
    with torch.no_grad():
        for path in files:
            target = args.output / (path.stem + '.npy')
            if target.exists():
                raise FileExistsError(str(target))
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(str(path))
            logits = model(preprocessing_kitti(image).to(device))
            logits = torch.nn.functional.interpolate(logits, size=image.shape[:2], mode='bilinear', align_corners=False)
            probabilities = torch.softmax(logits, dim=1)[0].permute(1, 2, 0).cpu().numpy()
            np.save(str(target), probabilities.astype(np.float16))
            print(path.stem)


if __name__ == '__main__':
    main()
