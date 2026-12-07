"""Author RGB preprocessing; GT depth values/poses are never read for prediction."""
import numpy as np

def rgb_path(root, scene, frame, dataset):
    if dataset == '7scenes':
        return root / scene / f'frame-{frame:06d}.color.png'
    return root / scene / 'images' / f'img{frame}.png'


def image_input(path, dataset='nrgbd'):
    from .runtime import bootstrap
    bootstrap()
    from eval.mv_recon.base import BaseStereoViewDataset
    from dust3r.utils.image import imread_cv2
    helper=BaseStereoViewDataset(resolution=(512,384),seed=0)
    im=imread_cv2(str(path));h,w=im.shape[:2]
    focal = 525.0 if dataset == '7scenes' else 554.2562584220408
    K=np.array([[focal,0,320],[0,focal,240],[0,0,1]],np.float32)
    image,_,intr=helper._crop_resize_if_necessary(im,np.zeros((h,w),np.float32),K,(512,384),rng=np.random.default_rng(0),info=str(path))
    return helper.transform(image)[None],np.int32([[image.height,image.width]]),np.asarray(image.convert('L')),image,intr
