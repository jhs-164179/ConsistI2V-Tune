import os
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torchvision.transforms as transforms
from torch.utils.data.dataset import Dataset
from diffusers.utils import logging
from . import video_transforms

logger = logging.get_logger(__name__)

IMG_EXTENSIONS = (".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp")
VID_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")
IMG_FPS = 120

def pil_loader(path: str) -> Image.Image:
    # open path as file to avoid ResourceWarning (https://github.com/python-pillow/Pillow/issues/835)
    with open(path, "rb") as f:
        img = Image.open(f)
        return img.convert("RGB")
    
def read_video(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: Unable to open video")
        raise ValueError
    else:
        fps = cap.get(cv2.CAP_PROP_FPS)
        vinfo = {"video_fps": fps,}
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame[:,:,::-1]) # BGR to RGB
            # Exit if 'q' is pressed
            if cv2.waitKey(25) & 0xFF == ord("q"):
                break
        cap.release()
        cv2.destroyAllWindows()
        frames = np.stack(frames)
        frames = torch.from_numpy(frames).permute(0,3,1,2) # [T, H, W, C=3] -> [T, C=3, H, W]
        return frames, vinfo

def center_crop_arr(pil_image, image_size):
    """
    Center cropping implementation from ADM.
    https://github.com/openai/guided-diffusion/blob/8fb3ad9197f16bbc40620447b2742e13458d2831/guided_diffusion/image_datasets.py#L126
    """
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(tuple(x // 2 for x in pil_image.size), resample=Image.BOX)

    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC)

    arr = np.array(pil_image)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return Image.fromarray(arr[crop_y : crop_y + image_size, crop_x : crop_x + image_size])

def resize_crop_to_fill(pil_image, image_size):
    w, h = pil_image.size  # PIL is (W, H)
    th, tw = image_size
    rh, rw = th / h, tw / w
    if rh > rw:
        sh, sw = th, round(w * rh)
        image = pil_image.resize((sw, sh), Image.BICUBIC)
        i = 0
        j = int(round((sw - tw) / 2.0))
    else:
        sh, sw = round(h * rw), tw
        image = pil_image.resize((sw, sh), Image.BICUBIC)
        i = int(round((sh - th) / 2.0))
        j = 0
    arr = np.array(image)
    assert i + th <= arr.shape[0] and j + tw <= arr.shape[1]
    return Image.fromarray(arr[i : i + th, j : j + tw])

def temporal_random_crop(vframes, num_frames, frame_interval):
    temporal_sample = video_transforms.TemporalRandomCrop(num_frames * frame_interval)
    total_frames = len(vframes)
    start_frame_ind, end_frame_ind = temporal_sample(total_frames)
    assert (
        end_frame_ind - start_frame_ind >= num_frames
    ), f"Not enough frames to sample, {end_frame_ind} - {start_frame_ind} < {num_frames}"
    frame_indice = np.linspace(start_frame_ind, end_frame_ind - 1, num_frames, dtype=int)
    video = vframes[frame_indice]
    return video

def transform_image(name="resize_crop", image_size=(256,256)):
    if name=="center":
        assert image_size[0]==image_size[1], "Image size must be square for center crop."
        transform = transforms.Compose([
            transforms.Lambda(lambda pil_image: center_crop_arr(pil_image, image_size[0])),
            transforms.ToTensor(), transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True)
        ])
    elif name=="resize_crop":
        transform = transforms.Compose([
            transforms.Lambda(lambda pil_image: resize_crop_to_fill(pil_image, image_size)),
            transforms.ToTensor(), transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True)
        ])
    else:
        raise NotImplementedError(f"Transform {name} not implemented.")
    return transform
        
def transform_video(name="resize_crop", image_size=(256,256)):
    if name=="center":
        assert image_size[0]==image_size[1], "Image size must be square for center crop."
        transform = transforms.Compose([
            video_transforms.ToTensorVideo(), # TCHW
            video_transforms.UCFCenterCropVideo(image_size[0]), transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True)
        ])
    elif name=="resize_crop":
        transform = transforms.Compose([
            video_transforms.ToTensorVideo(), # TCHW
            video_transforms.ResizeCrop(image_size), transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True)
        ])
    else:
        raise NotImplementedError(f"Transform {name} not implemented.")
    return transform
    
class PISA_PSFT(Dataset):
    """Load video according to the csv file.
    https://github.com/vision-x-nyu/pisa-experiments
    Args:
        target_video_len (int): the number of video frames will be load.
        align_transform (callable): Align different videos in a specified size.
        temporal_sample (callable): Sample the target length of a video.
    """
    def __init__(self, 
                 data_path=None, num_frames=32, frame_interval=1,
                 image_size=(256,256), transform_name="resize_crop", extra_keys=False,
                 fps=None, N=500):
        # for validation 
        # plz set data_path as below:
        # /SSD3/hsjin/pisa-experiments/configs/dataset/val.csv
        # extra_keys=True, fps=16, N=None
        self.data_path = data_path
        self.data = pd.read_csv(data_path)
        if N is not None:
            self.data = self.data.head(N)
        self.get_text = "text" in self.data.columns
        self.num_frames = num_frames
        self.frame_interval = frame_interval
        self.image_size = image_size
        self.transforms = {
            "image": transform_image(transform_name, image_size),
            "video": transform_video(transform_name, image_size)
        }
        self.extra_keys = extra_keys
        self.fps = fps
        
    def _print_data_number(self):
        num_videos = 0
        num_images = 0
        for path in self.data["path"]:
            if self.get_type(path) == "video":
                num_videos += 1
            else:
                num_images += 1
        print(f"Dataset contains {num_videos} videos and {num_images} images.")
        
    def get_type(self, path):
        ext = os.path.splitext(path)[-1].lower()
        if os.path.isdir(path):
            return "dir"
        elif ext.lower() in VID_EXTENSIONS:
            return "video"
        else:
            assert ext.lower() in IMG_EXTENSIONS, f"Unsupported file format: {ext}"
            return "image"
                
    def get_batch(self, idx):
        sample = self.data.iloc[idx]
        path = sample["path"]
        file_type = self.get_type(path)
        if file_type=="dir":
            vframes = []
            for i in range(32):
                img = pil_loader(os.path.join(path, f"rgba_{i:05d}.jpg"))
                img = np.array(img)
                vframes.append(img)
            video = torch.from_numpy(np.stack(vframes)).permute(0,3,1,2)
            video_fps = 16
            transform = self.transforms["video"]
            video = transform(video) # T C H W
        elif file_type=="video":
            vframes, vinfo = read_video(path)
            video_fps = vinfo["video_fps"] if "video_fps" in vinfo else 24
            video = temporal_random_crop(vframes, self.num_frames, self.frame_interval)
            transform = self.transforms["video"]
            video = transform(video) # T C H W
        else:
            image = pil_loader(path)
            video_fps = IMG_FPS
            transform = self.transforms["image"]
            image = transform(image)
            video = image.unsqueeze(0).repeat(self.num_frames, 1, 1, 1) # T C H W
        # TCHW -> CTHW
        video = video.permute(1, 0, 2, 3)
        ret = {"video": video, "fps": self.fps if self.fps is not None else video_fps,
               "height": sample["height"], "width": sample["width"], "num_frames": sample["num_frames"]}
        if self.get_text:
            ret["text"] = sample["text"]
        if self.extra_keys:
            for k in sample.keys():
                if not k in ret:
                    ret[k] = sample[k]
        return ret
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        for _ in range(10):
            try:
                # return self.get_batch(idx)
                ret = self.get_batch(idx)
                video = ret["video"].permute(1,0,2,3) # [C,T,H,W] -> [T,C,H,W]
                sample = {"pixel_value": video, "text": ret.get("text", "")}
                return sample
            except Exception as e:
                path = self.data.iloc[idx]["path"]
                print(f"data {path}: {e}")
                idx = np.random.randint(len(self))
        raise RuntimeError("Too many bad data.")
    

class WISA80K(Dataset):
    def __init__(self):
        pass
    
    def get_batch(self, idx):
        pass
    
    def __len__(self):
        pass
    
    def __getitem__(self, idx):
        pass