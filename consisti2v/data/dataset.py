import os, math, random
import cv2
import json
import numpy as np
import pandas as pd
from PIL import Image
from decord import VideoReader
import torch
import torchvision.transforms as transforms
from torch.utils.data.dataset import Dataset

from diffusers.utils import logging

from . import video_transforms

logger = logging.get_logger(__name__)

class WebVid10M(Dataset):
    def __init__(
            self,
            json_path, video_folder=None,
            sample_size=256, sample_stride=4, sample_n_frames=16,
            is_image=False,
            **kwargs,
        ):
        logger.info(f"loading annotations from {json_path} ...")
        with open(json_path, 'rb') as json_file:
            json_list = list(json_file)
        self.dataset = [json.loads(json_str) for json_str in json_list]
        self.length = len(self.dataset)
        logger.info(f"data scale: {self.length}")

        self.video_folder    = video_folder
        self.sample_stride   = sample_stride if isinstance(sample_stride, int) else tuple(sample_stride)
        self.sample_n_frames = sample_n_frames
        self.is_image        = is_image
        
        sample_size = tuple(sample_size) if not isinstance(sample_size, int) else (sample_size, sample_size)
        self.pixel_transforms = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.Resize(sample_size[0], antialias=None),
            transforms.CenterCrop(sample_size),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True),
        ])
    
    def get_batch(self, idx):
        video_dict = self.dataset[idx]
        video_relative_path, name = video_dict['file'], video_dict['text']
        
        if self.video_folder is not None:
            if video_relative_path[0] == '/':
                video_dir = os.path.join(self.video_folder, os.path.basename(video_relative_path))
            else:
                video_dir = os.path.join(self.video_folder, video_relative_path)
        else:
            video_dir = video_relative_path
        video_reader = VideoReader(video_dir)
        video_length = len(video_reader)
        
        if not self.is_image:
            if isinstance(self.sample_stride, int):
                stride = self.sample_stride
            elif isinstance(self.sample_stride, tuple):
                stride = random.randint(self.sample_stride[0], self.sample_stride[1])
            clip_length = min(video_length, (self.sample_n_frames - 1) * stride + 1)
            start_idx   = random.randint(0, video_length - clip_length)
            batch_index = np.linspace(start_idx, start_idx + clip_length - 1, self.sample_n_frames, dtype=int)
        else:
            frame_difference = random.randint(2, self.sample_n_frames)
            clip_length = min(video_length, (frame_difference - 1) * self.sample_stride + 1)
            start_idx = random.randint(0, video_length - clip_length)
            batch_index = [start_idx, start_idx + clip_length - 1]

        pixel_values = torch.from_numpy(video_reader.get_batch(batch_index).asnumpy()).permute(0, 3, 1, 2).contiguous()
        pixel_values = pixel_values / 255.
        del video_reader
        
        return pixel_values, name

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        while True:
            try:
                pixel_values, name = self.get_batch(idx)
                break

            except Exception as e:
                idx = random.randint(0, self.length-1)

        pixel_values = self.pixel_transforms(pixel_values)
        sample = dict(pixel_values=pixel_values, text=name)
        return sample


class Pexels(Dataset):
    def __init__(
            self,
            json_path, caption_json_path, video_folder=None,
            sample_size=256, sample_duration=1, sample_fps=8,
            is_image=False,
            **kwargs,
        ):
        logger.info(f"loading captions from {caption_json_path} ...")
        with open(caption_json_path, 'rb') as caption_json_file:
            caption_json_list = list(caption_json_file)
        self.caption_dict = {json.loads(json_str)['id']: json.loads(json_str)['text'] for json_str in caption_json_list}
        
        logger.info(f"loading annotations from {json_path} ...")
        with open(json_path, 'rb') as json_file:
            json_list = list(json_file)
        dataset = [json.loads(json_str) for json_str in json_list]

        self.dataset = []
        for data in dataset:
            data['text'] = self.caption_dict[data['id']]
            if data['height'] / data['width'] < 0.625:
                self.dataset.append(data)
        self.length = len(self.dataset)
        logger.info(f"data scale: {self.length}")

        self.video_folder    = video_folder
        self.sample_duration = sample_duration
        self.sample_fps      = sample_fps
        self.sample_n_frames = sample_duration * sample_fps
        self.is_image        = is_image
        
        sample_size = tuple(sample_size) if not isinstance(sample_size, int) else (sample_size, sample_size)
        self.pixel_transforms = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.Resize(sample_size[0], antialias=None),
            transforms.CenterCrop(sample_size),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True),
        ])
    
    def get_batch(self, idx):
        video_dict = self.dataset[idx]
        video_relative_path, name = video_dict['file'], video_dict['text']
        fps = video_dict['fps']
        
        if self.video_folder is not None:
            if video_relative_path[0] == '/':
                video_dir = os.path.join(self.video_folder, os.path.basename(video_relative_path))
            else:
                video_dir = os.path.join(self.video_folder, video_relative_path)
        else:
            video_dir = video_relative_path
        video_reader = VideoReader(video_dir)
        video_length = len(video_reader)
        
        if not self.is_image:
            clip_length = min(video_length, math.ceil(fps * self.sample_duration))
            start_idx   = random.randint(0, video_length - clip_length)
            batch_index = np.linspace(start_idx, start_idx + clip_length - 1, self.sample_n_frames, dtype=int)
        else:
            frame_difference = random.randint(2, self.sample_n_frames)
            sample_stride = math.ceil((fps * self.sample_duration) / (self.sample_n_frames - 1) - 1)
            clip_length = min(video_length, (frame_difference - 1) * sample_stride + 1)
            start_idx = random.randint(0, video_length - clip_length)
            batch_index = [start_idx, start_idx + clip_length - 1]

        pixel_values = torch.from_numpy(video_reader.get_batch(batch_index).asnumpy()).permute(0, 3, 1, 2).contiguous()
        pixel_values = pixel_values / 255.
        del video_reader
        
        return pixel_values, name

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        while True:
            try:
                pixel_values, name = self.get_batch(idx)
                break

            except Exception as e:
                idx = random.randint(0, self.length-1)

        pixel_values = self.pixel_transforms(pixel_values)
        sample = dict(pixel_values=pixel_values, text=name)
        return sample


class JointDataset(Dataset):
    def __init__(
            self,
            webvid_config, pexels_config,
            sample_size=256,
            sample_duration=None, sample_fps=None, sample_stride=None, sample_n_frames=None,
            is_image=False,
            **kwargs,
        ):
        assert (sample_duration is None and sample_fps is None) or (sample_duration is not None and sample_fps is not None), "sample_duration and sample_fps should be both None or not None"
        if sample_duration is not None and sample_fps is not None:
            assert sample_stride is None, "when sample_duration and sample_fps are not None, sample_stride should be None"
        if sample_stride is not None:
            assert sample_fps is None and sample_duration is None, "when sample_stride is not None, sample_duration and sample_fps should be both None"

        self.dataset = []

        if pexels_config.enable:
            logger.info(f"loading pexels dataset")
            logger.info(f"loading captions from {pexels_config.caption_json_path} ...")
            with open(pexels_config.caption_json_path, 'rb') as caption_json_file:
                caption_json_list = list(caption_json_file)
            self.caption_dict = {json.loads(json_str)['id']: json.loads(json_str)['text'] for json_str in caption_json_list}
            
            logger.info(f"loading annotations from {pexels_config.json_path} ...")
            with open(pexels_config.json_path, 'rb') as json_file:
                json_list = list(json_file)
            dataset = [json.loads(json_str) for json_str in json_list]

            for data in dataset:
                data['text'] = self.caption_dict[data['id']]
                data['dataset'] = 'pexels'
                if data['height'] / data['width'] < 0.625:
                    self.dataset.append(data)
        
        if webvid_config.enable:
            logger.info(f"loading webvid dataset")
            logger.info(f"loading annotations from {webvid_config.json_path} ...")
            with open(webvid_config.json_path, 'rb') as json_file:
                json_list = list(json_file)
            dataset = [json.loads(json_str) for json_str in json_list]
            for data in dataset:
                data['dataset'] = 'webvid'
            self.dataset.extend(dataset)

        self.length = len(self.dataset)
        logger.info(f"data scale: {self.length}")

        self.pexels_folder   = pexels_config.video_folder
        self.webvid_folder   = webvid_config.video_folder
        self.sample_duration = sample_duration
        self.sample_fps      = sample_fps
        self.sample_n_frames = sample_duration * sample_fps if sample_n_frames is None else sample_n_frames
        self.sample_stride   = sample_stride if (sample_stride is None) or (sample_stride is not None and isinstance(sample_stride, int)) else tuple(sample_stride)
        self.is_image        = is_image
        
        sample_size = tuple(sample_size) if not isinstance(sample_size, int) else (sample_size, sample_size)
        self.pixel_transforms = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.Resize(sample_size[0], antialias=None),
            transforms.CenterCrop(sample_size),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True),
        ])
    
    def get_batch(self, idx):
        video_dict = self.dataset[idx]
        video_relative_path, name = video_dict['file'], video_dict['text']

        if video_dict['dataset'] == 'pexels':
            video_folder = self.pexels_folder
        elif video_dict['dataset'] == 'webvid':
            video_folder = self.webvid_folder
        else:
            raise NotImplementedError
        
        if video_folder is not None:
            if video_relative_path[0] == '/':
                video_dir = os.path.join(video_folder, os.path.basename(video_relative_path))
            else:
                video_dir = os.path.join(video_folder, video_relative_path)
        else:
            video_dir = video_relative_path
        video_reader = VideoReader(video_dir)
        video_length = len(video_reader)
        
        stride = None
        if not self.is_image:
            if self.sample_duration is not None:
                fps = video_dict['fps']
                clip_length = min(video_length, math.ceil(fps * self.sample_duration))
            elif self.sample_stride is not None:
                if isinstance(self.sample_stride, int):
                    stride = self.sample_stride
                elif isinstance(self.sample_stride, tuple):
                    stride = random.randint(self.sample_stride[0], self.sample_stride[1])
                clip_length = min(video_length, (self.sample_n_frames - 1) * stride + 1)

            start_idx   = random.randint(0, video_length - clip_length)
            batch_index = np.linspace(start_idx, start_idx + clip_length - 1, self.sample_n_frames, dtype=int)

        else:
            frame_difference = random.randint(2, self.sample_n_frames)
            if self.sample_duration is not None:
                fps = video_dict['fps']
                sample_stride = math.ceil((fps * self.sample_duration) / (self.sample_n_frames - 1) - 1)
            elif self.sample_stride is not None:
                sample_stride = self.sample_stride
            
            clip_length = min(video_length, (frame_difference - 1) * sample_stride + 1)
            start_idx = random.randint(0, video_length - clip_length)
            batch_index = [start_idx, start_idx + clip_length - 1]

        pixel_values = torch.from_numpy(video_reader.get_batch(batch_index).asnumpy()).permute(0, 3, 1, 2).contiguous()
        pixel_values = pixel_values / 255.
        del video_reader
        
        return pixel_values, name, stride

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        while True:
            try:
                pixel_values, name, stride = self.get_batch(idx)
                break

            except Exception as e:
                idx = random.randint(0, self.length-1)

        pixel_values = self.pixel_transforms(pixel_values)
        sample = dict(pixel_values=pixel_values, text=name, stride=stride)
        return sample


class PISA_PSFT(Dataset):
    """Load video according to the csv file.
    https://github.com/vision-x-nyu/pisa-experiments
    Args:
        target_video_len (int): the number of video frames will be load.
        align_transform (callable): Align different videos in a specified size.
        temporal_sample (callable): Sample the target length of a video.
    """
    def __init__(self, 
                 data_path=None, num_frames=16, frame_interval=1,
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
            for i in range(self.num_frames):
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