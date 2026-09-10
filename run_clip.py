import argparse
from pathlib import Path
import glob
from PIL import Image
import ttach as tta
import os
os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = str(2**50)
import cv2
import numpy as np
import torch
import albumentations as albu
from catalyst.dl import SupervisedRunner
from skimage.morphology import remove_small_holes, remove_small_objects
from tools.cfg import py2cfg
from torch import nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from train_supervision import *
import random


# os.environ.setdefault('OPENCV_IO_MAX_IMAGE_PIXELS', '20000000000')
os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = pow(2, 50).__str__()


def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


def seaice2rgb_2class(mask):
    h, w = mask.shape[0], mask.shape[1]
    mask_rgb = np.zeros(shape=(h, w, 3), dtype=np.uint8)
    mask_convert = mask[np.newaxis, :, :]
    mask_rgb[np.all(mask_convert == 0, axis=0)] = [0, 0, 0]
    mask_rgb[np.all(mask_convert == 1, axis=0)] = [255, 255, 255]
    return mask_rgb

def seaice2rgb_5class(mask):
    h, w = mask.shape[0], mask.shape[1]
    mask_rgb = np.zeros(shape=(h, w, 3), dtype=np.uint8)
    mask_convert = mask[np.newaxis, :, :]
    mask_rgb[np.all(mask_convert == 0, axis=0)] = [255, 255, 255]  # 薄冰
    mask_rgb[np.all(mask_convert == 1, axis=0)] = [255, 204, 0]  # 厚冰
    mask_rgb[np.all(mask_convert == 2, axis=0)] = [0, 0, 255]  # 海水
    mask_rgb[np.all(mask_convert == 3, axis=0)] = [0, 255, 128]  # 陆地
    mask_rgb[np.all(mask_convert == 4, axis=0)] = [0, 204, 255]  # 池塘冰
    mask_rgb[np.all(mask_convert == 5, axis=0)] = [0, 0, 0]  # None
    mask_rgb = cv2.cvtColor(mask_rgb, cv2.COLOR_RGB2BGR)
    return mask_rgb


# def get_args():
#     parser = argparse.ArgumentParser()
#     arg = parser.add_argument
#     arg("-i", "--image_path", type=Path, required=True, help="Path to  huge image folder")
#     arg("-c", "--config_path", type=Path, required=True, help="Path to  config")
#     arg("-o", "--output_path", type=Path, help="Path to save resulting masks.", required=True)
#     arg("-t", "--tta", help="Test time augmentation.", default=None, choices=[None, "d4", "lr"])
#     arg("-ph", "--patch-height", help="height of patch size", type=int, default=512)
#     arg("-pw", "--patch-width", help="width of patch size", type=int, default=512)
#     arg("-b", "--batch-size", help="batch size", type=int, default=2)
#     arg("-d", "--dataset", help="dataset", default="pv", choices=["pv", "landcoverai", "uavid", "building"])
#     return parser.parse_args()


def get_img_padded(image, patch_size, stride_size):
    oh, ow = image.shape[0], image.shape[1]
    # 补边后保证最后一个重叠窗口恰好落在图像内，避免遗漏边缘区域。
    padded_h = patch_size[0] + max(0, int(np.ceil((oh - patch_size[0]) / stride_size[0]))) * stride_size[0]
    padded_w = patch_size[1] + max(0, int(np.ceil((ow - patch_size[1]) / stride_size[1]))) * stride_size[1]
    height_pad = padded_h - oh
    width_pad = padded_w - ow
    h, w = oh + height_pad, ow + width_pad

    pad = albu.PadIfNeeded(min_height=h, min_width=w, position='bottom_right',
                           border_mode=0, value=[0, 0, 0])(image=image)
    img_pad = pad['image']
    return img_pad, height_pad, width_pad


class InferenceDataset(Dataset):
    def __init__(self, tile_list=None, transform=albu.Normalize()):
        self.tile_list = tile_list
        self.transform = transform

    def __getitem__(self, index):
        img = self.tile_list[index]
        img_id = index
        aug = self.transform(image=img)
        img = aug['image']
        img = torch.from_numpy(img).permute(2, 0, 1).float()
        results = dict(img_id=img_id, img=img)
        return results

    def __len__(self):
        return len(self.tile_list)


def make_dataset_for_one_huge_image(img_path, patch_size, stride_size):
    print(img_path)
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    tile_list = []
    image_pad, height_pad, width_pad = get_img_padded(img.copy(), patch_size, stride_size)

    output_height, output_width = image_pad.shape[0], image_pad.shape[1]
    tile_positions = []

    for x in range(0, output_height - patch_size[0] + 1, stride_size[0]):
        for y in range(0, output_width - patch_size[1] + 1, stride_size[1]):
            image_tile = image_pad[x:x + patch_size[0], y:y + patch_size[1]]
            tile_list.append(image_tile)
            tile_positions.append((x, y))

    dataset = InferenceDataset(tile_list=tile_list)
    return dataset, tile_positions, width_pad, height_pad, output_width, output_height, img.shape


def make_blend_weight(patch_size, edge_weight=0.05):
    """生成中心权重高、边缘权重低的窗口，用于平滑重叠块的融合。"""
    weight_y = np.hanning(patch_size[0])
    weight_x = np.hanning(patch_size[1])
    weight = np.outer(weight_y, weight_x).astype(np.float32)
    # Hann 窗边界为 0；保留一个小权重，以保证整图最外圈也有有效预测。
    return np.maximum(weight, edge_weight)


def main():
    # args = get_args()
    seed_everything(42)
    patch_size = (512, 512)
    # 25% 重叠。若显存允许，可减小至 (256, 256) 以进一步弱化接缝。
    stride_size = (128, 128)
    config = py2cfg('config/seaice/unetformer_all.py')
    tta_para = None
    output_path = Path('huge/view1/')
    image_path = Path('huge/image8/')  # E:/Datasets/SeaIce/seaice/origin/test/image/
    # cuda:0 为第一块 GPU；没有 GPU 时自动回退到 CPU，避免静默失败。
    device = torch.device('cuda:6' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
        print(f'Using GPU: {torch.cuda.get_device_name(device)}')
    else:
        print('CUDA is unavailable; inference will run on CPU.')
    batch_size = 8
    model = Supervision_Train.load_from_checkpoint(
        os.path.join(config.weights_path, config.test_weights_name + '.ckpt'), config=config)
    model.to(device)
    model.eval()
    if tta_para == "lr":
        transforms = tta.Compose(
            [
                tta.HorizontalFlip(),
                tta.VerticalFlip()
            ]
        )
        model = tta.SegmentationTTAWrapper(model, transforms)
    elif tta_para == "d4":
        transforms = tta.Compose(
            [
                tta.HorizontalFlip(),
                tta.Scale(scales=[0.75, 1, 1.25, 1.5, 1.75]),
            ]
        )
        model = tta.SegmentationTTAWrapper(model, transforms)

    img_paths = []
    output_path.mkdir(parents=True, exist_ok=True)
    for ext in ('*.tif', '*.png', '*.jpg'):
        img_paths.extend(glob.glob(str(image_path / ext)))
    img_paths.sort()
    for img_path in img_paths:
        img_name = Path(img_path).name
        dataset, tile_positions, width_pad, height_pad, output_width, output_height, img_shape = \
            make_dataset_for_one_huge_image(img_path, patch_size, stride_size)
        blend_weight = make_blend_weight(patch_size)
        probability_sum = None
        weight_sum = np.zeros(shape=(output_height, output_width), dtype=np.float32)
        with torch.no_grad():
            dataloader = DataLoader(dataset=dataset, batch_size=batch_size,
                                    drop_last=False, shuffle=False,
                                    pin_memory=(device.type == 'cuda'))
            for input in tqdm(dataloader):
                # pin_memory + non_blocking 可减少 CPU 到 GPU 的传输等待。
                images = input['img'].to(device, non_blocking=(device.type == 'cuda'))
                raw_predictions = model(images)
                raw_predictions = nn.Softmax(dim=1)(raw_predictions)
                image_ids = input['img_id']

                # 在概率图（而非 argmax 后的离散掩膜）上融合，消除块边界的跳变。
                probabilities = raw_predictions.cpu().numpy()
                if probability_sum is None:
                    num_classes = probabilities.shape[1]
                    probability_sum = np.zeros(
                        shape=(num_classes, output_height, output_width), dtype=np.float32)

                for i in range(probabilities.shape[0]):
                    tile_index = int(image_ids[i].cpu().numpy())
                    x, y = tile_positions[tile_index]
                    probability_sum[:, x:x + patch_size[0], y:y + patch_size[1]] += \
                        probabilities[i] * blend_weight[np.newaxis, :, :]
                    weight_sum[x:x + patch_size[0], y:y + patch_size[1]] += blend_weight

        output_mask = (probability_sum / np.maximum(weight_sum[np.newaxis, :, :], 1e-6)).argmax(axis=0)
        # 补边只发生在右侧和下侧，必须从左上角裁回原图，不能从数组末尾截取。
        output_mask = output_mask[:img_shape[0], :img_shape[1]].astype(np.uint8)

        # output_mask = seaice2rgb_5class(output_mask) #多分类
        output_mask = seaice2rgb_2class(output_mask) #二分类

        cv2.imwrite(os.path.join(output_path, img_name), output_mask)


if __name__ == "__main__":
    main()
