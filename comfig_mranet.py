from torch.utils.data import DataLoader, ConcatDataset
from geoseg.losses import *
from geoseg.datasets.seaice_dataset import *
from geoseg.datasets.seice_dataset_hy import *
from geoseg.models.UNetFormer import UNetFormer
from geoseg.models.ABCNet import ABCNet
from geoseg.models.MANet import MANet
from geoseg.models.FTUNetFormer import ft_unetformer
from geoseg.models.DCSwin import DCSwin
from geoseg.models.BANet import BANet
from geoseg.models.A2FPN import A2FPN, FPN
from geoseg.models.unet import UNet
from geoseg.models.unet_r import unet_r
from geoseg.models.SASSIM import SASSIM
from catalyst.contrib.nn import Lookahead
from catalyst import utils


# training hparam
max_epoch = 300
ignore_index = len(CLASSES)
train_batch_size = 36
val_batch_size = 8
lr = 6e-4
weight_decay = 0.01
backbone_lr = 6e-5
backbone_weight_decay = 0.01
num_classes = len(CLASSES)
classes = CLASSES

weights_name = "SASSIM"
weights_path = "model_weights/MIX/{}".format(weights_name)
#
test_weights_name = weights_name
log_name = 'seaice/{}'.format(weights_name)
monitor = 'val_mIoU'
monitor_mode = 'max'
save_top_k = 1
save_last = True
check_val_every_n_epoch = 1
pretrained_ckpt_path = None # the path for the pretrained model weight
gpus = [6]  # default or gpu ids:[0] or gpu nums: 2, more setting can refer to pytorch_lightning
resume_ckpt_path = None  # whether continue training with the checkpoint, default None

#  define the network
net = SASSIM(num_classes=num_classes)

# define the loss
loss = UnetFormerLoss(ignore_index=ignore_index)
use_aux_loss = True

# define the dataloader


train_dataset_GF = SeaIceDataset(
    data_root='GF/train',
    mode='train',
    mosaic_ratio=0.25,
    transform=train_aug
)


train_dataset_S2 = SeaIceDataset(
    data_root='Sentinel-2/train',
    mode='train',
    mosaic_ratio=0.25,
    transform=train_aug
)


train_dataset_HY = SeaIceDataset_hy(
    data_root='HY/train',
    mode='train',
    mosaic_ratio=0.25,
    transform=train_aug
)


train_dataset = ConcatDataset(
    [
        train_dataset_GF,
        train_dataset_S2,
        train_dataset_HY
    ]
)

val_dataset_GF = SeaIceDataset(
    data_root='GF/test',
    transform=val_aug
)


val_dataset_S2 = SeaIceDataset(
    data_root='Sentinel-2/test',
    transform=val_aug
)


val_dataset_HY = SeaIceDataset_hy(
    data_root='HY/test',
    transform=val_aug
)


val_dataset = ConcatDataset(
    [
        val_dataset_GF,
        val_dataset_S2,
        val_dataset_HY
    ]
)

train_loader = DataLoader(dataset=train_dataset,
                          batch_size=train_batch_size,
                          num_workers=2,
                          pin_memory=True,
                          shuffle=True,
                          drop_last=True,
                          persistent_workers=True)

val_loader = DataLoader(dataset=val_dataset,
                        batch_size=val_batch_size,
                        num_workers=2,
                        shuffle=False,
                        pin_memory=True,
                        drop_last=False,
                        persistent_workers=True)

# define the optimizer
layerwise_params = {"backbone.*": dict(lr=backbone_lr, weight_decay=backbone_weight_decay)}
net_params = utils.process_model_params(net, layerwise_params=layerwise_params)
base_optimizer = torch.optim.AdamW(net_params, lr=lr, weight_decay=weight_decay)
optimizer = Lookahead(base_optimizer)
lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=15, T_mult=2)

