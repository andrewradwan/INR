import torch
from torch import nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from pathlib import Path
import cv2
import csv
import os
import random

class SineActivationMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, n_layers, n_trainable_weights, n_func_weights):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.n_layers = n_layers
        self.n_trainable_weights = n_trainable_weights
        self.n_func_weights = n_func_weights

        # create all weights
        self.fc = nn.ModuleList([
            nn.ModuleList([
                nn.Linear(input_dim, hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Linear(hidden_dim, output_dim),
            ])
            for _ in range(self.n_trainable_weights)
        ])

        # SIREN initialize trainable weights
        for i in range(n_trainable_weights):
            nn.init.uniform_(self.fc[i][0].weight, a=-1 / input_dim, b=1 / input_dim)
            for j in range(1, 6):
                num_input = self.fc[i][j].weight.size(1)
                bound = np.sqrt(6 / num_input) / OMEGA
                nn.init.uniform_(self.fc[i][j].weight, a=-bound, b=bound)

    def forward(self, x, net_idx):
        # Ensure net_idx is a 1D tensor of shape (B,) even if a single scalar is passed
        if net_idx.ndim == 0:
            net_idx = net_idx.unsqueeze(0)


        # Compute coefficients for all indices at once: shape (B,)
        c = (self.n_func_weights - 1 - net_idx.float()) / (self.n_func_weights - 1)
        # Stack into shape (B, 2) -> (batch_size, n_trainable_weights)
        alphas = torch.stack([c, 1.0 - c], dim=-1)


        for i in range(self.n_layers):
            # Stack basis weights & biases across the J trainable networks
            # w_basis shape: (J, out_features, in_features)
            # b_basis shape: (J, out_features)
            w_basis = torch.stack(
                [self.fc[j][i].weight for j in range(self.n_trainable_weights)], dim=0
            )
            b_basis = torch.stack(
                [self.fc[j][i].bias for j in range(self.n_trainable_weights)], dim=0
            )


            # Blend weights and biases across basis networks (J) for each index (B)
            # w shape: (B, out_features, in_features)
            # b shape: (B, out_features)
            w = torch.einsum('bj,joi->boi', alphas, w_basis)
            b = torch.einsum('bj,jo->bo', alphas, b_basis)


            # Apply batched linear layer
            if i == 0:
                # First layer: x is shared across all networks with shape (P, in_features)
                # Output shape: (B, P, out_features)
                x = torch.einsum('pi,boi->bpo', x, w) + b.unsqueeze(1)
            else:
                # Subsequent layers: x already has batch dim B with shape (B, P, in_features)
                # Output shape: (B, P, out_features)
                x = torch.einsum('bpi,boi->bpo', x, w) + b.unsqueeze(1)
            if i < self.n_layers - 1:
                x = torch.sin(OMEGA * x)
            


        return x  # Final shape: (B, P, out_features)

def marginal_entropy(x):
    bins = np.zeros(256)
    np.add.at(bins, x, 1)

    bins = bins / np.size(x)
    t = bins * np.log2(bins, out=np.zeros_like(bins, dtype=float), where=(bins > 0))
    return -1 * sum(t)

def joint_entropy(x,y):
    bins = np.zeros((256, 256))
    np.add.at(bins, (x.ravel(), y.ravel()), 1)

    bins = bins / np.size(x)
    t = bins * np.log2(bins, out=np.zeros_like(bins, dtype=float), where=(bins > 0))
    return -1 * np.sum(t)

OMEGA = 30              # applied to hidden sine activations
VIDEO = True            # video input
FRAMES = 20             # frame cap on video input
VOFFSET = 2             # offset from start of video in seconds
SHUFFLE = False         # shuffles images
DIRECTORY_MODE = True   # reads all files from a directory
RESIZE = True           # resizes input until less than MAXW, preserves aspect ratio
MAXW = 300              # max width when resized

# Ground truth tensor setup
input_files = ["dog2.png", "dog5.png", "dog10.png"]
# input_files = ["dog1.png", "dog2.png", "dog3.png", "dog4.png", "dog5.png", "dog6.png", "dog7.png", "dog8.png", "dog9.png", "dog10.png"]
# input_files = ["dog4.png", "dog1.png", "dog7.png", "dog9.png", "dog8.png", "dog6.png", "dog2.png", "dog10.png", "dog5.png", "dog3.png"]
video_file = "BigBuckBunny_320x180.mp4"
directory_name = "multi_view_dinos"

n_files = -1
h, w = -1, -1
gt_list = []
gtint8_list = []
gt_flattened_list = []
fps = -1

# Output directory creation
parent_str = "./outputs_ws"
parent_dir = Path(parent_str)
parent_dir.mkdir(parents=True, exist_ok=True)
i = 0
while(True):
    string = "test" + str(i)

    matching_dirs = [
    d for d in parent_dir.iterdir() 
    if d.is_dir() and string in d.name
    ]

    if matching_dirs != []:
        i = i + 1
        continue
    else:
        if VIDEO:
            dir_str = parent_str + "/" + string + "__" + video_file
        if not VIDEO:
            if DIRECTORY_MODE:
                dir_str = parent_str + "/" + string + "__" + directory_name
            if not DIRECTORY_MODE:
                dir_str = parent_str + "/" + string + "__" + input_files[0]
        Path(dir_str).mkdir(parents=True, exist_ok=True)
        break

if VIDEO:
    n_files = FRAMES
    file = Path("./inputs/" + video_file)
    vid = cv2.VideoCapture(file)
    vid.set(cv2.CAP_PROP_POS_MSEC, 1000*VOFFSET)
    i = 0
    while vid.isOpened() and i < FRAMES:
        fps = vid.get(cv2.CAP_PROP_FPS)
        # caputure non consecutive frames
        # vid.set(cv2.CAP_PROP_POS_MSEC, 10000*i+1)# here
        ret, frame = vid.read()
        if not ret:
            break
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        gtint8 = np.asarray(frame_rgb)
        gtint8_list.append(gtint8)
        gt = np.clip((gtint8 / 127.5) - 1.0, -1.0, 1.0)
        gt_list.append(gt)
        h, w = gt.shape[0], gt.shape[1]
        gt_tensor = torch.from_numpy(gt).float()
        gt_flattened_list.append(gt_tensor.reshape(-1, gt_tensor.shape[-1]))
        i = i + 1
    vid.release()

if not VIDEO:
    if DIRECTORY_MODE:
        directory = Path("./inputs/" + directory_name)
        input_files = [directory_name + "/" + f.name for f in directory.iterdir() if f.is_file()]
    n_files = len(input_files)
    for file in input_files:
        file = Path("./inputs/" + file)
        with Image.open(file).convert("RGB") as img:
            if RESIZE:
                while(img.width > MAXW):
                    img = img.resize((int(img.width/2), int(img.height/2)), Image.Resampling.LANCZOS)
            gtint8 = np.asarray(img)
            gtint8_list.append(gtint8)
            gt = np.clip((gtint8 / 127.5) - 1.0, -1.0, 1.0)
            gt_list.append(gt)
            h, w = gt.shape[0], gt.shape[1]
            gt_tensor = torch.from_numpy(gt).float()
            gt_flattened_list.append(gt_tensor.reshape(-1, gt_tensor.shape[-1]))



image_indices = list(range(n_files))
if SHUFFLE:
    seed = 537279
    random.Random(seed).shuffle(image_indices)
    random.Random(seed).shuffle(gt_list)
    random.Random(seed).shuffle(gtint8_list)
    random.Random(seed).shuffle(gt_flattened_list)

# mutual information between images
m_info = []
for i in range(n_files - 1):
    m_info.append(marginal_entropy(gtint8_list[i]) + marginal_entropy(gtint8_list[i+1]) - joint_entropy(gtint8_list[i], gtint8_list[i+1]))

with open(dir_str + "/mutualInformation.txt", "w", encoding="utf-8") as file:
    for i in range(n_files - 1):
        line = "(" + str(image_indices[i]) + "->" + str(image_indices[i+1]) + ") = " + str(m_info[i]) + "\n"
        file.write(line)

# Coordinate tensor setup
x, y = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing='ij')
coords = np.dstack((x, y))
coords_tensor = torch.from_numpy(coords).float()
coords_flattened = coords_tensor.reshape(-1, coords_tensor.shape[-1])

# Data loader
dataset = TensorDataset(coords_flattened, *gt_flattened_list)
loader = DataLoader(dataset, batch_size=n_files*w*h, shuffle=True, pin_memory=True)

# Model setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Running on: ", device)
print("Torch version: ", torch.__version__)
print("Torch CUDA version: ", torch.version.cuda)
print("CUDA available?: ", torch.cuda.is_available())
model = SineActivationMLP(input_dim=2, hidden_dim=128, output_dim=3, n_layers=6, n_trainable_weights=2, n_func_weights=n_files)
total_params = sum(p.numel() for p in model.parameters())
dtype = next(model.parameters()).dtype
bPP = total_params*dtype.itemsize / (n_files*np.size(gt))
print(model)
model = model.to(device)

# Loss fn and optimizer
lossfn = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# scheduler
scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[100], gamma=.1)

if(torch.cuda.is_available()):
    constant_coords_in = coords_flattened.to(device)
    constant_gt_pixels = torch.stack(gt_flattened_list).to(device)
    constant_indicies = torch.tensor(list(range(n_files))).to(device)
if(not torch.cuda.is_available()):
    gt_pixels = torch.stack(gt_flattened_list)
    indicies = torch.tensor(list(range(n_files)))

# Training loop
max_epochs = 10000
loss_array = []

for epoch in range(1, max_epochs+1):
    model.train()

    if(not torch.cuda.is_available()):
        # Run model
        optimizer.zero_grad(set_to_none=True)
        outputs = model(coords_flattened, indicies)

        # Loss and update
        loss = lossfn(outputs, gt_pixels)
        loss.backward()
        optimizer.step()

    if(torch.cuda.is_available()):
        # Run model
        optimizer.zero_grad(set_to_none=True)

        outputs = model(constant_coords_in, constant_indicies)

        loss = lossfn(outputs, constant_gt_pixels)
        loss.backward()
        optimizer.step()

    scheduler.step()
    loss_array.append(loss.item())
    print("Epoch: ", epoch, " Loss: ", loss_array[-1])

    # Output
    if(np.mod(epoch, 1) == 0):
        model.eval()

        # save model
        if DIRECTORY_MODE:
            torch.save(model.state_dict(), dir_str + "/" + directory_name + "weights.pth")
        if not DIRECTORY_MODE:
            torch.save(model.state_dict(), dir_str + "/" + input_files[0] + "weights.pth")

        psnr = 0
        # fig1 video comparison
        if VIDEO:
            # video out
            with torch.no_grad():
                if (torch.cuda.is_available()):
                    vid = model(constant_coords_in, constant_indicies)
                if not (torch.cuda.is_available()):
                    vid = model(coords_flattened, indicies)
                npvid = vid.detach().cpu().numpy()

            npvid = npvid.reshape(len(gt_list), *gt_list[0].shape)
            npvid = np.clip(((npvid+1)*127.5), 0, 255).astype(np.uint8)
            gt_scaled = np.clip(((np.asarray(gt_list)+1)*127.5), 0, 255).astype(np.uint8)
            mse = np.mean((gt_scaled - npvid)**2)
            psnr = 10*np.log10((255**2)/mse)

            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            filename = dir_str + "/" + video_file + "Epoch" + str(epoch) + ".mp4"
            out = cv2.VideoWriter(filename, fourcc, fps, (w, 2*h))

            npvid = np.concatenate((npvid, gt_scaled), axis=1) # .transpose(0, 2, 1, 3)

            
            for i in range(n_files):
                out.write(npvid[i])
            out.release()

            # free image from memory
            del vid
            torch.cuda.empty_cache()

            # CSV out
            filename = dir_str + "/metrics.csv"
            # Check if the file already exists so we only write the header row once
            file_exists = os.path.isfile(filename)
            # Define column headers and the current row's data
            headers = ["Epoch", "Loss", "PSNR", "Total Params", "Dtype", "BPP"]
            row = [
                epoch,
                f"{loss_array[-1]:.2e}",
                f"{psnr:.2f}",
                total_params,
                str(dtype),
                f"{bPP:.3f}"
            ]
            # Open in append mode ('a') to add a new row every time this runs
            with open(filename, mode="a", newline="") as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(headers)
                writer.writerow(row)


        # fig1 image comparison
        if not VIDEO:
            # generate image from model
            with torch.no_grad():
                if (torch.cuda.is_available()):
                    ims = model(constant_coords_in, constant_indicies)
                if not (torch.cuda.is_available()):
                    ims = model(coords_flattened, indicies)
                imsnp = ims.detach().cpu().numpy()
            imsnp = np.reshape(imsnp, (n_files, h, w, 3))
            imsnp = np.clip(((imsnp+1)*127.5), 0, 255).astype(np.uint8)
            gt_scaled = np.clip(((np.asarray(gt_list)+1)*127.5), 0, 255).astype(np.uint8)

            mse = np.mean((gt_scaled - imsnp)**2)
            psnr = 10*np.log10((255**2)/mse)

            # determine how many figures to generate
            filespfigure = n_files
            figures = 1
            while (filespfigure > 5):
                filespfigure = filespfigure // 2
                figures = figures + 1

            # generate figure
            fig1, ax1 = plt.subplots(nrows=2 * figures, ncols=filespfigure, figsize=(20, 8 * figures))
            for currfig in range(figures):
                # plot
                for i in range(filespfigure):
                    index = currfig*filespfigure + i
                    ax1[currfig*2,i].imshow(gt_scaled[index,:,:,:])
                    ax1[currfig*2+1,i].imshow(imsnp[index,:,:,:])

            fig1.suptitle(input_files[0] + " Ground Truth vs Epoch " + format(epoch, ',') + "\nLoss: " + format(loss_array[-1], '.2e') + " Params: " + format(total_params, ',') + " " + str(dtype) + "\nPSNR: " + format(psnr, ',.2f') + " dB BPP: " + format(bPP, ',.3f'))

            if DIRECTORY_MODE:
                filename = dir_str + "/" + directory_name + "Epoch" + str(epoch) + ".png"
            if not DIRECTORY_MODE:
                filename = dir_str + "/" + input_files[0] + "Epoch" + str(epoch) + ".png"

            plt.savefig(filename)
            plt.close(fig1)


            del ims
        torch.cuda.empty_cache()

        # fig2 loss graph
        fig2, ax2 = plt.subplots()
        ax2.plot(loss_array)
        ax2.set_yscale("log")
        ax2.set_title("Loss of " + input_files[0]  + "\n Params: " + format(total_params, ","))
        ax2.set_xlabel("Epochs")
        ax2.set_ylabel("Loss")
        ax2.grid(True)
        ax2.set_xlim([0, epoch])
        ax2.set_ylim([0, loss_array[0]])
        fig2.savefig(dir_str + "/Loss.png")
        plt.close(fig2)