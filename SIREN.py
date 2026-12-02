import torch
from torch import nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from pathlib import Path

class SineActivationMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, hidden_dim)
        self.fc5 = nn.Linear(hidden_dim, hidden_dim)
        self.fc6 = nn.Linear(hidden_dim, output_dim)
        nn.init.uniform_(self.fc1.weight, a=-1 / input_dim, b=1 / input_dim)
        for layer in [self.fc2, self.fc3, self.fc4, self.fc5]:
            num_input = layer.weight.size(1)
            bound = np.sqrt(6 / num_input) / OMEGA
            nn.init.uniform_(layer.weight, a=-bound, b=bound)

    def forward(self, x):
        # Apply sine mathematically to the layer outputs
        x = torch.sin(OMEGA*self.fc1(x))
        x = torch.sin(OMEGA*self.fc2(x))
        x = torch.sin(OMEGA*self.fc3(x))
        x = torch.sin(OMEGA*self.fc4(x))
        x = torch.sin(OMEGA*self.fc5(x))
        x = self.fc6(x)
        return x

OMEGA = 30

# Ground truth tensor setup
#input_file = "dog10.png"
input_file = "kodim06.png"
#input_file = "rgb.jpg"
file = Path("./inputs/" + input_file)
img = Image.open(file)
gt = np.asarray(img)
gt = np.clip((gt / 127.5) - 1.0, -1.0, 1.0)
gt_tensor = torch.from_numpy(gt).float()
gt_flattened = gt_tensor.reshape(-1, gt_tensor.shape[-1])

# Coordinate tensor setup
h, w = gt_tensor.shape[0], gt_tensor.shape[1]
x, y = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing='ij')
coords = np.dstack((x, y))
coords_tensor = torch.from_numpy(coords).float()
coords_flattened = coords_tensor.reshape(-1, coords_tensor.shape[-1])

# Data loader
dataset = TensorDataset(coords_flattened, gt_flattened)
loader = DataLoader(dataset, batch_size=w*h, shuffle=True, pin_memory=True)

# Model setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Running on: ", device)
print("Torch version: ", torch.__version__)
print("Torch CUDA version: ", torch.version.cuda)
print("CUDA available?: ", torch.cuda.is_available())
model = SineActivationMLP(input_dim=2, hidden_dim=128, output_dim=3)
total_params = sum(p.numel() for p in model.parameters())
dtype = next(model.parameters()).dtype
bPP = total_params*dtype.itemsize / (np.size(gt))
print(model)
model.to(device)

# Loss fn and optimizer
lossfn = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# scheduler
scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[100], gamma=.1)

# Output directory creation
parent_str = "./outputs"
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
        dir_str = parent_str + "/" + string + "__" + input_file
        Path(dir_str).mkdir(parents=True, exist_ok=True)
        break

if(torch.cuda.is_available()):
    constant_pixel_in = coords_flattened.to(device)
    constant_gt_pixel = gt_flattened.to(device)

# Training loop
max_epochs = 10000
loss_array = []
for epoch in range(1, max_epochs+1):
    model.train()

    if(not torch.cuda.is_available()):
        # Batch train
        for idx, (pixel_in, gt_pixel) in enumerate(loader):
            # Load data
            pixel_in = pixel_in.to(device)
            gt_pixel = gt_pixel.to(device)

            # Run model
            optimizer.zero_grad(set_to_none=True)
            outputs = model(pixel_in)

            # Loss and update
            loss = lossfn(outputs, gt_pixel)
            loss.backward()
            optimizer.step()

    if(torch.cuda.is_available()):
        optimizer.zero_grad(set_to_none=True)
        outputs = model(constant_pixel_in)
        loss = lossfn(outputs, constant_gt_pixel)
        loss.backward()
        optimizer.step()

    scheduler.step()
    loss_array.append(loss.item())
    print("Epoch: ", epoch, " Loss: ", loss_array[-1])

    # Output
    if(np.mod(epoch, 100) == 0):
        model.eval()

        # save model
        torch.save(model.state_dict(), dir_str + "/" + input_file + " weights.pth")

        # generate image from model
        with torch.no_grad():
            if(not torch.cuda.is_available()):
                im = model(coords_flattened)
            if(torch.cuda.is_available()):
                im = model(constant_pixel_in)
            imnp = im.detach().cpu().numpy()
        imnp = np.reshape(imnp, (h, w, 3))
        imnp = np.clip(((imnp+1)*127.5), 0, 255).astype(np.uint8)
        gt_scaled = np.clip(((gt+1)*127.5), 0, 255).astype(int)
        mse = np.mean((gt_scaled - imnp)**2)
        psnr = 10*np.log10((255**2)/mse)

        if torch.cuda.is_available():
            del im
            torch.cuda.empty_cache()

        # fig1 image comparison
        fig1, ax1 = plt.subplots(nrows=1, ncols=2, figsize=(10, 4))
        ax1[0].imshow(gt_scaled)
        ax1[1].imshow(imnp)
        fig1.suptitle(input_file + " Ground Truth vs Epoch " + format(epoch, ",")
                      + "\nLoss: " + format(loss_array[-1], ",.2e") + " Params: " + format(total_params, ",") + " " + str(dtype)
                      + "\nPSNR: " + format(psnr, ",.2f") + "dB BPP: " + format(bPP, ",.3f")) 
        filename = dir_str + "/" + input_file + "Epoch" + str(epoch) + ".png"
        plt.savefig(filename)
        plt.close(fig1)

        # fig2 loss graph
        fig2, ax2 = plt.subplots()
        ax2.plot(loss_array)
        ax2.set_yscale("log")
        ax2.set_title("Loss of " + input_file  + "\n Params: " + format(total_params, ","))
        ax2.set_xlabel("Epochs")
        ax2.set_ylabel("Loss")
        ax2.grid(True)
        ax2.set_xlim([0, epoch])
        ax2.set_ylim([0, loss_array[0]])
        fig2.savefig(dir_str + "/Loss.png")
        plt.close(fig2)