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
        nn.init.uniform_(self.fc1.weight, a=-30, b=30)
        for layer in [self.fc2, self.fc3, self.fc4, self.fc5]:
            num_input = layer.weight.size(1)
            nn.init.uniform_(layer.weight, a=-np.sqrt(6 / num_input), b=np.sqrt(6 / num_input))
        
    def forward(self, x):
        # Apply sine mathematically to the layer outputs
        x = torch.sin(self.fc1(x))
        x = torch.sin(self.fc2(x))
        x = torch.sin(self.fc3(x))
        x = torch.sin(self.fc4(x))
        x = torch.sin(self.fc5(x))
        x = self.fc6(x)
        return x

# Model setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Running on: ", device)
print("Torch version: ", torch.__version__)
print("Torch CUDA version: ", torch.version.cuda)
print("CUDA available?: ", torch.cuda.is_available())
model = SineActivationMLP(input_dim=2, hidden_dim=256, output_dim=3)
total_params = sum(p.numel() for p in model.parameters())
print(model)
model.to(device)

# Loss fn and optimizer
lossfn = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Ground truth tensor setup
input_files = ["dog2.png", "dog5.png", "dog10.png"]
n_files = len(input_files)
gt_flattened_list = []
h, w = -1, -1
for file in input_files:
    with Image.open(file) as img:
        gt = np.asarray(img)
        h, w = gt.shape[0], gt.shape[1]
        gt_tensor = torch.from_numpy(gt).float()
        gt_flattened_list.append(gt_tensor.reshape(-1, gt_tensor.shape[-1]))

# Coordinate tensor setup
x, y = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
coords = np.dstack((x, y))
coords_tensor = torch.from_numpy(coords).float()
coords_flattened = coords_tensor.reshape(-1, coords_tensor.shape[-1])

# Data loader
dataset = TensorDataset(coords_flattened, *gt_flattened_list)
loader = DataLoader(dataset, batch_size=n_files*w*h, shuffle=True, pin_memory=True)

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
        dir_str = parent_str + "/" + string + "__" + input_files[0]
        Path(dir_str).mkdir(parents=True, exist_ok=True)
        break
if(torch.cuda.is_available()):
    constant_pixel_in = coords_flattened.to(device)
    constant_gt_pixels = [gt.to(device) for gt in gt_flattened_list]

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
            print("model on ",next(model.parameters()).device, " inputs on ", pixel_in.device)
            outputs = model(pixel_in)

            # Loss and update
            loss = lossfn(outputs, gt_pixel)
            loss.backward()
            optimizer.step()

    if(torch.cuda.is_available()):
        for img in constant_gt_pixels:
            optimizer.zero_grad(set_to_none=True)
            outputs = model(constant_pixel_in)
            loss = lossfn(outputs, img)
            loss.backward()
            optimizer.step()

    loss_array.append(loss.item())
    print("Epoch: ", epoch, " Loss: ", loss_array[-1])

    # Output
    if(np.mod(epoch, 1) == 0):
        model.eval()

        # save model
        torch.save(model.state_dict(), dir_str + "/" + input_files[0] + " weights.pth")

        # generate image from model
        with torch.no_grad():
            if(not torch.cuda.is_available()):
                im = model(coords_flattened)
            if(torch.cuda.is_available()):
                im = model(constant_pixel_in)
            imnp = im.detach().cpu().numpy().astype(int)
        imnp = np.reshape(imnp, (h, w, 3))

        if torch.cuda.is_available():
            del im
            torch.cuda.empty_cache()

        # fig1 image comparison
        for i in range(n_files):
            fig1, ax1 = plt.subplots(nrows=1, ncols=2, figsize=(10, 4))
            ax1[0].imshow(gt.astype(int))
            ax1[1].imshow(imnp)
            fig1.suptitle(input_files[0] + " Ground Truth vs Epoch " + format(epoch, ",") + "\nLoss: " + format(loss_array[-1], ",.2f") + " Params: " + format(total_params, ","))
            filename = dir_str + "/" + input_files[0] + "Epoch" + str(epoch) + ".png"
            plt.savefig(filename)
            plt.close(fig1)  

        # fig2 loss graph
        fig2, ax2 = plt.subplots()
        ax2.plot(loss_array)
        ax2.set_title("Loss of " + input_files[0]  + "\n Params: " + format(total_params, ","))
        ax2.set_xlabel("Epochs")
        ax2.set_ylabel("Loss")
        ax2.grid(True)
        ax2.set_xlim([0, epoch])
        ax2.set_ylim([0, loss_array[0]])
        fig2.savefig(dir_str + "/Loss.png")
        plt.close(fig2)