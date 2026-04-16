import sys
import os
import math
import logging
logging.basicConfig(format="%(asctime)s - %(levelname)s: %(message)s", level=logging.INFO, datefmt="%m/%d/%Y %H:%M:%S")

import torch
from torch import nn
from torch import optim
from torchinfo import summary

from data_loader import *
from modules import UNet
from diffusions import Diffusion, Conditional_Diffusion

pi = math.pi; exp = torch.exp; nu = 10**-3
nx = 128; ny = 128; mx = 3*nx//2; my = 3*ny//2; a = 0; b = 2*pi; L = b-a
dx = L/nx; dy = L/ny; T = 3*10**1; dt = 2.5*10**-3; n = int(T/dt); K = 20

trans = torch.linspace(a, b, nx+1, dtype=torch.float64)
longi = torch.linspace(a, b, ny+1, dtype=torch.float64)

kx = [(2*pi/L)*px for px in range(nx//2+1)]
kx = torch.unsqueeze(torch.DoubleTensor(kx), dim=0)
ky = [(2*pi/L)*py if py < ny/2 else (2*pi/L)*py-ny for py in range(ny)]
ky = torch.unsqueeze(torch.DoubleTensor(ky), dim=-1)

k_mag = kx**2+ky**2
k_round = torch.round(torch.sqrt(k_mag)).to(torch.int16); k_max = torch.max(k_round)
k_index, k_count = torch.unique(k_round, return_counts=True)



def setup_logging(Filename, run_name):
    os.makedirs(os.path.join(Filename, "MODELS", run_name), exist_ok=True)
    os.makedirs(os.path.join(Filename, run_name), exist_ok=True)

def train(args):
    Filename = args.Filename; run_name = args.run_name
    setup_logging(Filename, run_name)

    device = args.device; data_res = args.data_res; batch_size = args.batch_size
    nt = args.lead_time; start = args.start; use_data = args.seq_length + nt + 1
    data_train, _, data_test, scaling_factor = read_data(args)

    model = UNet(dim=64, channels=1, dim_mults=(1, 2, 4, 8), self_condition=True).to(device)
    summary(model, input_size=[(batch_size, model.channels, *((data_res,) * 2)), (batch_size,)])
    print("UNet : ", sum(p.numel() for p in model.parameters() if p.requires_grad))
    print(model)
    print(f'Allocated: {torch.cuda.memory_allocated()/1024**3} GB')
    print(f'Reserved: {torch.cuda.memory_reserved()/1024**3} GB')

    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    # scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    huber = nn.HuberLoss(reduction='none')

    T = args.time_steps
    diffusion = Conditional_Diffusion(img_size=data_res, timesteps=T, device=device)

    Filewrite1 = os.path.join(Filename, run_name, f"{run_name} training MSE.plt")
    fMSE = open(Filewrite1, 'w')
    fMSE.write('VARIABLES="epoch","Training MSE"\n')
    fMSE.write('Zone T="MSE"\n')
    fMSE.close()

    for epoch in range(1,args.epochs+1):
        train_dataloader = get_batch(data_train, args, shuffle=True); l = len(train_dataloader)
        logging.info(f"Starting epoch {epoch}:")
        logging.info(f"Number of batches {l}" if epoch == 1 else None)
        for iter, (X, Y) in enumerate(train_dataloader):
            optimizer.zero_grad()

            cond_input = X.to(device); x0 = Y.to(device)
            t = diffusion.sample_timesteps(x0.shape[0]).to(device)
            x_t, noise = diffusion.q_sample(x0, t)
            predicted_noise = model(x_t, t, cond_input)
            loss = huber(noise, predicted_noise)
            loss = torch.sum(torch.mean(loss, dim=(2,3)))

            loss.backward()
            optimizer.step()

            if iter % 200 == 0: logging.info(f"Iter {iter}, loss {loss.item()}")

            if epoch == 1 and iter == 0:
                fMSE = open(Filewrite1, 'a')
                fMSE.write('%d %.10f \n' %(epoch-1, loss.item()))
                fMSE.close()
        # scheduler.step()
        logging.info(f"End of epoch{epoch} loss {loss.item():.10f}")

        fMSE = open(Filewrite1, 'a')
        fMSE.write('%d %.10f\n' %(epoch, loss.item()))
        fMSE.close()

        if epoch % 25 == 0:
            torch.save(model.state_dict(), os.path.join(Filename, "MODELS", run_name, f"{epoch}ckpt.pt"))

            test_dataloader = get_batch(data_test[-1:,:,:,:,:], args, shuffle=False); sample_mode = "xt_eps"
            for it, (X, Y) in enumerate(test_dataloader):
                test_X = X.to(device); test_Y = Y.to(device)
                x_t = torch.randn_like(test_X)
                pred_field = diffusion.p_sample_loop(model, x_t, t_index=T, sample_mode=sample_mode, condition=test_X)[:,-1:,:,:]
                if it == 0:
                    pred = pred_field.to(device='cpu', dtype=torch.float64)
                else:
                    pred = torch.cat((pred,pred_field.to(device='cpu', dtype=torch.float64)), dim=0)

            Filewrite2 = os.path.join(Filename, run_name, f"{run_name} test50 prediction epoch={epoch}.plt")
            fvis = open(Filewrite2, 'w')
            fvis.write('VARIABLES="x/pi","y/pi","w"\n')
            for q in range(use_data-nt):
                fvis.write('ZONE T="T=%.4lf" I=%d J=%d\n' %(dt*K*(q+start+nt),data_res,data_res))
                for j in range(data_res):
                    for i in range(data_res):
                        fvis.write('%lf %lf %lf\n'%(trans[i]/pi,longi[j]/pi,pred[q,0,j,i]))
            fvis.close()

def launch():
    import argparse
    parser = argparse.ArgumentParser()
    args = parser.parse_args(args = [])
    args.Filename = '/data/jykim3994/2.diffusion'
    args.Data_Dir = '/data/jykim3994/00_Data/2D DHIT/resolution 128'
    args.data_res = 128
    args.seq_length = 100
    args.lead_time = 40
    args.start = 150
    args.epochs = 100
    args.batch_size = 32
    args.lr = 9e-5 #1e-4
    args.device = "cuda"
    args.time_steps = 500
    args.run_name = f"20250402 nt{args.lead_time} scale shift T{args.time_steps}"

    train(args)

if __name__ == '__main__':
    launch()
