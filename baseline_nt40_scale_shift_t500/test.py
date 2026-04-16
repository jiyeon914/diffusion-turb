import sys
import os
import math
import logging
logging.basicConfig(format="%(asctime)s - %(levelname)s: %(message)s", level=logging.INFO, datefmt="%m/%d/%Y %H:%M:%S")

import torch
from torch import nn
from torch import optim
from torchinfo import summary
import numpy as np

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

def setup_logging(Filename, model_case):
    os.makedirs(os.path.join(Filename, "MODELS", model_case), exist_ok=True)
    os.makedirs(os.path.join(Filename, model_case), exist_ok=True)

def probability_density(var, num_bins):
    S, T, H, W = var.shape
    lrange = var.min(); rrange = var.max(); bin_size = (rrange - lrange)/num_bins

    var_pdf = np.zeros((S, T, num_bins), dtype=np.float64)
    for p in range(S):
        for q in range(T):
            var_pdf[p,q], edge = np.histogram(var[p,q], bins=num_bins, range=(lrange,rrange), density=True)
    middle = (edge[:-1] + 0.5*bin_size)
    return var_pdf, middle

def two_point_corr(w):
    S, T, H, W = w.shape

    fluc = w - np.mean(w, axis=(-2,-1), keepdims=True)
    Rx = np.zeros((S, T, W))
    Ry = np.zeros((S, T, H))
    for p in range(S):
        for q in range(T):
            for i in range(W):
                Rx[p,q,i] = np.mean(fluc[p,q]*np.roll(fluc[p,q], -i, axis=-1))/np.std(fluc[p,q])**2
            for j in range(H):
                Ry[p,q,j] = np.mean(fluc[p,q]*np.roll(fluc[p,q], -j, axis=-2))/np.std(fluc[p,q])**2
    return 0.5*(Rx + Ry)



def test(args):
    Filename = args.Filename; model_case = args.model_case; run_name = args.run_name
    setup_logging(Filename, model_case)
    device = args.device; data_res = args.data_res
    nt = args.lead_time; start = args.start; use_data = args.seq_length + nt + 1

    data_train, _, data_test, scaling_factor = read_data(args)
    num_train = data_train.shape[0]; num_test = data_test.shape[0]
    args.batch_size = num_test #10
    test_loader = get_batch(data_test, args, shuffle=False); print(len(test_loader))
    N = args.batch_size; M = len(test_loader); SL = args.seq_length + 1

    model = UNet(dim=64, channels=1, dim_mults=(1, 2, 4, 8), self_condition=True).to(device)
    print("UNet : ", sum(p.numel() for p in model.parameters() if p.requires_grad))
    Restore_Dir = os.path.join(args.Filename, "MODELS", args.model_case, f"{args.epochs}ckpt.pt")
    model.load_state_dict(torch.load(Restore_Dir))

    T = args.time_steps
    diffusion = Conditional_Diffusion(img_size=data_res, timesteps=T, device=device)
    sample_mode = "xt_eps"

    predict = torch.zeros((num_test,SL,data_res,data_res), dtype=torch.float64)
    for i, (X,Y) in enumerate(test_loader):
        cond_input = X.to(device); x0 = Y.to(device)

        logging.info(f"Prediction of test data t{i} input from p(x_T)")
        x_t = torch.randn_like(x0).to(device)
        pred_field = diffusion.p_sample_loop(model, x_t, t_index=T, sample_mode=sample_mode, condition=cond_input)[:,-1:,:,:]

        predict[:,i:i+1,:,:] = pred_field.to(device='cpu', dtype=torch.float64)
        logging.info(f"batch {i+1} done.")
    tar = data_test[:,nt:,0,:,:]#*scaling2
    # predict *= scaling2

    for num in range(1,num_test+1):
        if num != 1 and num != num_test: continue
        Filewrite = os.path.join(args.Filename, args.model_case, f"{args.run_name} {sample_mode} test{num}.plt")
        fvis = open(Filewrite, 'w')
        fvis.write('VARIABLES="x/pi","y/pi","x0_sampled","target"\n')
        for q in range(SL):
            fvis.write(f'Zone T="T=%.4lf" I={nx} J={ny}\n' %(dt*K*(q+start+nt)))
            for j in range(ny):
                for i in range(nx):
                    fvis.write('%lf %lf %lf %lf\n' \
                    %(trans[i]/pi,longi[j]/pi,predict[num-1,q,j,i],tar[num-1,q,j,i]))
        fvis.close()


    tar_mean = torch.mean(tar, dim=(2,3), keepdims=True)
    tar_fluc = tar - tar_mean
    tar_rms = torch.std(tar_fluc, dim=(2,3), correction=0)
    tar_skew = torch.mean(tar_fluc**3, dim=(2,3))/tar_rms**3
    tar_flat = torch.mean(tar_fluc**4, dim=(2,3))/tar_rms**4

    pred_mean = torch.mean(predict, dim=(2,3), keepdims=True)
    pred_fluc = predict - pred_mean
    pred_rms = torch.std(pred_fluc, dim=(2,3), correction=0)
    pred_skew = torch.mean(pred_fluc**3, dim=(2,3))/pred_rms**3
    pred_flat = torch.mean(pred_fluc**4, dim=(2,3))/pred_rms**4

    corr_coeff = torch.mean(tar_fluc*pred_fluc, dim=(2,3))/(tar_rms*pred_rms)
    error = predict - tar
    MSE = torch.mean(error**2, dim=(2,3))

    corr_coeff_avg = torch.mean(corr_coeff, dim=0)
    MSE_avg = torch.mean(MSE, dim=0)
    logging.info(f"Test result t0 input, CC={corr_coeff_avg[0]} MSE={MSE_avg[0]}")

    Filewrite = os.path.join(args.Filename, args.model_case, f"{args.run_name} {sample_mode} avg CC.plt")
    fw = open(Filewrite, 'w')
    fw.write('VARIABLES="t","Corr_Coef"\n')
    fw.write('ZONE T="correlation coefficient"\n')
    for q in range(SL):
        fw.write('%.2lf %.10lf\n'%(dt*K*(q+start+nt),corr_coeff_avg[q]))
    fw.close()

    Filewrite = os.path.join(args.Filename, args.model_case, f"{args.run_name} {sample_mode} avg MSE.plt")
    fw = open(Filewrite, 'w')
    fw.write('VARIABLES="t","MSE"\n')
    fw.write('ZONE T="Mean Square Error"\n')
    for q in range(SL):
        fw.write('%.2lf %.10lf\n'%(dt*K*(q+start+nt),MSE_avg[q]))
    fw.close()


    ### sampling 된 fields의 통계 분석 - enstrophy spectrum
    tark = torch.fft.rfft2(tar, dim=(2,3), norm='forward')
    predk = torch.fft.rfft2(predict, dim=(2,3), norm='forward')

    tar_ens_2D = pi*torch.reshape(k_round, [1,1,ny,nx//2+1])*torch.abs(tark)**2
    pred_ens_2D = pi*torch.reshape(k_round, [1,1,ny,nx//2+1])*torch.abs(predk)**2

    tar_ens_spectrum = torch.zeros([num_test,SL,k_max+1], dtype=torch.float64)
    pred_ens_spectrum = torch.zeros([num_test,SL,k_max+1], dtype=torch.float64)
    for i in k_index:
        tar_ens_spectrum[:,:,i] = torch.sum(tar_ens_2D[:,:,k_round == i], dim=-1)
        pred_ens_spectrum[:,:,i] = torch.sum(pred_ens_2D[:,:,k_round == i], dim=-1)
    tar_ens_spectrum_avg = torch.mean(tar_ens_spectrum, dim=0)
    pred_ens_spectrum_avg = torch.mean(pred_ens_spectrum, dim=0)

    Filewrite = os.path.join(args.Filename, args.model_case, f"{args.run_name} {sample_mode} enstrophy spectrum.plt")
    fE = open(Filewrite, 'w')
    fE.write('VARIABLES="k","DNS","pred"\n')
    for q in range(SL):
        fE.write('ZONE T="T=%.4lf"\n' %(dt*K*(q+start+nt)))
        for i in range(nx//2+1):
            fE.write('%d %.12lf %.12lf\n' %(k_index[i],tar_ens_spectrum_avg[q,i],pred_ens_spectrum_avg[q,i]))
    fE.close()


    tar_phase = torch.atan2(torch.imag(tark),torch.real(tark)); pred_phase = torch.atan2(torch.imag(predk),torch.real(predk))
    phase_diff = tar_phase - pred_phase
    phase_diff_abs = torch.where(torch.abs(phase_diff) >= pi, 2*pi-torch.abs(phase_diff), torch.abs(phase_diff));

    phase_err = torch.zeros([num_test,SL,k_max+1], dtype=torch.float64)
    for i in k_index:
        phase_err[:,:,i] = torch.sum(phase_diff_abs[:,:,k_round == i], dim=-1)/k_count[i]
    avg_phase_err = torch.mean(phase_err, dim=(0,1))

    Filewrite = os.path.join(args.Filename, args.model_case, f"{args.run_name} {sample_mode} avg phase err abs.plt")
    fw = open(Filewrite, 'w')
    fw.write('VARIABLES="k","phi err"\n')
    fw.write(f'ZONE T="nt{nt}"\n')
    for i in range(k_max+1):
        fw.write('%d %.10lf\n' %(k_index[i],avg_phase_err[i]))
    fw.close()


    target = np.asarray(tar); pred = np.asarray(predict)
    bins = 100
    pred_pdf, pred_middle = probability_density(pred, num_bins=bins)
    tar_pdf, tar_middle = probability_density(target, num_bins=bins)
    pred_pdf_avg, tar_pdf_avg = pred_pdf.mean(axis=0), tar_pdf.mean(axis=0)

    Filewrite = os.path.join(args.Filename, args.model_case, f"{args.run_name} {sample_mode} avg PDF.plt")
    with open(Filewrite, 'w') as fpdf:
        fpdf.write('VARIABLES="tar","tar dist","pred","pred dist"\n')
        for q in range(SL):
            fpdf.write(f'Zone T="T={(q+start+nt)*dt*K:.4f}"\n')
            for j in range(bins):
                fpdf.write(f'{tar_middle[j]} {tar_pdf_avg[q,j]} {pred_middle[j]} {pred_pdf_avg[q,j]}\n')
    logging.info(f'PDF done.')


    Rw_tar = two_point_corr(target); Rw_pred = two_point_corr(pred)
    Rw_tar_avg = Rw_tar.mean(axis=0); Rw_pred_avg = Rw_pred.mean(axis=0)
    Filewrite = os.path.join(args.Filename, args.model_case, f"{args.run_name} {sample_mode} avg two-point correlation.plt")
    with open(Filewrite, 'w') as fa:
        fa.write('VARIABLES="r/pi","Target","DDPM"\n')
        for q in range(SL):
            fa.write(f'ZONE T="T={(q+start+nt)*dt*K:.4f}"\n')
            for i in range(nx):
                fa.write(f'{trans[i]/pi} {Rw_tar_avg[q,i]} {Rw_pred_avg[q,i]}\n')
    logging.info(f'Two-point correlattion done.')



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

    args.model_case = f"20250402 nt{args.lead_time} scale shift T{args.time_steps}"
    args.run_name = f"20250403 nt{args.lead_time} scale shift T{args.time_steps}"
    test(args)

if __name__ == '__main__':
    launch()
