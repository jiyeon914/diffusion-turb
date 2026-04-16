import numpy as np
import h5py
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, Dataset, DataLoader
from einops import rearrange, reduce
import math
import logging
logging.basicConfig(format="%(asctime)s - %(levelname)s: %(message)s", level=logging.INFO, datefmt="%m/%d/%Y %H:%M:%S")

pi = math.pi; exp = torch.exp; nu = 10**-3
nx = 128; ny = 128; mx = 3*nx//2; my = 3*ny//2; a = 0; b = 2*pi; L = b-a
dx = L/nx; dy = L/ny; T = 3*10**1; dt = 2.5*10**-3; n = int(T/dt); K = 20

kx = [(2*pi/L)*px for px in range(nx//2+1)]
kx = torch.unsqueeze(torch.DoubleTensor(kx), dim=0)
ky = [(2*pi/L)*py if py < ny/2 else (2*pi/L)*py-ny for py in range(ny)]
ky = torch.unsqueeze(torch.DoubleTensor(ky), dim=-1)

k_mag = kx**2+ky**2
k_round = torch.round(torch.sqrt(k_mag)).to(torch.int16); k_max = torch.max(k_round)
k_index, k_count = torch.unique(k_round, return_counts=True)

def get_batch_superres_one_step_spectral(data, args, shuffle=True):
    nt = args.lead_time; start = args.start; use_data = args.seq_length + nt + 1
    # data_res = args.data_res; nx = ny = data_res; a = 0; b = 2*pi; L = b - a
    batch_size = args.batch_size; length = data.shape[0]

    data = data.to(torch.float32)
    # data /= torch.std(data, dim=(3,4), correction=0, keepdim=True)
    scale = args.scale; res_ratio = nx//(2*scale)
    input_field = data[:,:use_data-nt,:,:,:]
    input_field = spectral_cut_off(input_field, scale)
    input_field = rearrange(input_field, "s t c h w -> (t s) c h w")
    target = rearrange(data[:,nt:,:,:,:], "s t c h w -> (t s) c h w")
    data_cat = TensorDataset(input_field,target)
    dataloader = DataLoader(data_cat, batch_size=batch_size, shuffle=shuffle, num_workers=4)
    return dataloader

def get_batch_superres_one_step(data, args, shuffle=True):
    nt = args.lead_time; start = args.start; use_data = args.seq_length + nt + 1
    # data_res = args.data_res; nx = ny = data_res; a = 0; b = 2*pi; L = b - a
    batch_size = args.batch_size; length = data.shape[0]

    data = data.to(torch.float32)
    # data /= torch.std(data, dim=(3,4), correction=0, keepdim=True)
    scale = args.scale; res_ratio = nx//(2*scale)
    input_field = data[:,:use_data-nt,:,:,:]
    input_field = coarse_graining(input_field, scale)
    input_field = upsample_spatial_dims(input_field, res_ratio)
    input_field = rearrange(input_field, "s t c h w -> (t s) c h w")
    target = rearrange(data[:,nt:,:,:,:], "s t c h w -> (t s) c h w")
    data_cat = TensorDataset(input_field,target)
    dataloader = DataLoader(data_cat, batch_size=batch_size, shuffle=shuffle, num_workers=4)
    return dataloader

def get_batch_superres_two_step_spectral(data_low, data_high, args, shuffle=True):
    nt = args.lead_time; start = args.start; use_data = args.seq_length + nt + 1
    # data_res = args.data_res; nx = ny = data_res; a = 0; b = 2*pi; L = b - a
    batch_size = args.batch_size

    data_low = data_low.to(torch.float32); data_high = data_high.to(torch.float32)
    # data /= torch.std(data, dim=(3,4), correction=0, keepdim=True)
    scale = args.scale; res_ratio = nx//(2*scale)
    input_field = upsample_spectral(data_low, res_ratio)
    input_field = rearrange(input_field, "s t c h w -> (t s) c h w")
    target = rearrange(data_high[:,nt:,:,:,:], "s t c h w -> (t s) c h w")
    data_cat = TensorDataset(input_field,target)
    dataloader = DataLoader(data_cat, batch_size=batch_size, shuffle=shuffle, num_workers=4)
    return dataloader

def get_batch_superres_two_step(data_low, data_high, args, shuffle=True):
    nt = args.lead_time; start = args.start; use_data = args.seq_length + nt + 1
    # data_res = args.data_res; nx = ny = data_res; a = 0; b = 2*pi; L = b - a
    batch_size = args.batch_size

    data_low = data_low.to(torch.float32); data_high = data_high.to(torch.float32)
    # data /= torch.std(data, dim=(3,4), correction=0, keepdim=True)
    scale = args.scale; res_ratio = nx//(2*scale)
    input_field = upsample_spatial_dims(data_low, res_ratio)
    input_field = rearrange(input_field, "s t c h w -> (t s) c h w")
    target = rearrange(data_high[:,nt:,:,:,:], "s t c h w -> (t s) c h w")
    data_cat = TensorDataset(input_field,target)
    dataloader = DataLoader(data_cat, batch_size=batch_size, shuffle=shuffle, num_workers=4)
    return dataloader

def get_batch_superres_spectral(data, args, shuffle=True):
    nt = args.lead_time; start = args.start; use_data = args.seq_length + nt + 1
    # data_res = args.data_res; nx = ny = data_res; a = 0; b = 2*pi; L = b - a
    batch_size = args.batch_size; length = data.shape[0]

    data = data.to(torch.float32)
    # data /= torch.std(data, dim=(3,4), correction=0, keepdim=True)
    scale = args.scale; res_ratio = nx//(2*scale)
    input_field = spectral_cut_off(data, scale)
    input_field = rearrange(input_field, "s t c h w -> (t s) c h w")
    target = rearrange(data, "s t c h w -> (t s) c h w")
    data_cat = TensorDataset(input_field,target)
    dataloader = DataLoader(data_cat, batch_size=batch_size, shuffle=shuffle, num_workers=4)
    return dataloader

def get_batch_superres(data, args, shuffle=True):
    nt = args.lead_time; start = args.start; use_data = args.seq_length + nt + 1
    # data_res = args.data_res; nx = ny = data_res; a = 0; b = 2*pi; L = b - a
    batch_size = args.batch_size; length = data.shape[0]

    data = data.to(torch.float32)
    # data /= torch.std(data, dim=(3,4), correction=0, keepdim=True)
    scale = args.scale; res_ratio = nx//(2*scale)
    input_field = coarse_graining(data, scale)
    input_field = upsample_spatial_dims(input_field, res_ratio)
    input_field = rearrange(input_field, "s t c h w -> (t s) c h w")
    target = rearrange(data, "s t c h w -> (t s) c h w")
    data_cat = TensorDataset(input_field,target)
    dataloader = DataLoader(data_cat, batch_size=batch_size, shuffle=shuffle, num_workers=4)
    return dataloader

def upsample_spectral(data, resolution_ratio):
    # data shape: [simul., time, batch, H, W]
    S, T, B, H, W = data.shape
    padding = torch.zeros((S,T,B,H*resolution_ratio,W*resolution_ratio//2+1))

    datak = torch.fft.rfft2(data, dim=(-2,-1), norm='forward')
    s, t, b, h, w = datak.shape
    datak = torch.cat((datak, padding[:,:,:,h:,:w]), dim=-2)
    datak = torch.cat((datak, padding[:,:,:,:,w:]), dim=-1)
    return torch.fft.irfft2(datak, dim=(-2,-1),norm='forward')

def upsample_spatial_dims(data, resolution_ratio):
    # data shape: [simul., time, batch, H, W]
    S, T, B, H, W = data.shape
    # H와 W 차원만 upsample
    upsampled_data = F.interpolate(
        data.view(-1, 1, H, W),  # [simul*time*batch, 1, H, W]로 reshape
        scale_factor=resolution_ratio,
        mode='nearest'
    )
    # 원래 차원으로 복원
    upsampled_data = upsampled_data.view(S, T, B, H*resolution_ratio, W*resolution_ratio)
    return upsampled_data

def read_data_increase(args):
    nt = args.lead_time;  Data_Dir = args.Data_Dir; nx = ny = args.data_res
    start = args.start; use_data = args.seq_length + nt + 1
    num_train = 500; num_val = 100; num_test = 50

    data_train, data_val, data_test, scaling1 = read_data(args)

    scale = args.scale
    data_ratio = (nx//(2*scale))**2; increase_data = num_train*data_ratio
    train_increase = torch.zeros([increase_data,use_data,1,2*scale,2*scale], dtype=torch.float64)
    train_increase[:num_train,:,:,:,:] = coarse_graining(data_train, scale)
    del data_train
    for i in range(1,data_ratio):
        if i < 32:
            train_temp = np.zeros([num_train,use_data,ny,nx,1], dtype=np.float64)
            for num in range(num_train):
                ReadTraining = Data_Dir + '/Training data/Training%d 2D HIT n=%d T=%d dt=%.4lf K=%d data.h5' %(i*num_train+num+1,nx,T,dt,K)
                with h5py.File(ReadTraining, 'r') as fr:
                    train_temp[num,:,:,:,:] = fr['w'][start:start+use_data,:,:,:]
            train_temp = torch.from_numpy(train_temp)
            train_temp = train_temp.transpose(2,3).transpose(2,4)
            train_temp /= scaling1
            train_increase[i*num_train:(i+1)*num_train,:,:,:,:] = coarse_graining(train_temp, scale)
        else:
            train_temp = np.zeros([num_train,use_data,1,2*scale,2*scale], dtype=np.float64)
            for num in range(num_train):
                ReadTraining = Data_Dir + '/Training data/Training%d 2D HIT n=%d T=%d dt=%.4lf K=%d data.h5' %(i*num_train+num+1,nx,T,dt,K)
                with h5py.File(ReadTraining, 'r') as fr:
                    train_temp[num,:,:,:,:] = fr['w'][start:start+use_data,:,:,:]
            train_increase[i*num_train:(i+1)*num_train,:,:,:,:] = torch.from_numpy(train_temp)
    del train_temp
    logging.info(f"Total number of increased training simulations is {train_increase.shape[0]}")
    data_val = coarse_graining(data_val, scale)
    data_test = coarse_graining(data_test, scale)

    training_rms = torch.std(train_increase[:,0,:,:,:], dim=(2,3), correction=0)
    scaling2 = torch.mean(training_rms[:,0])
    train_increase /= scaling2; data_val /= scaling2; data_test /= scaling2
    return train_increase, data_val, data_test, scaling1, scaling2

def read_data_coarse(args):
    nt = args.lead_time;  Data_Dir = args.Data_Dir; nx = ny = args.data_res
    start = args.start; use_data = args.seq_length + nt + 1
    num_train = 500; num_val = 100; num_test = 50

    data_train, data_val, data_test, scaling1 = read_data(args)

    scale = args.scale
    data_train = coarse_graining(data_train, scale)
    data_val = coarse_graining(data_val, scale)
    data_test = coarse_graining(data_test, scale)

    training_rms = torch.std(data_train[:,0,:,:,:], dim=(2,3), correction=0)
    scaling2 = torch.mean(training_rms[:,0])
    data_train /= scaling2; data_val /= scaling2; data_test /= scaling2
    return data_train, data_val, data_test, scaling1, scaling2

def coarse_graining(data, scale):
    k_int = k_round.view(1,1,1,k_round.shape[0],k_round.shape[1])
    datak = torch.fft.rfft2(data, dim=(-2,-1), norm='forward')

    datak = torch.where(k_int<=scale, datak, 0)
    datak = torch.cat((datak[:,:,:,:scale,:],datak[:,:,:,-scale:,:]), axis=-2)
    datak = datak[:,:,:,:,:scale+1]
    return torch.fft.irfft2(datak, dim=(-2,-1),norm='forward')

def read_data_wave(args):
    nt = args.lead_time;  Data_Dir = args.Data_Dir; nx = ny = args.data_res
    start = args.start; use_data = args.seq_length + nt + 1
    num_train = 500; num_val = 100; num_test = 50

    data_train, data_val, data_test, scaling1 = read_data(args)

    scale = args.scale
    data_train = spectral_cut_off(data_train, scale)
    data_val = spectral_cut_off(data_val, scale)
    data_test = spectral_cut_off(data_test, scale)

    training_rms = torch.std(data_train[:,0,:,:,:], dim=(2,3), correction=0)
    scaling2 = torch.mean(training_rms[:,0])
    data_train /= scaling2; data_val /= scaling2; data_test /= scaling2
    return data_train, data_val, data_test, scaling1, scaling2

def spectral_cut_off(data, scale):
    k_int = k_round.view(1,1,1,k_round.shape[0],k_round.shape[1])
    datak = torch.fft.rfft2(data, dim=(-2,-1), norm='forward')
    datak = torch.where(k_int<=scale, datak, 0)
    return torch.fft.irfft2(datak, dim=(-2,-1),norm='forward')

def spectral_cut_off_square(data, scale):
    k_int = k_round.view(1,1,1,k_round.shape[0],k_round.shape[1])
    datak = torch.fft.rfft2(data, dim=(-2,-1), norm='forward')
    datak[:,:,:,scale:-scale,:] = 0
    datak[:,:,:,:,scale+1:] = 0
    datak = torch.where(k_int<=scale, datak, 0)
    return torch.fft.irfft2(datak, dim=(-2,-1),norm='forward')

def read_data_scaled(args):
    nt = args.lead_time;  Data_Dir = args.Data_Dir; nx = ny = args.data_res
    start = args.start; use_data = args.seq_length + nt + 1
    num_train = 500; num_val = 100; num_test = 50

    data_train, data_val, data_test, scaling1 = read_data(args)

    scale = args.scale
    data_train = scale_decomposition(data_train, scale)
    data_val = scale_decomposition(data_val, scale)
    data_test = scale_decomposition(data_test, scale)

    training_rms = torch.std(data_train[:,0,:,:,:], dim=(2,3), correction=0)
    scaling2 = torch.mean(training_rms[:,0])
    data_train /= scaling2; data_val /= scaling2; data_test /= scaling2
    return data_train, data_val, data_test, scaling1, scaling2

def scale_decomposition(data, scale):
    k_int = k_round.view(1,1,1,k_round.shape[0],k_round.shape[1])
    datak = torch.fft.rfft2(data, dim=(-2,-1), norm='forward')
    if scale == 'large':
        data_largek = torch.where(k_int<=4, datak, 0)
        return torch.fft.irfft2(data_largek, dim=(-2,-1),norm='forward')
    elif scale == 'intermed':
        data_intermedk = torch.where(k_int>4, datak, 0)
        data_intermedk = torch.where(k_int<=20, data_intermedk, 0)
        return torch.fft.irfft2(data_intermedk, dim=(-2,-1),norm='forward')
    elif scale == 'small':
        data_smallk = torch.where(k_int>20, datak, 0)
        return torch.fft.irfft2(data_smallk, dim=(-2,-1),norm='forward')
    else:
        raise NotImplementedError()

def get_batch(data, args, shuffle=True):
    nt = args.lead_time; start = args.start; use_data = args.seq_length + nt + 1
    # data_res = args.data_res; nx = ny = data_res; a = 0; b = 2*pi; L = b - a
    batch_size = args.batch_size; length = data.shape[0]

    data = data.to(torch.float32)
    # data /= torch.std(data, dim=(3,4), correction=0, keepdim=True)
    input_field = rearrange(data[:,:use_data-nt,:,:,:], "s t c h w -> (t s) c h w")
    target = rearrange(data[:,nt:,:,:,:], "s t c h w -> (t s) c h w")
    data_cat = TensorDataset(input_field,target)
    dataloader = DataLoader(data_cat, batch_size=batch_size, shuffle=shuffle, num_workers=4)
    return dataloader

def read_data(args):
    nt = args.lead_time;  Data_Dir = args.Data_Dir; nx = ny = args.data_res
    start = args.start; use_data = args.seq_length + nt + 1
    num_train = 500; num_val = 100; num_test = 50

    ### Read training data ###
    data_train = np.zeros([num_train,use_data,ny,nx,1], dtype=np.float64)
    for num in range(num_train):
        ReadTraining = Data_Dir + '/Training data/Training%d 2D HIT n=%d T=%d dt=%.4lf K=%d data.h5' %(num+1,nx,T,dt,K)
        fr = h5py.File(ReadTraining, 'r')
        data_train[num,:,:,:,:] = fr['w'][start:start+use_data,:,:,:]
        fr.close()
    data_train = torch.from_numpy(data_train)
    data_train = data_train.transpose(2,3).transpose(2,4)

    ### Read validation data ###
    data_val = np.zeros([num_val,use_data,ny,nx,1], dtype=np.float64)
    for num in range(num_val):
        ReadValidation = Data_Dir + '/Validation data/Validation%d 2D HIT n=%d T=%d dt=%.4lf K=%d data.h5' %(num+1,nx,T,dt,K)
        fr = h5py.File(ReadValidation, 'r')
        data_val[num,:,:,:,:] = fr['w'][start:start+use_data,:,:,:]
        fr.close()
    data_val = torch.from_numpy(data_val)
    data_val = data_val.transpose(2,3).transpose(2,4)

    ### Read test data ###
    data_test = np.zeros([num_test,use_data,ny,nx,1], dtype=np.float64)
    for num in range(num_test):
        ReadTest = Data_Dir + '/Test data/Test%d 2D HIT n=%d T=%d dt=%.4lf K=%d data.h5' %(num+1,nx,T,dt,K)
        fr = h5py.File(ReadTest, 'r')
        data_test[num,:,:,:,:] = fr['w'][start:start+use_data,:,:,:]
        fr.close()
    data_test = torch.from_numpy(data_test)
    data_test = data_test.transpose(2,3).transpose(2,4)

    training_rms = torch.std(data_train[:,0,:,:,:], dim=(2,3), correction=0)
    scaling_factor = torch.mean(training_rms[:,0])

    data_train /= scaling_factor; data_val /= scaling_factor; data_test /= scaling_factor
    return data_train, data_val, data_test, scaling_factor

def read_data_res128(args):
    num_train = 500; num_val = 100; num_test = 50
    Data_Dir = args.Data_Dir; nx = ny = args.data_res

    ### Read training data ###
    ReadTrain = Data_Dir + '/2D_DHIT_TRAINING.h5'
    fr = h5py.File(ReadTrain, 'r')
    data_train = np.zeros([num_train,ny,nx,1], dtype = np.float64)
    for t in range(num_train):
        vol = f"Simul{t} Vol_000"
        data_train[t,:] = fr[vol][:]
    fr.close()
    data_train = torch.from_numpy(data_train)
    data_train = data_train.transpose(1,2).transpose(1,3)

    # ### Read validation data ###
    ReadVal = Data_Dir + '/2D_DHIT_VALIDATION.h5'
    fr = h5py.File(ReadVal, 'r')
    data_val = np.zeros([num_val,ny,nx,1], dtype = np.float64)
    for t in range(num_val):
        vol = f"Simul{t} Vol_000"
        data_val[t,:] = fr[vol][:]
    fr.close()
    data_val = torch.from_numpy(data_val)
    data_val = data_val.transpose(1,2).transpose(1,3)

    # ### Read test data ###
    ReadTest = Data_Dir + '/2D_DHIT_TEST.h5'
    fr = h5py.File(ReadTest, 'r')
    data_test = np.zeros([num_test,ny,nx,1], dtype = np.float64)
    for t in range(num_test):
        vol = f"Simul{t} Vol_000"
        data_test[t,:] = fr[vol][:]
    fr.close()
    data_test = torch.from_numpy(data_test)
    data_test = data_test.transpose(1,2).transpose(1,3)

    scaling_factor = torch.std(data_train, dim = None, correction = 0)
    data_train /= scaling_factor
    data_val /= scaling_factor
    data_test /= scaling_factor
    return data_train, data_val, data_test, scaling_factor

def get_vel(vol, args):
    data_res = args.data_res; nx = ny = data_res; a = 0; b = 2*pi; L = b - a

    kx = [(2*pi/L)*px for px in range(nx//2+1)]
    kx = torch.unsqueeze(torch.DoubleTensor(kx), dim = 0)
    ky = [(2*pi/L)*py if py < ny/2 else (2*pi/L)*py-ny for py in range(ny)]
    ky = torch.unsqueeze(torch.DoubleTensor(ky), dim = -1)
    k_mag = kx**2 + ky**2
    k_cal = torch.reshape(k_mag, [1,1,ny,nx//2+1])

    psik = torch.zeros([vol.shape[0],1,ny,nx//2+1], dtype = torch.complex128)
    volk = torch.fft.rfft2(vol, dim = (2,3))/(nx*ny)

    psik[:,:,0:,1:] = volk[:,:,0:,1:]/k_cal[:,:,0:,1:]
    psik[:,:,1:,0:1] = volk[:,:,1:,0:1]/k_cal[:,:,1:,0:1]

    psi_xk = 1J*kx*psik; psi_yk = 1J*ky*psik
    psi_x = torch.fft.irfft2(psi_xk, dim = (2,3))*(nx*ny); psi_y = torch.fft.irfft2(psi_yk, dim = (2,3))*(nx*ny)
    return psi_y, -psi_x
