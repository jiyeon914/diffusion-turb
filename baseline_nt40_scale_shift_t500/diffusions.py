import torch
import torch.nn.functional as F
from tqdm import tqdm
import logging
logging.basicConfig(format = "%(asctime)s - %(levelname)s: %(message)s", level = logging.INFO, datefmt = "%I:%M:%S")
import math
pi = math.pi

class beta_schedule:
    def __init__(self, timesteps = 1000, beta_start = 1e-4, beta_end = 0.02):
        self.timesteps = timesteps
        self.beta_start = beta_start
        self.beta_end = beta_end

    def cosine_beta_schedule(self, s = 0.008):
        """    cosine schedule as proposed in https://arxiv.org/abs/2102.09672    """
        steps = self.timesteps + 1
        t = torch.linspace(0, self.timesteps, steps)
        f = torch.cos((t/self.timesteps + s)/(1 + s)*pi*0.5)**2
        alpha_bar = f/f[0]
        betas = 1 - (alpha_bar[1:]/alpha_bar[:-1])
        return torch.clip(betas, self.beta_start, 0.9999)

    def linear_beta_schedule(self):
        return torch.linspace(self.beta_start, self.beta_end, self.timesteps)

    def quadratic_beta_schedule(self):
        return torch.linspace(self.beta_start**0.5, self.beta_end**0.5, self.timesteps)**2

    def sigmoid_beta_schedule(self):
        betas = torch.linspace(-6, 6, self.timesteps)
        return torch.sigmoid(betas)*(self.beta_end - self.beta_start) + self.beta_start

class Diffusion(beta_schedule):
    def __init__(self, img_size, timesteps, device = "cuda"):
        super().__init__(timesteps)
        self.img_size = img_size
        self.device = device

        self.betas = self.cosine_beta_schedule().to(device)
        self.alphas = 1. - self.betas
        self.alpha_bar = torch.cumprod(self.alphas, dim = 0)
        self.alpha_bar_prev = F.pad(self.alpha_bar[:-1], (1, 0), value = 1.)
        self.beta_tilde = (1. - self.alpha_bar_prev)/(1. - self.alpha_bar)*self.betas
#         self.loss_weight = self.betas**2/(2*self.beta_tilde*self.alphas*(1. - self.alpha_bar));
#         self.loss_weight[-10:] = 0.1
        # posterior_variance = betas * (1. - alpha_bar_prev) / (1. - alpha_bar)

    def q_sample(self, x0, t, noise = None):
        if noise is None: noise = torch.randn_like(x0)
        sqrt_alpha_bar_t = torch.sqrt(self.alpha_bar[t][:, None, None, None])
        sqrt_one_minus_alpha_bar_t = torch.sqrt(1. - self.alpha_bar[t][:, None, None, None])
        return sqrt_alpha_bar_t*x0 + sqrt_one_minus_alpha_bar_t*noise, noise

    def sample_timesteps(self, batch_size):
        # return torch.randint(low = 1, high = self.timesteps, size = (batch_size,))
        return torch.randint(low = 0, high = self.timesteps, size = (batch_size,))

    def p_sampling(self, model, n):
        logging.info(f"Sampling {n} new images from p(x_T)....")
        model.eval()
        with torch.no_grad():
            x = torch.randn([n,1,self.img_size,self.img_size]).to(self.device)
            for i in reversed(range(self.timesteps)):
                t = (torch.ones(n) * i).long().to(self.device)
                predicted_noise = model(x, t)

                betas = self.betas[t][:, None, None, None]
                alphas = self.alphas[t][:, None, None, None]
                alpha_bar = self.alpha_bar[t][:, None, None, None]
                one_minus_alpha_bar = 1. - alpha_bar
                alpha_bar_prev = self.alpha_bar_prev[t][:, None, None, None]

                x0_pred = 1/torch.sqrt(alpha_bar)*(x - torch.sqrt(one_minus_alpha_bar)*predicted_noise)
                x0_pred -= torch.mean(x0_pred, dim = (2,3),keepdim = True)
                x0_pred /= torch.std(x0_pred, dim = (2,3), correction = 0, keepdim = True)

                mean_coeff1 = 1/one_minus_alpha_bar*torch.sqrt(alphas)*(1 - alpha_bar_prev)
                mean_coeff2 = 1/one_minus_alpha_bar*torch.sqrt(alpha_bar_prev)*betas

                if i > 0:
                    noise = torch.randn_like(x)
                else:
                    noise = torch.zeros_like(x)
                x = mean_coeff1*x + mean_coeff2*x0_pred + torch.sqrt(betas)*noise
        model.train()
        x -= torch.mean(x, dim = (2,3),keepdim = True)
        x /= torch.std(x, dim = (2,3), correction = 0, keepdim= True)
        return x

class Conditional_Diffusion(Diffusion):
    def __init__(self, img_size, timesteps, sampling_timesteps = None, ddim_eta = 0., device = "cuda"):
        super().__init__(img_size, timesteps, device)
        self.sampling_timesteps = self.timesteps if sampling_timesteps is None else sampling_timesteps
        self.ddim_eta = ddim_eta

    def p_sampling(self, model, n, condition):
        logging.info(f"Sampling {n} new images from p(x_T)....")
        model.eval()
        with torch.no_grad():
            x = torch.randn([n,1,self.img_size,self.img_size]).to(self.device)
            for i in reversed(range(self.timesteps)):
                t = (torch.ones(n) * i).long().to(self.device)
                predicted_noise = model(x, t, condition)

                betas = self.betas[t][:, None, None, None]
                alphas = self.alphas[t][:, None, None, None]
                alpha_bar = self.alpha_bar[t][:, None, None, None]
                one_minus_alpha_bar = 1. - alpha_bar
                alpha_bar_prev = self.alpha_bar_prev[t][:, None, None, None]

                x0_pred = 1/torch.sqrt(alpha_bar)*(x - torch.sqrt(one_minus_alpha_bar)*predicted_noise)
                x0_pred -= torch.mean(x0_pred, dim = (2,3),keepdim = True)
                x0_pred /= torch.std(x0_pred, dim = (2,3), correction = 0, keepdim = True)

                mean_coeff1 = 1/one_minus_alpha_bar*torch.sqrt(alphas)*(1 - alpha_bar_prev)
                mean_coeff2 = 1/one_minus_alpha_bar*torch.sqrt(alpha_bar_prev)*betas

                if i > 0:
                    noise = torch.randn_like(x)
                else:
                    noise = torch.zeros_like(x)
                x = mean_coeff1*x + mean_coeff2*x0_pred + torch.sqrt(betas)*noise
        model.train()
        x -= torch.mean(x, dim = (2,3),keepdim = True)
        x /= torch.std(x, dim = (2,3), correction = 0, keepdim= True)
        return x

    @torch.inference_mode()
    def p_sample(self, model, x_t, t_index, n, sample_mode, condition):
        t = (torch.ones(n) * t_index).long().to(self.device)
        predicted_noise = model(x_t, t, condition)

        betas = self.betas[t][:, None, None, None]
        alphas = self.alphas[t][:, None, None, None]
        alpha_bar = self.alpha_bar[t][:, None, None, None]
        one_minus_alpha_bar = 1. - alpha_bar
        alpha_bar_prev = self.alpha_bar_prev[t][:, None, None, None]
        beta_tildes = self.beta_tilde[t][:, None, None, None]

        x0_pred = 1/torch.sqrt(alpha_bar)*(x_t - torch.sqrt(one_minus_alpha_bar)*predicted_noise)
        x0_pred -= torch.mean(x0_pred, dim = (2,3),keepdim = True)
        # x0_pred /= torch.std(x0_pred, dim = (2,3), correction = 0, keepdim = True)

        if sample_mode == 'xt_x0':
            mean_coeff1 = 1/one_minus_alpha_bar*torch.sqrt(alphas)*(1 - alpha_bar_prev)
            mean_coeff2 = 1/one_minus_alpha_bar*torch.sqrt(alpha_bar_prev)*betas
            mean = mean_coeff1*x_t + mean_coeff2*x0_pred
        elif sample_mode == 'x0_eps':
            noise_coeff = (1.0 - alpha_bar_prev)*torch.sqrt(alphas/one_minus_alpha_bar)
            mean = torch.sqrt(alpha_bar_prev)*x0_pred + noise_coeff*predicted_noise
        elif sample_mode == 'xt_eps':
            mean = 1/torch.sqrt(alphas)*(x_t - betas/torch.sqrt(one_minus_alpha_bar)*predicted_noise)
        else:
            raise NotImplementedError()

        if t_index > 0:
            noise = torch.randn_like(x_t)
            return mean + torch.sqrt(beta_tildes)*noise
        else:
            mean -= torch.mean(mean, dim = (2,3), keepdim = True)
            # mean /= torch.std(mean, dim = (2,3), correction = 0, keepdim=True)
            return mean

    @torch.inference_mode()
    def p_sample_loop(self, model, x_t, t_index, sample_mode, condition):
        n = x_t.shape[0]
        logging.info(f"Sampling {n} new images using {sample_mode} starting from t = {t_index}....")

        x = x_t.clone()
        loop = [x]
        for i in reversed(range(t_index)):
            x = self.p_sample(model, x, i, n, sample_mode, condition)
            loop.append(x)
        x_trajec = torch.cat([loop[i] for i in range(t_index + 1)], dim = 1)
        return x_trajec

    @torch.inference_mode()
    def p_sample_ddim(self, model, x_t, t_index, t_next, n, condition):
        t = (torch.ones(n) * t_index).long().to(self.device)
        t_m1 = (torch.ones(n) * t_next).long().to(self.device)
        predicted_noise = model(x_t, t, condition)

        alpha_bar = self.alpha_bar[t][:, None, None, None]
        one_minus_alpha_bar = 1. - alpha_bar
        alpha_bar_next = self.alpha_bar[t_m1][:, None, None, None]

        x0_pred = 1/torch.sqrt(alpha_bar)*(x_t - torch.sqrt(one_minus_alpha_bar)*predicted_noise)
        x0_pred -= torch.mean(x0_pred, dim = (2,3),keepdim = True)
        x0_pred /= torch.std(x0_pred, dim = (2,3), correction = 0, keepdim = True)

        eta = self.ddim_eta
        sigma = eta*((1 - alpha_bar/alpha_bar_next)*(1 - alpha_bar_next)/(1 - alpha_bar)).sqrt()
        c = (1 - alpha_bar_next - sigma**2).sqrt()

        mean = alpha_bar_next.sqrt()*x0_pred + c*predicted_noise
        if t_next < 0:
            return x0_pred
        else:
            noise = torch.randn_like(x_t)
            return mean + sigma*noise

    @torch.inference_mode()
    def p_sample_loop_ddim(self, model, x_t, t_index, condition):
        n = x_t.shape[0]
        ddim_sampling_steps = self.sampling_timesteps
        logging.info(f"Sampling {n} new images using DDIM with the number of steps tau = {ddim_sampling_steps}....")

        times = torch.linspace(-1, t_index-1, steps = ddim_sampling_steps+1) # [-1, 0, 1, 2, ..., T-1] when ddim_sampling_steps == T
        logging.info(f"Sampling time steps {times}")
        times = list(reversed(times.int().tolist()))
        time_pairs = list(zip(times[:-1], times[1:])) # [(T-1, T-2), (T-2, T-3), ..., (2, 1), (1, 0), (0, -1)]

        x = x_t.clone()
        loop = [x]
        for t, t_m1 in time_pairs:
            x = self.p_sample_ddim(model, x, t, t_m1, n, condition)
            loop.append(x)
        x_trajec = torch.cat([loop[i] for i in range(ddim_sampling_steps+1)], dim = 1)
        return x_trajec
