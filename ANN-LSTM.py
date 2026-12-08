# ANN-LSTM.py
import os
import re
import argparse
import torch
from torch.utils.data import Dataset, DataLoader, RandomSampler, SequentialSampler
import torch.nn.functional as F
import torch.nn as nn
import scipy.io
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime
import ipdb
from pesq import pesq
from pystoi import stoi


def parse_args():
    p = argparse.ArgumentParser(description="Train BLSTM speech enhancement network")
    p.add_argument("--domain", choices=["amb", "mic", "beam"], default="amb",
                   help="Signal domain to train on: ambisonics (amb), microphone (mic), "
                        "or beamformer output (beam).")
    p.add_argument("--ref_channel", type=int, default=0,
                   help="Index of the input channel used as the reference for mask "
                        "reconstruction. Must be in [0, INPUT_CHANNELS). For amb the "
                        "channels are SH coefficients (0 = W); for beam the channels "
                        "are Fibonacci-grid directions.")
    p.add_argument("--resume", type=str, default=None,
                   help="Path to a checkpoint .pt file to resume training from. "
                        "Restores model weights, optimizer state, epoch counter and "
                        "best validation loss. Domain/ref_channel must match the "
                        "ones the checkpoint was trained with.")
    p.add_argument("--epochs", type=int, default=20,
                   help="Number of epochs to run in this invocation (when resuming, "
                        "this many additional epochs on top of the checkpoint).")
    return p.parse_args()


args = parse_args()
if args.resume and not os.path.isfile(args.resume):
    raise FileNotFoundError(
        f"--resume checkpoint not found: {args.resume!r}. "
        f"Check the path (run from the project root) and that the file exists.")
DOMAIN = args.domain
REF_CHANNEL = args.ref_channel
print(f"Training domain: {DOMAIN}")
print(f"Reference channel: {REF_CHANNEL}")
print(torch.version.cuda)  # Should print the CUDA version
print(torch.backends.cudnn.enabled)  # Should be True if cuDNN is installed
writer = SummaryWriter()
print('device cude: ', torch.cuda.is_available())
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_device(device)

# Number of SH channels used by the network. For sh_order N, this is (N+1)^2.
# sh_order=1 -> 4, sh_order=2 -> 9, sh_order=3 -> 16, sh_order=4 -> 25.
SH_ORDER = 1
N_CHANNELS = (SH_ORDER+1)**2

# Beamformer grid: N_SPATIAL directions on a Fibonacci sphere.
N_SPATIAL = N_CHANNELS

if DOMAIN == "beam":
    from shroom.utils.grid_utils import from_fibonacci_grid
    from scipy.spatial.transform import Rotation
    grid = from_fibonacci_grid(N_SPATIAL, sh_type="complex")
    # Align beam 0 with the target look direction (az=0, el=0) -> +x axis.
    # The raw Fibonacci grid starts near the north pole; rotate it so the first
    # grid point coincides with the target direction set in generate_data.py.
    target_dir = np.array([[1.0, 0.0, 0.0]])
    rot, _ = Rotation.align_vectors(target_dir, grid.vecs[0:1])
    grid.rotate(rot)
    BEAM_MATRIX = torch.from_numpy(grid.Y(SH_ORDER)).to(torch.complex64).to(device)  # (N_SPATIAL, N_CHANNELS)
    INPUT_CHANNELS = N_SPATIAL
else:
    BEAM_MATRIX = None
    INPUT_CHANNELS = N_CHANNELS

if not (0 <= REF_CHANNEL < INPUT_CHANNELS):
    raise ValueError(
        f"--ref_channel={REF_CHANNEL} is out of range for domain={DOMAIN} "
        f"(must be in [0, {INPUT_CHANNELS}))."
    )

def sdr(estimate, reference, epsilon=1e-8):
    error = estimate - reference
    reference_pow = reference.pow(2).mean(axis=1)
    error_pow = error.pow(2).mean(axis=1)
    return 10 * torch.log10(reference_pow + epsilon) - 10 * torch.log10(error_pow + epsilon)

class SimDS(Dataset):
    def __init__(self, data_dir, data_type):
        self.data_type = data_type
        self.data_dir = os.path.join(data_dir, data_type)
        files_list = os.listdir(self.data_dir)
        self.ex_list = [file_name for file_name in files_list if 'ex_' in file_name]

    def __len__(self):
        return len(self.ex_list)

    def __getitem__(self, idx):
        try:
            file_path = os.path.join(self.data_dir, self.ex_list[idx])
            ex = scipy.io.loadmat(file_path)
        except:
            print(self.ex_list[idx])
            return self.__getitem__(idx + 1)

        # change to pt, pDirect and pTarget
        noisy_speech = ex['anmt'].transpose()
        clean_speech = ex['anmtTarget'].transpose()
        noise = noisy_speech - ex['anmtTarget'].transpose()

        # change the casting to to.float()
        noisy_speech = torch.from_numpy(noisy_speech).to(torch.complex64).to(device).requires_grad_(False)
        clean_speech = torch.from_numpy(clean_speech).to(torch.complex64).to(device).requires_grad_(False)
        noise = torch.from_numpy(noise).to(torch.complex64).to(device).requires_grad_(False)

        # Find the trim point on the W channel (ambisonic ch 0) BEFORE any domain
        # transform: W is omnidirectional and always contains source energy, whereas
        # a single beam direction can sit in a null of the source.
        if self.data_type == 'si_tr_s':
            max_length = 6
            # Threshold relative to the channel's own peak so it is robust to the
            # overall amplitude of the signal (ambisonic targets can sit at very
            # low absolute levels, e.g. peak ~1e-3). An absolute threshold would
            # match nothing for quiet files and crash on the empty .nonzero().
            w = clean_speech[0, :].abs()
            above = (w > 0.05 * w.max()).nonzero()
            first = above[0][0].item() if above.numel() > 0 else 0
            last = first + max_length * 16000

        # Domain transform: ambisonics -> beamformer outputs on a Fibonacci grid.
        # BEAM_MATRIX is (N_SPATIAL, N_CHANNELS); signals are (N_CHANNELS, T) here.
        if DOMAIN == "beam":
            noisy_speech = BEAM_MATRIX @ noisy_speech
            clean_speech = BEAM_MATRIX @ clean_speech
            noise = BEAM_MATRIX @ noise

        if self.data_type == 'si_tr_s':
            noisy_speech = noisy_speech[:, first:last]
            clean_speech = clean_speech[:, first:last]
            noise = noise[:, first:last]

        win = torch.hamming_window(window_length=512)
        clean_speech_tf = torch.stft(clean_speech, n_fft=512, hop_length=256, win_length=512, window=win, center=True, normalized=False, return_complex=True).transpose(0, 2)
        noisy_speech_tf = torch.stft(noisy_speech, n_fft=512, hop_length=256, win_length=512, window=win, center=True, normalized=False, return_complex=True).transpose(0, 2)
        noise_tf        = torch.stft(noise,        n_fft=512, hop_length=256, win_length=512, window=win, center=True, normalized=False, return_complex=True).transpose(0, 2)

        # this 3 lines remove negative frequencies from the representation, you dont have to change them.
        clean_speech_tf = clean_speech_tf[:,0:257,:]
        noisy_speech_tf = noisy_speech_tf[:,0:257,:]
        noise_tf = noise_tf[:,0:257,:]
        
        # normalization
        max_val = noisy_speech_tf.abs().max().item()
        clean_speech_tf = clean_speech_tf / max_val
        noisy_speech_tf = noisy_speech_tf / max_val
        noise_tf = noise_tf / max_val
        clean_speech = clean_speech / max_val
        noise = noise / max_val

        noisy_speech_tf = torch.cat((noisy_speech_tf.real, noisy_speech_tf.imag), 2)
        
        return noisy_speech_tf, clean_speech_tf[:, :, REF_CHANNEL], noise_tf[:, :, REF_CHANNEL], clean_speech[REF_CHANNEL, :].float(), noise[REF_CHANNEL, :].float()


class FT_JNF(nn.Module):
    def __init__(self, input_dim, hidden1_dim, hidden2_dim, output_dim):
        super().__init__()

        # FC Small model
        #self.ff1 = nn.Linear(input_dim, hidden1_dim)
        #self.ff2 = nn.Linear(hidden1_dim, hidden2_dim)
        #self.linear = nn.Linear(hidden2_dim, output_dim)


        #LSTM model
        self.LSTM1 = nn.LSTM(input_size=input_dim,hidden_size=hidden1_dim,num_layers=1,batch_first=True,bidirectional=True)
        self.LSTM2 = nn.LSTM(input_size=2*hidden1_dim,hidden_size=hidden2_dim,num_layers=1,batch_first=True,bidirectional=True)
        self.linear = nn.Linear(2*hidden2_dim,output_dim)

        self.hamming_window = torch.hamming_window(512, device=device)
        
        # Initialize weights
    
        # FC Small model
                #nn.init.xavier_uniform_(self.ff1.weight)
        #self.ff1.bias.data.fill_(0)
        #nn.init.xavier_uniform_(self.ff2.weight)
        #self.ff2.bias.data.fill_(0)
        #nn.init.xavier_uniform_(self.linear.weight)
        #self.linear.bias.data.fill_(0)
    
        # LSTM model
        for name, param in self.LSTM1.named_parameters():
            if 'weight_ih' in name:  # Input-hidden weights
                nn.init.xavier_uniform_(param.data)  # Xavier initialization
            elif 'weight_hh' in name:  # Hidden-hidden weights
                nn.init.orthogonal_(param.data)  # Orthogonal initialization
            elif 'bias' in name:
                param.data.fill_(0)  # Bias initialized to zero
        for name, param in self.LSTM2.named_parameters():
            if 'weight_ih' in name:  # Input-hidden weights
                nn.init.xavier_uniform_(param.data)  # Xavier initialization
            elif 'weight_hh' in name:  # Hidden-hidden weights
                nn.init.orthogonal_(param.data)  # Orthogonal initialization
            elif 'bias' in name:
                param.data.fill_(0)  # Bias initialized to zero
        nn.init.xavier_uniform_(self.linear.weight)
        self.linear.bias.data.fill_(0)


    def forward(self, x):

        # LSTM model
        x, hidden = self.LSTM1(x.view(x.shape[1],x.shape[2],x.shape[3])) #TxFx512 
        x, hidden = self.LSTM2(x.permute(1,0,2)) #FxTx256
        x = self.linear(x) #FxTx2
        x = x.permute(1,0,2) #TxFx2
   
        # FC Small model
        #x = x.view(-1, x.shape[-1])  # Flatten the input for the feed-forward network
        #x = F.relu(self.ff1(x))
        #x = F.relu(self.ff2(x))
        #x = self.linear(x)
        #x = x.view(-1, 257, 2)  # Reshape back to match the output dimensions
        
        return x


    def training_step(self, batch, batch_idx):
        #x, S, V, s, v, x_normalized = batch
        x, S, V, s, v = batch

        # Model prediction
        M = self(x)
        Ms = M[:, :, 0] + 1j * M[:, :, 1]
        # Mv = 1 - M[:, :, 0] - 1j * M[:, :, 1]
        # Reference channel for mask reconstruction (--ref_channel). Real/imag are
        # concatenated along the last dim, so imag of channel k sits at INPUT_CHANNELS + k.
        Y = x[0, :, :, REF_CHANNEL] + 1j * x[0, :, :, INPUT_CHANNELS + REF_CHANNEL]

        # Reconstruct signals
        S_hat = Ms * Y
        #V_hat = Mv * Y
        s_hat = torch.istft(S_hat.T, n_fft=512, hop_length=256, win_length=512,
                            window=self.hamming_window, center=True, normalized=False,
                            onesided=True, return_complex=False, length=s.shape[1])
        #v_hat = torch.istft(V_hat.T, n_fft=512, hop_length=256, win_length=512,
        #                    window=self.hamming_window, center=True, normalized=False,
        #                    onesided=True, return_complex=False, length=v.shape[1])


        # Compute losses
        # alpha = 10
        # loss_time = alpha * torch.norm(s_hat - s, p=1) + alpha * torch.norm(v_hat - v, p=1)
        # loss_freq = torch.norm((S.abs() - S_hat.abs()), p=1) + torch.norm(V.abs()-V_hat.abs(),p=1)
        # loss = loss_time + loss_freq
        loss = -sdr(s_hat.unsqueeze(0),s)
        return loss

torch.manual_seed(0)
data_dir = 'sim_dataset_mic/' if DOMAIN == 'mic' else 'sim_dataset_ambisonics/'
train_ds = SimDS(data_dir, 'si_tr_s')
val_ds = SimDS(data_dir, 'si_et_05')

generator = torch.Generator(device=device)
train_sampler = RandomSampler(train_ds, generator=generator)
val_sampler = RandomSampler(val_ds, generator=generator)

trainloader = DataLoader(train_ds, sampler=train_sampler, batch_size=1)
valloader = DataLoader(val_ds, batch_size=1, shuffle=False)
current_time = datetime.now()

net = FT_JNF(input_dim=2 * INPUT_CHANNELS, hidden1_dim=80, hidden2_dim=40, output_dim=2).to(device)
optimizer = torch.optim.Adam(net.parameters(), lr=0.001, weight_decay=1e-6)
prev_loss = float('inf')
start_epoch = 0

if args.resume:
    ckpt = torch.load(args.resume, map_location=device)

    # Make sure we're resuming the same configuration the checkpoint was trained
    # with. Newer checkpoints store domain/ref_channel directly; older ones don't,
    # so fall back to parsing them out of the filename (e.g. "ANN_LSTM,amb,ref0_...").
    ckpt_domain = ckpt.get('domain')
    ckpt_ref = ckpt.get('ref_channel')
    if ckpt_domain is None or ckpt_ref is None:
        base = os.path.basename(args.resume)
        m = re.search(r'ANN_LSTM,(amb|mic|beam),ref(\d+)', base)
        if m:
            ckpt_domain = ckpt_domain if ckpt_domain is not None else m.group(1)
            ckpt_ref = ckpt_ref if ckpt_ref is not None else int(m.group(2))

    if ckpt_domain is not None and ckpt_domain != DOMAIN:
        raise ValueError(
            f"Checkpoint domain {ckpt_domain!r} does not match --domain {DOMAIN!r}. "
            f"Resume with --domain {ckpt_domain}.")
    if ckpt_ref is not None and ckpt_ref != REF_CHANNEL:
        raise ValueError(
            f"Checkpoint ref_channel {ckpt_ref} does not match --ref_channel "
            f"{REF_CHANNEL}. Resume with --ref_channel {ckpt_ref}.")
    if ckpt_domain is None or ckpt_ref is None:
        print("Warning: could not determine domain/ref_channel from the checkpoint "
              "or its filename; skipping the match check. Make sure --domain and "
              "--ref_channel are correct.")

    net.load_state_dict(ckpt['model_state_dict'])
    optimizer.load_state_dict(ckpt['optimizer_state_dict'])
    start_epoch = ckpt['epoch'] + 1
    prev_loss = ckpt['loss']
    print(f"Resumed from {args.resume}: starting at epoch {start_epoch + 1}, "
          f"best val loss so far {prev_loss:.4f}")

total_params = sum(p.numel() for p in net.parameters())
print(f"Number of parameters: {total_params}")


max_files_to_process = 600  # Limit for both training and validation

for epoch in range(start_epoch, start_epoch + args.epochs):
    net.train()
    train_loss = 0.0

    # Training Loop
    for i, data in enumerate(trainloader, 0):
        if i >= max_files_to_process:  # Limit to 100 files
            break
            
        #with torch.no_grad():
        #    norms=data[0].abs().max(dim=-1,keepdim=True)[0]
        #    x_normalized = data[0] / (norms + 1e-12)         # avoid division by zero
        #    freq_index = torch.linspace(0, 1, steps=257).float()  # shape: [257]
        #    freq_index = freq_index.view(1, 1, 257, 1)  # shape: [1, 1, 257, 1]
        #    freq_index = freq_index.expand(x_normalized.shape[0], x_normalized.shape[1], 257, 1)  # [1, 544, 257, 1]
        #    x_normalized = torch.cat((x_normalized, freq_index,norms), dim=-1)  # [1, 544, 257, 19]
        #    data.append(spikegen.rate(x_normalized, snn_net.num_steps))
        
        optimizer.zero_grad()
        loss = net.training_step(data, i)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

        if i % 100 == 99: # print every 100 iterations
            print('epoch: %d, iteration: %d, loss: %.3f' % (epoch + 1, i + 1, train_loss / i))

    writer.add_scalar("Loss", train_loss / i, epoch)

    train_loss = 0.0
    val_loss = 0.0

    # Validation Loop
    net.eval()
    with torch.no_grad():
        for i, data in enumerate(valloader, 0):
            #norms=data[0].abs().max(dim=-1,keepdim=True)[0]
            #x_normalized = data[0] / (norms + 1e-12)         # avoid division by zero
            #freq_index = torch.linspace(0, 1, steps=257).float()  # shape: [257]
            #freq_index = freq_index.view(1, 1, 257, 1)  # shape: [1, 1, 257, 1]
            #freq_index = freq_index.expand(x_normalized.shape[0], x_normalized.shape[1], 257, 1)  # [1, 544, 257, 1]
            #x_normalized = torch.cat((x_normalized, freq_index,norms), dim=-1)  # [1, 544, 257, 19]
            #data.append(spikegen.rate(x_normalized, snn_net.num_steps))
            loss = net.training_step(data, i)
            val_loss += loss.item()

        writer.add_scalar("val_loss", val_loss / i, epoch)

        if val_loss / i < prev_loss:
            prev_loss = val_loss / i
            save_dir = os.path.join('checkpoints', DOMAIN)
            os.makedirs(save_dir, exist_ok=True)
            filename = os.path.join(
                save_dir,
                'ANN_LSTM,{domain},ref{ref}_{date:%Y-%m-%d_%H-%M-%S}.pt'.format(
                    domain=DOMAIN, ref=REF_CHANNEL, date=current_time))
            torch.save({
                'epoch': epoch,
                'domain': DOMAIN,
                'ref_channel': REF_CHANNEL,
                'model_state_dict': net.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': val_loss / i}, filename)
            print(f'Model saved as {filename}')
        print(f"Epoch {epoch + 1}: Training Loss = {train_loss / i:.4f}, Validation Loss = {val_loss / i:.4f}")

print('Finished Training')
writer.close()
