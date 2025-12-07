import os
import pandas as pd
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import torchaudio

# FIX: Ép dùng soundfile
try: torchaudio.set_audio_backend('soundfile')
except: pass

class AudioVisualDataset(Dataset):
    def __init__(self, annotations_file, audio_dir, img_dir, num_tokens=64, frame_size=160):
        super(AudioVisualDataset, self).__init__()
        self.annos = pd.read_csv(annotations_file)
        self.audio_dir = audio_dir
        self.img_dir = img_dir
        self.num_tokens = num_tokens
        self.frame_size = frame_size
        self.transforms = T.Compose([T.ToTensor(), T.ConvertImageDtype(torch.float32), T.Resize(frame_size), T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
        self.number_of_target_frames = num_tokens

    def __len__(self): return len(self.annos)

    def __getitem__(self, idx):
        clip_name = str(self.annos.iloc[idx, 0])
        audio_path = os.path.join(self.audio_dir, clip_name + '.wav')
        
        # Handle audio
        try:
            waveform, sample_rate = torchaudio.load(audio_path)
            waveform = waveform[0]
            clip_duration = len(waveform) / sample_rate
            new_sample_rate = int(321.893491124260 * self.num_tokens / (clip_duration if clip_duration > 0 else 1))
            if new_sample_rate <= 0: new_sample_rate = 16000
            waveform = torchaudio.functional.resample(waveform, sample_rate, new_sample_rate)
        except:
            waveform = torch.zeros(int(321.89 * self.num_tokens))
        mono_waveform = waveform.unsqueeze(0).type(torch.float32)

        # Handle face
        file_path = os.path.join(self.img_dir, clip_name)
        face_frames = []
        if os.path.exists(file_path):
            frame_names = [i for i in os.listdir(file_path) if i.endswith('.jpg')]
            if len(frame_names) > 0:
                target_frames = np.linspace(0, len(frame_names) - 1, num=self.number_of_target_frames)
                target_frames = np.around(target_frames).astype(int)
                for i in target_frames:
                    try:
                        img = np.asarray(Image.open(os.path.join(file_path, frame_names[i]))) / 255.0
                        if len(img.shape) == 2: img = np.stack((img,)*3, axis=-1)
                        face_frames.append(self.transforms(img))
                    except: pass
        if len(face_frames) == 0:
            face_frames = [torch.zeros(3, self.frame_size, self.frame_size) for _ in range(self.num_tokens)]
        elif len(face_frames) < self.num_tokens:
            while len(face_frames) < self.num_tokens: face_frames.append(face_frames[-1])
        face_frames = torch.stack(face_frames[:self.num_tokens], 0).type(torch.float32)

        # FIX: Handle Label
        raw_label = str(self.annos.iloc[idx, 1]).strip().lower()
        if raw_label in ['truth', 'truthful', '0', '0.0', 't']: label = 0
        elif raw_label in ['deception', 'lie', '1', '1.0', 'f', 'false']: label = 1
        else: label = 0 # Default safe
        return mono_waveform, face_frames, label

def af_collate_fn(batch):
    tensors, face_tensors, targets = [], [], []
    for waveform, face_frames, label in batch:
        tensors += [waveform]
        face_tensors += [face_frames]
        targets += [torch.tensor(label)]
    tensors = [item.t() for item in tensors]
    tensors = torch.nn.utils.rnn.pad_sequence(tensors, batch_first=True, padding_value=0.).permute(0, 2, 1)
    face_tensors = torch.stack(face_tensors)
    targets = torch.stack(targets)
    return tensors, face_tensors, targets
