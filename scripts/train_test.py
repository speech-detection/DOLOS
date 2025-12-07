import argparse
import os
import numpy as np
import time
import ast
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from dataloader.audio_visual_dataset import AudioVisualDataset, af_collate_fn
from models.audio_model import W2V2_Model
from models.fusion_model import Fusion
from sklearn.metrics import classification_report, accuracy_score, f1_score, roc_curve, auc
from models.visual_model import ViT_model

def parse_options():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=str, default="cuda:0")
    parser.add_argument('--device_ID', type=str, default="cuda:0")
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--when', type=int, default=15)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--num_epochs', type=int, default=20)
    parser.add_argument('--seed', type=int, default=1111)
    parser.add_argument('--multi', action='store_true')
    parser.add_argument('--num_encoders', type=int, default=4)
    parser.add_argument('--adapter', action='store_true')
    parser.add_argument('--adapter_type', type=str, default='efficient_conv')
    parser.add_argument('--data_root', type=str, default='/home/nithish/WILTY/data/')
    parser.add_argument('--audio_path', type=str, default='/home/nithish/WILTY/data/audio_files/')
    parser.add_argument('--visual_path', type=str, default='/home/nithish/WILTY/data/face_frames/')
    parser.add_argument('--log', type=str, default="logs")
    parser.add_argument('--protocols', type=str, default="[['train_fold3.csv', 'test_fold3.csv']]")
    parser.add_argument('--full_annotation', type=str, default='/DOLOS/data/protocols/WILTY_binary.csv')
    parser.add_argument('--model_name', type=str, default='DOLOS_')
    parser.add_argument('--model_to_train', type=str, default='fusion')
    parser.add_argument('--fusion_type', type=str, default='cross2')

    opts = parser.parse_args()
    try:
        if isinstance(opts.protocols, str):
            opts.protocols = ast.literal_eval(opts.protocols)
    except: pass
    torch.manual_seed(opts.seed)
    opts.device = torch.device(opts.device_ID)
    if opts.adapter:
        opts.model_name = opts.model_name + opts.model_to_train + "_Encoders_" + str(opts.num_encoders) + "_Adapter_" + str(opts.adapter) + "_type_" + str(opts.adapter_type)
    else:
        opts.model_name = opts.model_name + opts.model_to_train + "_Encoders_" + str(opts.num_encoders) + "_Adapter_" + str(opts.adapter)
    if not os.path.exists(opts.log): os.makedirs(opts.log)
    return opts

def train_one_epoch(args, train_data_loader, model, optimizer, loss_fn, loss_audio, loss_vision, loss_multi):
    epoch_loss, epoch_predictions, epoch_labels = [], [], []
    model.train()
    # Logic tối giản để tránh lỗi indent
    for i, (waves, faces, labels) in enumerate(train_data_loader):
        waves = waves.squeeze(1).to(args.device)
        faces = faces.to(args.device) if args.model_to_train != 'audio' else None
        labels = labels.to(args.device)
        
        optimizer.zero_grad()
        if args.model_to_train == "audio":
            preds = model(waves)
        elif args.model_to_train == "vision":
            preds = model(faces)
        else:
            preds, a_preds, v_preds = model(waves, faces)
            
        _loss = loss_fn(preds, labels)
        if args.multi and args.model_to_train == "fusion":
            _loss += loss_audio(a_preds, labels) + loss_vision(v_preds, labels)
            
        epoch_loss.append(_loss.item())
        _loss.backward()
        optimizer.step()
        epoch_predictions.append(torch.argmax(preds, dim=1))
        epoch_labels.append(labels)
        
        if i % 10 == 0: print("iter {}, loss {:.5f}".format(str(i), _loss.item()))
            
    return np.mean(epoch_loss), torch.cat(epoch_predictions), torch.cat(epoch_labels), None, None

def val_one_epoch(args, val_data_loader, model, loss_fn, loss_audio, loss_vision, loss_multi):
    epoch_loss, epoch_predictions, epoch_labels = [], [], []
    model.eval()
    with torch.no_grad():
        for waves, faces, labels in val_data_loader:
            waves = waves.squeeze(1).to(args.device)
            faces = faces.to(args.device) if args.model_to_train != 'audio' else None
            labels = labels.to(args.device)
            
            if args.model_to_train == "audio":
                preds = model(waves)
            elif args.model_to_train == "vision":
                preds = model(faces)
            else:
                preds, a_preds, v_preds = model(waves, faces)
            
            _loss = loss_fn(preds, labels)
            epoch_loss.append(_loss.item())
            epoch_predictions.append(torch.argmax(preds, dim=1))
            epoch_labels.append(labels)
            
    return np.mean(epoch_loss), torch.cat(epoch_predictions), torch.cat(epoch_labels), None, None

def evaluation(labels, preds):
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, zero_division=0)
    try:
        fpr, tpr, thresholds = roc_curve(labels, preds, pos_label=1)
        auc_score = auc(fpr, tpr)
    except: auc_score = 0.5
    return acc, f1, auc_score

def train_test(log_name, args):
    f = open(log_name, 'a')
    for P in args.protocols:
        print("\n\nCurrent protocol.....................", P)
        train, test = P
        f.write("\n\nTrain file = " + train.split('.')[0] + "\nTest file = " + test.split('.')[0])
        
        train_anno = os.path.join(args.data_root, 'protocols', train)
        test_anno = os.path.join(args.data_root, 'protocols', test)
        
        train_dataset = AudioVisualDataset(train_anno, args.audio_path, args.visual_path)
        test_dataset = AudioVisualDataset(test_anno, args.audio_path, args.visual_path)
        
        # Fix num_workers=0 để tránh lỗi đa luồng trên Colab đôi khi gặp phải
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=af_collate_fn, num_workers=2)
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=af_collate_fn, num_workers=2)
        
        print("\t Dataset Loaded")
        if args.model_to_train == 'audio': model = W2V2_Model(args.num_encoders, args.adapter, args.adapter_type)
        elif args.model_to_train == 'vision': model = ViT_model(args.num_encoders, args.adapter, args.adapter_type)
        else: model = Fusion(args.fusion_type, args.num_encoders, args.adapter, args.adapter_type, args.multi)
        model.to(args.device)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        loss_fn = nn.CrossEntropyLoss()
        
        # FIX: Khai báo đầy đủ biến
        loss_audio = nn.CrossEntropyLoss() if args.multi else None
        loss_vision = nn.CrossEntropyLoss() if args.multi else None
        loss_multi = None 
        
        best_acc = 0.0
        print("\t Started Training")
        for epoch in range(args.num_epochs):
            loss, preds, lables, _, _ = train_one_epoch(args, train_loader, model, optimizer, loss_fn, loss_audio, loss_vision, loss_multi)
            train_acc, train_f1, train_auc = evaluation(lables.detach().cpu().numpy(), preds.detach().cpu().numpy())
            
            val_loss, val_preds, val_lables, _, _ = val_one_epoch(args, test_loader, model, loss_fn, loss_audio, loss_vision, loss_multi)
            val_acc, val_f1, val_auc = evaluation(val_lables.detach().cpu().numpy(), val_preds.detach().cpu().numpy())
            
            print("epoch {}, train_acc {:.5f}, test_acc {:.5f}".format(epoch, train_acc, val_acc))
            f.write("epoch {}, test_acc {:.5f}\n".format(epoch, val_acc))
            
            if val_acc > best_acc:
                best_acc = val_acc
                results = "best results are acc {:.5f}".format(val_acc)
                # Fix: labels=[0,1] để tránh lỗi report
                val_results = classification_report(val_lables.cpu().numpy(), val_preds.cpu().numpy(), labels=[0, 1], target_names=["truth", "deception"], zero_division=0)
        
        print("results:\n", results)
        f.write("****************\n" + results + "\n\n" + val_results + "\n\n")
    f.close()

if __name__ == "__main__":
    opts = parse_options()
    log_name = os.path.join(opts.log, str(time.time()) + '_' + opts.model_name + '.txt')
    with open(log_name, 'w') as f: f.write("Start Training...")
    train_test(log_name, args=opts)
