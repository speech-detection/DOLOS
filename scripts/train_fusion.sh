
for LR in 1e-4
do
  for SEED in 2222
  do
    # FIX OOM: Batch size = 4 (An toàn cho T4 GPU)
    CUDA_VISIBLE_DEVICES=0 python train_test.py \
    --batch_size=4 \
    --model_to_train "fusion" \
    --fusion_type "cross2" \
    --adapter \
    --num_encoders=4 \
    --adapter_type="efficient_conv" \
    --num_epochs=30 \
    --lr=$LR \
    --seed=$SEED \
    --data_root '/content/DOLOS_Dataset/' \
    --audio_path '/content/DOLOS_Dataset/audio_files/' \
    --visual_path '/content/DOLOS_Dataset/face_frames/' \
    --protocols "[['train_fold1.csv', 'test_fold1.csv']]"
  done
done
