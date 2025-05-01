python infer_and_eval.py \
        --checkpoint_path saved_model/syn2sp/compareMethod/3P_RevNormProjFtWmd4W_SoftDice_noSchelur_200Mt9e2_CosMix_10Ch_CE_M34_SGD1e3_zh/04-07-22_31/checkpoint_val_target_Sp.tar \
        --result_dir res_pred/syn2sp/3P_RevNormProjFtWmd4W_SoftDice_noSchelur_200Mt9e2_CosMix_10Ch_CE_M34_SGD1e3_zh \
        --batch_size 8 \
        --num_classes 14 \
        --domain target \
        --cfg configs/SynLiDAR2SemanticPOSS/CosMix.yaml

        

python infer_and_eval.py \
        --checkpoint_path saved_model/syn2sp/compareMethod/2P_RevNormProjFtWmd4W_Sac1e1_DgtXYShift1e1_CE_100Mt9e2_M34_Ps9_Adam25e4_Lm_zh/04-05-23_58/checkpoint_val_target_Sp.tar \
        --result_dir res_pred/syn2sp/2P_RevNormProjFtWmd4W_Sac1e1_DgtXYShift1e1_CE_100Mt9e2_M34_Ps9_Adam25e4_Lm_zh \
        --batch_size 8 \
        --num_classes 14 \
        --domain target \
        --cfg configs/SynLiDAR2SemanticPOSS/CosMix.yaml
# syn2sk

python infer_and_eval.py \
        --checkpoint_path saved_model/syn2sk/0K_Mt9e3_DGT_KlST5e2Wf_SpCh_Dh_lovNorm0_STOriD3_CE_M34_Adam25e4_u8/12-17-10_55/checkpoint_val_target_Sp.tar \
        --result_dir res_pred/syn2sk/0K_Mt9e3_DGT_KlST5e2Wf_SpCh_Dh_lovNorm0_STOriD3_CE_M34_Adam25e4_u8 \
        --batch_size 8 \
        --num_classes 20 \
        --domain target \
        --cfg configs/SynLiDAR2SemanticKITTI/stage_2_SAC_LM.yaml

python infer.py \
        --checkpoint_path preTraModel/Syn2SK/SynLiDAR2SK_M34_XYZ/2022-10-25-13_42/checkpoint_epoch_10.tar \
        --result_dir res_pred/syn2sk/SynLiDAR2SK_M34_XYZ_Epoch10 \
        --batch_size 8 \
        --num_classes 20 \
        --domain target \
        --cfg configs/SynLiDAR2SemanticKITTI/stage_2_SAC_LM.yaml

python eval.py \
        --dataset ~/dataset/semanticKITTI/dataset/sequences \
        --predictions res_pred/syn2sk/SynLiDAR2SK_M34_XYZ_Epoch10 \
        --sequences 08 \
        --num-classes 20 \
        --dataset-name SemanticKITTI \
        --datacfg dataset/configs/SynLiDAR2SemanticKITTI/semantic-kitti.yaml

# syn2sp
python infer.py \
        --checkpoint_path preTraModel/Syn2Sp/SynLiDAR2SP_M34_XYZ/2022-10-27-08_58/checkpoint_epoch_10.tar \
        --result_dir res_pred/syn2sp/SynLiDAR2SP_M34_XYZ_Epoch10 \
        --batch_size 8 \
        --num_classes 20 \
        --domain target \
        --cfg configs/SynLiDAR2SemanticPOSS/stage_2_SAC_LM.yaml

python eval.py \
        --dataset ~/dataset/semanticPOSS/dataset/sequences/ \
        --predictions res_pred/syn2sp/SynLiDAR2SP_M34_XYZ_Epoch10 \
        --sequences 03 \
        --num-classes 14 \
        --dataset-name SemanticPOSS \
        --datacfg dataset/configs/SynLiDAR2SemanticPOSS/semantic-poss.yaml