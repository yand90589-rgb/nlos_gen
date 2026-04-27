<img width="1024" height="390" alt="image" src="https://github.com/user-attachments/assets/2c935936-d7ea-4b4b-8081-761cd2a9b913" /># nlos_gen
Code:Semantic-guided GAN with frequency-enhanced transformer for non-line-of-sight reconstruction

pip:
pip install opencv-python -i https://pypi.tuna.tsinghua.edu.cn/simple 
pip install tensorboard -i https://pypi.tuna.tsinghua.edu.cn/simple 
pip install scipy -i https://pypi.tuna.tsinghua.edu.cn/simple  
pip install scikit-learn -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install einops -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install timm -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install fvcore -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install scikit-image -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install matplotlib -i https://pypi.tuna.tsinghua.edu.cn/simple

bash train.sh:
python train_gan.py --bacth_size 1 --model_dir ./out_ --model_name dual_physicis --data_dir ./bike --nlost_datapath ./data/cvpr2023_data --fk_datapath ./data/align_fk_256_512

Our method decomposes reconstruction into three complementary components: a spatial branch for structural fidelity, a frequency branch for high-frequency detail restoration, and a CLIP-based semantic constraint for perceptual consistency at the feature level. The spatial branch employs Dense Residual modules to extract spatial representations in the image domain, enhancing structural coherence through progressive feature aggregation across receptive fields. The frequency branch leverages FFT-based Transformer modules to model features in the frequency domain, enabling explicit spectral processing that enhances high-frequency detail reconstruction, including edges and fine textures.

