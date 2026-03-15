# DL_PSYCHE
A deep learning method for obtaining ultra-clean pure shift NMR spectra. 

# Profiles
PSYCHE experimental data of strychnine, estradiol, D-Fructose and a mixture of 1-Naphthalenemethylamine and Ethyl 3-bromopropionate:
1. exp_strychnine.mat
2. exp_estradiol.mat
3. exp_DFructose.mat
4. exp_mix.mat

Model：
1.EDHR_Net.h5

Model can be tested or used by the file:
1. model_test.py

Model training code is shown in the file：
1. train.py
2. model_logic2.py
3. generator0.py

The network code is shown in the file：
1. HRNet_1D.py

The Spinach simulations for PSYCHE
1. psyche.m
2. psychestrongcoupling.m

Matlab code for drawing
1. draw.m

# Dependencies
1. keras == 2.2.4
2. numpy == 1.19.2
3. tensorfolw == 1.14.0
4. h5py == 2.10.0
5. Matlab == r2023a

Model has been written and tested with the above dependencies. Performance with other module versions has not been tested.

# Preparing Data
The input to the model must be in '.mat' format with variable name of 'data', which can be edited in MATLAB or Python. 

Prior to input into the network model, the FID data needs to be zero-filled to 4096 complex points and Fourier transformed to the spectrum. Then, the spectrum is phased, taken as the real part, and normalized to 1. 

