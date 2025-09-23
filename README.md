# **Image Denoising with DnCNN**

This project implements the **DnCNN** neural network ([Zhang et al., 2016](https://arxiv.org/abs/1608.03981)) for image denoising using **PyTorch**.  
DnCNN is based on the following:  
- a sequence of convolutional blocks composed of **2D Convolution**, **Batch Normalization (BN)**, and **ReLU**,  
- systematic use of **3 × 3 kernels** similar to VGG architectures,  
- a **skip-connection** linking the input to the output, allowing the network to learn the noise rather than the clean image.  

---

## **Repository Structure**

```
dncnn_image_denoising/
├── checkpoints/
│   └── dncnn_mnist.pt        # trained model (example)
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── dncnn.py          # model definition
│   └── data/
│       ├── __init__.py
│       └── noisy_mnist.py    # noisy MNIST dataset
├── train.py                  # training
├── eval.py                   # evaluation (MSE, PSNR)
├── visualize.py              # visualization (clean/noisy/denoised)
├── requirements.txt          # dependencies
```

---

## **Dataset**

- Dataset used: **MNIST** (automatically downloaded via `torchvision`).  
- Images are **normalized** to the range `[0,1]`.  
- **Additive Gaussian noise** `N(0,σ²)` is applied, with `σ` set by the user (default 0.1).  
- Noisy images are then **clipped** to `[0,1]` to avoid out-of-range values.  

---

## **Model**

The DnCNN architecture is composed of:  
- an initial convolution layer followed by ReLU,  
- several intermediate Conv+BN+ReLU layers,  
- a final linear convolution layer,  
- a **skip-connection** enabling the network to predict the noise:  

$$
\hat{v} = R_{	heta}(x_{	ext{noisy}}),
$$  

and subtract it from the noisy image to obtain the denoised one:  

$$
\hat{x} = x_{	ext{noisy}} - R_{	heta}(x_{	ext{noisy}}).
$$

**Architecture illustration:**  
![DnCNN Architecture](assets/architecture_dncnn.png)

---

## **Training**

Training is carried out with the **MSE loss function** and the **Adam optimizer**.  
Default hyperparameters:  
- batch size: 128  
- epochs: 200  
- Gaussian noise: σ = 0.1  
- learning rate: 1e-3  

**Training example:**  

```
python train.py   --epochs 200   --batch-size 128   --sigma 0.1   --lr 1e-3   --save-path checkpoints/dncnn_mnist.pt
```

The loss function is defined as:
$$
\mathcal{L}_{	ext{MSE}} = \frac{1}{B} \sum_{i=1}^{B} \frac{1}{n} \, \lVert y_i - t_i 
\Vert_2^2 ,
$$

where $B$ is the batch size, $y_i$ is the network output, and $t_i$ the corresponding target. 

---

## **Evaluation**

Performance is evaluated on the test set using two metrics:  
- **MSE (Mean Squared Error)**  
- **PSNR (Peak Signal-to-Noise Ratio)**  

**Example:**  

```
python eval.py   --checkpoint checkpoints/dncnn_mnist.pt   --sigma 0.1   --batch-size 256
```

---

## **Visualization**

The script `visualize.py` allows visual comparison of:  
- the clean image,  
- the noisy image,  
- the denoised output.  

**Example:**  

```
python visualize.py   --checkpoint checkpoints/dncnn_mnist.pt   --sigma 0.1   --num-samples 8   --output-dir runs/vis_mnist_sigma0p1
```

**Result:**  
![Visual examples (clean / noisy / denoised)](assets/visual_results_mnist.png) 

---

## **Author**

**Adel Messaoudi** - [amessaoudi.am@gmail.com](mailto:amessaoudi.am@gmail.com)
