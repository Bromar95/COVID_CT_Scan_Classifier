# 🫁 COVID-19 CT Scan Classifier

🚀 **Live App:** [covid-ct-scan-classifier.onrender.com](https://covid-ct-scan-classifier.onrender.com)

## 📌 Project Overview

This project is a PyTorch image classifier that sorts single chest CT slices into three classes: normal, COVID-19 positive, and non-informative (the slice does not show enough of the lungs to judge). It uses transfer learning on MobileNetV3-Large, pretrained on ImageNet and fine-tuned on 19,685 CT slices from two hospitals in Wuhan. A Flask web app lets anyone upload a slice and see the prediction, a calibrated confidence score, and a heatmap of where the model looked. The system is part of Bimar Health AI, named after the bimaristan, the hospital of the medieval Islamic world.

A model like this usually reports one accuracy number from a random split of slices, and that number comes out above 99%. I wanted to ask what a radiologist would ask before trusting it. Are the test slices really new? How does the model do on each class, especially missed COVID-19 cases? Can its confidence be trusted? Is it looking at the lungs? The audit found that **with a random split, 90.2% of test slices had a neighboring slice from the same scan in the training set.** When whole stretches of scans were kept out of training, **test accuracy fell from 99.53% to 97.09%**, which is the more honest estimate for scans the model has never seen.

## 🎯 Key Features

✅ Dataset Audit: Image counts, file numbering, image sizes, and a search for exact duplicate images (55 found).<br>
✅ Leakage Check: Tested whether neighboring file numbers are neighboring slices of the same scan, then measured how many test slices have a neighbor in training.<br>
✅ Block Split: A second train/validation/test split that keeps blocks of 50 consecutive slices together and drops duplicate copies.<br>
✅ Side-by-Side Training: Two models trained from identical starting weights on the random and block splits, keeping the epoch with the lowest validation loss.<br>
✅ Per-Class Results: Precision, recall, and F1 for each class, confusion matrices, and the most confident mistakes.<br>
✅ Calibration: Expected calibration error, a confidence vs accuracy chart, and temperature scaling to correct overconfidence.<br>
✅ Grad-CAM Heatmaps: Written by hand with PyTorch hooks, plus a check of how much attention falls on the image border.<br>
✅ Baseline Comparison: A frozen-backbone model (only the new head trained) to show what full fine-tuning adds.<br>
✅ Reproducible Notebook: One seed for everything, and a `RETRAIN` switch that loads the saved models so the whole notebook reruns in minutes.<br>
✅ Web App: Flask app with upload, example slices, calibrated probabilities, an uncertainty warning, and a Grad-CAM overlay, under the Bimar Health AI brand.<br>
✅ Live Deployment: Hosted on Render with gunicorn and CPU-only PyTorch.

## 📂 Repository Files

| File | Description |
|---|---|
| `COVID_CT_Analysis.ipynb` | Notebook with the dataset audit, both splits, training, per-class results, calibration, Grad-CAM, and baseline |
| `ct_engine.py` | Loads the block-split model and returns the prediction, calibrated probabilities, and Grad-CAM overlay |
| `app.py` | Flask web app |
| `templates/index.html` | App page |
| `static/style.css`, `static/script.js` | Page design and upload behavior |
| `static/samples/` | Three example test slices, one per class |
| `outputs/checkpoints/mobilenet_v3_large_block.pth` | Trained block-split model used by the app |
| `outputs/history_*.csv` | Epoch-by-epoch training history for the three models |
| `figures/` | Charts saved from the notebook |
| `requirements.txt` | Packages for the notebook (Apple Silicon Mac) |
| `.gitignore` | Keeps the dataset and extra model files out of the repository |
| `requirements-app.txt`, `.python-version` | Packages and Python version for deployment |

## 🧹 Data Preparation

- Used the original (not lung-cropped) slices from the Kaggle dataset. Most are 512 x 512 pixels.

| Class | Meaning | Slices |
|---|---|---:|
| `nCT` | Normal. The lungs are visible and show no signs of COVID-19. | 9,979 |
| `pCT` | COVID-19 positive. The lungs show changes typical of COVID-19 pneumonia. | 4,001 |
| `NiCT` | Non-informative. The slice does not show enough of the lungs to judge. | 5,705 |
| **Total** | | **19,685** |

- Kept the non-informative class on purpose. A full CT scan contains many slices above and below the lungs, and a useful model has to recognize them instead of forcing them into normal or COVID-19.
- Loaded every file with relative paths, so the project runs on any computer and on Render.
- **Found 55 exact duplicate images** by hashing every file. All copies sit inside one class, so no image carries two labels.
- **Showed that file numbers follow scan order.** Neighboring numbers were 38% to 63% less different (in mean pixel difference) than random pairs of the same class, and runs of consecutive files step through a single scan (below).
- Built two splits of about 70% training, 15% validation, and 15% test per class:
  - **Random split:** 13,778 / 2,951 / 2,956 slices, shuffled per slice with seed 42.
  - **Block split:** 13,803 / 2,940 / 2,887 slices. Blocks of 50 consecutive numbers stay together, and the 55 extra copies are left out.
- Resized, center-cropped to 224 x 224, and normalized with ImageNet statistics. Training images also get random crops and horizontal flips.
- Fine-tuned the full network for 25 epochs on each split (AdamW, learning rate 0.0001, batch size 16) and kept the epoch with the lowest validation loss. The frozen-backbone baseline trained for 10 epochs.
- To rerun the notebook, download the dataset from Kaggle and copy the original `nCT`, `NiCT`, and `pCT` folders into a folder called `CT Scans` next to the notebook. With `RETRAIN = False`, the notebook loads the saved models instead of training again.

![Example slices from each class](figures/ct_examples.png)

![Eight consecutive COVID-19 slices from one scan](figures/consecutive_slices.png)

## 🛠️ Skills & Tools Applied

- **Language and Environment:** Python, Visual Studio Code, Jupyter Notebook, Apple Silicon GPU (MPS)
- **Libraries:** PyTorch, torchvision, NumPy, pandas, scikit-learn, Matplotlib, Pillow, Flask
- **Deep Learning:** Transfer learning, fine-tuning MobileNetV3-Large, data augmentation, model selection on validation loss
- **Model Evaluation:** Leakage-aware splitting, precision, recall, F1, confusion matrices, expected calibration error, temperature scaling
- **Explainability:** Grad-CAM with PyTorch hooks
- **Web and Deployment:** Flask, HTML, CSS, JavaScript, gunicorn, GitHub, Render
- **Clinical Knowledge:** Why missed positives matter in screening, reading chest CT slices, safe wording for a non-diagnostic tool

## 📈 Business Questions Answered

This project provides insights into:

- Is the reported 99%+ test accuracy realistic for scans the model has never seen?
- How well does the model do on each class, and how often does it miss COVID-19?
- Can the model's confidence be trusted?
- Is the model looking at the lungs or at something else in the image?
- Is fine-tuning the whole network worth it compared with a simpler model?

## 💡 Key Insights

### Base Model
- On the random split, test accuracy was **99.53%** (validation 99.56%).
- But **90.2% of the random test slices had a neighboring slice (one number before or after) in training**, and 6 test slices had an exact copy in training.

### Honest Evaluation
- On the block split, only 2.9% of test slices had a neighbor in training and none had a copy.
- **Test accuracy fell to 97.09%** (validation 97.76%). The gap of about 2.4 points shows how much the random split overstated performance.

| Split | Train | Validation | Test |
|---|---:|---:|---:|
| Random (per slice) | 99.67% | 99.56% | 99.53% |
| Block (50 slices) | 99.61% | 97.76% | 97.09% |

![Validation accuracy and loss per epoch](figures/training_curves.png)

### Per-Class Results (block split test set)

| Class | Precision | Recall | F1 | Slices |
|---|---:|---:|---:|---:|
| Non-informative | 98.75% | 94.27% | 96.45% | 837 |
| Normal | 97.27% | 98.34% | 97.81% | 1,450 |
| COVID-19 | 94.53% | 98.00% | 96.24% | 600 |

- **12 of 600 COVID-19 slices were missed** (9 called normal, 3 called non-informative), so recall was 98.00%.
- **17 normal slices were called COVID-19**, which lowers COVID-19 precision.
- The most common error was a non-informative slice called normal (31 slices).

![Confusion matrices](figures/confusion_matrices.png)

![Most confident mistakes on the block split](figures/misclassified_examples.png)

### Calibration
- The block-split model was slightly overconfident: mean confidence 98.36% against 97.09% accuracy, with an expected calibration error of 1.31%. It made 8 mistakes at 99% or higher confidence.
- **Temperature scaling (T = 1.30, fitted on the validation set) cut the calibration error to 1.01% and the mistakes made at 99%+ confidence from 8 to 0**, with no change in accuracy. The app uses this setting.

![Confidence vs accuracy](figures/calibration.png)

### Grad-CAM
- On 100 test slices per class, only **10.8% to 14.7% of the heatmap fell in the outer image border**, against 35.4% if attention were spread evenly. For normal and COVID-19 slices, attention sat mainly on the lungs.
- Two normal slices called COVID-19 at 99% had attention on both lungs, so these errors are not explained by the model looking outside the chest.

![Grad-CAM examples](figures/gradcam_examples.png)

### Baseline
- A frozen-backbone model (only the new head trained, 1.2 million weights instead of 4.2 million) trained for 10 epochs in about 7 minutes and reached **95.67%** test accuracy, with COVID-19 precision of **88.80%**, against **97.09%** and **94.53%** for the fully fine-tuned model. COVID-19 recall was similar (97.83% vs 98.00%).

*Data limits: all scans come from the iCTCF resource, collected at hospitals in Wuhan, China, in 2020 (Ning et al., 2020). Patient IDs are not in the dataset, so blocks of 50 consecutive slices stand in for scans, and some leakage at block edges remains. The model judges single slices, not whole scans or patients. Results show associations in this data and are not clinical accuracy. This is not a medical device.*

## ✅ Recommendations

- Split medical images by patient or scan, never by single image, before reporting accuracy.
- Check file order and duplicates before splitting, because both can leak test data into training.
- Report recall and precision for the disease class, not just overall accuracy.
- Calibrate confidence scores before showing them to users.
- Use heatmaps to check where a model looks, and treat them as a sanity check rather than proof.

## 🚀 Learning Outcomes

Building this project strengthened my skills in:

📌 Building and deploying my first deep learning image classifier, from notebook to live web app<br>
📌 Fine-tuning a pretrained network with PyTorch on an Apple Silicon GPU<br>
📌 Finding hidden data leakage in medical images and designing a fairer split<br>
📌 Evaluating a classifier by class, by confidence, and against a baseline<br>
📌 Explaining image predictions with Grad-CAM<br>
📌 Deploying a PyTorch model with Flask, gunicorn, GitHub, and Render

## 🔮 Next Steps

- Train and test on data with real patient IDs, such as the full iCTCF release, so the split is fully patient-level.
- Test on scans from other hospitals and scanners.
- Combine slice predictions into one result per scan.
- Compare other architectures such as EfficientNet or a vision transformer.
- Have radiologists review the heatmaps and the most confident mistakes.

## 🙌 Acknowledgment

This project taught me that in medical imaging, how you split the data matters as much as the model. A 99.5% score looked finished, but asking where the test slices came from turned it into a 97% result I can stand behind and explain.

Dataset: [CT Scans for COVID-19 Classification](https://www.kaggle.com/datasets/azaemon/preprocessed-ct-scans-for-covid19) by Abu Zahid Bin Aziz, licensed under CC BY 4.0. The original images are from the [iCTCF](http://ictcf.biocuckoo.cn/) resource: Ning, W. et al., "iCTCF: an integrative resource of chest computed tomography images and clinical features of patients with COVID-19 pneumonia" (2020). Model: Howard, A. et al., ["Searching for MobileNetV3"](https://arxiv.org/abs/1905.02244), ICCV 2019. Pretrained weights from [torchvision](https://pytorch.org/vision/stable/models/mobilenetv3.html).

## 👨‍💻 Author

**Omar Shazley**: Data Analyst | Python, Excel, SQL, and healthcare data analytics

💼 [LinkedIn](https://www.linkedin.com/in/omar-shazley-914a16b1/)<br>
💻 [GitHub Portfolio](https://github.com/Bromar95)<br>
📧 Email: [omarshazley@gmail.com](mailto:omarshazley@gmail.com)

✨ If you like this project, don't forget to ⭐ star the repo!
