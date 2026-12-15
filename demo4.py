import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms, models
from sklearn.decomposition import PCA
from sklearn.utils import Bunch
from sklearn.cluster import KMeans, BisectingKMeans, SpectralClustering, DBSCAN, AgglomerativeClustering
from sklearn.metrics.cluster import fowlkes_mallows_score
from sklearn.metrics import silhouette_score

# Sequentially selects 50 images each from Annual Crop, Forest, Residential,
# and River classes and extracts features for each image from the last convolution layer 
# of ResNet18 deep learning architecture.
#   Return: A Bunch object containing an array of image features, an array 
#       of classes, a Pandas DataFrame containing the features and classes,
#       and an array containing the names of the target classes and the column header name.
def FeatureBunch():
    lands = ["AnnualCrop", "Forest", "Residential", "River"]
    data = []
    target = []
    count = 0
    for i in lands:                                                                         # Iterate through lands
        set = "EuroSAT_RGB/"+i+"/"
        for j in range(1, 51):
            img = Image.open(f"EuroSAT_RGB/"+i+"/"+i+"_"+str(j)+".jpg")                     # Sequentially select images
            batch = transform(img).unsqueeze(0).to(device)                                  # Apply image transforms
            out = extractor(batch)[0]                                                       # Extract image features
            data.append(out.flatten())                                                      # Add features to array
            target.append(count)                                                            # Add class to array
        count = count+1

    return convertBunch(data, target, lands, 25088, "Land Cover")


# Converts a data array and its class information into a Bunch object.
#   data: An array of data.
#   target: An array containing the class for each data sample.
#   names: An array containing the class names corresponding to the target data.
#   data_cols: The number of features for the data array.
#   target_head: A string representing the name of the target array.
#   sparse_data: A boolean indicating whether the data array is sparse. False by default.
#   Return: A Bunch object containing the data array, the class array, a Pandas DataFrame
#       containing the data and classes, an array containing the names of the target 
#       classes, and the target column header name.
def convertBunch(data, target, names, data_cols, target_head, sparse_data=False):

    if not sparse_data:                                                                     # Assemble data DataFrame
        data_df = pd.DataFrame(data, columns=list(range(data_cols)), copy=False)    
    else:
        data_df = pd.DataFrame.sparse.from_spmatrix(data, columns=list(range(data_cols)))

    target_df = pd.DataFrame(target, columns=[target_head])                                 # Assemble target DataFrame
    combined_df = pd.concat([data_df, target_df], axis=1)                                   # Combine DataFrames
    X = combined_df[list(range(data_cols))]
    y = combined_df[[target_head]]

    if y.shape[1] == 1:
        y = y.iloc[:, 0]

    return Bunch( data=X, target=y, frame=combined_df, target_names=names, target_head=target_head)


# Feature Extractor class, using logic from Deep knowledge on 
# YouTube: https://www.youtube.com/watch?v=irAfQGi_zrQ
#   layer_indices: The layers to return features from.
#   device: The device to work on.
#   Return: Features from the convolution layer at each specified layer index.
class FeatureExtraction(nn.Module):
    def __init__(self, layer_indices, device):
        super().__init__()
        self.backbone = models.resnet18(weights = True)
        self.device = device
        self.layer_indices = layer_indices

    def forward(self, batch):
        with torch.no_grad():
            batch = self.backbone.conv1(batch)
            batch = self.backbone.bn1(batch)
            batch = self.backbone.relu(batch)
            batch = self.backbone.maxpool(batch)

            layer1 = self.backbone.layer1(batch)
            layer2 = self.backbone.layer2(layer1)
            layer3 = self.backbone.layer3(layer2)
            layer4 = self.backbone.layer4(layer3)
            layers = [layer1, layer2, layer3, layer4]

            if self.layer_indices is not None:
                layers = [layers[i] for i in self.layer_indices]

            return layers

# A set of transforms to apply to each image. Resizes the image to 224 x 224 pixels, converts
# the image to a tensor and normalizes values, then scales and normalizes RGB values.
transform = transforms.Compose([
        transforms.Resize((224, 224)),                                                              # Resize image to 224 x 224 pixels
        transforms.ToTensor(),                                                                      # Convert image to tensor
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])                 # Normalize RGB values
    ])


## ------------------------------------------------------------------------------------------------ ##
## Feature Extraction and Dimensionality Reduction ##
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
extractor = FeatureExtraction(layer_indices=[3], device=device)                                     # Initialize Feature Extractor

dataset = FeatureBunch()                                                                            # Compile image feature dataset
dataset_2D = PCA(n_components=2).fit_transform(dataset.data)                                        # Dimensionally reduce dataset to 2D

## Clustering Algorithm Analysis ##
kmeans = KMeans(n_clusters=4, init='random').fit_predict(dataset_2D)                                # K-Means
kmeansplus = KMeans(n_clusters=4, init='k-means++').fit_predict(dataset_2D)                         # K-Means++
bisectingkmeans = BisectingKMeans(n_clusters=4, init='random').fit_predict(dataset_2D)              # Bisecting K-Means
spectralclustering = SpectralClustering().fit_predict(dataset_2D)                                   # Spectral Clustering
dbscan = DBSCAN(eps=5, min_samples=6).fit_predict(dataset_2D)                                       # DBSCAN with eps = 5 a
singlelink = AgglomerativeClustering(n_clusters=4, linkage='single').fit_predict(dataset_2D)        # Single-Link Heirarchical Clustering
completelink = AgglomerativeClustering(n_clusters=4, linkage='complete').fit_predict(dataset_2D)    # Complete-Link Heirarchical Clustering
groupaverage = AgglomerativeClustering(n_clusters=4, linkage='average').fit_predict(dataset_2D)     # Group Average Heirarchical Clustering
ward = AgglomerativeClustering(n_clusters=4, linkage='ward').fit_predict(dataset_2D)                # Heirarchical Clustering by Ward's Method

clusterings = [kmeans, kmeansplus, bisectingkmeans, 
              spectralclustering, dbscan, singlelink, completelink, groupaverage, ward]
algorithms = ["K-Means", "K-Means++", "Bisecting K-Means", "Spectral Clustering", 
              "DBSCAN", "Single Link", "Complete Link", "Group Average", "Ward's Method"]

fig, axs = plt.subplots(nrows=3, ncols=3, figsize=(12, 12))                                         # Plot clusterings by algorithm
axs[0, 0].scatter(dataset_2D[:, 0], dataset_2D[:, 1], c=kmeans)
axs[0, 0].set_title("K-Means")
axs[0, 1].scatter(dataset_2D[:, 0], dataset_2D[:, 1], c=kmeansplus)
axs[0, 1].set_title("K-Means++")
axs[0, 2].scatter(dataset_2D[:, 0], dataset_2D[:, 1], c=bisectingkmeans)
axs[0, 2].set_title("Bisecting K-Means")
axs[1, 0].scatter(dataset_2D[:, 0], dataset_2D[:, 1], c=spectralclustering)
axs[1, 0].set_title("Spectral Clustering")
axs[1, 1].scatter(dataset_2D[:, 0], dataset_2D[:, 1], c=dbscan)
axs[1, 1].set_title("DBSCAN")
axs[1, 2].scatter(dataset_2D[:, 0], dataset_2D[:, 1], c=singlelink)
axs[1, 2].set_title("Single-Link")
axs[2, 0].scatter(dataset_2D[:, 0], dataset_2D[:, 1], c=completelink)
axs[2, 0].set_title("Complete-Link")
axs[2, 1].scatter(dataset_2D[:, 0], dataset_2D[:, 1], c=groupaverage)
axs[2, 1].set_title("Group Average")
axs[2, 2].scatter(dataset_2D[:, 0], dataset_2D[:, 1], c=ward)
axs[2, 2].set_title("Ward's Method")

plt.suptitle("Land Classification Clustering Analysis by Algorithm").set_y(0.95)
plt.show()

## Clustering Evaluation ##
fm = []
sil = []
count = 0
for i in clusterings:
    fm.append([algorithms[count], fowlkes_mallows_score(dataset.target, i)])                        # Evaluate clusterings by Fowlkes-Mallows score
    sil.append([algorithms[count], silhouette_score(dataset.data.to_numpy(), i)])                   # Evaluate clusterings by silhouette score
    count = count + 1

fm.sort(key=lambda x: x[1], reverse=True)                                                           # Sort clusterings by best Fowlkes-Mallows score 
sil.sort(key=lambda x: x[1], reverse=True)                                                          # Sort clusterings by best silhouette score 

print("\n============== Ranked by Folkes-Mallows Score ==============")
for i in fm:
    print(f"{i[0]}: {i[1]}")                                                                        # Show Fowlkes-Mallows rankings from best to worst
print("\n================ Ranked by Silhouette Score ================")
for i in sil:
    print(f"{i[0]}: {i[1]}")                                                                        # Show silhouette score rankings from best to worst
print("==============================================================\n")