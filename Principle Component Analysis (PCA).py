# PCA

# Importing the libraries
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

#Word/Term                    Definition

# PCA                        →   Comment/title indicating this
                              #notebook covers Principal Component Analysis — a dimensionality reduction technique

# Importing the libraries    →   Comment marking the start of the import section

#import numpy as np           →   Loads numpy for numerical array operations

#import matplotlib.pyplot     →   Loads plotting library for
#as plt                          visualizations (e.g. explained variance plots, PCA component plots)

#import pandas as pd          →   Loads pandas for data manipulation and DataFrame operations


#This cell sets up the basic libraries needed to begin a PCA (Principal Component Analysis) workflow — data handling with
#pandas, numerical operations with numpy, and visualization with matplotlib, likely to be followed by loading a dataset,
#scaling it, and reducing its dimensions using PCA.

# Importing the dataset
dataset = pd.read_csv('Wine.csv')
X = dataset.iloc[:, 0:13].values
y = dataset.iloc[:, 13].values

#Word/Term                    Definition

# Importing the dataset      →   Comment marking the start of the data loading section

#dataset = pd.read_csv        →   Loads the "Wine.csv" file into a
#('Wine.csv')                    pandas DataFrame

#X = dataset.iloc             →   Selects all rows and columns 0
#[:, 0:13].values                through 12 (13 columns total) as the independent features, converted to a numpy array

#y = dataset.iloc             →   Selects all rows of column index 13
#[:, 13].values                   (the 14th column) as the target variable, converted to a numpy array


#This cell loads the Wine dataset and splits it into independent features (X — the first 13 columns, likely chemical properties
#like alcohol, acidity, etc.) and the target variable (y — the 14th column, likely the wine class/category), setting up the
#data for the upcoming PCA dimensionality reduction and classification steps.

# Splitting the dataset into the Training set and Test set
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 0)

#Word/Term                    Definition

#Splitting the dataset     →   Comment marking the start of the
#into the Training set           train/test split section
#and Test set

#from sklearn.model_selection →   Imports the function to split data
#import train_test_split         into training and testing subsets

#X_train, X_test,             →   Splits X (features) and y (target)
#y_train, y_test =               into training and testing sets,
#train_test_split(X, y,           with 20% of the data (test_size =
#test_size = 0.2,                 0.2) reserved for testing, and a
#random_state = 0)                fixed random_state for reproducible results


#This cell splits the Wine dataset into training (80%) and testing (20%) sets, preparing the data for feature scaling
#and PCA — a standard step before applying dimensionality reduction and training classifiers.

# Feature Scaling
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

#Word/Term                    Definition

#Feature Scaling             →   Comment marking the start of the feature scaling section

#from sklearn.preprocessing   →   Imports the StandardScaler class
#import StandardScaler           for standardizing features

#sc = StandardScaler()        →   Creates a StandardScaler object to standardize features (mean = 0, variance = 1)

#X_train =                    →   Fits the scaler on training data
#sc.fit_transform(X_train)       and transforms it (learns mean/std from training set only)

#X_test = sc.transform         →   Transforms test data using the
#(X_test)                        same scaler fitted on training data (prevents data leakage)


#This cell standardizes the Wine dataset's features before PCA — an essential step, since PCA is sensitive to the scale of the
#original variables (features with larger ranges would otherwise dominate the principal components).

# Applying PCA
from sklearn.decomposition import PCA
pca = PCA(n_components = 2)
X_train = pca.fit_transform(X_train)
X_test = pca.transform(X_test)
explained_variance = pca.explained_variance_ratio_

#Word/Term                    Definition

#Applying PCA                →   Comment marking the start of the PCA (Principal Component Analysis) section

#from sklearn.decomposition   →   Imports the PCA class for
#import PCA                      dimensionality reduction

#pca = PCA(n_components = 2)  →   Creates a PCA object configured to reduce the data down to 2 principal
                              #components (from the original 13 features)

#X_train =                    →   Fits PCA on the training data and
#pca.fit_transform(X_train)      transforms it into 2 principal components (learns the principal components from the training set only)

#X_test = pca.transform        →   Transforms test data using the
#(X_test)                         same principal components learned from training data (ensures test set stays unseen/consistent)

#explained_variance =          →   Stores the proportion of total
#pca.explained_variance_ratio_    variance in the original 13 features that is captured by each of the 2 selected principal components


#This cell reduces the Wine dataset from 13 features down to just 2 principal components using PCA, and captures how much of the
#original data's variance is preserved — this sets up the data for both visualization (2D plotting) and training a classifier
#on the reduced feature space.

# Fitting Logistic Regression to the Training set
from sklearn.linear_model import LogisticRegression
classifier = LogisticRegression(random_state = 0)
classifier.fit(X_train, y_train)

#Word/Term                    Definition

#Fitting Logistic            →   Comment correctly describing this
#Regression to the                cell — training a Logistic
#Training set                     Regression model

#from sklearn.linear_model     →   Imports the Logistic Regression
#import LogisticRegression        class

#classifier =                  →   Creates a Logistic Regression model
#LogisticRegression                instance with a fixed random_state
#(random_state = 0)                for reproducible results

#classifier.fit                →   Trains the classifier on the
#(X_train, y_train)                PCA-reduced training features (2 components) and their corresponding labels


#This cell trains a Logistic Regression classifier on the 2-component PCA-reduced Wine data, setting up the model to
#later predict wine classes and be evaluated (likely followed by a confusion matrix and visualization of the decision
#boundary across the 2 principal components).

# Predicting the Test set results
y_pred = classifier.predict(X_test)

#Word/Term                    Definition

#Predicting the Test          →   Comment marking the start of the
#set results                       prediction section

#y_pred = classifier.predict   →   Uses the trained Logistic
#(X_test)                          Regression classifier to predict
                                #wine classes for the PCA-reduced
                                #test features (X_test), storing the
                                #predicted labels in y_pred


#This cell generates predictions on the unseen test set using the trained classifier — the next step will likely compare y_pred
#against the actual y_test values using a confusion matrix and an accuracy score to evaluate how well PCA + Logistic Regression
#performs on the Wine dataset.

# Making the Confusion Matrix
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, y_pred)

#Word/Term                    Definition

#Making the Confusion         →   Comment correctly describing this
#Matrix                            cell — building a confusion matrix

#from sklearn.metrics           →   Imports the function to compute a
#import confusion_matrix           confusion matrix (table of actual vs predicted classifications)

#cm = confusion_matrix          →   Builds the confusion matrix
#(y_test, y_pred)                  comparing true labels (y_test)
                                #against predicted labels (y_pred),
                                #showing how many wine samples were
                                #correctly/incorrectly classified into each class


#This cell evaluates how well the Logistic Regression model performed on the PCA-reduced (2-component) Wine test data by
#building a confusion matrix — this will show whether the 3 wine classes are being separated well using just 2 principal
#components, likely followed by a visualization of the decision boundary.

# Visualising the Training set results
from matplotlib.colors import ListedColormap
X_set, y_set = X_train, y_train
X1, X2 = np.meshgrid(np.arange(start = X_set[:, 0].min() - 1, stop = X_set[:, 0].max() + 1, step = 0.01),
                     np.arange(start = X_set[:, 1].min() - 1, stop = X_set[:, 1].max() + 1, step = 0.01))
plt.contourf(X1, X2, classifier.predict(np.array([X1.ravel(), X2.ravel()]).T).reshape(X1.shape),
             alpha = 0.75, cmap = ListedColormap(('red', 'green', 'blue')))
plt.xlim(X1.min(), X1.max())
plt.ylim(X2.min(), X2.max())
for i, j in enumerate(np.unique(y_set)):
    plt.scatter(X_set[y_set == j, 0], X_set[y_set == j, 1],
                c = ListedColormap(('red', 'green', 'blue'))(i), label = j)
plt.title('Logistic Regression (Training set)')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.legend()
plt.show()

#Word/Term                    Definition

# Visualising the             →   Comment marking the start of the
#Training set results             visualization section

#from matplotlib.colors        →   Imports ListedColormap to define
#import ListedColormap             custom colors for plotting different classes

#X_set, y_set =                →   Creates aliases X_set and y_set
#X_train, y_train                  pointing to the training data, so the same plotting code can be
                                #reused later for the test set

#X1, X2 = np.meshgrid          →   Creates a grid of points covering
#(np.arange(...), np.arange       the full range of both PCA
#(...))                            components (PC1 and PC2), with a
                                #small step (0.01) for a smooth
                                #decision boundary; range extended
                                #by ±1 beyond min/max values

#plt.contourf(X1, X2,          →   For every point on the grid,
#classifier.predict                predicts the class using the
#(np.array([X1.ravel(),            trained classifier, reshapes the
#X2.ravel()]).T)                   predictions to match the grid
#.reshape(X1.shape),                shape, then draws filled contour
#alpha = 0.75, cmap =               regions (with 75% transparency)
#ListedColormap                     showing the decision boundary —
#(('red','green','blue')))          colored red/green/blue for each of the 3 wine classes

#plt.xlim / plt.ylim           →   Sets the plot's x-axis and y-axis
#(X1.min(), X1.max()) /            limits to match the grid range
#(X2.min(), X2.max())

#for i, j in enumerate          →   Loops through each unique class
#(np.unique(y_set))                label (j) in y_set, with i as the loop index

#plt.scatter(X_set             →   Plots the actual training data
#[y_set == j, 0],                  points for class j, using PC1
#X_set[y_set == j, 1],              (column 0) and PC2 (column 1) as
#c = ListedColormap                 x/y coordinates, colored
#(('red','green','blue'))           according to its class
#(i), label = j)

#plt.title('Logistic           →   Sets the plot title
#Regression (Training set)')

#plt.xlabel('PC1') /            →   Labels the x-axis as "PC1" and
#plt.ylabel('PC2')                 y-axis as "PC2" (the two principal components from PCA)

#plt.legend()                   →   Displays a legend showing which color corresponds to which wine class

#plt.show()                     →   Renders and displays the final plot


#This cell visualizes how well Logistic Regression separates the 3 wine classes using just the 2 PCA components on the training
#set — the colored background regions show the model's decision boundaries, while the scattered points show where the actual
#training samples fall, making it easy to see if PCA + Logistic Regression cleanly separates the classes.

# Visualising the Test set results
from matplotlib.colors import ListedColormap
X_set, y_set = X_test, y_test
X1, X2 = np.meshgrid(np.arange(start = X_set[:, 0].min() - 1, stop = X_set[:, 0].max() + 1, step = 0.01),
                     np.arange(start = X_set[:, 1].min() - 1, stop = X_set[:, 1].max() + 1, step = 0.01))
plt.contourf(X1, X2, classifier.predict(np.array([X1.ravel(), X2.ravel()]).T).reshape(X1.shape),
             alpha = 0.75, cmap = ListedColormap(('red', 'green', 'blue')))
plt.xlim(X1.min(), X1.max())
plt.ylim(X2.min(), X2.max())
for i, j in enumerate(np.unique(y_set)):
    plt.scatter(X_set[y_set == j, 0], X_set[y_set == j, 1],
                c = ListedColormap(('red', 'green', 'blue'))(i), label = j)
plt.title('Logistic Regression (Test set)')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.legend()
plt.show()

#Word/Term                    Definition

#Visualising the Test        →   Comment marking the start of the
#set results                      test set visualization section

#from matplotlib.colors        →   Imports ListedColormap to define
#import ListedColormap             custom colors for plotting different classes

#X_set, y_set =                →   Creates aliases X_set and y_set,
#X_test, y_test                    this time pointing to the test
                                #data (instead of training data)

#X1, X2 = np.meshgrid          →   Creates a grid of points covering
#(np.arange(...), np.arange       the full range of both PCA
#(...))                            components (PC1 and PC2), with a
                                #small step (0.01) for a smooth
                                #decision boundary; range extended
                                #by ±1 beyond min/max values of the test set

#plt.contourf(X1, X2,          →   For every point on the grid,
#classifier.predict                predicts the class using the
#(np.array([X1.ravel(),            SAME trained classifier (already
#X2.ravel()]).T)                   fit on training data), draws
#.reshape(X1.shape),                filled contour regions (75%
#alpha = 0.75, cmap =               transparency) showing the
#ListedColormap                     decision boundary — colored
#(('red','green','blue')))          red/green/blue for each class

#plt.xlim / plt.ylim           →   Sets the plot's x-axis and y-axis
#(X1.min(), X1.max()) /            limits to match the test set's
#(X2.min(), X2.max())              grid range

#for i, j in enumerate          →   Loops through each unique class
#(np.unique(y_set))                label (j) found in the test set

#plt.scatter(X_set             →   Plots the actual test data points
#[y_set == j, 0],                  for class j, using PC1 (column 0)
#X_set[y_set == j, 1],              and PC2 (column 1) as x/y
#c = ListedColormap                 coordinates, colored according
#(('red','green','blue'))           to its true class
#(i), label = j)

#plt.title('Logistic           →   Sets the plot title, labeled
#Regression (Test set)')           "Test set" to distinguish from the training set plot

#plt.xlabel('PC1') /            →   Labels the x-axis as "PC1" and
#plt.ylabel('PC2')                 y-axis as "PC2"

#plt.legend()                   →   Displays a legend showing which
                                #color corresponds to which wine class

#plt.show()                     →   Renders and displays the final plot


#This cell visualizes how well the Logistic Regression model (trained earlier on the training set) generalizes to unseen
#test data — comparing this plot against the training set plot shows whether the decision boundary learned from training data
#also correctly separates the 3 wine classes in the test set, which is the real test of how well PCA + Logistic Regression
#performs on new data.