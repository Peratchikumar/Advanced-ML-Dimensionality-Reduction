#LDA

#Importing the libraries
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

#Word/Term                    Definition

#LDA                          →   Comment/title indicating this notebook covers Linear Discriminant
                                #Analysis — a dimensionality reduction technique that, unlike
                                #PCA, uses class labels to maximize separation between classes

#Importing the libraries      →   Comment marking the start of the import section

#import numpy as np            →   Loads numpy for numerical array operations

#import matplotlib.pyplot      →   Loads plotting library for
#as plt                            visualizations (e.g. decision boundary plots after LDA)

#import pandas as pd           →   Loads pandas for data manipulation and DataFrame operations


#This cell sets up the basic libraries needed to begin an LDA (Linear Discriminant Analysis) workflow — likely following the
#same pipeline as your PCA notebook (load Wine.csv, split into train/test, scale, apply LDA, train Logistic Regression, and
#visualize decision boundaries, but using LDA's supervised approach instead of PCA's unsupervised one.

#Importing the dataset
dataset = pd.read_csv('Wine.csv')
X = dataset.iloc[:, 0:13].values
y = dataset.iloc[:, 13].values

#Word/Term                    Definition

#Importing the dataset      →   Comment marking the start of the data loading section

#dataset = pd.read_csv        →   Loads the "Wine.csv" file into a
#('Wine.csv')                    pandas DataFrame

#X = dataset.iloc             →   Selects all rows and columns 0
#[:, 0:13].values                through 12 (13 columns total) as
                              #the independent features, converted
                              #to a numpy array

#y = dataset.iloc             →   Selects all rows of column index 13
#[:, 13].values                   (the 14th column) as the target
                              #variable, converted to a numpy array


#This cell loads the same Wine dataset used in the PCA notebook and splits it into independent features (X — 13 chemical properties)
#and the target variable (y — wine class) — since LDA is a supervised technique, having y available here matters
#even more than it did for PCA, as LDA will use these class labels directly when finding the components that best separate the classes.

#Splitting the dataset into the Training set and Test set
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 0)

#Word/Term                    Definition

#Splitting the dataset       →   Comment marking the start of the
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
#and LDA — identical setup to the PCA notebook, so results between the two dimensionality reduction techniques can be fairly compared later.

#Feature Scaling
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

#Word/Term                    Definition

#Feature Scaling              →   Comment marking the start of the
                              #feature scaling section

#from sklearn.preprocessing   →   Imports the StandardScaler class
#import StandardScaler           for standardizing features

#sc = StandardScaler()        →   Creates a StandardScaler object to
                              #standardize features (mean = 0, variance = 1)

#X_train =                    →   Fits the scaler on training data
#sc.fit_transform(X_train)       and transforms it (learns mean/std from training set only)

#X_test = sc.transform         →   Transforms test data using the
#(X_test)                        same scaler fitted on training data (prevents data leakage)


#This cell standardizes the Wine dataset's features before LDA — just like with PCA, LDA is sensitive to feature scale, so
#standardizing ensures no single feature (e.g. one with a much larger numeric range) disproportionately influences the discriminant components.

#Applying LDA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
lda = LDA(n_components = 2)
X_train = lda.fit_transform(X_train, y_train)
X_test = lda.transform(X_test)

#Word/Term                    Definition

#Applying LDA                 →   Comment marking the start of the
                              #LDA (Linear Discriminant Analysis) section

#from sklearn.discriminant_    →   Imports the LinearDiscriminantAnalysis
#analysis import                  class, aliased as LDA for shorter
#LinearDiscriminantAnalysis        reference
#as LDA

#lda = LDA(n_components = 2)   →   Creates an LDA object configured
                              #to reduce the data down to 2
                              #linear discriminants (from the
                              #original 13 features)

#X_train =                    →   Fits LDA on the training data
#lda.fit_transform                using BOTH features and labels
#(X_train, y_train)               (y_train), then transforms X_train
                              #into 2 discriminant components —
                              #unlike PCA, LDA needs the class
                              #labels to find components that best separate the classes

#X_test = lda.transform         →   Transforms test data using the
#(X_test)                          same discriminants learned from
                                #training data (no labels needed
                                #here, since LDA is already fitted)


#This cell reduces the Wine dataset from 13 features down to 2 linear discriminants using LDA — the key difference from PCA is
#that LDA uses the class labels (y_train) during fitting, so it finds components that maximize separation between the 3 wine
#classes, rather than just maximizing overall variance as PCA does. This usually means LDA will separate classes more cleanly
#than PCA when visualized.

#Fitting Logistic Regression to the Training set
from sklearn.linear_model import LogisticRegression
classifier = LogisticRegression(random_state = 0)
classifier.fit(X_train, y_train)

#Word/Term                    Definition

#Fitting Logistic              →   Comment correctly describing this
#Regression to the                 cell — training a Logistic
#Training set                      Regression model

#from sklearn.linear_model     →   Imports the Logistic Regression
#import LogisticRegression        class

#classifier =                  →   Creates a Logistic Regression model
#LogisticRegression                instance with a fixed random_state
#(random_state = 0)                for reproducible results

#classifier.fit                →   Trains the classifier on the
#(X_train, y_train)                LDA-reduced training features (2
                                #discriminant components) and their
                                #corresponding labels


#This cell trains a Logistic Regression classifier on the 2-component LDA-reduced Wine data — same setup as the PCA
#notebook, so the next steps (prediction, confusion matrix, and visualization) will let you directly compare how well
#LDA vs PCA prepares the data for this classifier.

#Predicting the Test set results
y_pred = classifier.predict(X_test)

#Word/Term                    Definition

#Predicting the Test          →   Comment marking the start of the
#set results                       prediction section

#y_pred = classifier.predict   →   Uses the trained Logistic
#(X_test)                          Regression classifier to predict
                                #wine classes for the LDA-reduced
                                #test features (X_test), storing the
                                #predicted labels in y_pred


#This cell generates predictions on the unseen test set using the classifier trained on LDA-reduced features — the next step will
#likely build a confusion matrix comparing y_pred against y_test, letting you check whether LDA's supervised approach produces
#fewer misclassifications than PCA did on the same Wine dataset.

#Making the Confusion Matrix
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


#This cell evaluates how well the Logistic Regression model performed on the LDA-reduced (2-component) Wine test data —
#Comparing this confusion matrix to the one from your PCA notebook will show whether LDA's supervised dimensionality
#reduction leads to fewer misclassifications than PCA's unsupervised approach on the same dataset.

#Visualising the Training set results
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
plt.xlabel('LD1')
plt.ylabel('LD2')
plt.legend()
plt.show()

#Word/Term                    Definition

#Visualising the               →   Comment marking the start of the
#Training set results              visualization section

#from matplotlib.colors        →   Imports ListedColormap to define
#import ListedColormap             custom colors for plotting different classes

#X_set, y_set =                →   Creates aliases X_set and y_set
#X_train, y_train                  pointing to the training data

#X1, X2 = np.meshgrid          →   Creates a grid of points covering
#(np.arange(...), np.arange       the full range of both LDA
#(...))                            components (LD1 and LD2), with a
                                #small step (0.01) for a smooth
                                #decision boundary; range extended
                                #by ±1 beyond min/max values

#plt.contourf(X1, X2,          →   For every point on the grid,
#classifier.predict                predicts the class using the
#(np.array([X1.ravel(),            trained classifier, reshapes the
#X2.ravel()]).T)                   predictions to match the grid
#.reshape(X1.shape),                shape, then draws filled contour
#alpha = 0.75, cmap =               regions (75% transparency)
#ListedColormap                     showing the decision boundary —
#(('red','green','blue')))          colored red/green/blue for each of the 3 wine classes

#plt.xlim / plt.ylim           →   Sets the plot's x-axis and y-axis
#(X1.min(), X1.max()) /            limits to match the grid range
#(X2.min(), X2.max())

#for i, j in enumerate          →   Loops through each unique class
#(np.unique(y_set))                label (j) in y_set

#plt.scatter(X_set             →   Plots the actual training data
#[y_set == j, 0],                  points for class j, using LD1
#X_set[y_set == j, 1],              (column 0) and LD2 (column 1) as
#c = ListedColormap                 x/y coordinates, colored
#(('red','green','blue'))           according to its class
#(i), label = j)

#plt.title('Logistic           →   Sets the plot title
#Regression (Training set)')

#plt.xlabel('LD1') /            →   Labels the x-axis as "LD1" and
#plt.ylabel('LD2')                 y-axis as "LD2" (the two linear
                                #discriminants from LDA — note this
                                #differs from the PCA notebook,
                                #which used 'PC1'/'PC2')

#plt.legend()                   →   Displays a legend showing which
                                #color corresponds to which wine class

#plt.show()                     →   Renders and displays the final plot


#This cell visualizes how well Logistic Regression separates the 3 wine classes using just the 2 LDA components on the training
#set. Since LDA explicitly optimizes for class separation (unlike PCA), you should expect to see cleaner, more distinct clusters
#here compared to the equivalent PCA training set plot.

#Visualising the Test set results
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
plt.xlabel('LD1')
plt.ylabel('LD2')
plt.legend()
plt.show()

#Word/Term                    Definition

#Visualising the Test          →   Comment marking the start of the
#set results                       test set visualization section

#from matplotlib.colors        →   Imports ListedColormap to define
#import ListedColormap             custom colors for plotting different classes

#X_set, y_set =                →   Creates aliases X_set and y_set,
#X_test, y_test                    this time pointing to the test
                                #data (instead of training data)

#X1, X2 = np.meshgrid          →   Creates a grid of points covering
#(np.arange(...), np.arange       the full range of both LDA
#(...))                            components (LD1 and LD2), with a
                                #small step (0.01) for a smooth
                                #decision boundary; range extended
                                #by ±1 beyond the min/max values of the
                                #test set

#plt.contourf(X1, X2,          →   For every point on the grid,
#classifier.predict                predicts the class using the
#(np.array([X1.ravel(),            SAME trained classifier (already
#X2.ravel()]).T)                   fit on training data, draws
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
#[y_set == j, 0],                  for class j, using LD1 (column 0)
#X_set[y_set == j, 1],              and LD2 (column 1) as x/y
#c = ListedColormap                 coordinates, colored according
#(('red','green','blue'))           to its true class
#(i), label = j)

#plt.title('Logistic           →   Sets the plot title, labeled
#Regression (Test set)')           "Test set" to distinguish from the training set plot

#plt.xlabel('LD1') /            →   Labels the x-axis as "LD1" and
#plt.ylabel('LD2')                 y-axis as "LD2"

#plt.legend()                   →   Displays a legend showing which color corresponds to which wine class

#plt.show()                     →   Renders and displays the final plot


#This cell tests how well the Logistic Regression model (trained on LDA-reduced training data) generalizes to unseen test data —
#comparing this plot to the LDA training set plot and to your PCA test set plot will show which dimensionality reduction
#technique gives cleaner class separation and better generalization on new Wine samples.





